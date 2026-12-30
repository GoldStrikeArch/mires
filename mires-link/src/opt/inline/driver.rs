//! Dynamic ready-queue DAG scheduling, metadata pooling, and whole-program inlining orchestration.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet};
use std::sync::{Arc, Condvar, Mutex};

use mires_object::index_vec::IndexVec;
use mires_object::jir::hash::{Hash128, Hasher128};

use crate::analysis::host_str_region::HostStrTypeMemo;
use crate::fast_hash::LookupMap;
use crate::item::JsName;
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::origin::{CallerLocation, OriginId};
use crate::jir::repr::{
    CarrierPolicy, Func, OpKind, PreAbi, RBlockId, RCallee, RTerm, VerifiedFunc,
};
use crate::jir::types::TypeId;
use crate::ptr_key::InternsKey;

use super::super::cfg::Cfg;
use super::cost::{callee_loop_shape, CostModel, CostPolicy};
use super::eligibility::{
    callee_is_closure, callee_is_inline_leaf, callee_takes_closure_param, count_direct_sites,
    has_param_carrier_mismatch, trivial_pure_leaf, virtualizable,
};
use super::remap::{
    DenseScratch, InternsDelta, InternsPool, InternsView, MetaRef, Metadata,
    PreparedCalleeTemplate, SameUnivGraph, SameUnivGraphCache, ScratchBackend, TypeTableLen,
    WorkMeta,
};
use super::scratch::{CheckedOutUniverse, UniverseScratchPool};
use super::sites::{in_same_scc, HostStrFnFacts, HostStrSiteCache, SiteCollector};
use super::worker::CallerWorker;
use super::{
    caller_probe_budget, BudgetReplayFail, InlineBudgetTrace, InlineConfig, InlineDecline,
    InlineIncrementalBudget, InlineIncrementalOutcome, InlineRunOutput, InlineStats, Site,
    WaveItemEntry, IMPORTED_PREINLINE_LEAF_MAX_BYTES, IMPORTED_PREINLINE_MAX_BYTES_SIZE,
    IMPORTED_PREINLINE_MAX_BYTES_SPEED, SHARED_CALLEE_FOOTPRINT,
    SPEED_EARLY_EXIT_SINGLE_LOOP_MAX_BYTES, SPEED_EXEMPT_GROWTH_CAP,
    SPEED_FAST_PATH_ACCESSOR_FOOTPRINT, SPEED_HOT_LOOP_CALLER_CAP,
    SPEED_LOOP_ACYCLIC_HELPER_FOOTPRINT, SPEED_LOOP_CALLEE_FOOTPRINT,
    SPEED_RECURSIVE_LOOP_CALLER_CAP, SPEED_SINGLE_LOOP_CLOSURE_HELPER_FOOTPRINT,
};

/// Stack size for DAG worker threads (8 MiB, matching `crate::par` and typical main-thread limits
/// so multi-threaded inlining never has less stack headroom than `MIRES_THREADS=1`).
const WORKER_STACK_SIZE: usize = 8 * 1024 * 1024;

/// Program budget threshold below which bounded topological wave commits are used instead of
/// speculating the entire DAG against round-start growth.
const SIZE_WAVE_BUDGET_THRESHOLD: u64 = 8_192;

/// Fixed deterministic chunk size for large topological levels in wave-commit mode (independent of
/// worker thread count so `MIRES_THREADS=1` and `MIRES_THREADS=N` produce bit-for-bit identical IR).
const SIZE_WAVE_CHUNK: usize = 256;

/// Per-caller overlay holding only modified hard-dependency callees visible to one DAG worker.
#[derive(Default)]
pub(super) struct LookupOverlay<'m> {
    pub(super) funcs: BTreeMap<JsName, Arc<VerifiedFunc<PreAbi>>>,
    pub(super) metadata: BTreeMap<JsName, WorkMeta<'m>>,
    pub(super) deltas: BTreeMap<JsName, Arc<InternsDelta>>,
    pub(super) sizes: BTreeMap<JsName, u64>,
}

/// Read-only view of the function and metadata tables shared across site collection and splicing.
#[derive(Clone, Copy)]
pub(super) struct SiteLookup<'a, 'm> {
    pub(super) funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    pub(super) metadata: &'a BTreeMap<JsName, Metadata<'m>>,
    pub(super) overlay: Option<&'a LookupOverlay<'m>>,
}

impl<'a, 'm> SiteLookup<'a, 'm> {
    pub(super) const fn plain(
        funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        metadata: &'a BTreeMap<JsName, Metadata<'m>>,
    ) -> Self {
        Self {
            funcs,
            metadata,
            overlay: None,
        }
    }

    pub(super) fn func(&self, name: &JsName) -> Option<&'a VerifiedFunc<PreAbi>> {
        if let Some(overlay) = self.overlay {
            if let Some(func) = overlay.funcs.get(name) {
                return Some(func.as_ref());
            }
        }
        self.funcs.get(name).and_then(|res| res.as_ref().ok())
    }

    pub(super) fn metadata(&self, name: &JsName) -> Option<MetaRef<'a>> {
        if let Some(overlay) = self.overlay {
            if let Some(meta) = overlay.metadata.get(name) {
                return Some(meta.as_ref());
            }
        }
        self.metadata.get(name).map(MetaRef::from_metadata)
    }

    pub(super) fn orig_universe(&self, name: &JsName) -> Option<&'m Interns> {
        self.metadata.get(name).map(|meta| meta.universe)
    }

    pub(super) fn universe_key(&self, name: &JsName) -> Option<InternsKey<'m>> {
        self.orig_universe(name).map(InternsKey::of)
    }

    pub(super) fn delta(&self, name: &JsName) -> Option<&'a InternsDelta> {
        self.overlay
            .and_then(|overlay| overlay.deltas.get(name).map(Arc::as_ref))
    }

    pub(super) fn is_overlaid(&self, name: &JsName) -> bool {
        self.overlay
            .is_some_and(|overlay| overlay.funcs.contains_key(name))
    }

    pub(super) fn size(&self, base_sizes: &BTreeMap<JsName, u64>, name: &JsName) -> Option<u64> {
        if let Some(overlay) = self.overlay {
            if let Some(&bytes) = overlay.sizes.get(name) {
                return Some(bytes);
            }
        }
        base_sizes.get(name).copied()
    }
}

/// ABI facts of one call site passed to `body_decline` and `prepare_callee_for_site`.
#[derive(Clone, Copy)]
pub(super) struct CallSiteAbi {
    pub(super) args_len: usize,
    pub(super) caller_caller_location: bool,
    pub(super) track_caller: CallerLocation,
}

/// Backing IR, metadata, and acceptance state for the caller currently being processed.
///
/// Couples the working IR directly with whether any site has been accepted yet, making the
/// impossible state "working IR points to `Accepted`, but `accepted` is `None`" unrepresentable
/// at compile time.
pub(super) enum CallerIr<'a, 'm> {
    /// No site has been accepted yet; working IR borrows the original verified caller directly.
    Initial {
        func: &'a VerifiedFunc<PreAbi>,
        metadata: Box<WorkMeta<'m>>,
    },
    /// At least one site has been accepted; `working` retains the uncleaned spliced IR when later
    /// unprocessed sites still index into it, or `None` to borrow [`AcceptedCaller::func`] directly.
    Accepted {
        accepted: Box<AcceptedCaller<'m>>,
        working: Option<Box<Func>>,
    },
}

/// Mutable state for the caller currently being processed.
pub(super) struct CallerState<'a, 'm> {
    pub(super) caller: &'a JsName,
    pub(super) ir: CallerIr<'a, 'm>,
    /// Block count of the uncleaned working caller IR (preserved for `probe_budget_exhausted`
    /// even when the uncleaned `Func` is moved into `clean_candidate` on the final site).
    pub(super) current_blocks: usize,
    pub(super) entry_bytes: u64,
    pub(super) limit: u64,
    pub(super) looping: IndexVec<RBlockId, bool>,
    pub(super) cold_diverging: IndexVec<RBlockId, bool>,
    pub(super) probes: u32,
    pub(super) start_growth: i64,
    pub(super) peak_budget_checked_delta: Option<i64>,
    pub(super) max_rejected_budget_delta: i64,
    pub(super) has_uncleaned_non_trivial_splice: bool,
}

pub(super) struct AcceptedUpdate<'m> {
    /// Retained uncleaned spliced IR when remaining unprocessed sites still reference original
    /// `(block, op)` indices; `None` reuses `func` directly via [`CallerIr::Accepted`].
    pub(super) current: Option<Func>,
    pub(super) current_blocks: usize,
    pub(super) func: VerifiedFunc<PreAbi>,
    pub(super) metadata: WorkMeta<'m>,
    pub(super) bytes: u64,
    pub(super) refs: BTreeSet<JsName>,
    pub(super) sites_applied: u32,
    pub(super) used_pool_interns: bool,
    pub(super) inlined_non_leaf: bool,
    pub(super) trivial_leaf_only: bool,
}

impl<'a, 'm> CallerState<'a, 'm> {
    #[inline]
    pub(super) fn current(&self) -> &Func {
        match &self.ir {
            CallerIr::Initial { func, .. } => func.as_func(),
            CallerIr::Accepted { accepted, working } => working
                .as_deref()
                .unwrap_or_else(|| accepted.func.as_func()),
        }
    }

    #[inline]
    pub(super) fn take_working_owned(&mut self) -> Func {
        match &mut self.ir {
            CallerIr::Initial { func, .. } => func.as_func().clone(),
            CallerIr::Accepted { accepted, working } => working
                .take()
                .map(|f| *f)
                .unwrap_or_else(|| accepted.func.as_func().clone()),
        }
    }

    #[inline]
    pub(super) fn carrier_policy(&self) -> CarrierPolicy {
        match &self.ir {
            CallerIr::Initial { func, .. } => func.carrier_policy(),
            CallerIr::Accepted { accepted, .. } => accepted.func.carrier_policy(),
        }
    }

    pub(super) fn into_accepted(self) -> Option<AcceptedCaller<'m>> {
        match self.ir {
            CallerIr::Initial { .. } => None,
            CallerIr::Accepted { accepted, .. } => Some(*accepted),
        }
    }

    pub(super) fn switch_to_accepted(&mut self) {
        if let CallerIr::Accepted { accepted, working } = &mut self.ir {
            *working = None;
            self.current_blocks = accepted.func.blocks.len();
        }
    }

    pub(super) fn metadata(&self) -> &WorkMeta<'m> {
        match &self.ir {
            CallerIr::Initial { metadata, .. } => metadata,
            CallerIr::Accepted { accepted, .. } => &accepted.metadata,
        }
    }

    pub(super) fn bytes(&self) -> u64 {
        match &self.ir {
            CallerIr::Initial { .. } => self.entry_bytes,
            CallerIr::Accepted { accepted, .. } => accepted.bytes,
        }
    }

    pub(super) fn applied_here(&self) -> u32 {
        match &self.ir {
            CallerIr::Initial { .. } => 0,
            CallerIr::Accepted { accepted, .. } => accepted.applied_here,
        }
    }

    pub(super) fn used_pool_interns(&self) -> bool {
        match &self.ir {
            CallerIr::Initial { .. } => false,
            CallerIr::Accepted { accepted, .. } => accepted.used_pool_interns,
        }
    }

    pub(super) fn is_looping(&self, block: RBlockId) -> bool {
        self.looping.get(block).copied().unwrap_or(false)
    }

    pub(super) fn is_cold_diverging(&self, block: RBlockId) -> bool {
        self.cold_diverging.get(block).copied().unwrap_or(false)
    }

    pub(super) fn record_rejected_budget_delta(&mut self, delta: i64) {
        if delta > self.max_rejected_budget_delta {
            self.max_rejected_budget_delta = delta;
        }
    }

    pub(super) fn probe_budget_exhausted(&self) -> bool {
        caller_probe_budget(self.current_blocks, self.bytes()).is_some_and(|cap| self.probes >= cap)
    }

    pub(super) fn speed_exempt_limit(&self) -> u64 {
        self.entry_bytes
            .max(SPEED_HOT_LOOP_CALLER_CAP)
            .saturating_add(SPEED_EXEMPT_GROWTH_CAP)
    }

    pub(super) fn record_accepted(&mut self, update: AcceptedUpdate<'m>) {
        let (prev_applied, prev_pool, prev_non_leaf) = match &self.ir {
            CallerIr::Initial { .. } => (0, false, false),
            CallerIr::Accepted { accepted, .. } => (
                accepted.applied_here,
                accepted.used_pool_interns,
                accepted.inlined_non_leaf,
            ),
        };
        self.current_blocks = update.current_blocks;
        self.has_uncleaned_non_trivial_splice |= !update.trivial_leaf_only;
        self.ir = CallerIr::Accepted {
            accepted: Box::new(AcceptedCaller {
                func: Arc::new(update.func),
                metadata: update.metadata,
                bytes: update.bytes,
                refs: update.refs,
                used_pool_interns: prev_pool || update.used_pool_interns,
                applied_here: prev_applied + update.sites_applied,
                inlined_non_leaf: prev_non_leaf || update.inlined_non_leaf,
            }),
            working: update.current.map(Box::new),
        };
    }
}

/// Verified result of atomically inlining every remaining call site to a sole-caller callee.
pub(super) struct InlinedBatch<'m> {
    pub(super) candidate: VerifiedFunc<PreAbi>,
    pub(super) metadata: WorkMeta<'m>,
    pub(super) after_bytes: u64,
    pub(super) refs: BTreeSet<JsName>,
    pub(super) sites_applied: u32,
    pub(super) cross_object: u32,
    pub(super) used_pool_interns: bool,
    pub(super) ticket: Option<super::cost::BudgetTicket>,
}

/// Read-only interns lookup strategy shared by [`SiteCollector`] across sequential pool runs and
/// parallel DAG/wave workers.
#[derive(Clone, Copy)]
pub(super) enum InternsResolver<'a> {
    Pool(&'a InternsPool<'a>),
    Direct {
        caller: &'a Interns,
        universe_overrides: &'a BTreeMap<InternsKey<'a>, &'a Interns>,
    },
}

impl<'a> InternsResolver<'a> {
    pub(super) fn caller_interns<'b>(self, meta: MetaRef<'b>) -> &'b Interns
    where
        'a: 'b,
    {
        match self {
            Self::Pool(pool) => pool.interns_of_ref(meta),
            Self::Direct { caller, .. } => caller,
        }
    }

    pub(super) fn callee_view<'b>(
        self,
        provider: MetaRef<'b>,
        delta: Option<&'b InternsDelta>,
    ) -> InternsView<'b>
    where
        'a: 'b,
    {
        let base = match self {
            Self::Pool(pool) => pool.interns_of_ref(provider),
            Self::Direct {
                universe_overrides, ..
            } => provider.resolve_interns(universe_overrides),
        };
        if let Some(delta) = delta {
            InternsView::Delta { base, delta }
        } else {
            InternsView::Full(base)
        }
    }
}

/// Snapshot token for rolling back speculative mutations to a caller's [`Interns`] table
/// (such as helper strings/types synthesized during a `HostIntrinsic::BoxRef`/`BoxMut` probe).
pub(super) struct CallerInternsMark<'m> {
    kind: CallerInternsMarkKind<'m>,
}

enum CallerInternsMarkKind<'m> {
    PoolInsertedFresh(InternsKey<'m>),
    PoolCheckpoint(
        InternsKey<'m>,
        mires_object::jir::interns::FullInternsCheckpoint,
    ),
    OwnedCheckpoint(mires_object::jir::interns::FullInternsCheckpoint),
    ScratchFreshCheckout,
    ScratchCheckpoint(mires_object::jir::interns::FullInternsCheckpoint),
}

pub(super) enum ImportBackend<'a, 'w, 'p, 'm> {
    Pool(&'p mut InternsPool<'m>),
    Scratch(ScratchBackend<'a, 'w, 'p, 'm>),
}

impl<'a, 'w, 'p, 'm> ImportBackend<'a, 'w, 'p, 'm> {
    pub(super) fn resolver<'s>(&'s self) -> InternsResolver<'s>
    where
        'm: 's,
        'w: 's,
    {
        match self {
            Self::Pool(pool) => InternsResolver::Pool(pool),
            Self::Scratch(scratch) => InternsResolver::Direct {
                caller: scratch.caller_interns(),
                universe_overrides: scratch.universe_overrides,
            },
        }
    }

    pub(super) fn caller_interns<'b>(&'b self, meta: &'b WorkMeta<'_>) -> &'b Interns
    where
        'm: 'b,
    {
        match self {
            Self::Pool(pool) => pool.interns_of_work(meta),
            Self::Scratch(scratch) => scratch.caller_interns(),
        }
    }

    /// Checks out mutable access to the caller's [`Interns`] table together with a rollback
    /// [`CallerInternsMark`] and `used_pool` flag so speculative synthesis can be undone cleanly
    /// if a probe fails verification or exceeds the cost budget.
    pub(super) fn caller_interns_mut_with_mark<'b>(
        &'b mut self,
        caller: &'b mut WorkMeta<'m>,
    ) -> (&'b mut Interns, CallerInternsMark<'m>, bool) {
        match self {
            Self::Pool(pool) => {
                if matches!(caller.interns, Cow::Borrowed(_)) {
                    let uk = caller.universe_key();
                    let inserted_fresh = !pool.has_universe(uk);
                    let target = pool.get_or_clone_universe_mut(uk, caller.interns.as_ref());
                    let mark = if inserted_fresh {
                        CallerInternsMark {
                            kind: CallerInternsMarkKind::PoolInsertedFresh(uk),
                        }
                    } else {
                        CallerInternsMark {
                            kind: CallerInternsMarkKind::PoolCheckpoint(
                                uk,
                                target.checkpoint_full(),
                            ),
                        }
                    };
                    (target, mark, true)
                } else {
                    let target = caller.interns.to_mut();
                    let mark = CallerInternsMark {
                        kind: CallerInternsMarkKind::OwnedCheckpoint(target.checkpoint_full()),
                    };
                    (target, mark, false)
                }
            }
            Self::Scratch(scratch) => {
                let was_none = scratch.checked_out.is_none();
                let co = scratch.checked_out.get_or_insert_with(|| {
                    scratch
                        .scratch_pool
                        .checkout(scratch.caller_base_key, scratch.caller_base)
                });
                let target = co.interns_mut();
                let mark = if was_none {
                    CallerInternsMark {
                        kind: CallerInternsMarkKind::ScratchFreshCheckout,
                    }
                } else {
                    CallerInternsMark {
                        kind: CallerInternsMarkKind::ScratchCheckpoint(target.checkpoint_full()),
                    }
                };
                caller.interns = Cow::Borrowed(caller.universe);
                (target, mark, true)
            }
        }
    }

    /// Rolls back mutations made after [`Self::caller_interns_mut_with_mark`].
    pub(super) fn rollback_caller_interns(
        &mut self,
        caller: &mut WorkMeta<'m>,
        mark: CallerInternsMark<'m>,
    ) {
        match (self, mark.kind) {
            (Self::Pool(pool), CallerInternsMarkKind::PoolInsertedFresh(uk)) => {
                pool.remove_universe_on_rollback(uk);
            }
            (Self::Pool(pool), CallerInternsMarkKind::PoolCheckpoint(uk, cp)) => {
                pool.rollback_universe(uk, cp);
            }
            (Self::Pool(_), CallerInternsMarkKind::OwnedCheckpoint(cp)) => {
                caller.interns.to_mut().rollback_full(cp, &[]);
            }
            (Self::Scratch(scratch), CallerInternsMarkKind::ScratchFreshCheckout) => {
                *scratch.checked_out = None;
            }
            (Self::Scratch(scratch), CallerInternsMarkKind::ScratchCheckpoint(cp)) => {
                if let Some(co) = scratch.checked_out.as_mut() {
                    co.interns_mut().rollback_full(cp, &[]);
                }
            }
            _ => unreachable!("invariant: CallerInternsMark must match the backend that minted it"),
        }
    }

    pub(super) fn callee_view<'b>(
        &'b self,
        provider: MetaRef<'b>,
        delta: Option<&'b InternsDelta>,
    ) -> InternsView<'b>
    where
        'm: 'b,
        'w: 'b,
    {
        let base = match self {
            Self::Pool(pool) => pool.interns_of_ref(provider),
            Self::Scratch(scratch) => provider.resolve_interns(scratch.universe_overrides),
        };
        if let Some(delta) = delta {
            InternsView::Delta { base, delta }
        } else {
            InternsView::Full(base)
        }
    }

    pub(super) fn import_in_place(
        &mut self,
        caller: &mut WorkMeta<'m>,
        mut provider: MetaRef<'_>,
        provider_uk: Option<InternsKey<'m>>,
        provider_delta: Option<&InternsDelta>,
        body: &Func,
        call: OriginId,
    ) -> Result<(Func, bool), InlineDecline> {
        // Under workspace-only S5 decoding, workspace callers carry `Some(origins)` while
        // external callees carry `None` (and vice versa). Normalize asymmetric pairs so
        // cross-boundary inlining maps callee ops to `call` without failing `OriginUnavailable`
        // or allocating origin tables on external callers.
        static EMPTY_ORIGINS: std::sync::OnceLock<crate::jir::origin::OriginTable> =
            std::sync::OnceLock::new();
        match (&caller.origins, provider.origins) {
            (Some(_), None) => {
                provider.origins =
                    Some(EMPTY_ORIGINS.get_or_init(|| {
                        crate::jir::origin::OriginTable::empty(crate::jir::StrId(0))
                    }));
            }
            (None, Some(_)) => {
                provider.origins = None;
            }
            _ => {}
        }
        match self {
            Self::Pool(pool) => {
                debug_assert!(
                    provider_delta.is_none(),
                    "sequential pool backend never reads overlay deltas"
                );
                pool.import_into_in_place(caller, provider, provider_uk, body, call)
            }
            Self::Scratch(scratch) => {
                scratch.import_in_place(caller, provider, provider_uk, provider_delta, body, call)
            }
        }
    }

    pub(super) fn import_template(
        &mut self,
        caller: &mut WorkMeta<'m>,
        provider: MetaRef<'_>,
        provider_uk: Option<InternsKey<'m>>,
        provider_delta: Option<&InternsDelta>,
        body: &Func,
    ) -> Result<PreparedCalleeTemplate, InlineDecline> {
        match self {
            Self::Pool(pool) => {
                debug_assert!(
                    provider_delta.is_none(),
                    "sequential pool backend never reads overlay deltas"
                );
                pool.import_template(caller, provider, provider_uk, body)
            }
            Self::Scratch(scratch) => {
                scratch.import_template(caller, provider, provider_uk, provider_delta, body)
            }
        }
    }
}

pub(super) struct AcceptedCaller<'m> {
    pub(super) func: Arc<VerifiedFunc<PreAbi>>,
    pub(super) metadata: WorkMeta<'m>,
    pub(super) bytes: u64,
    pub(super) refs: BTreeSet<JsName>,
    pub(super) used_pool_interns: bool,
    pub(super) applied_here: u32,
    pub(super) inlined_non_leaf: bool,
}

pub(super) struct CallerWorkResult<'m> {
    pub(super) accepted: Option<AcceptedCaller<'m>>,
    pub(super) entry_bytes: u64,
    pub(super) net_growth_charged: i64,
    pub(super) peak_budget_checked_delta: Option<i64>,
    pub(super) max_rejected_budget_delta: i64,
    pub(super) stats: InlineStats,
    pub(super) mutual_inlined: Vec<JsName>,
}

/// Completed hard-dependency snapshot handed from a finished callee SCC to dependent callers.
#[derive(Clone)]
struct ModifiedSnapshot<'m> {
    func: Arc<VerifiedFunc<PreAbi>>,
    metadata: WorkMeta<'m>,
    /// `Some` iff the callee accepted a cross-universe inline that appended entries beyond its
    /// base `Interns` table; `None` when its `Func` indexes strictly into its base `Interns`.
    delta: Option<Arc<InternsDelta>>,
    bytes: u64,
}

#[derive(Clone)]
struct CompletedSnapshot<'m> {
    wakes_parents: bool,
    modified: Option<ModifiedSnapshot<'m>>,
    mutual_inlined: Vec<JsName>,
}

struct MemberOutcome<'m> {
    node_i: usize,
    work_res: CallerWorkResult<'m>,
    worker_delta: Option<Arc<InternsDelta>>,
    min_rejected_budget_delta: Option<i64>,
    max_speed_ok_delta: Option<i64>,
}

struct SccOutcome<'m> {
    members: Vec<MemberOutcome<'m>>,
    peak_budget_checked_delta: Option<i64>,
}

impl SccOutcome<'_> {
    fn has_budget_conflict(&self, current_growth: i64, budget_limit: i64) -> bool {
        self.peak_budget_checked_delta
            .is_some_and(|peak| current_growth + peak > budget_limit)
    }
}

/// Observable summary of one sequential caller commit, used to verify whether a conflict rerun
/// diverged from the snapshot a speculative DAG worker published to dependent SCCs.
#[derive(Default)]
struct SeqCommitSummary {
    modified: bool,
    used_pool_interns: bool,
    bytes: Option<u64>,
    mutual_inlined: Vec<JsName>,
}

/// Block-count threshold separating critical-path heavy SCCs (scheduled globally heaviest-first)
/// from normal SCCs (scheduled by caller `InternsKey` locality to maximize `UniverseScratchPool`
/// and per-worker verified-type cache hits).
const HEAVY_SCC_BLOCKS: usize = 64;

struct InlineDag<'m> {
    nodes: Vec<JsName>,
    hard_edges: Vec<Vec<usize>>,
    sccs: Vec<Vec<usize>>,
    scc_of: Vec<usize>,
    scc_deps: Vec<Vec<usize>>,
    dependents: Vec<Vec<usize>>,
    /// Exact count of distinct external dependent SCCs that read `completed_nodes[node_i]`.
    node_ext_consumers: Vec<usize>,
    /// Whether each SCC contains at least one node able to reach `active_eligible` /
    /// `dirty_work_set` (always `true` when `skip_unreachable_ineligible == false`).
    scc_active: Vec<bool>,
    scc_priority: Vec<(usize, usize, std::cmp::Reverse<usize>)>,
    /// Primary caller [`InternsKey`] of each SCC for universe-locality worker scheduling.
    scc_universe: Vec<Option<InternsKey<'m>>>,
}

/// Ready-item scheduler combining global heaviest-first dispatch for critical-path heavy items
/// with per-[`InternsKey`] buckets for normal items so workers process consecutive callers from the
/// same CGU universe without thrashing `UniverseScratchPool`'s LRU.
#[derive(Default)]
struct UniverseReadyQueue<'m> {
    heavy: BinaryHeap<(usize, usize, std::cmp::Reverse<usize>)>,
    by_universe: BTreeMap<Option<InternsKey<'m>>, Vec<usize>>,
}

impl<'m> UniverseReadyQueue<'m> {
    fn push(
        &mut self,
        priority: (usize, usize, std::cmp::Reverse<usize>),
        universe: Option<InternsKey<'m>>,
        item: usize,
    ) {
        if priority.0 >= HEAVY_SCC_BLOCKS {
            self.heavy
                .push((priority.0, priority.1, std::cmp::Reverse(item)));
        } else {
            self.by_universe.entry(universe).or_default().push(item);
        }
    }

    fn pop(&mut self, preferred_universe: Option<InternsKey<'m>>) -> Option<usize> {
        if let Some((_, _, std::cmp::Reverse(item))) = self.heavy.pop() {
            return Some(item);
        }
        if let Some(uk) = preferred_universe {
            let key = Some(uk);
            if let Some(bucket) = self.by_universe.get_mut(&key) {
                let item = bucket.pop();
                if bucket.is_empty() {
                    self.by_universe.remove(&key);
                }
                if item.is_some() {
                    return item;
                }
            }
        }
        let best_key = self
            .by_universe
            .iter()
            .max_by_key(|(_, bucket)| bucket.len())
            .map(|(k, _)| *k)?;
        let bucket = self.by_universe.get_mut(&best_key)?;
        let item = bucket.pop();
        if bucket.is_empty() {
            self.by_universe.remove(&best_key);
        }
        item
    }
}

struct DagQueueState<'m> {
    ready: UniverseReadyQueue<'m>,
    remaining_deps: Vec<usize>,
    remaining_consumers: Vec<usize>,
    completed_nodes: Vec<Option<CompletedSnapshot<'m>>>,
    scc_outcomes: Vec<Option<SccOutcome<'m>>>,
    unfinished_sccs: usize,
}

type CrossVerifiedMap<'m> = BTreeMap<(InternsKey<'m>, TypeTableLen), HashSet<TypeId>>;
type SourceGraphSlot<'m> = (InternsKey<'m>, TypeTableLen, Arc<SameUnivGraph>);

struct CallerCacheHandles<'a, 'm> {
    base_cross_verified: Option<&'a mut CrossVerifiedMap<'m>>,
    caller_base_graph: Option<Arc<SameUnivGraph>>,
    last_source_graph: Option<SourceGraphSlot<'m>>,
    dce_workspace: &'a mut crate::opt::dce::DceWorkspace,
}

/// Per-worker reusable caches persisted across callers inside one immutable DAG or wave execution.
#[derive(Default)]
struct WorkerCaches<'m> {
    base_cross_verified_key: Option<(InternsKey<'m>, TypeTableLen)>,
    base_cross_verified: CrossVerifiedMap<'m>,
    last_caller_graph: Option<(InternsKey<'m>, TypeTableLen, usize, Arc<SameUnivGraph>)>,
    last_source_graph: Option<SourceGraphSlot<'m>>,
    dce_workspace: crate::opt::dce::DceWorkspace,
    host_str_type_memos: LookupMap<(InternsKey<'m>, TypeTableLen), HostStrTypeMemo>,
    host_str_fn_cache: LookupMap<JsName, HostStrFnFacts>,
}

impl<'m> WorkerCaches<'m> {
    fn prepare_for_caller(
        &mut self,
        caller_base_key: Option<InternsKey<'m>>,
        caller_base: &Interns,
    ) -> CallerCacheHandles<'_, 'm> {
        let base_types_len = TypeTableLen::of(caller_base);
        let base_sigs_len = caller_base.sigs.len();
        let caller_base_graph = caller_base_key.and_then(|uk| {
            self.last_caller_graph
                .as_ref()
                .and_then(|(g_uk, g_tlen, g_slen, g)| {
                    (*g_uk == uk && *g_tlen == base_types_len && *g_slen == base_sigs_len)
                        .then(|| Arc::clone(g))
                })
        });
        let last_source_graph = self.last_source_graph.take();
        let base_cross_verified = caller_base_key.map(|uk| {
            let key = (uk, base_types_len);
            if self.base_cross_verified_key != Some(key) {
                self.base_cross_verified.clear();
                self.base_cross_verified_key = Some(key);
            }
            &mut self.base_cross_verified
        });
        CallerCacheHandles {
            base_cross_verified,
            caller_base_graph,
            last_source_graph,
            dce_workspace: &mut self.dce_workspace,
        }
    }

    fn finish_caller(
        &mut self,
        caller_base_key: Option<InternsKey<'m>>,
        caller_base: &Interns,
        caller_graph: Option<Arc<SameUnivGraph>>,
        source_graph: Option<SourceGraphSlot<'m>>,
    ) {
        if let (Some(uk), Some(g)) = (caller_base_key, caller_graph) {
            self.last_caller_graph =
                Some((uk, TypeTableLen::of(caller_base), caller_base.sigs.len(), g));
        }
        if source_graph.is_some() {
            self.last_source_graph = source_graph;
        }
    }
}

struct WaveCaches<'a, 'm> {
    scratch_pool: &'a UniverseScratchPool<'m>,
    graph_cache: &'a SameUnivGraphCache<'m>,
    dense_scratches: &'a [Mutex<DenseScratch>],
}

struct DagSharedCx<'a, 'w, 'm> {
    config: &'a InlineConfig<'a>,
    policy: CostPolicy,
    budget: u64,
    base_growth: i64,
    debug_func_filter: Option<Arc<str>>,
    sizes: &'a BTreeMap<JsName, u64>,
    recursive: &'a HashSet<JsName>,
    base_mutual_callees: &'a BTreeSet<JsName>,
    initial_eligible: Option<&'a BTreeSet<JsName>>,
    read_only_callees: Option<&'a BTreeSet<JsName>>,
    preinline_imported: &'a HashSet<JsName>,
    funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    metadata: &'a BTreeMap<JsName, Metadata<'m>>,
    universe_overrides: &'a BTreeMap<InternsKey<'m>, &'w Interns>,
    dag: &'a InlineDag<'m>,
    scratch_pool: &'a UniverseScratchPool<'m>,
    graph_cache: &'a SameUnivGraphCache<'m>,
    host_str_fn_cache: &'a LookupMap<JsName, HostStrFnFacts>,
}

/// Shared execution context across callers for one inliner pass.
pub(super) struct InlineCx<'a, 'm> {
    pub(super) config: InlineConfig<'a>,
    pub(super) sizes: BTreeMap<JsName, u64>,
    pub(super) cost: CostModel,
    /// Precomputed set of recursive call-graph nodes (`O(1)` lookup replacing `Callgraph::recursive`'s
    /// linear scan over all SCCs).
    pub(super) recursive: HashSet<JsName>,
    /// Mutually-recursive sole-caller helpers already spliced into their sole caller (now dead).
    pub(super) inlined_mutual_callees: BTreeSet<JsName>,
    pub(super) pool: InternsPool<'m>,
    pub(super) share_interns: bool,
    pub(super) committed_universes: BTreeSet<InternsKey<'m>>,
    pub(super) pool_updated_callers: Vec<(JsName, InternsKey<'m>)>,
    /// Optional round-2 caller filter: when `Some`, only callers in this set are evaluated, and
    /// committing a modified caller dynamically inserts its direct callers from `callers_of`.
    pub(super) active_eligible: Option<BTreeSet<JsName>>,
    /// Full upward-closed dirty `work_set` during incremental Phase O (superset of
    /// `active_eligible` in inner rounds >= 1).
    pub(super) dirty_work_set: Option<&'a BTreeSet<JsName>>,
    /// Complete set of read-only `keep_set` callees loaded into `funcs` during incremental
    /// dirty-closure Phase O; never promoted into `active_eligible` or mutated.
    pub(super) read_only_callees: Option<&'a BTreeSet<JsName>>,
    /// Pre-inline structural DAG shapes for read-only `keep_set` callees loaded at post-round-0.
    pub(super) read_only_pre_shapes: Option<&'a BTreeMap<JsName, super::PreInlineCalleeShape>>,
    /// Compact imported callees promoted strictly by `expand_eligible_for_imported_preinline`.
    /// Because imported callees are never emitted into this partition's JS output, they run
    /// under a fixed local growth cap without charging `self.cost.growth`, recording into
    /// `InlineBudgetTrace` growth/wave items, or waking callers via `callers_of`, keeping full
    /// and dirty-closure incremental Phase O bit-exact.
    pub(super) preinline_imported: HashSet<JsName>,
    /// Currently executing wave level during incremental wave replay, paired with each `work_set`
    /// node's `(scc_full_level, is_multi_node_scc)` so dynamic wakeups inside `dirty_work_set`
    /// only avoid failing closed when full-mode wave order is provably identical.
    pub(super) active_wave_level: Option<u32>,
    pub(super) work_wave_info: HashMap<JsName, (u32, bool)>,
    pub(super) prev_item_levels: Option<&'a BTreeMap<JsName, u32>>,
    pub(super) callers_of: LookupMap<&'a str, Vec<&'a JsName>>,
    /// Callers whose edge to a large shared callee was speculatively omitted from the dependency
    /// DAG; re-queued into `fixup_callers` if that callee ever shrinks below the qualifying
    /// footprint.
    pub(super) deferred_callers_of: BTreeMap<JsName, Vec<JsName>>,
    pub(super) fixup_callers: BTreeSet<JsName>,
    pub(super) fixup_shrunk_callees: BTreeSet<JsName>,
    pub(super) stats: InlineStats,
    pub(super) dce_workspace: crate::opt::dce::DceWorkspace,
    /// Optional per-caller positive growth deltas recorded when `record_budget_trace` or
    /// `incremental_budget` is active.
    pub(super) track_item_growth: bool,
    pub(super) recorded_item_growth: BTreeMap<JsName, i64>,
    /// When `Some`, moves each mutated caller's pre-mutation `VerifiedFunc<PreAbi>` out of `funcs`
    /// via `std::mem::replace` (zero clones) on its first commit in this round.
    pub(super) pre_mutation_funcs: Option<BTreeMap<JsName, VerifiedFunc<PreAbi>>>,
    /// Growth baseline at the start of the active topological level during incremental wave
    /// replay, paired with the maximum `BudgetChecked` peak delta and minimum rejected budget
    /// delta committed in that level.
    pub(super) level_entry_growth: i64,
    pub(super) level_peak_budget_delta: Option<i64>,
    pub(super) level_min_rejected_delta: Option<i64>,
    /// Current wave-level (or fixup-phase) accepted/rejected budget-after extremes, plus
    /// round-wide extremes recorded into [`InlineBudgetTrace`].
    pub(super) cur_max_accepted_after: Option<i64>,
    pub(super) cur_min_rejected_after: Option<i64>,
    pub(super) round_max_accepted_after: i64,
    pub(super) round_min_rejected_after: i64,
    /// Non-empty iff an initially-ineligible node (e.g. an external `inline_import` calling back
    /// into `work_set`) was dynamically promoted into `active_eligible` during commit.
    pub(super) dynamic_external_eligible: bool,
    /// When `Some`, records per-item canonical [`WaveItemEntry`] entries during
    /// `run_inline_dag_waves` while `record_budget_trace` is active.
    pub(super) cur_level_items: Option<Vec<WaveItemEntry>>,
    pub(super) cur_item_max_accepted: Option<i64>,
    pub(super) cur_item_min_rejected: Option<i64>,
    /// Cross-wave per-function cache of `host_str_region` local predicates, invalidated per
    /// mutated caller in `commit_caller_result`.
    pub(super) host_str_fn_cache: LookupMap<JsName, HostStrFnFacts>,
    /// Per-universe cycle-safe type-predicate memo for sequential site collection and DAG
    /// dependency scanning, keyed by lifetime-branded `(InternsKey<'m>, TypeTableLen)`.
    pub(super) host_str_type_memos: LookupMap<(InternsKey<'m>, TypeTableLen), HostStrTypeMemo>,
}

impl<'a, 'm> InlineCx<'a, 'm> {
    pub(super) fn new(
        config: InlineConfig<'a>,
        share_interns: bool,
        eligible_callers: Option<BTreeSet<JsName>>,
    ) -> Self {
        let _prof = crate::profile::scope("inline.cx_init");
        // Run aggressive speed-first inlining only in the post-representation O pass for non-size
        // optimized profiles (`ReleaseSpeed` / `ReleaseFast`), keeping `ReleaseSize` on the compact
        // size-first `CostModel` (tight shared-callee cap, net <= 0 growth rule, small program
        // budget, batched trivial-leaf cleanup) and keeping pre-repr carrier analysis
        // (`NativeVec`/`NativeMap`/`HostString`) clean.
        let policy = if config.allow_std_post_repr
            && config.profile != Some(crate::opts::Profile::ReleaseSize)
        {
            CostPolicy::SpeedFirst
        } else {
            CostPolicy::SizeFirst
        };
        let sizes = config.sizes.clone();
        let cost = CostModel::new(policy, config.program_bytes);
        let mut recursive = HashSet::new();
        if config.graph.sccs.len() <= 1 {
            if let Some(scc) = config.graph.sccs.first() {
                for name in scc {
                    if config.graph.recursive(name) {
                        recursive.insert(name.clone());
                    }
                }
            }
        } else {
            for scc in &config.graph.sccs {
                if scc.len() > 1 {
                    for name in scc {
                        recursive.insert(name.clone());
                    }
                }
            }
            for (caller, callees) in &config.graph.callees {
                if callees.contains(caller) {
                    recursive.insert(caller.clone());
                }
            }
        }
        let mut callers_of: LookupMap<&'a str, Vec<&'a JsName>> = LookupMap::default();
        if eligible_callers.is_some() {
            for (caller, callees) in &config.graph.callees {
                for callee in callees {
                    callers_of.entry(callee.as_str()).or_default().push(caller);
                }
            }
        }
        Self {
            config,
            sizes,
            cost,
            recursive,
            inlined_mutual_callees: BTreeSet::new(),
            pool: InternsPool::new(),
            share_interns,
            committed_universes: BTreeSet::new(),
            pool_updated_callers: Vec::new(),
            active_eligible: eligible_callers,
            dirty_work_set: None,
            read_only_callees: None,
            read_only_pre_shapes: None,
            preinline_imported: HashSet::new(),
            active_wave_level: None,
            work_wave_info: HashMap::new(),
            prev_item_levels: None,
            callers_of,
            deferred_callers_of: BTreeMap::new(),
            fixup_callers: BTreeSet::new(),
            fixup_shrunk_callees: BTreeSet::new(),
            stats: InlineStats::default(),
            dce_workspace: crate::opt::dce::DceWorkspace::default(),
            track_item_growth: false,
            recorded_item_growth: BTreeMap::new(),
            pre_mutation_funcs: None,
            level_entry_growth: 0,
            level_peak_budget_delta: None,
            level_min_rejected_delta: None,
            cur_max_accepted_after: None,
            cur_min_rejected_after: None,
            round_max_accepted_after: 0,
            round_min_rejected_after: i64::MAX,
            dynamic_external_eligible: false,
            cur_level_items: None,
            cur_item_max_accepted: None,
            cur_item_min_rejected: None,
            host_str_fn_cache: LookupMap::new(),
            host_str_type_memos: LookupMap::new(),
        }
    }

    pub(super) fn with_dirty_work_set(
        mut self,
        dirty_work_set: Option<&'a BTreeSet<JsName>>,
    ) -> Self {
        self.dirty_work_set = dirty_work_set;
        self
    }

    pub(super) fn with_read_only_callees(
        mut self,
        read_only_callees: Option<&'a BTreeSet<JsName>>,
    ) -> Self {
        self.read_only_callees = read_only_callees;
        self
    }

    pub(super) fn with_read_only_pre_shapes(
        mut self,
        read_only_pre_shapes: Option<&'a BTreeMap<JsName, super::PreInlineCalleeShape>>,
    ) -> Self {
        self.read_only_pre_shapes = read_only_pre_shapes;
        self
    }

    pub(super) fn with_prev_item_levels(
        mut self,
        prev_item_levels: Option<&'a BTreeMap<JsName, u32>>,
    ) -> Self {
        self.prev_item_levels = prev_item_levels;
        self
    }

    pub(super) fn collect_sites(
        &mut self,
        caller: &JsName,
        func: &Func,
        caller_metadata: &Metadata<'m>,
        lookup: SiteLookup<'_, 'm>,
    ) -> Vec<Site> {
        let mut host_str_cache = HostStrSiteCache {
            type_memos: &mut self.host_str_type_memos,
            seed_fn_cache: None,
            fn_cache: &mut self.host_str_fn_cache,
        };
        let collector = SiteCollector {
            config: &self.config,
            policy: self.cost.policy,
            resolver: InternsResolver::Pool(&self.pool),
            recursive: &self.recursive,
            base_mutual_callees: &self.inlined_mutual_callees,
            local_mutual_callees: &[],
        };
        collector.collect_sites_cached(
            caller,
            func,
            MetaRef::from_metadata(caller_metadata),
            lookup,
            Some(&mut self.stats),
            &mut host_str_cache,
        )
    }

    pub(super) fn collect_sites_silent(
        &mut self,
        caller: &JsName,
        func: &Func,
        caller_metadata: &Metadata<'m>,
        lookup: SiteLookup<'_, 'm>,
    ) -> Vec<Site> {
        let mut host_str_cache = HostStrSiteCache {
            type_memos: &mut self.host_str_type_memos,
            seed_fn_cache: None,
            fn_cache: &mut self.host_str_fn_cache,
        };
        let collector = SiteCollector {
            config: &self.config,
            policy: self.cost.policy,
            resolver: InternsResolver::Pool(&self.pool),
            recursive: &self.recursive,
            base_mutual_callees: &self.inlined_mutual_callees,
            local_mutual_callees: &[],
        };
        collector.collect_sites_cached(
            caller,
            func,
            MetaRef::from_metadata(caller_metadata),
            lookup,
            None,
            &mut host_str_cache,
        )
    }

    /// Collects hard inlining dependency edges for `caller` (filtering out non-inlinable indirect,
    /// drop, standard-op, recursive, and `#[inline(never)]` edges) and records speculatively
    /// deferred large-shared edges into `self.deferred_callers_of`.
    pub(super) fn collect_inline_dep_edges(
        &mut self,
        caller: &JsName,
        nodes: &[JsName],
        node_idx: &HashMap<&str, usize>,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        metadata: &BTreeMap<JsName, Metadata<'m>>,
    ) -> Vec<usize> {
        let (Some(Ok(func)), Some(caller_meta)) = (funcs.get(caller), metadata.get(caller)) else {
            return Vec::new();
        };
        let speed = self.cost.is_speed();
        let defer_margin: u64 = if speed {
            2_048
        } else if matches!(self.config.profile, Some(crate::opts::Profile::ReleaseSize)) {
            SPEED_FAST_PATH_ACCESSOR_FOOTPRINT
        } else {
            512
        };
        let caller_interns = self.pool.interns_of(caller_meta);
        let caller_retargets = self.config.call_retargets.and_then(|map| map.get(caller));
        let direct_site_counts = if speed {
            count_direct_sites(func, caller_interns)
        } else {
            BTreeMap::new()
        };
        let mut lazy_looping: Option<IndexVec<RBlockId, bool>> = None;
        let mut seen_hard: HashSet<usize> = HashSet::new();
        let mut seen_deferred: HashSet<usize> = HashSet::new();
        let mut hard = Vec::new();
        let caller_uk = MetaRef::from_metadata(caller_meta)
            .interns_is_borrowed
            .then(|| InternsKey::of(caller_meta.universe));
        let allow_std_post_repr = self.config.allow_std_post_repr;
        let fat_str = self.config.fat_str;
        let mut host_str_cache = HostStrSiteCache {
            type_memos: &mut self.host_str_type_memos,
            seed_fn_cache: None,
            fn_cache: &mut self.host_str_fn_cache,
        };
        let mut lazy_caller_requires_bytes: Option<bool> = None;
        let mut get_caller_requires_bytes = || -> bool {
            *lazy_caller_requires_bytes.get_or_insert_with(|| {
                allow_std_post_repr
                    && !fat_str
                    && host_str_cache.func_locally_requires_bytes(
                        caller,
                        func,
                        caller_interns,
                        caller_uk,
                        true,
                    )
            })
        };
        let collector = SiteCollector {
            config: &self.config,
            policy: self.cost.policy,
            resolver: InternsResolver::Pool(&self.pool),
            recursive: &self.recursive,
            base_mutual_callees: &self.inlined_mutual_callees,
            local_mutual_callees: &[],
        };
        for (block_id, block) in func.blocks.iter_enumerated() {
            for op_index in 0..block.op_count() {
                let Some(op) = block.op(op_index) else {
                    continue;
                };
                // Post-repr `HostIntrinsic::BoxRef` / `BoxMut` closures are SSA-inlined directly
                // inside `CallerWorker::try_inline_host_box_borrow_closures`; add a hard DAG edge
                // so the closure body optimizes bottom-up before its caller and is visible in
                // parallel workers' `LookupOverlay`.
                if allow_std_post_repr {
                    if let Some(cl_name) = super::worker::resolve_host_box_borrow_closure_name(
                        func,
                        op,
                        caller_interns,
                        self.config.items,
                    ) {
                        if cl_name.as_str() != caller.as_str() {
                            if let Some(&callee_i) = node_idx.get(cl_name.as_str()) {
                                if !seen_hard.contains(&callee_i) {
                                    let callee = &nodes[callee_i];
                                    let retargeted = self
                                        .config
                                        .call_retargets
                                        .and_then(|map| map.get(cl_name.as_str()))
                                        .is_some_and(|retargets| !retargets.is_empty());
                                    if !retargeted
                                        && !self.recursive.contains(callee)
                                        && (self.config.zombie_free)(callee)
                                        && metadata
                                            .get(callee)
                                            .is_some_and(|cm| caller_meta.compatible(cm))
                                        && funcs.get(callee).is_some_and(|res| {
                                            res.as_ref().is_ok_and(|cf| {
                                                !cf.sig.abi.caller_location
                                                    && !cf.sig.abi.inline.is_never()
                                            })
                                        })
                                    {
                                        seen_hard.insert(callee_i);
                                        hard.push(callee_i);
                                    }
                                }
                            }
                        }
                        continue;
                    }
                }
                let OpKind::Call {
                    callee: RCallee::Direct { item, link_name },
                    args,
                    track_caller,
                    semantic,
                } = &op.kind
                else {
                    continue;
                };
                if semantic.is_host() {
                    continue;
                }
                if caller_retargets.is_some_and(|retargets| retargets.contains_key(item)) {
                    continue;
                }
                if block.is_invoke_op(op_index) {
                    let unwind_uses_result = matches!(
                        &block.term,
                        RTerm::Invoke { unwind, .. }
                            if op.result.is_some_and(|r| unwind.args.contains(&r))
                    );
                    if !(speed || self.config.allow_std_post_repr) || unwind_uses_result {
                        continue;
                    }
                }
                if !collector.call_semantic_allowed(
                    func,
                    caller_interns,
                    semantic,
                    args,
                    &mut get_caller_requires_bytes,
                ) {
                    continue;
                }
                let Some(callee_str) = caller_interns.str(*link_name) else {
                    continue;
                };
                if callee_str == caller.as_str() {
                    continue;
                }
                let Some(&callee_i) = node_idx.get(callee_str) else {
                    continue;
                };
                if seen_hard.contains(&callee_i) {
                    continue;
                }
                if self
                    .config
                    .call_retargets
                    .and_then(|map| map.get(callee_str))
                    .is_some_and(|retargets| !retargets.is_empty())
                {
                    continue;
                }
                let callee = &nodes[callee_i];
                let is_sole = (self.config.sole_referrer)(callee, caller);
                if self.recursive.contains(callee) {
                    let allow_rec_edge = speed
                        && (!in_same_scc(self.config.graph, caller, callee)
                            || (is_sole
                                && matches!(
                                    direct_site_counts.get(callee_str).copied().unwrap_or(0),
                                    1 | 2
                                ))
                            || {
                                let caller_bytes =
                                    self.config.sizes.get(caller).copied().unwrap_or(u64::MAX);
                                let callee_bytes =
                                    self.config.sizes.get(callee).copied().unwrap_or(u64::MAX);
                                caller_bytes <= SPEED_RECURSIVE_LOOP_CALLER_CAP
                                    && callee_bytes <= SPEED_LOOP_ACYCLIC_HELPER_FOOTPRINT
                                    && (caller_bytes, caller.as_str())
                                        > (callee_bytes, callee.as_str())
                            });
                    if !allow_rec_edge {
                        continue;
                    }
                }
                if !(self.config.zombie_free)(callee) {
                    continue;
                }
                let Some(callee_meta) = metadata.get(callee) else {
                    continue;
                };
                if !caller_meta.compatible(callee_meta) {
                    continue;
                }
                let Some(Ok(callee_func)) = funcs.get(callee) else {
                    continue;
                };
                if callee_func.sig.abi.inline.is_never()
                    || (!speed && callee_func.sig.abi.spread.is_some())
                    || (callee_func.sig.abi.caller_location && track_caller.is_not_tracked())
                    || (!callee_func.sig.abi.caller_location && track_caller.is_tracked())
                {
                    continue;
                }
                let callee_interns = InternsView::Full(self.pool.interns_of(callee_meta));
                if collector.is_protected_callee(
                    callee,
                    callee_func,
                    callee_interns,
                    callee_meta.origins.is_none(),
                    &mut get_caller_requires_bytes,
                    semantic,
                    is_sole,
                ) || collector.is_protected_const_encode_utf8_site(
                    func,
                    block_id,
                    callee.as_str(),
                    callee_func,
                    args,
                ) {
                    continue;
                }
                if has_param_carrier_mismatch(func, callee_func, args) {
                    continue;
                }
                let callee_is_trivial_leaf = self
                    .read_only_pre_shapes
                    .and_then(|shapes| shapes.get(callee))
                    .map_or_else(|| trivial_pure_leaf(callee_func), |s| s.trivial_pure_leaf);
                let is_hard = self.sizes.get(callee).is_none_or(|&b| b <= defer_margin)
                    || is_sole
                    || callee_is_trivial_leaf
                    || {
                        let looping = lazy_looping
                            .get_or_insert_with(|| IndexVec::from(Cfg::of(func).looping_blocks()));
                        looping.get(block_id).copied().unwrap_or(false)
                            && args
                                .iter()
                                .map(|arg| func.values[*arg].ty)
                                .chain(op.result.map(|r| func.values[r].ty))
                                .any(|ty| virtualizable(&caller_interns.types, ty))
                    };
                if is_hard {
                    seen_hard.insert(callee_i);
                    hard.push(callee_i);
                } else if seen_deferred.insert(callee_i) {
                    self.deferred_callers_of
                        .entry(callee.clone())
                        .or_default()
                        .push(caller.clone());
                }
            }
        }
        hard.sort_unstable();
        hard
    }

    /// Computes the set of nodes in `self.config.graph` that can reach at least one node in
    /// `eligible` along direct/callgraph edges (reverse BFS over `self.callers_of`).
    fn compute_can_reach_eligible<'n>(&'n self, eligible: &'n BTreeSet<JsName>) -> HashSet<&'n str>
    where
        'a: 'n,
    {
        let mut reachable: HashSet<&str> = HashSet::with_capacity(eligible.len() * 2);
        let mut stack: Vec<&str> = Vec::with_capacity(eligible.len());
        for name in eligible {
            if reachable.insert(name.as_str()) {
                stack.push(name.as_str());
            }
        }
        while let Some(cur) = stack.pop() {
            if let Some(parents) = self.callers_of.get(cur) {
                for parent in parents {
                    if reachable.insert(parent.as_str()) {
                        stack.push(parent.as_str());
                    }
                }
            }
        }
        reachable
    }

    /// Builds the inlining dependency DAG over only genuinely inlinable call edges, breaking fake
    /// SCCs and sequential chains caused by indirect calls, drop glue, non-inlinable standard ops,
    /// and large shared callees.
    ///
    /// When `skip_unreachable_ineligible` is `true` and `self.active_eligible` is `Some`, nodes
    /// that can neither reach any eligible caller (upward via `callers_of`) nor be reached as a
    /// non-cached imported dependency of an eligible caller (downward via `callees`, excluding
    /// `read_only_post_sizes`) never execute or change Tarjan order for eligible SCCs, so their
    /// `hard_edges` stay empty in O(1).
    fn build_inline_dag(
        &mut self,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        metadata: &BTreeMap<JsName, Metadata<'m>>,
        skip_unreachable_ineligible: bool,
        read_only_post_sizes: Option<&BTreeMap<JsName, u64>>,
        expand_preinline: bool,
    ) -> (InlineDag<'m>, Vec<JsName>) {
        let nodes: Vec<JsName> = self
            .config
            .graph
            .sccs
            .iter()
            .flat_map(|scc| scc.iter().cloned())
            .collect();
        if nodes.is_empty() {
            return (
                InlineDag {
                    nodes,
                    hard_edges: Vec::new(),
                    sccs: Vec::new(),
                    scc_of: Vec::new(),
                    scc_deps: Vec::new(),
                    dependents: Vec::new(),
                    node_ext_consumers: Vec::new(),
                    scc_active: Vec::new(),
                    scc_priority: Vec::new(),
                    scc_universe: Vec::new(),
                },
                Vec::new(),
            );
        }
        let node_idx: HashMap<&str, usize> = nodes
            .iter()
            .enumerate()
            .map(|(i, name)| (name.as_str(), i))
            .collect();
        let (mut node_active, scan_edges): (Vec<bool>, Vec<bool>) = if skip_unreachable_ineligible {
            if let Some(elig) = self.dirty_work_set.or(self.active_eligible.as_ref()) {
                let can_reach = self.compute_can_reach_eligible(elig);
                let active: Vec<bool> = nodes
                    .iter()
                    .map(|name| can_reach.contains(name.as_str()))
                    .collect();
                let scan = if expand_preinline && self.active_eligible.is_some() {
                    let mut scan_names = can_reach;
                    let mut down_stack: Vec<&str> = elig.iter().map(JsName::as_str).collect();
                    let mut seen_down: HashSet<&str> = down_stack.iter().copied().collect();
                    while let Some(cur) = down_stack.pop() {
                        if let Some(callees) = self.config.graph.callees.get(cur) {
                            for callee in callees {
                                if self.read_only_callees.is_some_and(|ro| ro.contains(callee))
                                    || read_only_post_sizes
                                        .is_some_and(|ro| ro.contains_key(callee))
                                {
                                    continue;
                                }
                                if seen_down.insert(callee.as_str()) {
                                    scan_names.insert(callee.as_str());
                                    down_stack.push(callee.as_str());
                                }
                            }
                        }
                    }
                    nodes
                        .iter()
                        .map(|name| scan_names.contains(name.as_str()))
                        .collect()
                } else {
                    active.clone()
                };
                (active, scan)
            } else {
                (vec![true; nodes.len()], vec![true; nodes.len()])
            }
        } else {
            (vec![true; nodes.len()], vec![true; nodes.len()])
        };
        let mut hard_edges: Vec<Vec<usize>> = Vec::with_capacity(nodes.len());
        for (node_i, caller) in nodes.iter().enumerate() {
            if scan_edges[node_i] {
                hard_edges.push(
                    self.collect_inline_dep_edges(caller, &nodes, &node_idx, funcs, metadata),
                );
            } else {
                hard_edges.push(Vec::new());
            }
        }
        let sccs =
            crate::analysis::graph::tarjan_scc(nodes.len(), |i| hard_edges[i].iter().copied());
        let added_preinline = if expand_preinline && self.active_eligible.is_some() {
            self.expand_eligible_for_imported_preinline(
                &nodes,
                &hard_edges,
                &sccs,
                &mut node_active,
                funcs,
                metadata,
                read_only_post_sizes,
            )
        } else {
            Vec::new()
        };
        let mut scc_of = vec![0usize; nodes.len()];
        let mut scc_active = vec![false; sccs.len()];
        for (scc_idx, members) in sccs.iter().enumerate() {
            let mut active = false;
            for &node_i in members {
                scc_of[node_i] = scc_idx;
                active |= node_active[node_i];
            }
            scc_active[scc_idx] = active;
        }
        let mut scc_deps: Vec<Vec<usize>> = vec![Vec::new(); sccs.len()];
        let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); sccs.len()];
        let mut node_ext_consumers = vec![0usize; nodes.len()];
        let mut scc_priority: Vec<(usize, usize, std::cmp::Reverse<usize>)> =
            Vec::with_capacity(sccs.len());
        let mut scc_universe: Vec<Option<InternsKey<'m>>> = Vec::with_capacity(sccs.len());
        for (scc_idx, members) in sccs.iter().enumerate() {
            if !scc_active[scc_idx] {
                scc_priority.push((0, 0, std::cmp::Reverse(scc_idx)));
                scc_universe.push(None);
                continue;
            }
            let mut deps: Vec<usize> = Vec::new();
            let mut seen_ext_callees: BTreeSet<usize> = BTreeSet::new();
            let mut total_blocks = 0usize;
            let mut total_hard_edges = 0usize;
            let mut primary_univ: Option<InternsKey<'m>> = None;
            for &node_i in members {
                if primary_univ.is_none() {
                    primary_univ = metadata.get(&nodes[node_i]).map(InternsPool::universe_key);
                }
                if let Some(Ok(func)) = funcs.get(&nodes[node_i]) {
                    total_blocks += func.blocks.len();
                }
                total_hard_edges += hard_edges[node_i].len();
                for &callee_i in &hard_edges[node_i] {
                    let callee_scc = scc_of[callee_i];
                    if callee_scc != scc_idx {
                        deps.push(callee_scc);
                        if scc_active[callee_scc] && seen_ext_callees.insert(callee_i) {
                            node_ext_consumers[callee_i] += 1;
                        }
                    }
                }
            }
            deps.sort_unstable();
            deps.dedup();
            for &callee_scc in &deps {
                dependents[callee_scc].push(scc_idx);
            }
            scc_deps[scc_idx] = deps;
            scc_priority.push((total_blocks, total_hard_edges, std::cmp::Reverse(scc_idx)));
            scc_universe.push(primary_univ);
        }
        (
            InlineDag {
                nodes,
                hard_edges,
                sccs,
                scc_of,
                scc_deps,
                dependents,
                node_ext_consumers,
                scc_active,
                scc_priority,
                scc_universe,
            },
            added_preinline,
        )
    }

    pub(super) fn run_caller_fixup(
        &mut self,
        caller: &JsName,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        metadata: &mut BTreeMap<JsName, Metadata<'m>>,
    ) {
        if self.inlined_mutual_callees.contains(caller)
            || self.read_only_callees.is_some_and(|ro| ro.contains(caller))
            || self
                .active_eligible
                .as_ref()
                .is_some_and(|set| !set.contains(caller))
        {
            return;
        }
        let Some(current_metadata) = metadata.get(caller) else {
            return;
        };
        let Some(Ok(func)) = funcs.get(caller) else {
            return;
        };
        let lookup = SiteLookup::plain(funcs, metadata);
        let sites = self.collect_sites_silent(caller, func, current_metadata, lookup);
        if sites.is_empty()
            && !(self.config.allow_std_post_repr
                && super::worker::func_has_host_box_borrow_call(
                    func.as_func(),
                    self.pool.interns_of(current_metadata),
                ))
        {
            return;
        }
        self.run_prepared_caller_sequential(caller, &sites, funcs, metadata);
    }

    pub(super) fn run(
        self,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        metadata: &mut BTreeMap<JsName, Metadata<'m>>,
    ) -> (InlineStats, BTreeMap<usize, Arc<Interns>>) {
        self.run_with_workers(funcs, metadata, crate::par::num_threads())
    }

    pub(super) fn run_with_workers(
        self,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        metadata: &mut BTreeMap<JsName, Metadata<'m>>,
        workers: usize,
    ) -> (InlineStats, BTreeMap<usize, Arc<Interns>>) {
        let out = self.run_with_opts(funcs, metadata, workers, None, false, None, false);
        (out.stats, out.shared_interns)
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "internal inliner entry point threading worker count, incremental replay, and zero-clone snapshot capture"
    )]
    pub(super) fn run_with_opts(
        mut self,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        metadata: &mut BTreeMap<JsName, Metadata<'m>>,
        workers: usize,
        read_only_post_sizes: Option<&BTreeMap<JsName, u64>>,
        record_budget_trace: bool,
        incremental_budget: Option<&InlineIncrementalBudget<'_>>,
        record_pre_mutation: bool,
    ) -> InlineRunOutput {
        self.track_item_growth = record_budget_trace || incremental_budget.is_some();
        self.pre_mutation_funcs = record_pre_mutation.then(BTreeMap::new);
        let initial_eligible_snapshot =
            incremental_budget.and_then(|_| self.active_eligible.clone());
        let effective_work_set = self.dirty_work_set.or(initial_eligible_snapshot.as_ref());
        let mut recorded_trace: Option<InlineBudgetTrace> = None;
        let mut inc_outcome: Option<InlineIncrementalOutcome> = None;

        let total_nodes: usize = self.config.graph.sccs.iter().map(Vec::len).sum();
        if total_nodes == 1 {
            if let Some(post_sizes) = read_only_post_sizes {
                for (name, &bytes) in post_sizes {
                    if self.sizes.contains_key(name) {
                        self.sizes.insert(name.clone(), bytes);
                    }
                }
            }
            let only = self
                .config
                .graph
                .sccs
                .iter()
                .find_map(|scc| scc.first())
                .cloned();
            if let Some(inc) = incremental_budget {
                let budget_limit = self.cost.budget as i64;
                let use_waves = self.cost.policy == CostPolicy::SizeFirst
                    || self.cost.budget < SIZE_WAVE_BUDGET_THRESHOLD;
                let work_hits_prev_fixup = only.as_ref().is_some_and(|w| {
                    inc.prev_trace.fixup_callers.contains(w)
                        || self.config.graph.callees.get(w).is_some_and(|cs| {
                            cs.iter()
                                .any(|c| inc.prev_trace.fixup_shrunk_callees.contains(c))
                        })
                });
                let mut fail_reason: Option<BudgetReplayFail> = if work_hits_prev_fixup {
                    Some(BudgetReplayFail::FixupHit)
                } else if use_waves && !inc.prev_trace.used_waves {
                    Some(BudgetReplayFail::NotWaves)
                } else if !use_waves
                    && (inc.prev_work_growth != 0
                        || inc.prev_trace.final_growth > budget_limit
                        || !inc.prev_trace.allows_budget(self.cost.budget))
                {
                    Some(BudgetReplayFail::NonWaveWorkGrowth)
                } else {
                    None
                };
                let mut exact = fail_reason.is_none();
                let mut work_growth = 0i64;
                let mut merged_level_growth = Vec::new();
                let mut merged_level_items = Vec::new();
                let mut work_callees_hash = BTreeMap::new();
                let mut work_hard_edges_hash = BTreeMap::new();
                let mut work_fn_ptrs_hash = BTreeMap::new();
                let mut merged_level_max_accepted = BTreeMap::new();
                let mut merged_level_min_rejected = BTreeMap::new();
                let mut merged_fixup_max_accepted = None;
                let mut merged_fixup_min_rejected = None;
                let mut round_max_acc = 0i64;
                let mut round_min_rej = i64::MAX;

                let mut single_order_exact = exact
                    && use_waves
                    && inc.same_partition_scope
                    && !inc.prev_trace.level_items.is_empty();
                if single_order_exact {
                    if let Some(w) = only.as_ref() {
                        let c_h = compute_in_graph_callees_hash(w, self.config.graph);
                        let he_h = compute_hard_edges_hash(&[], &[]);
                        let fp_h = compute_item_fn_ptrs_hash_from_tables(w, funcs, metadata);
                        if inc.prev_trace.level_of(w) == 0
                            && inc.prev_trace.item_callees_hash.get(w) == Some(&c_h)
                            && inc.prev_trace.item_hard_edges_hash.get(w) == Some(&he_h)
                            && fp_h.is_some_and(|h| {
                                inc.prev_trace.item_fn_ptrs_hash.get(w) == Some(&h)
                            })
                        {
                            work_callees_hash.insert(w.clone(), c_h);
                            work_hard_edges_hash.insert(w.clone(), he_h);
                            if let Some(h) = fp_h {
                                work_fn_ptrs_hash.insert(w.clone(), h);
                            }
                        } else {
                            single_order_exact = false;
                        }
                    } else {
                        single_order_exact = false;
                    }
                }

                if exact && single_order_exact {
                    let only_name = only.as_ref().expect("single_order_exact verified Some");
                    let mut d = 0i64;
                    let mut prev_work_seen = 0i64;
                    let mut saw_only = false;
                    for (lvl_idx, prev_level) in inc.prev_trace.level_items.iter().enumerate() {
                        let lvl_u32 = lvl_idx as u32;
                        let level_start = inc.prev_trace.level_start_growth(lvl_u32) + d;
                        let mut new_level: Vec<WaveItemEntry> =
                            Vec::with_capacity(prev_level.len());
                        let mut lvl_max_acc: Option<i64> = None;
                        let mut lvl_min_rej: Option<i64> = None;
                        for entry in prev_level {
                            if &entry.name == only_name {
                                saw_only = true;
                                let item_start = entry.start_growth + d;
                                if item_start < 0
                                    || (!self.cost.is_speed() && item_start > budget_limit)
                                {
                                    exact = false;
                                    fail_reason = Some(BudgetReplayFail::EntryGrowth);
                                    break;
                                }
                                self.cost.growth = item_start;
                                self.cur_item_max_accepted = None;
                                self.cur_item_min_rejected = None;
                                self.run_caller_sequential(only_name, funcs, metadata);
                                let item_delta = self.cost.growth - item_start;
                                let item_max_acc = self.cur_item_max_accepted.unwrap_or(i64::MIN);
                                let item_min_rej = self.cur_item_min_rejected.unwrap_or(i64::MAX);
                                new_level.push(WaveItemEntry {
                                    name: only_name.clone(),
                                    start_growth: item_start,
                                    delta: item_delta,
                                    max_accepted: item_max_acc,
                                    min_rejected: item_min_rej,
                                });
                                if item_max_acc != i64::MIN {
                                    lvl_max_acc = Some(
                                        lvl_max_acc.map_or(item_max_acc, |c| c.max(item_max_acc)),
                                    );
                                }
                                if item_min_rej != i64::MAX {
                                    lvl_min_rej = Some(
                                        lvl_min_rej.map_or(item_min_rej, |c| c.min(item_min_rej)),
                                    );
                                }
                                work_growth += item_delta;
                                prev_work_seen += entry.delta;
                                d = work_growth - prev_work_seen;
                            } else {
                                let new_start = entry.start_growth + d;
                                let new_end = new_start + entry.delta;
                                if new_start < 0
                                    || (!self.cost.is_speed() && new_end > budget_limit)
                                {
                                    exact = false;
                                    fail_reason = Some(BudgetReplayFail::KeepLvlGrowth);
                                    break;
                                }
                                if entry.max_accepted != i64::MIN
                                    && entry.max_accepted + d > budget_limit
                                {
                                    exact = false;
                                    fail_reason = Some(BudgetReplayFail::KeepLvlMaxAcc);
                                    break;
                                }
                                if entry.min_rejected != i64::MAX
                                    && entry.min_rejected + d <= budget_limit
                                {
                                    exact = false;
                                    fail_reason = Some(BudgetReplayFail::KeepLvlMinRej);
                                    break;
                                }
                                let shifted_max = if entry.max_accepted == i64::MIN {
                                    i64::MIN
                                } else {
                                    entry.max_accepted + d
                                };
                                let shifted_min = if entry.min_rejected == i64::MAX {
                                    i64::MAX
                                } else {
                                    entry.min_rejected + d
                                };
                                new_level.push(WaveItemEntry {
                                    name: entry.name.clone(),
                                    start_growth: new_start,
                                    delta: entry.delta,
                                    max_accepted: shifted_max,
                                    min_rejected: shifted_min,
                                });
                                if shifted_max != i64::MIN {
                                    lvl_max_acc = Some(
                                        lvl_max_acc.map_or(shifted_max, |c| c.max(shifted_max)),
                                    );
                                }
                                if shifted_min != i64::MAX {
                                    lvl_min_rej = Some(
                                        lvl_min_rej.map_or(shifted_min, |c| c.min(shifted_min)),
                                    );
                                }
                            }
                        }
                        if !exact {
                            break;
                        }
                        let level_end = inc.prev_trace.level_end_growth(lvl_u32) + d;
                        merged_level_growth.push((level_start, level_end));
                        merged_level_items.push(new_level);
                        if let Some(m) = lvl_max_acc {
                            merged_level_max_accepted.insert(lvl_u32, m);
                            round_max_acc = round_max_acc.max(m);
                        }
                        if let Some(r) = lvl_min_rej {
                            merged_level_min_rejected.insert(lvl_u32, r);
                            round_min_rej = round_min_rej.min(r);
                        }
                    }
                    if exact && (!saw_only || prev_work_seen != inc.prev_work_growth) {
                        exact = false;
                        fail_reason = Some(BudgetReplayFail::SingleNodeMismatch);
                    }
                    if exact && !self.fixup_callers.is_empty() {
                        exact = false;
                        fail_reason = Some(BudgetReplayFail::NewFixup);
                    }
                    if exact && self.dynamic_external_eligible {
                        exact = false;
                        fail_reason = Some(BudgetReplayFail::DynamicExternal);
                    }
                    if exact {
                        let new_post_wave = inc.prev_trace.post_wave_growth + d;
                        if new_post_wave < 0
                            || (!self.cost.is_speed() && new_post_wave > budget_limit)
                        {
                            exact = false;
                            fail_reason = Some(BudgetReplayFail::PostWave);
                        }
                        if exact && inc.prev_trace.had_fixup_callers() {
                            let new_final = inc.prev_trace.final_growth + d;
                            if (!self.cost.is_speed() && new_final > budget_limit)
                                || inc
                                    .prev_trace
                                    .fixup_max_accepted
                                    .is_some_and(|m| m + d > budget_limit)
                                || inc
                                    .prev_trace
                                    .fixup_min_rejected
                                    .is_some_and(|r| r + d <= budget_limit)
                            {
                                exact = false;
                                fail_reason = Some(BudgetReplayFail::FixupEnv);
                            } else {
                                merged_fixup_max_accepted =
                                    inc.prev_trace.fixup_max_accepted.map(|m| m + d);
                                merged_fixup_min_rejected =
                                    inc.prev_trace.fixup_min_rejected.map(|r| r + d);
                                if let Some(m) = merged_fixup_max_accepted {
                                    round_max_acc = round_max_acc.max(m);
                                }
                                if let Some(r) = merged_fixup_min_rejected {
                                    round_min_rej = round_min_rej.min(r);
                                }
                            }
                        }
                    }
                } else if exact {
                    let prev_start_0 = inc.prev_trace.level_start_growth(0);
                    let prev_end_0 = inc.prev_trace.level_end_growth(0);
                    let prev_work_0 = only
                        .as_ref()
                        .filter(|w| inc.prev_trace.level_of(w) == 0)
                        .and_then(|w| inc.prev_trace.item_growth_delta.get(w).copied())
                        .unwrap_or(0);
                    let keep_delta_0 = (prev_end_0 - prev_start_0) - prev_work_0;
                    if prev_work_0 != inc.prev_work_growth
                        || keep_delta_0 < 0
                        || prev_start_0 > budget_limit
                    {
                        exact = false;
                        fail_reason = Some(BudgetReplayFail::SingleNodeMismatch);
                    } else {
                        self.cost.growth = prev_start_0;
                        self.level_entry_growth = prev_start_0;
                        self.level_peak_budget_delta = None;
                        self.level_min_rejected_delta = None;
                        self.cur_max_accepted_after = None;
                        self.cur_min_rejected_after = None;
                        if let Some(only_ref) = only.as_ref() {
                            self.run_caller_sequential(only_ref, funcs, metadata);
                        }
                        work_growth = self.cost.growth - prev_start_0;
                        if !self.fixup_callers.is_empty() {
                            exact = false;
                            fail_reason = Some(BudgetReplayFail::NewFixup);
                        } else if self.dynamic_external_eligible {
                            exact = false;
                            fail_reason = Some(BudgetReplayFail::DynamicExternal);
                        }
                        if exact
                            && keep_delta_0 > 0
                            && (self.level_peak_budget_delta.is_some_and(|peak| {
                                prev_start_0 + keep_delta_0 + peak > budget_limit
                            }) || (!self.cost.is_speed()
                                && prev_start_0 + keep_delta_0 + work_growth > budget_limit)
                                || (self.cost.is_speed()
                                    && prev_start_0 + keep_delta_0 >= budget_limit))
                        {
                            exact = false;
                            fail_reason = Some(BudgetReplayFail::WorkKeepDelta);
                        }
                        let (keep_max_0, keep_min_0) = keep_only_level_bounds(
                            inc.prev_trace,
                            0,
                            only.as_ref(),
                            effective_work_set,
                        );
                        if exact {
                            let d_hi_0 = work_growth;
                            let d_lo_0 = -prev_work_0;
                            if (keep_delta_0 > 0 || self.cost.is_speed())
                                && keep_max_0.is_some_and(|m| m + d_hi_0 > budget_limit)
                            {
                                exact = false;
                                fail_reason = Some(BudgetReplayFail::WorkLvlMaxAcc);
                            }
                            if exact && keep_min_0.is_some_and(|r| r + d_lo_0 <= budget_limit) {
                                exact = false;
                                fail_reason = Some(BudgetReplayFail::WorkLvlMinRej);
                            }
                        }
                        if exact {
                            merged_level_growth
                                .push((prev_start_0, prev_start_0 + keep_delta_0 + work_growth));
                            let mut acc_0: Option<i64> = None;
                            if let Some(m) = keep_max_0 {
                                let shifted = if keep_delta_0 > 0 || self.cost.is_speed() {
                                    m + work_growth
                                } else {
                                    prev_start_0 + work_growth
                                };
                                acc_0 = Some(acc_0.map_or(shifted, |c| c.max(shifted)));
                            }
                            if let Some(peak) = self.level_peak_budget_delta {
                                let v = prev_start_0 + keep_delta_0 + peak;
                                acc_0 = Some(acc_0.map_or(v, |c| c.max(v)));
                            }
                            if let Some(w_max) = self.cur_max_accepted_after {
                                let v = w_max + keep_delta_0;
                                acc_0 = Some(acc_0.map_or(v, |c| c.max(v)));
                            }
                            if let Some(v) = acc_0 {
                                merged_level_max_accepted.insert(0, v);
                                round_max_acc = round_max_acc.max(v);
                            }
                            let mut rej_0: Option<i64> = None;
                            if let Some(r) = keep_min_0 {
                                let shifted = r - prev_work_0;
                                rej_0 = Some(rej_0.map_or(shifted, |c| c.min(shifted)));
                            }
                            if let Some(w_min) = self.cur_min_rejected_after {
                                rej_0 = Some(rej_0.map_or(w_min, |c| c.min(w_min)));
                            }
                            if let Some(v) = rej_0 {
                                merged_level_min_rejected.insert(0, v);
                                round_min_rej = round_min_rej.min(v);
                            }

                            let d_after_0 = work_growth - prev_work_0;
                            let max_lvl = inc.prev_trace.level_growth.len().saturating_sub(1);
                            for lvl in 1..=max_lvl {
                                let lvl_u32 = lvl as u32;
                                let ps = inc.prev_trace.level_start_growth(lvl_u32);
                                let pe = inc.prev_trace.level_end_growth(lvl_u32);
                                let kd = pe - ps;
                                let ns = ps + d_after_0;
                                let ne = ns + kd;
                                let (km, kr) = keep_only_level_bounds(
                                    inc.prev_trace,
                                    lvl_u32,
                                    only.as_ref(),
                                    initial_eligible_snapshot.as_ref(),
                                );
                                if ns < 0 || (!self.cost.is_speed() && ne > budget_limit) {
                                    exact = false;
                                    fail_reason = Some(BudgetReplayFail::KeepLvlGrowth);
                                    break;
                                }
                                if (kd > 0 || self.cost.is_speed())
                                    && km.is_some_and(|m| m + d_after_0 > budget_limit)
                                {
                                    exact = false;
                                    fail_reason = Some(BudgetReplayFail::KeepLvlMaxAcc);
                                    break;
                                }
                                if kr.is_some_and(|r| r + d_after_0 <= budget_limit) {
                                    exact = false;
                                    fail_reason = Some(BudgetReplayFail::KeepLvlMinRej);
                                    break;
                                }
                                merged_level_growth.push((ns, ne));
                                if let Some(m) = km {
                                    let v = if kd > 0 || self.cost.is_speed() {
                                        m + d_after_0
                                    } else {
                                        ns
                                    };
                                    merged_level_max_accepted.insert(lvl_u32, v);
                                    round_max_acc = round_max_acc.max(v);
                                }
                                if let Some(r) = kr {
                                    let v = r + d_after_0;
                                    merged_level_min_rejected.insert(lvl_u32, v);
                                    round_min_rej = round_min_rej.min(v);
                                }
                            }
                            if exact {
                                let new_post_wave = inc.prev_trace.post_wave_growth + d_after_0;
                                if !self.cost.is_speed() && new_post_wave > budget_limit {
                                    exact = false;
                                    fail_reason = Some(BudgetReplayFail::PostWave);
                                }
                                if exact && inc.prev_trace.had_fixup_callers() {
                                    let new_final = inc.prev_trace.final_growth + d_after_0;
                                    if (!self.cost.is_speed() && new_final > budget_limit)
                                        || inc
                                            .prev_trace
                                            .fixup_max_accepted
                                            .is_some_and(|m| m + d_after_0 > budget_limit)
                                        || inc
                                            .prev_trace
                                            .fixup_min_rejected
                                            .is_some_and(|r| r + d_after_0 <= budget_limit)
                                    {
                                        exact = false;
                                        fail_reason = Some(BudgetReplayFail::FixupEnv);
                                    } else {
                                        merged_fixup_max_accepted = inc
                                            .prev_trace
                                            .fixup_max_accepted
                                            .map(|m| m + d_after_0);
                                        merged_fixup_min_rejected = inc
                                            .prev_trace
                                            .fixup_min_rejected
                                            .map(|r| r + d_after_0);
                                        if let Some(m) = merged_fixup_max_accepted {
                                            round_max_acc = round_max_acc.max(m);
                                        }
                                        if let Some(r) = merged_fixup_min_rejected {
                                            round_min_rej = round_min_rej.min(r);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                inc_outcome = Some(InlineIncrementalOutcome {
                    verified_exact: exact,
                    fail_reason: (!exact).then_some(fail_reason).flatten(),
                    work_growth,
                    work_item_levels: BTreeMap::new(),
                    work_item_growth_delta: std::mem::take(&mut self.recorded_item_growth),
                    merged_level_growth,
                    merged_level_items: if exact && single_order_exact {
                        merged_level_items
                    } else {
                        Vec::new()
                    },
                    work_callees_hash: if exact && single_order_exact {
                        work_callees_hash
                    } else {
                        BTreeMap::new()
                    },
                    work_hard_edges_hash: if exact && single_order_exact {
                        work_hard_edges_hash
                    } else {
                        BTreeMap::new()
                    },
                    work_fn_ptrs_hash: if exact && single_order_exact {
                        work_fn_ptrs_hash
                    } else {
                        BTreeMap::new()
                    },
                    merged_level_max_accepted,
                    merged_level_min_rejected,
                    merged_fixup_max_accepted,
                    merged_fixup_min_rejected,
                    max_accepted_budget_after: round_max_acc,
                    min_rejected_budget_after: round_min_rej,
                });
            } else {
                let use_waves = self.cost.policy == CostPolicy::SizeFirst
                    || self.cost.budget < SIZE_WAVE_BUDGET_THRESHOLD;
                let pre_fp = (record_budget_trace && use_waves)
                    .then(|| {
                        only.as_ref()
                            .and_then(|w| compute_item_fn_ptrs_hash_from_tables(w, funcs, metadata))
                    })
                    .flatten();
                self.cur_max_accepted_after = None;
                self.cur_min_rejected_after = None;
                self.cur_item_max_accepted = None;
                self.cur_item_min_rejected = None;
                if let Some(only_ref) = only.as_ref() {
                    self.run_caller_sequential(only_ref, funcs, metadata);
                }
                if record_budget_trace {
                    let final_growth = self.cost.growth;
                    let hit_budget =
                        self.stats.hit_program_budget || final_growth >= self.cost.budget as i64;
                    let mut level_max_accepted = BTreeMap::new();
                    let mut level_min_rejected = BTreeMap::new();
                    if let Some(m) = self.cur_max_accepted_after {
                        level_max_accepted.insert(0, m);
                    }
                    if let Some(r) = self.cur_min_rejected_after {
                        level_min_rejected.insert(0, r);
                    }
                    let mut level_items = Vec::new();
                    let mut item_callees_hash = BTreeMap::new();
                    let mut item_hard_edges_hash = BTreeMap::new();
                    let mut item_fn_ptrs_hash = BTreeMap::new();
                    if use_waves && hit_budget {
                        if let Some(w) = only {
                            level_items.push(vec![WaveItemEntry {
                                name: w.clone(),
                                start_growth: 0,
                                delta: final_growth,
                                max_accepted: self.cur_item_max_accepted.unwrap_or(i64::MIN),
                                min_rejected: self.cur_item_min_rejected.unwrap_or(i64::MAX),
                            }]);
                            item_callees_hash.insert(
                                w.clone(),
                                compute_in_graph_callees_hash(&w, self.config.graph),
                            );
                            item_hard_edges_hash
                                .insert(w.clone(), compute_hard_edges_hash(&[], &[]));
                            if let Some(h) = pre_fp {
                                item_fn_ptrs_hash.insert(w, h);
                            }
                        }
                    }
                    recorded_trace = Some(InlineBudgetTrace {
                        used_waves: use_waves,
                        budget: self.cost.budget,
                        level_growth: vec![(0, final_growth)],
                        level_items,
                        item_callees_hash,
                        item_hard_edges_hash,
                        item_fn_ptrs_hash,
                        level_max_accepted,
                        level_min_rejected,
                        fixup_max_accepted: None,
                        fixup_min_rejected: None,
                        max_accepted_budget_after: self.round_max_accepted_after,
                        min_rejected_budget_after: self.round_min_rejected_after,
                        item_level: BTreeMap::new(),
                        item_growth_delta: std::mem::take(&mut self.recorded_item_growth),
                        post_wave_growth: final_growth,
                        final_growth,
                        hit_program_budget: hit_budget,
                        fixup_callers: BTreeSet::new(),
                        fixup_shrunk_callees: BTreeSet::new(),
                    });
                }
            }
        } else if total_nodes > 1 {
            let use_waves = self.cost.policy == CostPolicy::SizeFirst
                || self.cost.budget < SIZE_WAVE_BUDGET_THRESHOLD;
            let skip_unreachable_ineligible = self.active_eligible.is_some()
                && (!use_waves
                    || incremental_budget.is_some_and(|inc| inc.same_partition_scope)
                    || self.prev_item_levels.is_some());
            let (dag, added_preinline) = crate::profile::time("inline.build_dag", || {
                self.build_inline_dag(
                    funcs,
                    metadata,
                    skip_unreachable_ineligible,
                    read_only_post_sizes,
                    self.active_eligible.is_some(),
                )
            });
            self.preinline_imported = added_preinline.into_iter().collect();
            // Apply post-inline sizes for read-only `keep_set` callees AFTER `build_inline_dag`
            // so `collect_inline_dep_edges` sees exact pre-inline sizes while `worker` sees exact
            // post-inline callee sizes.
            if let Some(post_sizes) = read_only_post_sizes {
                for (name, &bytes) in post_sizes {
                    if self.sizes.contains_key(name) {
                        self.sizes.insert(name.clone(), bytes);
                    }
                }
            }
            if let Some(inc) = incremental_budget {
                let outcome = self.run_inline_dag_incremental(
                    &dag,
                    funcs,
                    metadata,
                    workers.max(1),
                    inc,
                    effective_work_set,
                );
                inc_outcome = Some(outcome);
            } else {
                // Dirty-closure non-budget-hit rounds never persist `level_items` or per-item
                // graph hashes (if `hit_program_budget` fires, `verify_dirty_closure_post_budget`
                // fails closed to a full build anyway), so avoid scanning all 1,000+ read-only
                // functions for `pre_fn_ptrs_hashes`.
                let need_wave_trace_hashes =
                    record_budget_trace && use_waves && self.dirty_work_set.is_none();
                let pre_fn_ptrs_hashes: BTreeMap<JsName, Hash128> = if need_wave_trace_hashes {
                    dag.nodes
                        .iter()
                        .filter_map(|name| {
                            compute_item_fn_ptrs_hash_from_tables(name, funcs, metadata)
                                .map(|h| (name.clone(), h))
                        })
                        .collect()
                } else {
                    BTreeMap::new()
                };
                let mut trace =
                    self.run_inline_dag(&dag, funcs, metadata, workers.max(1), record_budget_trace);
                let post_wave_growth = self.cost.growth;
                // Soundness fixup for the rare case where a deferred >2 KB shared callee shrank
                // below the qualifying footprint and was omitted from the dependency DAG.
                self.cur_max_accepted_after = None;
                self.cur_min_rejected_after = None;
                let mut ran_fixup_callers: BTreeSet<JsName> = BTreeSet::new();
                for _ in 0..2 {
                    if self.fixup_callers.is_empty() {
                        break;
                    }
                    let batch: Vec<JsName> = std::mem::take(&mut self.fixup_callers)
                        .into_iter()
                        .collect();
                    for caller in &batch {
                        if record_budget_trace {
                            ran_fixup_callers.insert(caller.clone());
                        }
                        self.run_caller_fixup(caller, funcs, metadata);
                    }
                }
                if let Some(t) = trace.as_mut() {
                    t.budget = self.cost.budget;
                    t.post_wave_growth = post_wave_growth;
                    t.final_growth = self.cost.growth;
                    t.fixup_max_accepted = self.cur_max_accepted_after;
                    t.fixup_min_rejected = self.cur_min_rejected_after;
                    t.max_accepted_budget_after = self.round_max_accepted_after;
                    t.min_rejected_budget_after = self.round_min_rejected_after;
                    t.item_growth_delta = std::mem::take(&mut self.recorded_item_growth);
                    t.hit_program_budget = self.stats.hit_program_budget
                        || self.cost.growth >= self.cost.budget as i64;
                    t.fixup_callers = ran_fixup_callers;
                    t.fixup_shrunk_callees = std::mem::take(&mut self.fixup_shrunk_callees);
                    if t.used_waves && t.hit_program_budget && need_wave_trace_hashes {
                        for (node_i, name) in dag.nodes.iter().enumerate() {
                            t.item_callees_hash.insert(
                                name.clone(),
                                compute_in_graph_callees_hash(name, self.config.graph),
                            );
                            t.item_hard_edges_hash.insert(
                                name.clone(),
                                compute_hard_edges_hash(&dag.hard_edges[node_i], &dag.nodes),
                            );
                        }
                        t.item_fn_ptrs_hash = pre_fn_ptrs_hashes;
                    } else {
                        t.level_items.clear();
                    }
                }
                recorded_trace = trace;
            }
        } else if record_budget_trace {
            recorded_trace = Some(InlineBudgetTrace {
                used_waves: self.cost.policy == CostPolicy::SizeFirst
                    || self.cost.budget < SIZE_WAVE_BUDGET_THRESHOLD,
                budget: self.cost.budget,
                ..InlineBudgetTrace::default()
            });
        } else if let Some(inc) = incremental_budget {
            let work_hits_prev_fixup = inc.prev_trace.had_fixup_callers()
                && effective_work_set.is_none_or(|ws| {
                    ws.iter().any(|w| {
                        inc.prev_trace.fixup_callers.contains(w)
                            || self.config.graph.callees.get(w).is_some_and(|cs| {
                                cs.iter()
                                    .any(|c| inc.prev_trace.fixup_shrunk_callees.contains(c))
                            })
                    })
                });
            let (ok, fail_reason) = if work_hits_prev_fixup {
                (false, Some(BudgetReplayFail::FixupHit))
            } else if inc.prev_work_growth != 0 || !inc.prev_trace.allows_budget(self.cost.budget) {
                (false, Some(BudgetReplayFail::EmptyTraceBudget))
            } else {
                (true, None)
            };
            inc_outcome = Some(InlineIncrementalOutcome {
                verified_exact: ok,
                fail_reason,
                merged_level_growth: inc.prev_trace.level_growth.clone(),
                merged_level_items: inc.prev_trace.level_items.clone(),
                merged_level_max_accepted: inc.prev_trace.level_max_accepted.clone(),
                merged_level_min_rejected: inc.prev_trace.level_min_rejected.clone(),
                merged_fixup_max_accepted: inc.prev_trace.fixup_max_accepted,
                merged_fixup_min_rejected: inc.prev_trace.fixup_min_rejected,
                max_accepted_budget_after: inc.prev_trace.max_accepted_budget_after,
                min_rejected_budget_after: inc.prev_trace.min_rejected_budget_after,
                ..InlineIncrementalOutcome::default()
            });
        }

        let mut shared_interns: BTreeMap<usize, Arc<Interns>> = BTreeMap::new();
        if !self.committed_universes.is_empty() {
            let _prof = crate::profile::scope("inline.finalize_interns");
            let compact = self.dirty_work_set.is_none();
            if self.share_interns {
                for uk in self.committed_universes {
                    if let Some(mut interns) = self.pool.finalize_universe(uk) {
                        if compact {
                            interns.types.compact_base();
                        }
                        shared_interns.insert(uk.as_usize(), Arc::new(interns));
                    }
                }
            } else {
                let mut finalized: BTreeMap<InternsKey<'m>, Interns> = BTreeMap::new();
                for uk in self.committed_universes {
                    if let Some(mut interns) = self.pool.finalize_universe(uk) {
                        if compact {
                            interns.types.compact_base();
                        }
                        finalized.insert(uk, interns);
                    }
                }
                for (caller, uk) in self.pool_updated_callers {
                    if let (Some(meta), Some(interns)) =
                        (metadata.get_mut(&caller), finalized.get(&uk))
                    {
                        meta.interns = Cow::Owned(interns.clone());
                    }
                }
            }
        }
        self.stats.hit_program_budget |= self.cost.growth >= self.cost.budget as i64;
        self.stats.max_round_growth = self.stats.max_round_growth.max(self.cost.growth);
        InlineRunOutput {
            stats: self.stats,
            shared_interns,
            budget_trace: recorded_trace,
            incremental_outcome: inc_outcome,
            pre_mutation_funcs: self.pre_mutation_funcs.take().unwrap_or_default(),
        }
    }

    /// In filtered mode (`active_eligible = Some(own_set)`, e.g. ThinLTO Stage 2 partitions),
    /// expands `active_eligible` to also pre-inline tiny leaf/closure/`#[inline]` callees into
    /// compact imported dependencies (`<= 1,536 B` in `SpeedFirst`, `<= 1,024 B` in `SizeFirst`)
    /// bottom-up before their owned callers size or inline them (e.g. `RangeBounds::contains`
    /// folding `impl_64_le`, `slice::iter::find` folding its predicate closure, or
    /// `slice::binary_search_by` folding `partition_point`'s closure).
    #[expect(
        clippy::too_many_arguments,
        reason = "internal build_inline_dag helper threads DAG arrays, active mask, and read-only cache sizes"
    )]
    fn expand_eligible_for_imported_preinline(
        &mut self,
        nodes: &[JsName],
        hard_edges: &[Vec<usize>],
        sccs: &[Vec<usize>],
        node_active: &mut [bool],
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        metadata: &BTreeMap<JsName, Metadata<'m>>,
        read_only_post_sizes: Option<&BTreeMap<JsName, u64>>,
    ) -> Vec<JsName> {
        let Some(eligible) = self.active_eligible.as_mut() else {
            return Vec::new();
        };
        if eligible.is_empty() || sccs.is_empty() {
            return Vec::new();
        }
        // Mark every node transitively depended on by at least one originally-eligible caller.
        let mut needed_node = vec![false; nodes.len()];
        let mut work: Vec<usize> = Vec::new();
        for (node_i, name) in nodes.iter().enumerate() {
            if eligible.contains(name) {
                needed_node[node_i] = true;
                work.push(node_i);
            }
        }
        while let Some(node_i) = work.pop() {
            for &callee_i in &hard_edges[node_i] {
                if !needed_node[callee_i] {
                    needed_node[callee_i] = true;
                    work.push(callee_i);
                }
            }
        }

        let max_caller_bytes = if self.cost.is_speed() {
            IMPORTED_PREINLINE_MAX_BYTES_SPEED
        } else {
            IMPORTED_PREINLINE_MAX_BYTES_SIZE
        };
        let mut preinlined = vec![false; nodes.len()];
        let mut added: Vec<JsName> = Vec::new();
        // Walk Tarjan condensation SCCs bottom-up (`0..sccs.len()`, callees before callers).
        for members in sccs {
            if members.len() > 1 {
                continue;
            }
            let node_i = members[0];
            if !needed_node[node_i] {
                continue;
            }
            let caller = &nodes[node_i];
            if eligible.contains(caller)
                || self.read_only_callees.is_some_and(|ro| ro.contains(caller))
                || read_only_post_sizes.is_some_and(|ro| ro.contains_key(caller))
                || self.recursive.contains(caller)
                || hard_edges[node_i].is_empty()
            {
                continue;
            }
            let caller_bytes = self.sizes.get(caller).copied().unwrap_or(u64::MAX);
            if caller_bytes > max_caller_bytes {
                continue;
            }
            let has_compact_callee = hard_edges[node_i].iter().any(|&callee_i| {
                if preinlined[callee_i] {
                    return true;
                }
                let callee = &nodes[callee_i];
                let callee_bytes = self.sizes.get(callee).copied().unwrap_or(u64::MAX);
                let (Some(Ok(cf)), Some(cm)) = (funcs.get(callee), metadata.get(callee)) else {
                    return false;
                };
                let pre_shape = self.read_only_pre_shapes.and_then(|m| m.get(callee));
                let is_inline_leaf =
                    pre_shape.map_or_else(|| callee_is_inline_leaf(cf), |s| s.is_inline_leaf);
                let max_loop_le_1 = pre_shape
                    .map_or_else(|| callee_loop_shape(cf).0 <= 1, |s| s.max_loop_depth_le_1);
                let callee_types = &self.pool.interns_of(cm).types;
                if callee_bytes <= IMPORTED_PREINLINE_LEAF_MAX_BYTES {
                    return is_inline_leaf
                        || cf.sig.abi.inline.wants_inline()
                        || callee_is_closure(cf, callee_types);
                }
                self.cost.is_speed()
                    && ((callee_bytes <= SPEED_SINGLE_LOOP_CLOSURE_HELPER_FOOTPRINT
                        && cf.sig.abi.inline.wants_inline()
                        && max_loop_le_1
                        && callee_takes_closure_param(cf, callee_types))
                        || (callee_bytes <= SPEED_EARLY_EXIT_SINGLE_LOOP_MAX_BYTES
                            && is_inline_leaf
                            && max_loop_le_1))
            });
            if has_compact_callee {
                preinlined[node_i] = true;
                node_active[node_i] = true;
                eligible.insert(caller.clone());
                added.push(caller.clone());
            }
        }
        added
    }

    /// Executes the condensation DAG, choosing bounded topological wave commits under tight
    /// size-first budgets (so `CostModel::growth` updates after every wave and never cascades
    /// conflicts across thousands of SCCs) and the barrier-free dynamic ready-queue DAG under
    /// generous speed-first budgets. Both modes are bit-for-bit identical across `workers`
    /// (`1` vs `N`).
    fn run_inline_dag(
        &mut self,
        dag: &InlineDag<'m>,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        metadata: &mut BTreeMap<JsName, Metadata<'m>>,
        workers: usize,
        record_budget_trace: bool,
    ) -> Option<InlineBudgetTrace> {
        if dag.sccs.is_empty() {
            return record_budget_trace.then(|| InlineBudgetTrace {
                used_waves: self.cost.policy == CostPolicy::SizeFirst
                    || self.cost.budget < SIZE_WAVE_BUDGET_THRESHOLD,
                budget: self.cost.budget,
                ..InlineBudgetTrace::default()
            });
        }
        if self.cost.policy == CostPolicy::SizeFirst
            || self.cost.budget < SIZE_WAVE_BUDGET_THRESHOLD
        {
            self.run_inline_dag_waves(dag, funcs, metadata, workers, record_budget_trace)
        } else {
            self.run_inline_dag_full(dag, funcs, metadata, workers);
            record_budget_trace.then(|| {
                let mut scc_level = vec![0u32; dag.sccs.len()];
                for scc_idx in 0..dag.sccs.len() {
                    scc_level[scc_idx] = dag.scc_deps[scc_idx]
                        .iter()
                        .map(|&dep| scc_level[dep] + 1)
                        .max()
                        .unwrap_or(0);
                }
                let mut item_level = BTreeMap::new();
                let only_active = self.dirty_work_set.is_some();
                for (scc_idx, members) in dag.sccs.iter().enumerate() {
                    if only_active && !dag.scc_active[scc_idx] {
                        continue;
                    }
                    let lvl = scc_level[scc_idx];
                    if lvl > 0 {
                        for &node_i in members {
                            item_level.insert(dag.nodes[node_i].clone(), lvl);
                        }
                    }
                }
                InlineBudgetTrace {
                    used_waves: false,
                    budget: self.cost.budget,
                    level_growth: vec![(0, self.cost.growth)],
                    level_items: Vec::new(),
                    item_callees_hash: BTreeMap::new(),
                    item_hard_edges_hash: BTreeMap::new(),
                    item_fn_ptrs_hash: BTreeMap::new(),
                    level_max_accepted: BTreeMap::new(),
                    level_min_rejected: BTreeMap::new(),
                    fixup_max_accepted: None,
                    fixup_min_rejected: None,
                    max_accepted_budget_after: self.round_max_accepted_after,
                    min_rejected_budget_after: self.round_min_rejected_after,
                    item_level,
                    item_growth_delta: BTreeMap::new(),
                    post_wave_growth: self.cost.growth,
                    final_growth: self.cost.growth,
                    hit_program_budget: self.stats.hit_program_budget
                        || self.cost.growth >= self.cost.budget as i64,
                    fixup_callers: BTreeSet::new(),
                    fixup_shrunk_callees: BTreeSet::new(),
                }
            })
        }
    }

    /// Replays `work_set` against `inc.prev_trace`'s exact per-level growth ledger, proving
    /// bit-exact equivalence with a full-partition run across arbitrary multi-level `work_set`s,
    /// saturated levels, and budget shifts within proven accepted/rejected envelopes, or reporting
    /// `verified_exact = false` so the caller fails closed to full Phase O.
    #[expect(
        clippy::too_many_lines,
        reason = "unified multi-level topological wave replay verifying exact rank-ordered and interval Keep/Work budget envelopes"
    )]
    fn run_inline_dag_incremental(
        &mut self,
        dag: &InlineDag<'m>,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        metadata: &mut BTreeMap<JsName, Metadata<'m>>,
        workers: usize,
        inc: &InlineIncrementalBudget<'_>,
        work_set: Option<&BTreeSet<JsName>>,
    ) -> InlineIncrementalOutcome {
        let use_waves = self.cost.policy == CostPolicy::SizeFirst
            || self.cost.budget < SIZE_WAVE_BUDGET_THRESHOLD;
        let budget_limit = self.cost.budget as i64;
        let work_hits_prev_fixup = if inc.prev_trace.had_fixup_callers() {
            match work_set {
                None => true,
                Some(ws) => ws.iter().any(|w| {
                    inc.prev_trace.fixup_callers.contains(w)
                        || self.config.graph.callees.get(w).is_some_and(|cs| {
                            cs.iter()
                                .any(|c| inc.prev_trace.fixup_shrunk_callees.contains(c))
                        })
                }),
            }
        } else {
            false
        };
        if work_hits_prev_fixup {
            return InlineIncrementalOutcome {
                verified_exact: false,
                fail_reason: Some(BudgetReplayFail::FixupHit),
                ..InlineIncrementalOutcome::default()
            };
        }
        if dag.sccs.is_empty() {
            let ok = inc.prev_work_growth == 0 && inc.prev_trace.allows_budget(self.cost.budget);
            return InlineIncrementalOutcome {
                verified_exact: ok,
                fail_reason: (!ok).then_some(BudgetReplayFail::EmptyTraceBudget),
                merged_level_growth: inc.prev_trace.level_growth.clone(),
                merged_level_items: inc.prev_trace.level_items.clone(),
                merged_level_max_accepted: inc.prev_trace.level_max_accepted.clone(),
                merged_level_min_rejected: inc.prev_trace.level_min_rejected.clone(),
                merged_fixup_max_accepted: inc.prev_trace.fixup_max_accepted,
                merged_fixup_min_rejected: inc.prev_trace.fixup_min_rejected,
                max_accepted_budget_after: inc.prev_trace.max_accepted_budget_after,
                min_rejected_budget_after: inc.prev_trace.min_rejected_budget_after,
                ..InlineIncrementalOutcome::default()
            };
        }
        if !use_waves {
            // SpeedFirst with generous budget that happened to hit program budget in `prev`:
            // only accept if `prev_work_growth == 0`, `prev_trace.allows_budget(self.cost.budget)`
            // (so a larger budget cannot admit previously rejected `keep_set` sites and a smaller
            // budget cannot reject accepted peaks), `final_growth <= budget_limit`, and `work_set`
            // charges 0 growth with zero budget-checked peak > 0 or budget rejections.
            if inc.prev_work_growth != 0
                || inc.prev_trace.final_growth > budget_limit
                || !inc.prev_trace.allows_budget(self.cost.budget)
            {
                return InlineIncrementalOutcome {
                    verified_exact: false,
                    fail_reason: Some(BudgetReplayFail::NonWaveWorkGrowth),
                    ..InlineIncrementalOutcome::default()
                };
            }
            self.cost.growth = 0;
            self.level_entry_growth = 0;
            self.level_peak_budget_delta = None;
            self.level_min_rejected_delta = None;
            self.run_inline_dag_full(dag, funcs, metadata, workers);
            let work_growth = self.cost.growth;
            let exact = work_growth == 0
                && !self.stats.hit_program_budget
                && self.stats.declined_budget == 0
                && self.fixup_callers.is_empty()
                && !self.dynamic_external_eligible
                && self
                    .level_peak_budget_delta
                    .is_none_or(|peak| inc.prev_trace.final_growth + peak <= budget_limit);
            return InlineIncrementalOutcome {
                verified_exact: exact,
                fail_reason: (!exact).then_some(BudgetReplayFail::NonWaveBudget),
                work_growth,
                work_item_levels: BTreeMap::new(),
                work_item_growth_delta: std::mem::take(&mut self.recorded_item_growth),
                merged_level_growth: inc.prev_trace.level_growth.clone(),
                merged_level_items: Vec::new(),
                work_callees_hash: BTreeMap::new(),
                work_hard_edges_hash: BTreeMap::new(),
                work_fn_ptrs_hash: BTreeMap::new(),
                merged_level_max_accepted: inc.prev_trace.level_max_accepted.clone(),
                merged_level_min_rejected: inc.prev_trace.level_min_rejected.clone(),
                merged_fixup_max_accepted: inc.prev_trace.fixup_max_accepted,
                merged_fixup_min_rejected: inc.prev_trace.fixup_min_rejected,
                max_accepted_budget_after: inc
                    .prev_trace
                    .max_accepted_budget_after
                    .max(self.round_max_accepted_after),
                min_rejected_budget_after: inc
                    .prev_trace
                    .min_rejected_budget_after
                    .min(self.round_min_rejected_after),
            };
        }

        if !inc.prev_trace.used_waves {
            return InlineIncrementalOutcome {
                verified_exact: false,
                fail_reason: Some(BudgetReplayFail::NotWaves),
                ..InlineIncrementalOutcome::default()
            };
        }

        // Compute exact full-partition topological level of every SCC in `dag` by seeding
        // read-only `keep_set` / `inline_imports` SCCs with `inc.prev_trace.level_of(m)`.
        let mut scc_full_level = vec![0u32; dag.sccs.len()];
        let mut work_levels: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        let mut preinline_levels: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        let mut work_item_levels: BTreeMap<JsName, u32> = BTreeMap::new();
        self.work_wave_info.clear();
        for (scc_idx, members) in dag.sccs.iter().enumerate() {
            let is_preinline_scc =
                members.len() == 1 && self.preinline_imported.contains(&dag.nodes[members[0]]);
            let has_work_member = !is_preinline_scc
                && members
                    .iter()
                    .any(|&node_i| work_set.is_none_or(|ws| ws.contains(&dag.nodes[node_i])));
            let dep_lvl = dag.scc_deps[scc_idx]
                .iter()
                .map(|&dep| {
                    debug_assert!(
                        dep < scc_idx,
                        "Tarjan condensation DAG must place callee SCCs before caller SCCs"
                    );
                    scc_full_level[dep] + 1
                })
                .max()
                .unwrap_or(0);
            let lvl = if has_work_member || is_preinline_scc {
                dep_lvl
            } else {
                let prev_lvl = members
                    .iter()
                    .map(|&node_i| inc.prev_trace.level_of(&dag.nodes[node_i]))
                    .max()
                    .unwrap_or(0);
                dep_lvl.max(prev_lvl)
            };
            scc_full_level[scc_idx] = lvl;
            if is_preinline_scc {
                preinline_levels.entry(lvl).or_default().push(scc_idx);
            } else if has_work_member {
                work_levels.entry(lvl).or_default().push(scc_idx);
                let is_multi_scc = members.len() > 1;
                for &node_i in members {
                    let name = &dag.nodes[node_i];
                    if work_set.is_none_or(|ws| ws.contains(name)) {
                        self.work_wave_info
                            .insert(name.clone(), (lvl, is_multi_scc));
                        if lvl > 0 {
                            work_item_levels.insert(name.clone(), lvl);
                        }
                    }
                }
            }
        }

        // Check whether exact canonical intra-level commit order is provably preserved from `prev`:
        // same partition scope (`own_fn_set` + `inline_imports`), `level_items` captured in `prev`,
        // and identical in-graph callees, reified fn pointers, and `hard_edges` for every `work_set`
        // node (and every node able to reach `work_set`, e.g., an `inline_import` calling `work_set`).
        let mut work_callees_hash: BTreeMap<JsName, Hash128> = BTreeMap::new();
        let mut work_hard_edges_hash: BTreeMap<JsName, Hash128> = BTreeMap::new();
        let mut work_fn_ptrs_hash: BTreeMap<JsName, Hash128> = BTreeMap::new();
        let mut order_exact = inc.same_partition_scope
            && !inc.prev_trace.level_items.is_empty()
            && work_set.is_some();
        if order_exact {
            let ws = work_set.expect("checked Some");
            let can_reach_ws = self.compute_can_reach_eligible(ws);
            let mut seen_ws = 0usize;
            for (node_i, name) in dag.nodes.iter().enumerate() {
                if !can_reach_ws.contains(name.as_str()) {
                    continue;
                }
                let he_h = compute_hard_edges_hash(&dag.hard_edges[node_i], &dag.nodes);
                if inc.prev_trace.item_hard_edges_hash.get(name) != Some(&he_h) {
                    order_exact = false;
                    break;
                }
                if ws.contains(name) {
                    seen_ws += 1;
                    let c_h = compute_in_graph_callees_hash(name, self.config.graph);
                    let fp_h = compute_item_fn_ptrs_hash_from_tables(name, funcs, metadata);
                    if inc.prev_trace.item_callees_hash.get(name) != Some(&c_h)
                        || !fp_h
                            .is_some_and(|h| inc.prev_trace.item_fn_ptrs_hash.get(name) == Some(&h))
                    {
                        order_exact = false;
                        break;
                    }
                    work_callees_hash.insert(name.clone(), c_h);
                    work_hard_edges_hash.insert(name.clone(), he_h);
                    if let Some(h) = fp_h {
                        work_fn_ptrs_hash.insert(name.clone(), h);
                    }
                }
            }
            if seen_ws != ws.len() {
                order_exact = false;
            }
        }

        // Partition `prev_trace.item_growth_delta` for `work_set` by its exact previous wave level.
        // Because `work_hits_prev_fixup == false`, every `w ∈ work_set` delta came strictly from
        // wave `inc.prev_trace.level_of(w)`.
        let mut prev_work_by_level: BTreeMap<u32, i64> = BTreeMap::new();
        match work_set {
            Some(ws) => {
                for w in ws {
                    if let Some(&delta) = inc.prev_trace.item_growth_delta.get(w) {
                        if delta > 0 {
                            *prev_work_by_level
                                .entry(inc.prev_trace.level_of(w))
                                .or_default() += delta;
                        }
                    }
                }
            }
            None => {
                for (name, &delta) in &inc.prev_trace.item_growth_delta {
                    if delta > 0 {
                        *prev_work_by_level
                            .entry(inc.prev_trace.level_of(name))
                            .or_default() += delta;
                    }
                }
            }
        }

        let max_level = (inc.prev_trace.level_growth.len().saturating_sub(1) as u32)
            .max(work_levels.keys().next_back().copied().unwrap_or(0))
            .max(preinline_levels.keys().next_back().copied().unwrap_or(0))
            .max(prev_work_by_level.keys().next_back().copied().unwrap_or(0));

        let mut work_accumulated_growth = 0i64;
        let mut prev_work_before = 0i64;
        let mut exact = true;
        let mut fail_reason: Option<BudgetReplayFail> = None;
        let mut merged_level_growth: Vec<(i64, i64)> = Vec::with_capacity(max_level as usize + 1);
        let mut merged_level_items: Vec<Vec<WaveItemEntry>> = if order_exact {
            Vec::with_capacity(inc.prev_trace.level_items.len())
        } else {
            Vec::new()
        };
        let mut merged_level_max_accepted: BTreeMap<u32, i64> = BTreeMap::new();
        let mut merged_level_min_rejected: BTreeMap<u32, i64> = BTreeMap::new();
        let mut round_max_acc = 0i64;
        let mut round_min_rej = i64::MAX;

        if order_exact {
            let ws = work_set.expect("order_exact requires Some(work_set)");
            let mut d = 0i64;
            let total_levels = inc.prev_trace.level_items.len();
            if work_levels
                .keys()
                .next_back()
                .is_some_and(|&lvl| lvl as usize >= total_levels)
            {
                exact = false;
                fail_reason = Some(BudgetReplayFail::WorkLvlGrowth);
            }
            for lvl_idx in 0..total_levels {
                if !exact {
                    break;
                }
                let lvl = lvl_idx as u32;
                if let Some(pre_sccs) = preinline_levels.remove(&lvl) {
                    for scc_idx in pre_sccs {
                        let caller = &dag.nodes[dag.sccs[scc_idx][0]];
                        crate::profile::time("inline.wave_seq", || {
                            self.run_caller_sequential(caller, funcs, metadata)
                        });
                    }
                }
                self.active_wave_level = Some(lvl);
                let prev_level = &inc.prev_trace.level_items[lvl_idx];
                let active_sccs: Vec<usize> = work_levels
                    .remove(&lvl)
                    .unwrap_or_default()
                    .into_iter()
                    .filter(|&scc_idx| {
                        dag.sccs[scc_idx].iter().any(|&node_i| {
                            let caller = &dag.nodes[node_i];
                            !self.inlined_mutual_callees.contains(caller)
                                && self
                                    .active_eligible
                                    .as_ref()
                                    .is_none_or(|set| set.contains(caller))
                        })
                    })
                    .collect();
                let mut active_scc_by_first: BTreeMap<&JsName, usize> = BTreeMap::new();
                for &scc_idx in &active_sccs {
                    if let Some(&first_node) = dag.sccs[scc_idx].first() {
                        active_scc_by_first.insert(&dag.nodes[first_node], scc_idx);
                    }
                }
                let level_start = inc.prev_trace.level_start_growth(lvl) + d;
                let mut new_level: Vec<WaveItemEntry> = Vec::with_capacity(prev_level.len());
                let mut lvl_max_acc: Option<i64> = None;
                let mut lvl_min_rej: Option<i64> = None;
                let mut pos = 0usize;
                let mut matched_active_sccs = 0usize;

                while pos < prev_level.len() {
                    let entry = &prev_level[pos];
                    if let Some(&scc_idx) = active_scc_by_first.get(&entry.name) {
                        let members = &dag.sccs[scc_idx];
                        if pos + members.len() > prev_level.len()
                            || !members
                                .iter()
                                .enumerate()
                                .all(|(k, &node_i)| prev_level[pos + k].name == dag.nodes[node_i])
                        {
                            exact = false;
                            fail_reason = Some(BudgetReplayFail::WorkLvlGrowth);
                            break;
                        }
                        matched_active_sccs += 1;
                        let scc_start = entry.start_growth + d;
                        if scc_start < 0 || (!self.cost.is_speed() && scc_start > budget_limit) {
                            exact = false;
                            fail_reason = Some(BudgetReplayFail::EntryGrowth);
                            break;
                        }
                        self.cost.growth = scc_start;
                        for (k, &node_i) in members.iter().enumerate() {
                            let caller = &dag.nodes[node_i];
                            let prev_entry = &prev_level[pos + k];
                            let item_start = self.cost.growth;
                            self.cur_item_max_accepted = None;
                            self.cur_item_min_rejected = None;
                            crate::profile::time("inline.wave_seq", || {
                                self.run_caller_sequential(caller, funcs, metadata)
                            });
                            let item_delta = self.cost.growth - item_start;
                            let item_max_acc = self.cur_item_max_accepted.unwrap_or(i64::MIN);
                            let item_min_rej = self.cur_item_min_rejected.unwrap_or(i64::MAX);
                            new_level.push(WaveItemEntry {
                                name: caller.clone(),
                                start_growth: item_start,
                                delta: item_delta,
                                max_accepted: item_max_acc,
                                min_rejected: item_min_rej,
                            });
                            if item_max_acc != i64::MIN {
                                lvl_max_acc =
                                    Some(lvl_max_acc.map_or(item_max_acc, |c| c.max(item_max_acc)));
                            }
                            if item_min_rej != i64::MAX {
                                lvl_min_rej =
                                    Some(lvl_min_rej.map_or(item_min_rej, |c| c.min(item_min_rej)));
                            }
                            work_accumulated_growth += item_delta;
                            prev_work_before += prev_entry.delta;
                            d = work_accumulated_growth - prev_work_before;
                        }
                        pos += members.len();
                    } else if ws.contains(&entry.name) {
                        let new_start = entry.start_growth + d;
                        if new_start < 0 || (!self.cost.is_speed() && new_start > budget_limit) {
                            exact = false;
                            fail_reason = Some(BudgetReplayFail::WorkLvlGrowth);
                            break;
                        }
                        new_level.push(WaveItemEntry {
                            name: entry.name.clone(),
                            start_growth: new_start,
                            delta: 0,
                            max_accepted: i64::MIN,
                            min_rejected: i64::MAX,
                        });
                        prev_work_before += entry.delta;
                        d = work_accumulated_growth - prev_work_before;
                        pos += 1;
                    } else {
                        let new_start = entry.start_growth + d;
                        let new_end = new_start + entry.delta;
                        if new_start < 0 || (!self.cost.is_speed() && new_end > budget_limit) {
                            exact = false;
                            fail_reason = Some(BudgetReplayFail::KeepLvlGrowth);
                            break;
                        }
                        if entry.max_accepted != i64::MIN && entry.max_accepted + d > budget_limit {
                            exact = false;
                            fail_reason = Some(BudgetReplayFail::KeepLvlMaxAcc);
                            break;
                        }
                        if entry.min_rejected != i64::MAX && entry.min_rejected + d <= budget_limit
                        {
                            exact = false;
                            fail_reason = Some(BudgetReplayFail::KeepLvlMinRej);
                            break;
                        }
                        let shifted_max = if entry.max_accepted == i64::MIN {
                            i64::MIN
                        } else {
                            entry.max_accepted + d
                        };
                        let shifted_min = if entry.min_rejected == i64::MAX {
                            i64::MAX
                        } else {
                            entry.min_rejected + d
                        };
                        new_level.push(WaveItemEntry {
                            name: entry.name.clone(),
                            start_growth: new_start,
                            delta: entry.delta,
                            max_accepted: shifted_max,
                            min_rejected: shifted_min,
                        });
                        if shifted_max != i64::MIN {
                            lvl_max_acc =
                                Some(lvl_max_acc.map_or(shifted_max, |c| c.max(shifted_max)));
                        }
                        if shifted_min != i64::MAX {
                            lvl_min_rej =
                                Some(lvl_min_rej.map_or(shifted_min, |c| c.min(shifted_min)));
                        }
                        pos += 1;
                    }
                }
                if exact && matched_active_sccs != active_sccs.len() {
                    exact = false;
                    fail_reason = Some(BudgetReplayFail::WorkLvlGrowth);
                }
                if !exact {
                    break;
                }
                let level_end = inc.prev_trace.level_end_growth(lvl) + d;
                merged_level_growth.push((level_start, level_end));
                merged_level_items.push(new_level);
                if let Some(m) = lvl_max_acc {
                    merged_level_max_accepted.insert(lvl, m);
                    round_max_acc = round_max_acc.max(m);
                }
                if let Some(r) = lvl_min_rej {
                    merged_level_min_rejected.insert(lvl, r);
                    round_min_rej = round_min_rej.min(r);
                }
            }
            self.active_wave_level = None;
            if exact && prev_work_before != inc.prev_work_growth {
                exact = false;
                fail_reason = Some(BudgetReplayFail::WorkLvlGrowth);
            }
        } else {
            let scratch_pool = UniverseScratchPool::new(workers.max(1));
            let graph_cache = SameUnivGraphCache::default();
            let dense_scratches: Vec<Mutex<DenseScratch>> = (0..workers.max(1))
                .map(|_| Mutex::new(DenseScratch::default()))
                .collect();
            let caches = WaveCaches {
                scratch_pool: &scratch_pool,
                graph_cache: &graph_cache,
                dense_scratches: &dense_scratches,
            };

            for lvl in 0..=max_level {
                if let Some(pre_sccs) = preinline_levels.remove(&lvl) {
                    for scc_idx in pre_sccs {
                        let caller = &dag.nodes[dag.sccs[scc_idx][0]];
                        crate::profile::time("inline.wave_seq", || {
                            self.run_caller_sequential(caller, funcs, metadata)
                        });
                    }
                }
                let prev_start = inc.prev_trace.level_start_growth(lvl);
                let prev_end = inc.prev_trace.level_end_growth(lvl);
                let prev_work_l = prev_work_by_level.get(&lvl).copied().unwrap_or(0);
                let keep_delta_l = (prev_end - prev_start) - prev_work_l;
                if keep_delta_l < 0 {
                    exact = false;
                    fail_reason = Some(BudgetReplayFail::KeepDeltaNeg);
                    break;
                }
                let d = work_accumulated_growth - prev_work_before;
                let entry_growth = prev_start + d;
                if entry_growth < 0 || (!self.cost.is_speed() && entry_growth > budget_limit) {
                    exact = false;
                    fail_reason = Some(BudgetReplayFail::EntryGrowth);
                    break;
                }

                let active_sccs: Vec<usize> = work_levels
                    .remove(&lvl)
                    .unwrap_or_default()
                    .into_iter()
                    .filter(|&scc_idx| {
                        dag.sccs[scc_idx].iter().any(|&node_i| {
                            let caller = &dag.nodes[node_i];
                            !self.inlined_mutual_callees.contains(caller)
                                && self
                                    .active_eligible
                                    .as_ref()
                                    .is_none_or(|set| set.contains(caller))
                        })
                    })
                    .collect();

                let (keep_max_l, keep_min_l) =
                    keep_only_level_bounds(inc.prev_trace, lvl, None, work_set);

                if active_sccs.is_empty() {
                    // Keep-only level (plus any `prev_work_l` from a work item that moved out of `lvl`).
                    let end_growth = entry_growth + keep_delta_l;
                    if !self.cost.is_speed() && end_growth > budget_limit {
                        exact = false;
                        fail_reason = Some(BudgetReplayFail::KeepLvlGrowth);
                        break;
                    }
                    if (keep_delta_l > 0 || self.cost.is_speed())
                        && keep_max_l.is_some_and(|m| m + d > budget_limit)
                    {
                        exact = false;
                        fail_reason = Some(BudgetReplayFail::KeepLvlMaxAcc);
                        break;
                    }
                    if keep_min_l.is_some_and(|r| r + d - prev_work_l <= budget_limit) {
                        exact = false;
                        fail_reason = Some(BudgetReplayFail::KeepLvlMinRej);
                        break;
                    }
                    merged_level_growth.push((entry_growth, end_growth));
                    if let Some(m) = keep_max_l {
                        let v = if keep_delta_l > 0 || self.cost.is_speed() {
                            m + d
                        } else {
                            entry_growth
                        };
                        merged_level_max_accepted.insert(lvl, v);
                        round_max_acc = round_max_acc.max(v);
                    }
                    if let Some(r) = keep_min_l {
                        let v = r + d - prev_work_l;
                        merged_level_min_rejected.insert(lvl, v);
                        round_min_rej = round_min_rej.min(v);
                    }
                } else {
                    self.cost.growth = entry_growth;
                    self.level_entry_growth = entry_growth;
                    self.level_peak_budget_delta = None;
                    self.level_min_rejected_delta = None;
                    self.cur_max_accepted_after = None;
                    self.cur_min_rejected_after = None;

                    self.active_wave_level = Some(lvl);
                    self.run_wave_level_chunks(
                        &active_sccs,
                        dag,
                        funcs,
                        metadata,
                        workers,
                        &caches,
                    );
                    self.active_wave_level = None;

                    let level_work_delta = self.cost.growth - entry_growth;
                    let end_growth = entry_growth + keep_delta_l + level_work_delta;

                    // 1. Verify `keep_delta_l` at level `lvl` could not flip any `work` decision.
                    if keep_delta_l > 0
                        && (self
                            .level_peak_budget_delta
                            .is_some_and(|peak| entry_growth + keep_delta_l + peak > budget_limit)
                            || self
                                .cur_max_accepted_after
                                .is_some_and(|w_max| w_max + keep_delta_l > budget_limit)
                            || (!self.cost.is_speed() && end_growth > budget_limit)
                            || (self.cost.is_speed()
                                && entry_growth + keep_delta_l >= budget_limit))
                    {
                        exact = false;
                        fail_reason = Some(BudgetReplayFail::WorkKeepDelta);
                        break;
                    }

                    // 2. Verify `work` at level `lvl` could not flip any `keep` decision under any
                    //    intra-level Tarjan chunk interleaving (`[d - prev_work_l, d + level_work_delta]`).
                    let d_hi = d + level_work_delta;
                    let d_lo = d - prev_work_l;
                    if (keep_delta_l > 0 || self.cost.is_speed())
                        && keep_max_l.is_some_and(|m| m + d_hi > budget_limit)
                    {
                        exact = false;
                        fail_reason = Some(BudgetReplayFail::WorkLvlMaxAcc);
                        break;
                    }
                    if keep_min_l.is_some_and(|r| r + d_lo <= budget_limit) {
                        exact = false;
                        fail_reason = Some(BudgetReplayFail::WorkLvlMinRej);
                        break;
                    }
                    if !self.cost.is_speed() && end_growth > budget_limit {
                        exact = false;
                        fail_reason = Some(BudgetReplayFail::WorkLvlGrowth);
                        break;
                    }

                    merged_level_growth.push((entry_growth, end_growth));
                    let mut acc_l: Option<i64> = None;
                    if let Some(m) = keep_max_l {
                        let shifted = if keep_delta_l > 0 || self.cost.is_speed() {
                            m + d_hi
                        } else {
                            end_growth
                        };
                        acc_l = Some(acc_l.map_or(shifted, |c| c.max(shifted)));
                    }
                    if let Some(peak) = self.level_peak_budget_delta {
                        let v = entry_growth + keep_delta_l + peak;
                        acc_l = Some(acc_l.map_or(v, |c| c.max(v)));
                    }
                    if let Some(w_max) = self.cur_max_accepted_after {
                        let v = w_max + keep_delta_l;
                        acc_l = Some(acc_l.map_or(v, |c| c.max(v)));
                    }
                    if let Some(v) = acc_l {
                        merged_level_max_accepted.insert(lvl, v);
                        round_max_acc = round_max_acc.max(v);
                    }

                    let mut rej_l: Option<i64> = None;
                    if let Some(r) = keep_min_l {
                        let shifted = r + d_lo;
                        rej_l = Some(rej_l.map_or(shifted, |c| c.min(shifted)));
                    }
                    if let Some(w_min) = self.cur_min_rejected_after {
                        rej_l = Some(rej_l.map_or(w_min, |c| c.min(w_min)));
                    }
                    if let Some(v) = rej_l {
                        merged_level_min_rejected.insert(lvl, v);
                        round_min_rej = round_min_rej.min(v);
                    }

                    work_accumulated_growth += level_work_delta;
                }

                prev_work_before += prev_work_l;
            }
        }

        if exact && !self.fixup_callers.is_empty() {
            exact = false;
            fail_reason = Some(BudgetReplayFail::NewFixup);
        } else if exact && self.dynamic_external_eligible {
            exact = false;
            fail_reason = Some(BudgetReplayFail::DynamicExternal);
        }

        let mut merged_fixup_max_accepted = None;
        let mut merged_fixup_min_rejected = None;
        if exact {
            let final_d = work_accumulated_growth - inc.prev_work_growth;
            let new_post_wave = inc.prev_trace.post_wave_growth + final_d;
            if new_post_wave < 0 || (!self.cost.is_speed() && new_post_wave > budget_limit) {
                exact = false;
                fail_reason = Some(BudgetReplayFail::PostWave);
            }
            if exact && inc.prev_trace.had_fixup_callers() {
                let new_final = inc.prev_trace.final_growth + final_d;
                if (!self.cost.is_speed() && new_final > budget_limit)
                    || inc
                        .prev_trace
                        .fixup_max_accepted
                        .is_some_and(|m| m + final_d > budget_limit)
                    || inc
                        .prev_trace
                        .fixup_min_rejected
                        .is_some_and(|r| r + final_d <= budget_limit)
                {
                    exact = false;
                    fail_reason = Some(BudgetReplayFail::FixupEnv);
                } else {
                    merged_fixup_max_accepted =
                        inc.prev_trace.fixup_max_accepted.map(|m| m + final_d);
                    merged_fixup_min_rejected =
                        inc.prev_trace.fixup_min_rejected.map(|r| r + final_d);
                    if let Some(m) = merged_fixup_max_accepted {
                        round_max_acc = round_max_acc.max(m);
                    }
                    if let Some(r) = merged_fixup_min_rejected {
                        round_min_rej = round_min_rej.min(r);
                    }
                }
            }
        }

        InlineIncrementalOutcome {
            verified_exact: exact,
            fail_reason: (!exact).then_some(fail_reason).flatten(),
            work_growth: work_accumulated_growth,
            work_item_levels,
            work_item_growth_delta: std::mem::take(&mut self.recorded_item_growth),
            merged_level_growth,
            merged_level_items: if exact && order_exact {
                merged_level_items
            } else {
                Vec::new()
            },
            work_callees_hash: if exact && order_exact {
                work_callees_hash
            } else {
                BTreeMap::new()
            },
            work_hard_edges_hash: if exact && order_exact {
                work_hard_edges_hash
            } else {
                BTreeMap::new()
            },
            work_fn_ptrs_hash: if exact && order_exact {
                work_fn_ptrs_hash
            } else {
                BTreeMap::new()
            },
            merged_level_max_accepted,
            merged_level_min_rejected,
            merged_fixup_max_accepted,
            merged_fixup_min_rejected,
            max_accepted_budget_after: round_max_acc,
            min_rejected_budget_after: round_min_rej,
        }
    }

    fn run_wave_caller_recorded(
        &mut self,
        caller: &JsName,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        metadata: &mut BTreeMap<JsName, Metadata<'m>>,
    ) {
        let item_start = self.cost.growth;
        self.cur_item_max_accepted = None;
        self.cur_item_min_rejected = None;
        self.run_caller_sequential(caller, funcs, metadata);
        if !self.preinline_imported.contains(caller) {
            if let Some(items) = self.cur_level_items.as_mut() {
                items.push(WaveItemEntry {
                    name: caller.clone(),
                    start_growth: item_start,
                    delta: self.cost.growth - item_start,
                    max_accepted: self.cur_item_max_accepted.unwrap_or(i64::MIN),
                    min_rejected: self.cur_item_min_rejected.unwrap_or(i64::MAX),
                });
            }
        }
    }

    fn run_wave_level_chunks(
        &mut self,
        active_sccs: &[usize],
        dag: &InlineDag<'m>,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        metadata: &mut BTreeMap<JsName, Metadata<'m>>,
        workers: usize,
        caches: &WaveCaches<'_, 'm>,
    ) {
        for chunk in active_sccs.chunks(SIZE_WAVE_CHUNK) {
            if chunk.len() == 1 {
                let scc_idx = chunk[0];
                crate::profile::time("inline.wave_seq", || {
                    for &node_i in &dag.sccs[scc_idx] {
                        self.run_wave_caller_recorded(&dag.nodes[node_i], funcs, metadata);
                    }
                });
                self.evict_stale_wave_graphs(caches.graph_cache);
                continue;
            }
            let mut wave_outcomes = crate::profile::time("inline.dag_exec", || {
                self.execute_wave_chunk(chunk, dag, funcs, metadata, workers, caches)
            });
            crate::profile::time("inline.dag_commit", || {
                let budget_limit = self.cost.budget as i64;
                for (slot, &scc_idx) in chunk.iter().enumerate() {
                    let outcome = wave_outcomes[slot]
                        .take()
                        .expect("every wave SCC produced an outcome");
                    if outcome.has_budget_conflict(self.cost.growth, budget_limit) {
                        drop(outcome);
                        crate::profile::time("inline.dag_conflict_rerun", || {
                            for &node_i in &dag.sccs[scc_idx] {
                                self.run_wave_caller_recorded(&dag.nodes[node_i], funcs, metadata);
                            }
                        });
                        continue;
                    }
                    self.commit_speculative_scc(
                        scc_idx,
                        outcome,
                        dag,
                        funcs,
                        metadata,
                        budget_limit,
                    );
                }
            });
            self.evict_stale_wave_graphs(caches.graph_cache);
        }
    }

    /// Groups the condensation DAG by topological levels (chunked deterministically at
    /// [`SIZE_WAVE_CHUNK`]) and commits each wave in canonical order before starting the next.
    ///
    /// Because every hard dependency of an SCC lives in a strictly earlier level, intra-wave
    /// dependencies and `completed_nodes` snapshots do not exist and `self.cost.growth` stays
    /// fresh across waves.
    fn run_inline_dag_waves(
        &mut self,
        dag: &InlineDag<'m>,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        metadata: &mut BTreeMap<JsName, Metadata<'m>>,
        workers: usize,
        record_budget_trace: bool,
    ) -> Option<InlineBudgetTrace> {
        let mut levels: Vec<Vec<usize>> = Vec::new();
        let mut scc_level = vec![0usize; dag.sccs.len()];
        for scc_idx in 0..dag.sccs.len() {
            let dep_lvl = dag.scc_deps[scc_idx]
                .iter()
                .map(|&dep| {
                    debug_assert!(
                        dep < scc_idx,
                        "Tarjan condensation DAG must place callee SCCs before caller SCCs"
                    );
                    scc_level[dep] + 1
                })
                .max()
                .unwrap_or(0);
            let lvl = if dag.scc_active[scc_idx] {
                dep_lvl
            } else if let Some(prev_lvls) = self.prev_item_levels {
                let prev_lvl = dag.sccs[scc_idx]
                    .iter()
                    .map(|&node_i| prev_lvls.get(&dag.nodes[node_i]).copied().unwrap_or(0) as usize)
                    .max()
                    .unwrap_or(0);
                dep_lvl.max(prev_lvl)
            } else {
                dep_lvl
            };
            scc_level[scc_idx] = lvl;
            if lvl >= levels.len() {
                levels.resize_with(lvl + 1, Vec::new);
            }
            if dag.scc_active[scc_idx] {
                levels[lvl].push(scc_idx);
            }
        }

        let scratch_pool = UniverseScratchPool::new(workers.max(1));
        let graph_cache = SameUnivGraphCache::default();
        let dense_scratches: Vec<Mutex<DenseScratch>> = (0..workers.max(1))
            .map(|_| Mutex::new(DenseScratch::default()))
            .collect();
        let caches = WaveCaches {
            scratch_pool: &scratch_pool,
            graph_cache: &graph_cache,
            dense_scratches: &dense_scratches,
        };

        let record_level_items = record_budget_trace && self.dirty_work_set.is_none();
        let mut level_growth: Vec<(i64, i64)> = if record_budget_trace {
            Vec::with_capacity(levels.len())
        } else {
            Vec::new()
        };
        let mut level_items: Vec<Vec<WaveItemEntry>> = if record_level_items {
            Vec::with_capacity(levels.len())
        } else {
            Vec::new()
        };
        let mut level_max_accepted: BTreeMap<u32, i64> = BTreeMap::new();
        let mut level_min_rejected: BTreeMap<u32, i64> = BTreeMap::new();
        let prev_level_items = self.cur_level_items.take();
        if record_level_items {
            self.cur_level_items = Some(Vec::new());
        }

        for (lvl_idx, level) in levels.iter().enumerate() {
            let start_g = self.cost.growth;
            self.cur_max_accepted_after = None;
            self.cur_min_rejected_after = None;
            if let Some(items) = self.cur_level_items.as_mut() {
                items.clear();
            }
            let active_sccs: Vec<usize> = level
                .iter()
                .copied()
                .filter(|&scc_idx| {
                    dag.sccs[scc_idx].iter().any(|&node_i| {
                        let caller = &dag.nodes[node_i];
                        !self.inlined_mutual_callees.contains(caller)
                            && self
                                .active_eligible
                                .as_ref()
                                .is_none_or(|set| set.contains(caller))
                    })
                })
                .collect();
            self.run_wave_level_chunks(&active_sccs, dag, funcs, metadata, workers, &caches);
            if record_budget_trace {
                let lvl_u32 = lvl_idx as u32;
                level_growth.push((start_g, self.cost.growth));
                if let Some(items) = self.cur_level_items.as_mut() {
                    level_items.push(std::mem::take(items));
                }
                if let Some(m) = self.cur_max_accepted_after {
                    level_max_accepted.insert(lvl_u32, m);
                }
                if let Some(r) = self.cur_min_rejected_after {
                    level_min_rejected.insert(lvl_u32, r);
                }
            }
        }
        self.cur_level_items = prev_level_items;

        record_budget_trace.then(|| {
            let mut item_level = BTreeMap::new();
            let only_active = self.dirty_work_set.is_some();
            for (scc_idx, members) in dag.sccs.iter().enumerate() {
                if only_active && !dag.scc_active[scc_idx] {
                    continue;
                }
                let lvl = scc_level[scc_idx] as u32;
                if lvl > 0 {
                    for &node_i in members {
                        item_level.insert(dag.nodes[node_i].clone(), lvl);
                    }
                }
            }
            InlineBudgetTrace {
                used_waves: true,
                budget: self.cost.budget,
                level_growth,
                level_items,
                item_callees_hash: BTreeMap::new(),
                item_hard_edges_hash: BTreeMap::new(),
                item_fn_ptrs_hash: BTreeMap::new(),
                level_max_accepted,
                level_min_rejected,
                fixup_max_accepted: None,
                fixup_min_rejected: None,
                max_accepted_budget_after: self.round_max_accepted_after,
                min_rejected_budget_after: self.round_min_rejected_after,
                item_level,
                item_growth_delta: BTreeMap::new(),
                post_wave_growth: self.cost.growth,
                final_growth: self.cost.growth,
                hit_program_budget: self.stats.hit_program_budget
                    || self.cost.growth >= self.cost.budget as i64,
                fixup_callers: BTreeSet::new(),
                fixup_shrunk_callees: BTreeSet::new(),
            }
        })
    }

    fn evict_stale_wave_graphs(&self, graph_cache: &SameUnivGraphCache<'m>) {
        for &uk in &self.committed_universes {
            if let Some(interns) = self.pool.universe_interns(uk) {
                graph_cache.evict_if_stale(uk, TypeTableLen::of(interns), interns.sigs.len());
            }
        }
    }

    fn execute_wave_chunk(
        &self,
        chunk: &[usize],
        dag: &InlineDag<'m>,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        metadata: &BTreeMap<JsName, Metadata<'m>>,
        workers: usize,
        caches: &WaveCaches<'_, 'm>,
    ) -> Vec<Option<SccOutcome<'m>>> {
        let universe_overrides: BTreeMap<InternsKey<'m>, &Interns> = self
            .committed_universes
            .iter()
            .filter_map(|&uk| self.pool.universe_interns(uk).map(|interns| (uk, interns)))
            .collect();
        let worker_count = workers.min(chunk.len()).max(1);
        let shared = DagSharedCx {
            config: &self.config,
            policy: self.cost.policy,
            budget: self.cost.budget,
            base_growth: self.cost.growth,
            debug_func_filter: self.cost.debug_func_filter.clone(),
            sizes: &self.sizes,
            recursive: &self.recursive,
            base_mutual_callees: &self.inlined_mutual_callees,
            initial_eligible: self.active_eligible.as_ref(),
            read_only_callees: self.read_only_callees,
            preinline_imported: &self.preinline_imported,
            funcs,
            metadata,
            universe_overrides: &universe_overrides,
            dag,
            scratch_pool: caches.scratch_pool,
            graph_cache: caches.graph_cache,
            host_str_fn_cache: &self.host_str_fn_cache,
        };
        let mut exec_order: Vec<usize> = (0..chunk.len()).collect();
        exec_order.sort_by(|&a, &b| {
            let pa = dag.scc_priority[chunk[a]];
            let pb = dag.scc_priority[chunk[b]];
            let ha = pa.0 >= HEAVY_SCC_BLOCKS;
            let hb = pb.0 >= HEAVY_SCC_BLOCKS;
            hb.cmp(&ha).then_with(|| {
                if ha {
                    pb.cmp(&pa)
                } else {
                    dag.scc_universe[chunk[a]]
                        .cmp(&dag.scc_universe[chunk[b]])
                        .then_with(|| pb.cmp(&pa))
                }
            })
        });
        let mut outcomes: Vec<Option<SccOutcome<'m>>> = (0..chunk.len()).map(|_| None).collect();
        if worker_count <= 1 {
            let mut dense_scratch = caches.dense_scratches[0]
                .lock()
                .expect("wave dense scratch lock poisoned");
            let mut worker_caches = WorkerCaches::default();
            let empty_committed: BTreeSet<InternsKey<'m>> = BTreeSet::new();
            for &slot in &exec_order {
                let (_, outcome) = execute_dag_scc(
                    chunk[slot],
                    &[],
                    &shared,
                    &empty_committed,
                    &mut dense_scratch,
                    &mut worker_caches,
                    false,
                );
                outcomes[slot] = Some(outcome);
            }
        } else {
            let mut queue = UniverseReadyQueue::default();
            for &slot in &exec_order {
                let scc_idx = chunk[slot];
                queue.push(dag.scc_priority[scc_idx], dag.scc_universe[scc_idx], slot);
            }
            let queue_lock = Mutex::new(queue);
            let run_worker = |worker_slot: usize| {
                let mut dense_scratch = caches.dense_scratches[worker_slot]
                    .lock()
                    .expect("wave dense scratch lock poisoned");
                let mut worker_caches = WorkerCaches::default();
                let empty_committed: BTreeSet<InternsKey<'m>> = BTreeSet::new();
                let mut preferred_univ: Option<InternsKey<'m>> = None;
                let mut local = Vec::new();
                loop {
                    let slot = {
                        let mut guard = queue_lock.lock().expect("wave queue lock poisoned");
                        guard.pop(preferred_univ)
                    };
                    let Some(slot) = slot else {
                        break;
                    };
                    let scc_idx = chunk[slot];
                    preferred_univ = dag.scc_universe[scc_idx];
                    let (_, outcome) = execute_dag_scc(
                        scc_idx,
                        &[],
                        &shared,
                        &empty_committed,
                        &mut dense_scratch,
                        &mut worker_caches,
                        false,
                    );
                    local.push((slot, outcome));
                }
                local
            };
            let batches: Vec<Vec<(usize, SccOutcome<'m>)>> =
                if worker_count <= crate::par::num_threads() {
                    let worker_slots: Vec<usize> = (0..worker_count).collect();
                    crate::par::map(&worker_slots, |&worker_slot| run_worker(worker_slot))
                } else {
                    std::thread::scope(|scope| {
                        let handles: Vec<_> = (0..worker_count)
                            .map(|worker_slot| {
                                std::thread::Builder::new()
                                    .stack_size(WORKER_STACK_SIZE)
                                    .spawn_scoped(scope, move || run_worker(worker_slot))
                                    .expect("spawn inliner wave worker thread")
                            })
                            .collect();
                        handles
                            .into_iter()
                            .map(|h| h.join().expect("inliner wave worker thread panicked"))
                            .collect()
                    })
                };
            for batch in batches {
                for (slot, outcome) in batch {
                    outcomes[slot] = Some(outcome);
                }
            }
        }
        outcomes
    }

    /// Executes the entire condensation DAG with a barrier-free dynamic ready-queue scheduler
    /// (heaviest-first work-stealing across `workers` threads inside one `std::thread::scope`),
    /// then commits all SCC outcomes in exact canonical Tarjan topological order (`0..sccs.len()`),
    /// producing bit-for-bit identical results regardless of `workers` (`1` vs `N`).
    fn run_inline_dag_full(
        &mut self,
        dag: &InlineDag<'m>,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        metadata: &mut BTreeMap<JsName, Metadata<'m>>,
        workers: usize,
    ) {
        let mut active_scc_count = 0usize;
        let mut only_active_scc = 0usize;
        for (scc_idx, &active) in dag.scc_active.iter().enumerate() {
            if active {
                active_scc_count += 1;
                only_active_scc = scc_idx;
            }
        }
        if active_scc_count == 0 {
            return;
        }
        if active_scc_count == 1 && dag.sccs[only_active_scc].len() == 1 {
            let node_i = dag.sccs[only_active_scc][0];
            crate::profile::time("inline.dag_exec", || {
                self.run_caller_sequential(&dag.nodes[node_i], funcs, metadata);
            });
            return;
        }

        let mut scc_outcomes = crate::profile::time("inline.dag_exec", || {
            let mut ready = UniverseReadyQueue::default();
            let mut remaining_deps = Vec::with_capacity(dag.sccs.len());
            for (scc_idx, deps) in dag.scc_deps.iter().enumerate() {
                if !dag.scc_active[scc_idx] {
                    remaining_deps.push(0);
                    continue;
                }
                let active_deps = deps.iter().filter(|&&d| dag.scc_active[d]).count();
                remaining_deps.push(active_deps);
                if active_deps == 0 {
                    ready.push(
                        dag.scc_priority[scc_idx],
                        dag.scc_universe[scc_idx],
                        scc_idx,
                    );
                }
            }
            let state_lock = Mutex::new(DagQueueState {
                ready,
                remaining_deps,
                remaining_consumers: dag.node_ext_consumers.clone(),
                completed_nodes: (0..dag.nodes.len()).map(|_| None).collect(),
                scc_outcomes: (0..dag.sccs.len()).map(|_| None).collect(),
                unfinished_sccs: active_scc_count,
            });
            let cvar = Condvar::new();
            let worker_count = workers.min(active_scc_count).max(1);
            let scratch_pool = UniverseScratchPool::new(worker_count);
            let graph_cache = SameUnivGraphCache::default();
            let empty_overrides: BTreeMap<InternsKey<'m>, &Interns> = BTreeMap::new();
            let shared = DagSharedCx {
                config: &self.config,
                policy: self.cost.policy,
                budget: self.cost.budget,
                base_growth: self.cost.growth,
                debug_func_filter: self.cost.debug_func_filter.clone(),
                sizes: &self.sizes,
                recursive: &self.recursive,
                base_mutual_callees: &self.inlined_mutual_callees,
                initial_eligible: self.active_eligible.as_ref(),
                read_only_callees: self.read_only_callees,
                preinline_imported: &self.preinline_imported,
                funcs: &*funcs,
                metadata: &*metadata,
                universe_overrides: &empty_overrides,
                dag,
                scratch_pool: &scratch_pool,
                graph_cache: &graph_cache,
                host_str_fn_cache: &self.host_str_fn_cache,
            };
            if worker_count <= 1 {
                dag_worker_loop(&state_lock, &cvar, &shared);
            } else if worker_count <= crate::par::num_threads() {
                let worker_slots: Vec<usize> = (0..worker_count).collect();
                crate::par::map(&worker_slots, |_| {
                    dag_worker_loop(&state_lock, &cvar, &shared);
                });
            } else {
                std::thread::scope(|scope| {
                    let handles: Vec<_> = (0..worker_count)
                        .map(|_| {
                            std::thread::Builder::new()
                                .stack_size(WORKER_STACK_SIZE)
                                .spawn_scoped(scope, || {
                                    dag_worker_loop(&state_lock, &cvar, &shared);
                                })
                                .expect("spawn inliner DAG worker thread")
                        })
                        .collect();
                    for handle in handles {
                        handle.join().expect("inliner DAG worker thread panicked");
                    }
                });
            }
            let DagQueueState {
                remaining_consumers,
                completed_nodes,
                scc_outcomes,
                ..
            } = state_lock
                .into_inner()
                .expect("inliner DAG queue lock poisoned");
            debug_assert!(
                remaining_consumers.iter().all(|&c| c == 0),
                "every DAG hard-dependency consumer must release its snapshot"
            );
            debug_assert!(
                completed_nodes.iter().all(Option::is_none),
                "every completed_nodes snapshot must be released once all consumers read it"
            );
            scc_outcomes
        });

        // Deterministic canonical commit in exact bottom-up Tarjan topological order (`0..sccs.len()`).
        crate::profile::time("inline.dag_commit", || {
            let budget_limit = self.cost.budget as i64;
            let mut rerun_changed = vec![false; dag.sccs.len()];
            for scc_idx in 0..dag.sccs.len() {
                if !dag.scc_active[scc_idx] {
                    continue;
                }
                let outcome = scc_outcomes[scc_idx]
                    .take()
                    .expect("every active DAG SCC produced an outcome");
                let dep_reran = dag.scc_deps[scc_idx].iter().any(|&dep| rerun_changed[dep]);
                let budget_conflict = outcome.has_budget_conflict(self.cost.growth, budget_limit);
                if dep_reran || budget_conflict {
                    if self.rerun_dag_scc_checked(scc_idx, outcome, dag, funcs, metadata) {
                        rerun_changed[scc_idx] = true;
                    }
                    continue;
                }
                if self.commit_speculative_scc(scc_idx, outcome, dag, funcs, metadata, budget_limit)
                {
                    rerun_changed[scc_idx] = true;
                }
            }
        });
    }

    /// Reruns `scc_idx` sequentially after a dependency change or budget conflict, returning
    /// `true` iff any member's committed result diverged from what the speculative worker
    /// published to dependent SCCs (or `false` immediately when `scc_idx` has no dependents).
    fn rerun_dag_scc_checked(
        &mut self,
        scc_idx: usize,
        mut outcome: SccOutcome<'m>,
        dag: &InlineDag<'m>,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        metadata: &mut BTreeMap<JsName, Metadata<'m>>,
    ) -> bool {
        for member in &mut outcome.members {
            member.worker_delta = None;
        }
        if dag.dependents[scc_idx].is_empty() {
            drop(outcome);
            crate::profile::time("inline.dag_conflict_rerun", || {
                for &node_i in &dag.sccs[scc_idx] {
                    self.run_caller_sequential(&dag.nodes[node_i], funcs, metadata);
                }
            });
            return false;
        }
        let mut diverged = false;
        crate::profile::time("inline.dag_conflict_rerun", || {
            debug_assert_eq!(outcome.members.len(), dag.sccs[scc_idx].len());
            for member in &outcome.members {
                let caller = &dag.nodes[member.node_i];
                let seq = self.run_caller_sequential(caller, funcs, metadata);
                if !diverged
                    && !sequential_matches_speculative(caller, member, &seq, funcs, metadata)
                {
                    diverged = true;
                }
            }
        });
        diverged
    }

    /// Commits a conflict-free speculative SCC outcome into canonical state, falling back to
    /// sequential execution from the first member whose pool remap declines. Returns `true` iff
    /// a remap fallback occurred.
    fn commit_speculative_scc(
        &mut self,
        scc_idx: usize,
        outcome: SccOutcome<'m>,
        dag: &InlineDag<'m>,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        metadata: &mut BTreeMap<JsName, Metadata<'m>>,
        budget_limit: i64,
    ) -> bool {
        let mut fallback_from: Option<usize> = None;
        for (pos, member) in outcome.members.into_iter().enumerate() {
            let caller = &dag.nodes[member.node_i];
            let is_preinline = self.preinline_imported.contains(caller);
            let mut work_res = member.work_res;
            if !is_preinline
                && work_res.max_rejected_budget_delta > 0
                && self.cost.growth + work_res.max_rejected_budget_delta > budget_limit
            {
                self.stats.hit_program_budget = true;
            }
            let remap_failed = if let (Some(acc), Some(worker_delta)) =
                (work_res.accepted.as_mut(), member.worker_delta)
            {
                if acc.used_pool_interns {
                    !self.remap_worker_accepted_into_pool(caller, acc, &worker_delta, metadata)
                } else {
                    false
                }
            } else {
                false
            };
            if remap_failed {
                fallback_from = Some(pos);
                break;
            }
            let item_start = self.cost.growth;
            self.cur_item_max_accepted = None;
            self.cur_item_min_rejected = None;
            self.commit_caller_result(
                caller,
                work_res,
                member.min_rejected_budget_delta,
                member.max_speed_ok_delta,
                funcs,
                metadata,
            );
            if !is_preinline {
                if let Some(items) = self.cur_level_items.as_mut() {
                    items.push(WaveItemEntry {
                        name: caller.clone(),
                        start_growth: item_start,
                        delta: self.cost.growth - item_start,
                        max_accepted: self.cur_item_max_accepted.unwrap_or(i64::MIN),
                        min_rejected: self.cur_item_min_rejected.unwrap_or(i64::MAX),
                    });
                }
            }
        }
        if let Some(start_pos) = fallback_from {
            for &node_i in &dag.sccs[scc_idx][start_pos..] {
                self.run_wave_caller_recorded(&dag.nodes[node_i], funcs, metadata);
            }
            return true;
        }
        false
    }

    /// Merges an accepted worker's compact [`InternsDelta`] into canonical `self.pool` in O(|delta|)
    /// time in deterministic commit order. Returns `false` if merging or remapping declines,
    /// signalling the caller to fall back to sequential execution.
    fn remap_worker_accepted_into_pool(
        &mut self,
        caller: &JsName,
        acc: &mut AcceptedCaller<'m>,
        worker_delta: &InternsDelta,
        metadata: &BTreeMap<JsName, Metadata<'m>>,
    ) -> bool {
        let Some(base_meta) = metadata.get(caller) else {
            return false;
        };
        if self
            .pool
            .apply_delta(
                base_meta,
                worker_delta,
                Arc::make_mut(&mut acc.func),
                &mut acc.metadata.origins,
            )
            .is_err()
        {
            return false;
        }
        acc.metadata.interns = Cow::Borrowed(base_meta.universe);
        true
    }

    fn run_caller_sequential(
        &mut self,
        caller: &JsName,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        metadata: &mut BTreeMap<JsName, Metadata<'m>>,
    ) -> SeqCommitSummary {
        if self.inlined_mutual_callees.contains(caller)
            || self
                .active_eligible
                .as_ref()
                .is_some_and(|set| !set.contains(caller))
        {
            return SeqCommitSummary::default();
        }
        let Some(current_metadata) = metadata.get(caller) else {
            return SeqCommitSummary::default();
        };
        let Some(Ok(func)) = funcs.get(caller) else {
            return SeqCommitSummary::default();
        };
        let lookup = SiteLookup::plain(funcs, metadata);
        let sites = self.collect_sites(caller, func, current_metadata, lookup);
        if sites.is_empty()
            && !(self.config.allow_std_post_repr
                && super::worker::func_has_host_box_borrow_call(
                    func.as_func(),
                    self.pool.interns_of(current_metadata),
                ))
        {
            return SeqCommitSummary::default();
        }
        self.run_prepared_caller_sequential(caller, &sites, funcs, metadata)
    }

    fn run_prepared_caller_sequential(
        &mut self,
        caller: &JsName,
        sites: &[Site],
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        metadata: &mut BTreeMap<JsName, Metadata<'m>>,
    ) -> SeqCommitSummary {
        let Some(current_metadata) = metadata.get(caller).map(WorkMeta::from_metadata) else {
            return SeqCommitSummary::default();
        };
        let Some(Ok(func)) = funcs.get(caller) else {
            return SeqCommitSummary::default();
        };
        let lookup = SiteLookup::plain(funcs, metadata);
        let backend = ImportBackend::Pool(&mut self.pool);
        let (worker_budget, worker_growth) = if self.preinline_imported.contains(caller) {
            let cap = if self.cost.is_speed() {
                IMPORTED_PREINLINE_MAX_BYTES_SPEED
            } else {
                IMPORTED_PREINLINE_MAX_BYTES_SIZE
            };
            (cap, 0)
        } else {
            (self.cost.budget, self.cost.growth)
        };
        let mut worker = CallerWorker {
            config: &self.config,
            sizes: &self.sizes,
            committed_universes: &self.committed_universes,
            recursive: &self.recursive,
            base_mutual_callees: &self.inlined_mutual_callees,
            cost: CostModel::for_worker(
                self.cost.policy,
                worker_budget,
                worker_growth,
                self.cost.debug_func_filter.clone(),
            ),
            backend,
            stats: InlineStats::default(),
            mutual_inlined: Vec::new(),
            prepared_cache: HashMap::new(),
            multi_site_callees: HashSet::new(),
            dce_workspace: &mut self.dce_workspace,
        };
        let res = worker.process_caller(caller, func, current_metadata, sites, lookup);
        let min_rej = worker.cost.min_rejected_budget_delta();
        let max_ok = worker.cost.max_speed_ok_delta();
        self.commit_caller_result(caller, res, min_rej, max_ok, funcs, metadata)
    }

    fn commit_caller_result(
        &mut self,
        caller: &JsName,
        mut res: CallerWorkResult<'m>,
        min_rejected_budget_delta: Option<i64>,
        max_speed_ok_delta: Option<i64>,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        metadata: &mut BTreeMap<JsName, Metadata<'m>>,
    ) -> SeqCommitSummary {
        let is_preinline = self.preinline_imported.contains(caller);
        if !is_preinline {
            let before_growth = self.cost.growth;
            if let Some(peak) = res.peak_budget_checked_delta {
                let level_peak = (before_growth - self.level_entry_growth) + peak;
                self.level_peak_budget_delta = Some(
                    self.level_peak_budget_delta
                        .map_or(level_peak, |cur| cur.max(level_peak)),
                );
                let acc_after = before_growth + peak;
                self.cur_max_accepted_after = Some(
                    self.cur_max_accepted_after
                        .map_or(acc_after, |cur| cur.max(acc_after)),
                );
                self.cur_item_max_accepted = Some(
                    self.cur_item_max_accepted
                        .map_or(acc_after, |cur| cur.max(acc_after)),
                );
                self.round_max_accepted_after = self.round_max_accepted_after.max(acc_after);
            }
            if let Some(ok_delta) = max_speed_ok_delta {
                let ok_after = before_growth + ok_delta;
                self.cur_max_accepted_after = Some(
                    self.cur_max_accepted_after
                        .map_or(ok_after, |cur| cur.max(ok_after)),
                );
                self.cur_item_max_accepted = Some(
                    self.cur_item_max_accepted
                        .map_or(ok_after, |cur| cur.max(ok_after)),
                );
                self.round_max_accepted_after = self.round_max_accepted_after.max(ok_after);
            }
            if let Some(min_rej) = min_rejected_budget_delta {
                let mut rej_after = before_growth + min_rej;
                if self.cost.is_speed() && before_growth > self.cost.budget as i64 {
                    rej_after = rej_after.min(before_growth);
                }
                let level_rej = rej_after - self.level_entry_growth;
                self.level_min_rejected_delta = Some(
                    self.level_min_rejected_delta
                        .map_or(level_rej, |cur| cur.min(level_rej)),
                );
                self.cur_min_rejected_after = Some(
                    self.cur_min_rejected_after
                        .map_or(rej_after, |cur| cur.min(rej_after)),
                );
                self.cur_item_min_rejected = Some(
                    self.cur_item_min_rejected
                        .map_or(rej_after, |cur| cur.min(rej_after)),
                );
                self.round_min_rejected_after = self.round_min_rejected_after.min(rej_after);
            }
            self.cost.growth += res.net_growth_charged;
            if self.track_item_growth && res.net_growth_charged > 0 {
                *self.recorded_item_growth.entry(caller.clone()).or_insert(0) +=
                    res.net_growth_charged;
            }
        } else {
            res.stats.hit_program_budget = false;
            res.stats.declined_budget = 0;
        }
        self.stats.merge(res.stats);
        let mutual_inlined = res.mutual_inlined;
        self.inlined_mutual_callees
            .extend(mutual_inlined.iter().cloned());
        if let Some(accepted) = res.accepted {
            let used_pool_interns = accepted.used_pool_interns;
            let bytes = accepted.bytes;
            if !is_preinline {
                if let Some(eligible) = self.active_eligible.as_mut() {
                    if let Some(parents) = self.callers_of.get(caller.as_str()) {
                        for &parent in parents {
                            if self.read_only_callees.is_some_and(|ro| ro.contains(parent)) {
                                continue;
                            }
                            if !eligible.contains(parent) {
                                let safe_in_work_wave =
                                    self.dirty_work_set.is_some_and(|ws| ws.contains(parent))
                                        && self.active_wave_level.is_some_and(|cur_lvl| {
                                            self.work_wave_info.get(parent).is_some_and(
                                                |&(parent_lvl, parent_multi_scc)| {
                                                    parent_lvl != cur_lvl || !parent_multi_scc
                                                },
                                            )
                                        });
                                if !safe_in_work_wave {
                                    self.dynamic_external_eligible = true;
                                }
                                eligible.insert(parent.clone());
                            }
                        }
                    }
                }
            }
            let caller_uk = accepted.metadata.universe_key();
            if used_pool_interns || self.committed_universes.contains(&caller_uk) {
                self.committed_universes.insert(caller_uk);
                self.pool_updated_callers.push((caller.clone(), caller_uk));
            }
            self.stats.applied += accepted.applied_here;
            self.stats.bytes_before += res.entry_bytes;
            self.stats.bytes_after += bytes;
            if !self.stats.items.contains(caller) {
                self.stats.items.insert(caller.clone());
            }
            if let Some(slot) = self.stats.measurements.get_mut(caller) {
                *slot = (bytes, accepted.refs);
            } else {
                self.stats
                    .measurements
                    .insert(caller.clone(), (bytes, accepted.refs));
            }
            if (accepted.inlined_non_leaf || bytes < res.entry_bytes)
                && !self.stats.recheck_next_round.contains(caller)
            {
                self.stats.recheck_next_round.insert(caller.clone());
            }
            let shrink_threshold = if self.cost.is_speed() {
                SPEED_LOOP_CALLEE_FOOTPRINT
            } else if matches!(self.config.profile, Some(crate::opts::Profile::ReleaseSize)) {
                SPEED_FAST_PATH_ACCESSOR_FOOTPRINT
            } else {
                SHARED_CALLEE_FOOTPRINT
            };
            if !is_preinline && (bytes <= shrink_threshold || trivial_pure_leaf(&accepted.func)) {
                if let Some(parents) = self.deferred_callers_of.get(caller) {
                    if !parents.is_empty() && self.track_item_growth {
                        self.fixup_shrunk_callees.insert(caller.clone());
                    }
                    for parent in parents {
                        if self.read_only_callees.is_some_and(|ro| ro.contains(parent)) {
                            continue;
                        }
                        if let Some(eligible) = self.active_eligible.as_mut() {
                            if !eligible.contains(parent) {
                                let safe_in_work_wave =
                                    self.dirty_work_set.is_some_and(|ws| ws.contains(parent))
                                        && self.active_wave_level.is_some_and(|cur_lvl| {
                                            self.work_wave_info.get(parent).is_some_and(
                                                |&(parent_lvl, parent_multi_scc)| {
                                                    parent_lvl != cur_lvl || !parent_multi_scc
                                                },
                                            )
                                        });
                                if !safe_in_work_wave {
                                    self.dynamic_external_eligible = true;
                                }
                                eligible.insert(parent.clone());
                            }
                        }
                        if !self.fixup_callers.contains(parent) {
                            self.fixup_callers.insert(parent.clone());
                        }
                        if !self.stats.recheck_next_round.contains(parent) {
                            self.stats.recheck_next_round.insert(parent.clone());
                        }
                    }
                }
            }
            if let Some(slot) = self.sizes.get_mut(caller) {
                *slot = bytes;
            } else {
                self.sizes.insert(caller.clone(), bytes);
            }
            self.host_str_fn_cache.remove(caller);
            let next_func = Ok(Arc::unwrap_or_clone(accepted.func));
            if let Some(slot) = funcs.get_mut(caller) {
                if let Some(pre_map) = self.pre_mutation_funcs.as_mut() {
                    if !pre_map.contains_key(caller) {
                        let old = std::mem::replace(slot, next_func);
                        if let Ok(old_vf) = old {
                            pre_map.insert(caller.clone(), old_vf);
                        }
                    } else {
                        *slot = next_func;
                    }
                } else {
                    *slot = next_func;
                }
            } else {
                funcs.insert(caller.clone(), next_func);
            }
            let next_meta = accepted.metadata.into_metadata();
            if let Some(slot) = metadata.get_mut(caller) {
                *slot = next_meta;
            } else {
                metadata.insert(caller.clone(), next_meta);
            }
            return SeqCommitSummary {
                modified: true,
                used_pool_interns,
                bytes: Some(bytes),
                mutual_inlined,
            };
        }
        SeqCommitSummary {
            modified: false,
            used_pool_interns: false,
            bytes: None,
            mutual_inlined,
        }
    }
}

/// Hashes the sorted in-graph callees of `caller` matching `callgraph::tarjan`'s adjacency list.
fn compute_in_graph_callees_hash(
    caller: &JsName,
    graph: &crate::analysis::callgraph::Callgraph,
) -> Hash128 {
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.inline.cg_edges.v1\0");
    let mut count = 0u64;
    if let Some(callees) = graph.callees.get(caller) {
        for callee in callees {
            if graph.callees.contains_key(callee) {
                let s = callee.as_str().as_bytes();
                hasher.write(&(s.len() as u64).to_le_bytes());
                hasher.write(s);
                count += 1;
            }
        }
    }
    hasher.write(&count.to_le_bytes());
    hasher.finish()
}

/// Hashes sorted `InlineDag::hard_edges` target names independently of node-index numbering.
fn compute_hard_edges_hash(edges: &[usize], nodes: &[JsName]) -> Hash128 {
    let mut names: Vec<&str> = edges.iter().map(|&idx| nodes[idx].as_str()).collect();
    names.sort_unstable();
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.inline.hard_edges.v1\0");
    hasher.write(&(names.len() as u64).to_le_bytes());
    for name in names {
        let b = name.as_bytes();
        hasher.write(&(b.len() as u64).to_le_bytes());
        hasher.write(b);
    }
    hasher.finish()
}

/// Hashes `func.item` and the exact reified function-pointer targets scanned by `callgraph::build`.
fn compute_item_fn_ptrs_hash_from_tables(
    name: &JsName,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    metadata: &BTreeMap<JsName, Metadata<'_>>,
) -> Option<Hash128> {
    let func = funcs.get(name)?.as_ref().ok()?.as_func();
    let table = metadata.get(name).map(|m| &m.interns.types);
    let fn_pointer_targets = crate::analysis::callgraph::scan_func_fn_pointer_targets(func, table);
    let mut hasher = Hasher128::new();
    hasher.write(b"mires.inline.fn_ptrs.v1\0");
    hasher.write(&func.item.definition.crate_id.to_le_bytes());
    hasher.write(&func.item.definition.local_hash.to_le_bytes());
    hasher.write(&func.item.instantiation.to_le_bytes());
    hasher.write(&(fn_pointer_targets.len() as u64).to_le_bytes());
    for (sig_ty, targets) in fn_pointer_targets {
        hasher.write(&sig_ty.0.to_le_bytes());
        hasher.write(&(targets.len() as u64).to_le_bytes());
        for target in targets {
            hasher.write(&target.definition.crate_id.to_le_bytes());
            hasher.write(&target.definition.local_hash.to_le_bytes());
            hasher.write(&target.instantiation.to_le_bytes());
        }
    }
    Some(hasher.finish())
}

/// Returns `(keep_max_accepted, keep_min_rejected)` for level `lvl`, excluding `work_set` /
/// `only_work` items whenever per-item `prev_trace.level_items` was recorded.
fn keep_only_level_bounds(
    prev_trace: &InlineBudgetTrace,
    lvl: u32,
    only_work: Option<&JsName>,
    work_set: Option<&BTreeSet<JsName>>,
) -> (Option<i64>, Option<i64>) {
    if let Some(level) = prev_trace.level_items.get(lvl as usize) {
        let mut max_acc: Option<i64> = None;
        let mut min_rej: Option<i64> = None;
        for entry in level {
            let is_work = only_work.is_some_and(|w| w == &entry.name)
                || work_set.is_some_and(|ws| ws.contains(&entry.name));
            if is_work {
                continue;
            }
            if entry.max_accepted != i64::MIN {
                max_acc = Some(max_acc.map_or(entry.max_accepted, |c| c.max(entry.max_accepted)));
            }
            if entry.min_rejected != i64::MAX {
                min_rej = Some(min_rej.map_or(entry.min_rejected, |c| c.min(entry.min_rejected)));
            }
        }
        return (max_acc, min_rej);
    }
    (
        prev_trace.level_max_accepted.get(&lvl).copied(),
        prev_trace.level_min_rejected.get(&lvl).copied(),
    )
}

/// Returns `true` when the sequential commit produced the exact same state that the speculative
/// worker published to dependent SCCs via `CompletedSnapshot`.
fn sequential_matches_speculative(
    caller: &JsName,
    spec: &MemberOutcome<'_>,
    seq: &SeqCommitSummary,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    metadata: &BTreeMap<JsName, Metadata<'_>>,
) -> bool {
    if spec.work_res.mutual_inlined != seq.mutual_inlined {
        return false;
    }
    match (&spec.work_res.accepted, seq.modified) {
        (None, false) => true,
        (Some(acc), true) => {
            if acc.used_pool_interns || seq.used_pool_interns || seq.bytes != Some(acc.bytes) {
                return false;
            }
            let func_matches = funcs
                .get(caller)
                .and_then(|res| res.as_ref().ok())
                .is_some_and(|committed| committed.as_func() == acc.func.as_func());
            if !func_matches {
                return false;
            }
            metadata.get(caller).is_some_and(|committed_meta| {
                committed_meta.origins.as_deref() == acc.metadata.origins.as_deref()
                    && committed_meta.summary.as_deref() == acc.metadata.summary.as_deref()
            })
        }
        (Some(_), false) | (None, true) => false,
    }
}

fn dag_worker_loop<'w, 'm: 'w>(
    state_lock: &Mutex<DagQueueState<'m>>,
    cvar: &Condvar,
    shared: &DagSharedCx<'_, 'w, 'm>,
) {
    let mut dense_scratch = DenseScratch::default();
    let mut worker_caches = WorkerCaches::default();
    let empty_committed: BTreeSet<InternsKey<'m>> = BTreeSet::new();
    let mut preferred_univ: Option<InternsKey<'m>> = None;
    loop {
        let (scc_idx, dep_snapshots) = {
            let mut guard = state_lock.lock().expect("inliner DAG queue lock poisoned");
            let idx = loop {
                if let Some(idx) = guard.ready.pop(preferred_univ) {
                    break idx;
                }
                if guard.unfinished_sccs == 0 {
                    return;
                }
                guard = cvar
                    .wait(guard)
                    .expect("inliner DAG queue condvar poisoned");
            };
            let DagQueueState {
                completed_nodes,
                remaining_consumers,
                ..
            } = &mut *guard;
            let snaps =
                take_external_dep_snapshots(idx, shared.dag, completed_nodes, remaining_consumers);
            (idx, snaps)
        };

        preferred_univ = shared.dag.scc_universe[scc_idx];
        let (node_snaps, outcome) = execute_dag_scc(
            scc_idx,
            &dep_snapshots,
            shared,
            &empty_committed,
            &mut dense_scratch,
            &mut worker_caches,
            true,
        );
        drop(dep_snapshots);

        {
            let mut guard = state_lock.lock().expect("inliner DAG queue lock poisoned");
            for (node_i, snap) in node_snaps {
                if guard.remaining_consumers[node_i] > 0 {
                    guard.completed_nodes[node_i] = Some(snap);
                }
            }
            guard.scc_outcomes[scc_idx] = Some(outcome);
            guard.unfinished_sccs -= 1;
            let mut pushed = 0usize;
            for &dep_scc in &shared.dag.dependents[scc_idx] {
                if !shared.dag.scc_active[dep_scc] {
                    continue;
                }
                guard.remaining_deps[dep_scc] -= 1;
                if guard.remaining_deps[dep_scc] == 0 {
                    guard.ready.push(
                        shared.dag.scc_priority[dep_scc],
                        shared.dag.scc_universe[dep_scc],
                        dep_scc,
                    );
                    pushed += 1;
                }
            }
            if guard.unfinished_sccs == 0 || pushed > 1 {
                cvar.notify_all();
            } else if pushed == 1 {
                cvar.notify_one();
            }
        }
    }
}

fn take_external_dep_snapshots<'m>(
    scc_idx: usize,
    dag: &InlineDag<'m>,
    completed_nodes: &mut [Option<CompletedSnapshot<'m>>],
    remaining_consumers: &mut [usize],
) -> Vec<(usize, CompletedSnapshot<'m>)> {
    let mut seen: BTreeSet<usize> = BTreeSet::new();
    let mut snaps: Vec<(usize, CompletedSnapshot<'m>)> = Vec::new();
    for &node_i in &dag.sccs[scc_idx] {
        for &callee_i in &dag.hard_edges[node_i] {
            let callee_scc = dag.scc_of[callee_i];
            if callee_scc != scc_idx && dag.scc_active[callee_scc] && seen.insert(callee_i) {
                debug_assert!(
                    remaining_consumers[callee_i] > 0,
                    "external consumer count underflow for DAG node {callee_i}"
                );
                remaining_consumers[callee_i] -= 1;
                let snap = if remaining_consumers[callee_i] == 0 {
                    completed_nodes[callee_i]
                        .take()
                        .expect("hard-dependency callee completed before dependent")
                } else {
                    completed_nodes[callee_i]
                        .as_ref()
                        .expect("hard-dependency callee completed before dependent")
                        .clone()
                };
                snaps.push((callee_i, snap));
            }
        }
    }
    snaps
}

fn overlay_metadata_for<'m>(
    orig_meta: &Metadata<'m>,
    modified: &ModifiedSnapshot<'m>,
) -> WorkMeta<'m> {
    WorkMeta {
        universe: orig_meta.universe,
        interns: orig_meta.interns.clone(),
        origins: modified.metadata.origins.clone(),
        header: orig_meta.header,
        summary: modified.metadata.summary.clone(),
    }
}

fn empty_work_result<'m>() -> CallerWorkResult<'m> {
    CallerWorkResult {
        accepted: None,
        entry_bytes: 0,
        net_growth_charged: 0,
        peak_budget_checked_delta: None,
        max_rejected_budget_delta: 0,
        stats: InlineStats::default(),
        mutual_inlined: Vec::new(),
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "speculative DAG SCC worker body handling cyclic and acyclic SCCs with universe-scratch pooling"
)]
fn execute_dag_scc<'a, 'w: 'a, 'm: 'w>(
    scc_idx: usize,
    dep_snapshots: &[(usize, CompletedSnapshot<'m>)],
    shared: &DagSharedCx<'a, 'w, 'm>,
    empty_committed: &BTreeSet<InternsKey<'m>>,
    dense_scratch: &mut DenseScratch,
    worker_caches: &mut WorkerCaches<'m>,
    track_snapshots: bool,
) -> (Vec<(usize, CompletedSnapshot<'m>)>, SccOutcome<'m>) {
    let members = &shared.dag.sccs[scc_idx];
    let is_cyclic = members.len() > 1;

    let mut overlay: LookupOverlay<'m> = LookupOverlay::default();
    let mut any_dep_modified = false;
    let mut local_mutual = shared.base_mutual_callees.clone();
    for (callee_i, snap) in dep_snapshots {
        any_dep_modified |= snap.wakes_parents;
        local_mutual.extend(snap.mutual_inlined.iter().cloned());
        if let Some(modified) = &snap.modified {
            let callee_name = &shared.dag.nodes[*callee_i];
            if let Some(orig_meta) = shared.metadata.get(callee_name) {
                let ov_meta = overlay_metadata_for(orig_meta, modified);
                overlay
                    .funcs
                    .insert(callee_name.clone(), Arc::clone(&modified.func));
                overlay.metadata.insert(callee_name.clone(), ov_meta);
                if let Some(delta) = &modified.delta {
                    overlay
                        .deltas
                        .insert(callee_name.clone(), Arc::clone(delta));
                }
                overlay.sizes.insert(callee_name.clone(), modified.bytes);
            }
        }
    }

    let mut running_growth = shared.base_growth;
    let mut scc_peak: Option<i64> = None;
    let mut member_outcomes = Vec::with_capacity(members.len());
    let mut node_snaps = Vec::new();
    let mut any_member_modified = false;

    for &node_i in members {
        let caller = &shared.dag.nodes[node_i];
        let has_ext_consumers = track_snapshots && shared.dag.node_ext_consumers[node_i] > 0;
        let is_read_only = shared
            .read_only_callees
            .is_some_and(|ro| ro.contains(caller));
        let is_preinline = shared.preinline_imported.contains(caller);
        let eligible = !is_read_only
            && (shared
                .initial_eligible
                .is_none_or(|set| set.contains(caller))
                || any_dep_modified
                || any_member_modified);
        if !eligible || local_mutual.contains(caller) {
            if has_ext_consumers {
                node_snaps.push((
                    node_i,
                    CompletedSnapshot {
                        wakes_parents: false,
                        modified: None,
                        mutual_inlined: Vec::new(),
                    },
                ));
            }
            member_outcomes.push(MemberOutcome {
                node_i,
                work_res: empty_work_result(),
                worker_delta: None,
                min_rejected_budget_delta: None,
                max_speed_ok_delta: None,
            });
            continue;
        }
        let (Some(Ok(func)), Some(orig_metadata)) =
            (shared.funcs.get(caller), shared.metadata.get(caller))
        else {
            if has_ext_consumers {
                node_snaps.push((
                    node_i,
                    CompletedSnapshot {
                        wakes_parents: false,
                        modified: None,
                        mutual_inlined: Vec::new(),
                    },
                ));
            }
            member_outcomes.push(MemberOutcome {
                node_i,
                work_res: empty_work_result(),
                worker_delta: None,
                min_rejected_budget_delta: None,
                max_speed_ok_delta: None,
            });
            continue;
        };

        let lookup = SiteLookup {
            funcs: shared.funcs,
            metadata: shared.metadata,
            overlay: (!overlay.funcs.is_empty()).then_some(&overlay),
        };
        let orig_ref = MetaRef::from_metadata(orig_metadata);
        let caller_base = orig_ref.resolve_interns(shared.universe_overrides);

        let mut collect_stats = InlineStats::default();
        let sites = {
            let mut host_str_cache = HostStrSiteCache {
                type_memos: &mut worker_caches.host_str_type_memos,
                seed_fn_cache: Some(shared.host_str_fn_cache),
                fn_cache: &mut worker_caches.host_str_fn_cache,
            };
            let collector = SiteCollector {
                config: shared.config,
                policy: shared.policy,
                resolver: InternsResolver::Direct {
                    caller: caller_base,
                    universe_overrides: shared.universe_overrides,
                },
                recursive: shared.recursive,
                base_mutual_callees: &local_mutual,
                local_mutual_callees: &[],
            };
            collector.collect_sites_cached(
                caller,
                func,
                orig_ref,
                lookup,
                Some(&mut collect_stats),
                &mut host_str_cache,
            )
        };

        let (mut work_res, worker_delta, mut min_rejected_budget_delta, mut max_speed_ok_delta) =
            if sites.is_empty()
                && !(shared.config.allow_std_post_repr
                    && super::worker::func_has_host_box_borrow_call(func.as_func(), caller_base))
            {
                let mut empty = empty_work_result();
                empty.stats = collect_stats;
                (empty, None, None, None)
            } else {
                let caller_meta_view = WorkMeta::from_metadata(orig_metadata);
                let mut checked_out: Option<CheckedOutUniverse<'_, 'm>> = None;
                let mut cross_verified = BTreeMap::new();
                let caller_base_key = orig_ref
                    .interns_is_borrowed
                    .then(|| InternsKey::of(orig_metadata.universe));
                let CallerCacheHandles {
                    base_cross_verified,
                    caller_base_graph,
                    last_source_graph,
                    dce_workspace,
                } = worker_caches.prepare_for_caller(caller_base_key, caller_base);
                let (worker_budget, worker_growth) = if is_preinline {
                    let cap = if shared.policy == CostPolicy::SpeedFirst {
                        IMPORTED_PREINLINE_MAX_BYTES_SPEED
                    } else {
                        IMPORTED_PREINLINE_MAX_BYTES_SIZE
                    };
                    (cap, 0)
                } else {
                    (shared.budget, running_growth)
                };
                let mut worker = CallerWorker {
                    config: shared.config,
                    sizes: shared.sizes,
                    committed_universes: empty_committed,
                    recursive: shared.recursive,
                    base_mutual_callees: &local_mutual,
                    cost: CostModel::for_worker(
                        shared.policy,
                        worker_budget,
                        worker_growth,
                        shared.debug_func_filter.clone(),
                    ),
                    backend: ImportBackend::Scratch(ScratchBackend {
                        scratch_pool: shared.scratch_pool,
                        graph_cache: shared.graph_cache,
                        dense_scratch,
                        caller_base_key,
                        caller_base,
                        universe_overrides: shared.universe_overrides,
                        checked_out: &mut checked_out,
                        cross_verified: &mut cross_verified,
                        base_cross_verified,
                        caller_base_graph,
                        last_source_graph,
                    }),
                    stats: collect_stats,
                    mutual_inlined: Vec::new(),
                    prepared_cache: HashMap::new(),
                    multi_site_callees: HashSet::new(),
                    dce_workspace,
                };
                let mut res = worker.process_caller(caller, func, caller_meta_view, &sites, lookup);
                let min_rej = worker.cost.min_rejected_budget_delta();
                let max_ok = worker.cost.max_speed_ok_delta();
                let (returned_caller_graph, returned_source_graph) = match worker.backend {
                    ImportBackend::Scratch(scratch) => {
                        (scratch.caller_base_graph, scratch.last_source_graph)
                    }
                    ImportBackend::Pool(_) => (None, None),
                };
                worker_caches.finish_caller(
                    caller_base_key,
                    caller_base,
                    returned_caller_graph,
                    returned_source_graph,
                );
                let delta_arc = if let Some(acc) = res.accepted.as_mut() {
                    if acc.used_pool_interns {
                        if let Some(co) = checked_out.as_ref() {
                            let delta = co.extract_delta();
                            if delta.is_empty() {
                                // Every referenced entry already lived in `caller_base`: suppress the
                                // empty delta so upward same-universe callers stay on the zero-copy
                                // fast path and `dag_commit` skips remapping/re-verification.
                                acc.used_pool_interns = false;
                                None
                            } else {
                                Some(Arc::new(delta))
                            }
                        } else {
                            acc.used_pool_interns = false;
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                // Drop guard immediately rolls back in O(delta) and returns the pristine table.
                drop(checked_out);
                (res, delta_arc, min_rej, max_ok)
            };

        if !is_preinline {
            if let Some(peak) = work_res.peak_budget_checked_delta {
                let peak_from_base = (running_growth - shared.base_growth) + peak;
                scc_peak = Some(scc_peak.map_or(peak_from_base, |cur| cur.max(peak_from_base)));
            }
            if let Some(ok_delta) = max_speed_ok_delta {
                let ok_from_base = (running_growth - shared.base_growth) + ok_delta;
                scc_peak = Some(scc_peak.map_or(ok_from_base, |cur| cur.max(ok_from_base)));
            }
            running_growth += work_res.net_growth_charged;
        } else {
            work_res.peak_budget_checked_delta = None;
            work_res.max_rejected_budget_delta = 0;
            min_rejected_budget_delta = None;
            max_speed_ok_delta = None;
        }
        local_mutual.extend(work_res.mutual_inlined.iter().cloned());

        if let Some(acc) = &work_res.accepted {
            if !is_preinline {
                any_member_modified = true;
            }
            if has_ext_consumers || is_cyclic {
                let m = ModifiedSnapshot {
                    func: Arc::clone(&acc.func),
                    metadata: WorkMeta {
                        universe: orig_metadata.universe,
                        interns: Cow::Borrowed(orig_metadata.universe),
                        origins: acc.metadata.origins.clone(),
                        header: orig_metadata.header,
                        summary: acc.metadata.summary.clone(),
                    },
                    delta: worker_delta.clone(),
                    bytes: acc.bytes,
                };
                if is_cyclic {
                    let ov_meta = overlay_metadata_for(orig_metadata, &m);
                    overlay.funcs.insert(caller.clone(), Arc::clone(&m.func));
                    overlay.metadata.insert(caller.clone(), ov_meta);
                    if let Some(delta) = &m.delta {
                        overlay.deltas.insert(caller.clone(), Arc::clone(delta));
                    } else {
                        overlay.deltas.remove(caller);
                    }
                    overlay.sizes.insert(caller.clone(), m.bytes);
                }
                if has_ext_consumers {
                    node_snaps.push((
                        node_i,
                        CompletedSnapshot {
                            wakes_parents: !is_preinline,
                            modified: Some(m),
                            mutual_inlined: work_res.mutual_inlined.clone(),
                        },
                    ));
                }
            }
        } else if has_ext_consumers {
            node_snaps.push((
                node_i,
                CompletedSnapshot {
                    wakes_parents: false,
                    modified: None,
                    mutual_inlined: work_res.mutual_inlined.clone(),
                },
            ));
        }

        member_outcomes.push(MemberOutcome {
            node_i,
            work_res,
            worker_delta,
            min_rejected_budget_delta,
            max_speed_ok_delta,
        });
    }

    (
        node_snaps,
        SccOutcome {
            members: member_outcomes,
            peak_budget_checked_delta: scc_peak,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::callgraph;
    use crate::jir::repr::{FuncBuilder, RTerm};
    use crate::jir::semantic::{
        AbiSignature, BinaryOp, CallSemantic, ConstTree, DefinitionId, ItemId, Signature, TypeId,
    };
    use crate::jir::types::{IntFacts, IntWidth, JsFacts, LayoutFacts, TypeDescriptor, TypeKind};
    use crate::lower::js::host::ItemIndex;
    use mires_object::object::Header;

    const O: OriginId = OriginId(0);
    const I32: TypeId = TypeId(1);

    fn make_i32_interns() -> Interns {
        let mut interns = Interns::new();
        interns.intern_type(TypeDescriptor {
            id: I32,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::unknown(true),
            js: JsFacts {
                shape: crate::jir::types::JsShape::Int(IntFacts {
                    signed: true,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(I32)
            },
        });
        interns
    }

    fn make_item(id: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: id,
            },
            instantiation: 0,
        }
    }

    fn make_sig(args: usize) -> Signature {
        Signature {
            arguments: vec![I32; args],
            result: I32,
            abi: AbiSignature {
                parameters: args as u16,
                ..AbiSignature::default()
            },
        }
    }

    fn make_leaf(id: u64, k: u64) -> Func {
        let mut b = FuncBuilder::new(make_item(id), make_sig(1));
        let p = b.param(I32, O);
        let c = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: u128::from(k),
                width: IntWidth::W32,
            }),
            I32,
            O,
        );
        let s = b.op(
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
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(s)));
        b.finish()
    }

    fn make_caller(interns: &mut Interns, id: u64, callees: &[(u64, &str)]) -> Func {
        let mut b = FuncBuilder::new(make_item(id), make_sig(1));
        let mut cur = b.param(I32, O);
        for &(cid, cname) in callees {
            let sym = interns.intern_str(cname);
            cur = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: make_item(cid),
                        link_name: sym,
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
        b.finish()
    }

    fn make_header(crate_name: &str) -> Header {
        Header {
            jir_schema: crate::jir::JIR_SCHEMA,
            rustc_version_hash: 17,
            data_layout: "wasm32".to_owned(),
            crate_name: crate_name.to_owned(),
            codec: crate::jir::codec::Codec::Deflate,
            hash: crate::jir::hash::HashAlgorithm::SipHash13x128,
        }
    }

    #[test]
    fn size_first_wave_commits_cross_universe_determinism_across_workers() {
        let header_a = make_header("crate_a");
        let header_b = make_header("crate_b");

        let run_once = |workers: usize| -> (InlineStats, BTreeMap<JsName, Func>) {
            let mut interns_a = make_i32_interns();
            let interns_b = make_i32_interns();
            let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> =
                BTreeMap::new();
            let mut sizes: BTreeMap<JsName, u64> = BTreeMap::new();
            let mut is_a: BTreeSet<JsName> = BTreeSet::new();

            // Level 0 leaves in crate_b (`b_0..b_2`) so Level 1 callers in crate_a trigger
            // cross-universe imports and Level 2 callers in crate_a exercise `wave_metadata_view`
            // over already-committed universes.
            let mut raw_a: Vec<(String, Func)> = Vec::new();
            let mut raw_b: Vec<(String, Func)> = Vec::new();
            for i in 0..3u64 {
                raw_b.push((format!("b_{i}"), make_leaf(200 + i, i + 1)));
            }
            for i in 0..6u64 {
                let target = format!("b_{}", i % 3);
                raw_a.push((
                    format!("a_mid_{i}"),
                    make_caller(&mut interns_a, 100 + i, &[(200 + (i % 3), &target)]),
                ));
            }
            for i in 0..4u64 {
                let m1 = format!("a_mid_{i}");
                let m2 = format!("a_mid_{}", (i + 1) % 6);
                raw_a.push((
                    format!("a_top_{i}"),
                    make_caller(
                        &mut interns_a,
                        150 + i,
                        &[(100 + i, &m1), (100 + ((i + 1) % 6), &m2)],
                    ),
                ));
            }

            for (name, f) in raw_a {
                let jn = JsName::new(name);
                let v = f.into_verified::<PreAbi>(&interns_a.types).expect("a ok");
                sizes.insert(jn.clone(), 200);
                funcs.insert(jn.clone(), Ok(v));
                is_a.insert(jn);
            }
            for (name, f) in raw_b {
                let jn = JsName::new(name);
                let v = f.into_verified::<PreAbi>(&interns_b.types).expect("b ok");
                sizes.insert(jn.clone(), 120);
                funcs.insert(jn, Ok(v));
            }

            let interns_map: BTreeMap<JsName, &Interns> = funcs
                .keys()
                .map(|n| {
                    (
                        n.clone(),
                        if is_a.contains(n) {
                            &interns_a
                        } else {
                            &interns_b
                        },
                    )
                })
                .collect();
            let graph = callgraph::build(&funcs, &interns_map);
            let mut metadata: BTreeMap<JsName, Metadata<'_>> = funcs
                .keys()
                .map(|n| {
                    let (u, h) = if is_a.contains(n) {
                        (&interns_a, &header_a)
                    } else {
                        (&interns_b, &header_b)
                    };
                    (
                        n.clone(),
                        Metadata {
                            universe: u,
                            interns: Cow::Borrowed(u),
                            origins: None,
                            header: Some(h),
                            summary: None,
                        },
                    )
                })
                .collect();

            let (stats, _) = InlineCx::new(
                InlineConfig {
                    graph: &graph,
                    items: &ItemIndex::new(),
                    measure: &|_, func, meta| {
                        let calls = func
                            .blocks
                            .iter()
                            .flat_map(|b| b.all_ops())
                            .filter(|op| matches!(op.kind, OpKind::Call { .. }))
                            .count() as u64;
                        let ops: u64 = func.blocks.iter().map(|b| b.op_count() as u64).sum();
                        let refs = func
                            .blocks
                            .iter()
                            .flat_map(|b| b.all_ops())
                            .filter_map(|op| match op.kind {
                                OpKind::Call {
                                    callee: RCallee::Direct { link_name, .. },
                                    ..
                                } => meta
                                    .interns
                                    .str(link_name)
                                    .map(|s| JsName::new(s.to_owned())),
                                _ => None,
                            })
                            .collect();
                        Some((120 + ops * 8 + calls * 60, refs))
                    },
                    sole_referrer: &|_, _| false,
                    zombie_free: &|_| true,
                    program_bytes: 2_000,
                    sizes: &sizes,
                    allow_std_post_repr: false,
                    profile: None,
                    call_retargets: None,
                    fat_str: false,
                },
                false,
                None,
            )
            .run_with_workers(&mut funcs, &mut metadata, workers);

            for (name, res) in &funcs {
                let f = res.as_ref().expect("verified");
                let meta = &metadata[name];
                f.verify(&meta.interns.types)
                    .expect("final committed func verifies against its finalized interns");
            }
            let out = funcs
                .into_iter()
                .map(|(k, v)| (k, v.expect("ok").as_func().clone()))
                .collect();
            (stats, out)
        };

        let (stats_1, funcs_1) = run_once(1);
        let (stats_8, funcs_8) = run_once(8);
        assert!(stats_1.applied > 0);
        assert!(stats_1.cross_object_applied > 0);
        assert_eq!(stats_1, stats_8);
        assert_eq!(funcs_1, funcs_8);
    }

    #[test]
    fn sequential_matches_speculative_prevents_unnecessary_rerun_cascade() {
        let interns = make_i32_interns();
        let caller = JsName::new("caller".to_owned());
        let leaf_a = make_leaf(1, 1)
            .into_verified::<PreAbi>(&interns.types)
            .expect("leaf_a ok");
        let leaf_b = make_leaf(1, 2)
            .into_verified::<PreAbi>(&interns.types)
            .expect("leaf_b ok");
        let meta = Metadata {
            universe: &interns,
            interns: Cow::Borrowed(&interns),
            origins: None,
            header: None,
            summary: None,
        };
        let funcs = BTreeMap::from([(caller.clone(), Ok(leaf_a.clone()))]);
        let metadata = BTreeMap::from([(caller.clone(), meta.clone())]);

        // Both unmodified: no cascade.
        let unmod_spec = MemberOutcome {
            node_i: 0,
            work_res: empty_work_result(),
            worker_delta: None,
            min_rejected_budget_delta: None,
            max_speed_ok_delta: None,
        };
        assert!(sequential_matches_speculative(
            &caller,
            &unmod_spec,
            &SeqCommitSummary::default(),
            &funcs,
            &metadata,
        ));

        // Same-universe identical accepted body & bytes: no cascade.
        let same_spec = MemberOutcome {
            node_i: 0,
            work_res: CallerWorkResult {
                accepted: Some(AcceptedCaller {
                    func: Arc::new(leaf_a),
                    metadata: WorkMeta::from_metadata(&meta),
                    bytes: 120,
                    refs: BTreeSet::new(),
                    used_pool_interns: false,
                    applied_here: 1,
                    inlined_non_leaf: false,
                }),
                ..empty_work_result()
            },
            worker_delta: None,
            min_rejected_budget_delta: None,
            max_speed_ok_delta: None,
        };
        let same_seq = SeqCommitSummary {
            modified: true,
            used_pool_interns: false,
            bytes: Some(120),
            mutual_inlined: Vec::new(),
        };
        assert!(sequential_matches_speculative(
            &caller, &same_spec, &same_seq, &funcs, &metadata,
        ));

        // Modified vs unmodified: must propagate.
        assert!(!sequential_matches_speculative(
            &caller,
            &same_spec,
            &SeqCommitSummary::default(),
            &funcs,
            &metadata,
        ));

        // Body changed: must propagate.
        let diff_funcs = BTreeMap::from([(caller.clone(), Ok(leaf_b))]);
        assert!(!sequential_matches_speculative(
            &caller,
            &same_spec,
            &same_seq,
            &diff_funcs,
            &metadata,
        ));

        // Cross-universe pool interns: conservatively propagate.
        let pool_seq = SeqCommitSummary {
            used_pool_interns: true,
            ..same_seq
        };
        assert!(!sequential_matches_speculative(
            &caller, &same_spec, &pool_seq, &funcs, &metadata,
        ));
    }

    #[test]
    fn dag_node_ext_consumers_counts_distinct_dependent_sccs_and_leaves_roots_zero() {
        let mut interns = make_i32_interns();
        let leaf = make_leaf(1, 7);
        let mid_a = make_caller(&mut interns, 2, &[(1, "leaf"), (1, "leaf")]);
        let mid_b = make_caller(&mut interns, 3, &[(1, "leaf")]);
        let root = make_caller(&mut interns, 4, &[(2, "mid_a"), (3, "mid_b")]);

        let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
        let mut sizes: BTreeMap<JsName, u64> = BTreeMap::new();
        for (name, f, sz) in [
            ("leaf", leaf, 80u64),
            ("mid_a", mid_a, 160),
            ("mid_b", mid_b, 160),
            ("root", root, 240),
        ] {
            let jn = JsName::new(name.to_owned());
            let v = f.into_verified::<PreAbi>(&interns.types).expect("ok");
            funcs.insert(jn.clone(), Ok(v));
            sizes.insert(jn, sz);
        }
        let interns_map: BTreeMap<JsName, &Interns> =
            funcs.keys().map(|n| (n.clone(), &interns)).collect();
        let graph = callgraph::build(&funcs, &interns_map);
        let metadata: BTreeMap<JsName, Metadata<'_>> = funcs
            .keys()
            .map(|n| {
                (
                    n.clone(),
                    Metadata {
                        universe: &interns,
                        interns: Cow::Borrowed(&interns),
                        origins: None,
                        header: None,
                        summary: None,
                    },
                )
            })
            .collect();
        let items = ItemIndex::new();
        let mut cx = InlineCx::new(
            InlineConfig {
                graph: &graph,
                items: &items,
                measure: &|_, _, _| Some((100, BTreeSet::new())),
                sole_referrer: &|_, _| false,
                zombie_free: &|_| true,
                program_bytes: 100_000,
                sizes: &sizes,
                allow_std_post_repr: true,
                profile: Some(crate::opts::Profile::ReleaseSpeed),
                call_retargets: None,
                fat_str: false,
            },
            false,
            None,
        );
        let (dag, _) = cx.build_inline_dag(&funcs, &metadata, false, None, false);
        let count_of = |name: &str| {
            let idx = dag
                .nodes
                .iter()
                .position(|n| n.as_str() == name)
                .expect("node present");
            dag.node_ext_consumers[idx]
        };
        assert_eq!(count_of("leaf"), 2, "mid_a (deduped) + mid_b consume leaf");
        assert_eq!(count_of("mid_a"), 1);
        assert_eq!(count_of("mid_b"), 1);
        assert_eq!(count_of("root"), 0, "top-level root has zero consumers");
    }

    #[test]
    fn empty_delta_cross_universe_inline_skips_pool_promotion_and_non_empty_delta_is_deterministic()
    {
        let header_a = make_header("crate_a");
        let header_b = make_header("crate_b");

        let make_intrinsic_leaf = |interns: &mut Interns, id: u64, intr_name: &str| -> Func {
            let intr = interns.intern_str(intr_name);
            let mut b = FuncBuilder::new(make_item(id), make_sig(1));
            let p = b.param(I32, O);
            let out = b.op(
                FuncBuilder::ENTRY,
                OpKind::Intrinsic {
                    name: intr,
                    types: vec![I32],
                    fallback: None,
                    args: vec![p],
                    track_caller: CallerLocation::None,
                },
                I32,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
            b.finish()
        };

        let run_case = |speed: bool, with_extra_str: bool, workers: usize| {
            let mut interns_a = make_i32_interns();
            let mut interns_b = make_i32_interns();
            let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> =
                BTreeMap::new();
            let mut sizes: BTreeMap<JsName, u64> = BTreeMap::new();
            let mut is_a: BTreeSet<JsName> = BTreeSet::new();

            let mut raw_a: Vec<(String, Func)> = Vec::new();
            let mut raw_b: Vec<(String, Func)> = Vec::new();
            for i in 0..3u64 {
                let leaf = if with_extra_str {
                    make_intrinsic_leaf(&mut interns_b, 200 + i, &format!("black_box_{i}"))
                } else {
                    make_leaf(200 + i, i + 1)
                };
                raw_b.push((format!("b_{i}"), leaf));
            }
            for i in 0..6u64 {
                let target = format!("b_{}", i % 3);
                raw_a.push((
                    format!("a_mid_{i}"),
                    make_caller(&mut interns_a, 100 + i, &[(200 + (i % 3), &target)]),
                ));
            }
            for i in 0..4u64 {
                let m1 = format!("a_mid_{i}");
                let m2 = format!("a_mid_{}", (i + 1) % 6);
                raw_a.push((
                    format!("a_top_{i}"),
                    make_caller(
                        &mut interns_a,
                        150 + i,
                        &[(100 + i, &m1), (100 + ((i + 1) % 6), &m2)],
                    ),
                ));
            }

            for (name, f) in raw_a {
                let jn = JsName::new(name);
                let v = f.into_verified::<PreAbi>(&interns_a.types).expect("a ok");
                sizes.insert(jn.clone(), 160);
                funcs.insert(jn.clone(), Ok(v));
                is_a.insert(jn);
            }
            for (name, f) in raw_b {
                let jn = JsName::new(name);
                let v = f.into_verified::<PreAbi>(&interns_b.types).expect("b ok");
                sizes.insert(jn.clone(), 80);
                funcs.insert(jn, Ok(v));
            }

            let interns_map: BTreeMap<JsName, &Interns> = funcs
                .keys()
                .map(|n| {
                    (
                        n.clone(),
                        if is_a.contains(n) {
                            &interns_a
                        } else {
                            &interns_b
                        },
                    )
                })
                .collect();
            let graph = callgraph::build(&funcs, &interns_map);
            let mut metadata: BTreeMap<JsName, Metadata<'_>> = funcs
                .keys()
                .map(|n| {
                    let (u, h) = if is_a.contains(n) {
                        (&interns_a, &header_a)
                    } else {
                        (&interns_b, &header_b)
                    };
                    (
                        n.clone(),
                        Metadata {
                            universe: u,
                            interns: Cow::Borrowed(u),
                            origins: None,
                            header: Some(h),
                            summary: None,
                        },
                    )
                })
                .collect();

            let (stats, shared_interns) = InlineCx::new(
                InlineConfig {
                    graph: &graph,
                    items: &ItemIndex::new(),
                    measure: &|_, func, meta| {
                        let calls = func
                            .blocks
                            .iter()
                            .flat_map(|b| b.all_ops())
                            .filter(|op| matches!(op.kind, OpKind::Call { .. }))
                            .count() as u64;
                        let ops: u64 = func.blocks.iter().map(|b| b.op_count() as u64).sum();
                        let refs = func
                            .blocks
                            .iter()
                            .flat_map(|b| b.all_ops())
                            .filter_map(|op| match op.kind {
                                OpKind::Call {
                                    callee: RCallee::Direct { link_name, .. },
                                    ..
                                } => meta
                                    .interns
                                    .str(link_name)
                                    .map(|s| JsName::new(s.to_owned())),
                                _ => None,
                            })
                            .collect();
                        Some((80 + ops * 6 + calls * 60, refs))
                    },
                    sole_referrer: &|_, _| false,
                    zombie_free: &|_| true,
                    program_bytes: if speed { 100_000 } else { 2_000 },
                    sizes: &sizes,
                    allow_std_post_repr: speed,
                    profile: speed.then_some(crate::opts::Profile::ReleaseSpeed),
                    call_retargets: None,
                    fat_str: false,
                },
                true,
                None,
            )
            .run_with_workers(&mut funcs, &mut metadata, workers);

            let a_uk = InternsKey::of(&interns_a).as_usize();
            if !with_extra_str {
                // Empty deltas must suppress pool promotion completely!
                assert!(
                    shared_interns.is_empty(),
                    "empty-delta cross-universe inlines should not promote caller universe"
                );
            } else {
                let committed = shared_interns
                    .get(&a_uk)
                    .expect("non-empty delta promotes caller universe");
                for name in &is_a {
                    let f = funcs[name].as_ref().expect("ok");
                    f.verify(&committed.types)
                        .expect("func verifies against committed interns");
                    for block in &f.blocks {
                        for op in block.all_ops() {
                            if let OpKind::Intrinsic { name: intr_id, .. } = op.kind {
                                let resolved = committed
                                    .str(intr_id)
                                    .expect("remapped intrinsic StrId exists");
                                assert!(resolved.starts_with("black_box_"));
                            }
                        }
                    }
                }
            }

            let out: BTreeMap<JsName, Func> = funcs
                .into_iter()
                .map(|(k, v)| (k, v.expect("ok").as_func().clone()))
                .collect();
            (stats, out, shared_interns.get(&a_uk).cloned())
        };

        for speed in [false, true] {
            for with_extra_str in [false, true] {
                let (s1, f1, i1) = run_case(speed, with_extra_str, 1);
                let (s8, f8, i8) = run_case(speed, with_extra_str, 8);
                assert!(s1.applied > 0);
                assert!(s1.cross_object_applied > 0);
                assert_eq!(
                    s1, s8,
                    "stats mismatch (speed={speed}, extra={with_extra_str})"
                );
                assert_eq!(
                    f1, f8,
                    "funcs mismatch (speed={speed}, extra={with_extra_str})"
                );
                assert_eq!(
                    i1.as_deref(),
                    i8.as_deref(),
                    "interns mismatch (speed={speed}, extra={with_extra_str})"
                );
            }
        }
    }

    fn add_extra_u32_ty(interns: &mut Interns, id: u128) -> TypeId {
        let ty = TypeId(id);
        interns.intern_type(TypeDescriptor {
            id: ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::unknown(true),
            js: JsFacts {
                shape: crate::jir::types::JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(ty)
            },
        });
        ty
    }

    fn make_origins_with_dead(
        interns: &mut Interns,
        file: &str,
        line: u32,
        dead_count: usize,
    ) -> crate::jir::origin::OriginTable {
        use crate::jir::origin::{Origin, OriginKind, OriginTable, SourceFact};

        let f = interns.intern_str(file);
        let fact = interns.intern_source_fact(SourceFact {
            file: f,
            line,
            col: 1,
        });
        let mut entries = vec![Origin {
            kind: OriginKind::Statement,
            source: Some(fact),
            local_name: None,
            inline_stack: Vec::new(),
        }];
        if dead_count > 0 {
            let dead_s = interns.intern_str("dead_origin");
            for _ in 0..dead_count {
                entries.push(Origin {
                    kind: OriginKind::Generated(dead_s),
                    source: Some(fact),
                    local_name: Some(dead_s),
                    inline_stack: Vec::new(),
                });
            }
        }
        OriginTable {
            origins: IndexVec::from(entries),
            statements: Vec::new(),
            terminators: IndexVec::new(),
            locals: IndexVec::new(),
            item_path: f,
            root: Some(fact),
        }
    }

    fn make_typed_intrinsic_leaf(
        interns: &mut Interns,
        id: u64,
        intr_name: &str,
        extra_ty: TypeId,
    ) -> Func {
        let intr = interns.intern_str(intr_name);
        let mut b = FuncBuilder::new(make_item(id), make_sig(1));
        let p = b.param(I32, O);
        let out = b.op(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: intr,
                types: vec![extra_ty],
                fallback: None,
                args: vec![p],
                track_caller: CallerLocation::None,
            },
            I32,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
        b.finish()
    }

    #[test]
    fn multi_wave_persisted_scratch_and_graph_cache_with_origins_is_deterministic_across_workers() {
        use crate::jir::origin::OriginTable;

        let header_a = make_header("crate_a");
        let header_b = make_header("crate_b");
        let header_c = make_header("crate_c");

        let run_once = |workers: usize| {
            let mut interns_a = make_i32_interns();
            let mut interns_b = make_i32_interns();
            let mut interns_c = make_i32_interns();

            let ty_b = add_extra_u32_ty(&mut interns_b, 2001);
            let ty_c = add_extra_u32_ty(&mut interns_c, 3001);

            let orig_a = make_origins_with_dead(&mut interns_a, "a.rs", 10, 0);
            let orig_b = make_origins_with_dead(&mut interns_b, "b.rs", 20, 12);
            let orig_c = make_origins_with_dead(&mut interns_c, "c.rs", 30, 12);

            let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> =
                BTreeMap::new();
            let mut sizes: BTreeMap<JsName, u64> = BTreeMap::new();
            let mut crate_of: BTreeMap<JsName, u8> = BTreeMap::new();

            // Level 0 leaves in crate_b (`b_0..b_2`) and crate_c (`c_0..c_2`), each carrying
            // a distinct new TypeId + intrinsic StrId + 12 dead origins to stress tail-sync,
            // graph-cache invalidation, and live-origin compaction across 4 waves!
            let mut raw_a = Vec::new();
            let mut raw_b = Vec::new();
            let mut raw_c = Vec::new();
            for i in 0..3u64 {
                raw_b.push((
                    format!("b_{i}"),
                    make_typed_intrinsic_leaf(
                        &mut interns_b,
                        200 + i,
                        &format!("intr_b_{i}"),
                        ty_b,
                    ),
                ));
                raw_c.push((
                    format!("c_{i}"),
                    make_typed_intrinsic_leaf(
                        &mut interns_c,
                        300 + i,
                        &format!("intr_c_{i}"),
                        ty_c,
                    ),
                ));
            }
            // Level 1 in crate_a: imports from crate_b (grows crate_a's strings, facts, types).
            for i in 0..4u64 {
                let target = format!("b_{}", i % 3);
                raw_a.push((
                    format!("a_l1_{i}"),
                    make_caller(&mut interns_a, 100 + i, &[(200 + (i % 3), &target)]),
                ));
            }
            // Level 2 in crate_a: imports from Level 1 (`crate_a`, exercising `universe_overrides`)
            // AND cross-universe from `crate_c` (exercising persisted `UniverseScratchPool` tail
            // sync over Wave 1's committed `crate_a` + `SameUnivGraphCache` eviction!).
            for i in 0..4u64 {
                let l1 = format!("a_l1_{i}");
                let c = format!("c_{}", i % 3);
                raw_a.push((
                    format!("a_l2_{i}"),
                    make_caller(
                        &mut interns_a,
                        140 + i,
                        &[(100 + i, &l1), (300 + (i % 3), &c)],
                    ),
                ));
            }
            // Level 3 in crate_a: calls two Level 2 functions (tests 3-deep origin compaction).
            for i in 0..3u64 {
                let x = format!("a_l2_{i}");
                let y = format!("a_l2_{}", (i + 1) % 4);
                raw_a.push((
                    format!("a_l3_{i}"),
                    make_caller(
                        &mut interns_a,
                        180 + i,
                        &[(140 + i, &x), (140 + ((i + 1) % 4), &y)],
                    ),
                ));
            }

            for (name, f) in raw_a {
                let calls = f
                    .blocks
                    .iter()
                    .flat_map(|b| b.all_ops())
                    .filter(|op| matches!(op.kind, OpKind::Call { .. }))
                    .count() as u64;
                let ops: u64 = f.blocks.iter().map(|b| b.op_count() as u64).sum();
                let jn = JsName::new(name);
                let v = f.into_verified::<PreAbi>(&interns_a.types).expect("a ok");
                sizes.insert(jn.clone(), 80 + ops * 4 + calls * 80);
                funcs.insert(jn.clone(), Ok(v));
                crate_of.insert(jn, 0);
            }
            for (name, f) in raw_b {
                let jn = JsName::new(name);
                let v = f.into_verified::<PreAbi>(&interns_b.types).expect("b ok");
                sizes.insert(jn.clone(), 84);
                funcs.insert(jn.clone(), Ok(v));
                crate_of.insert(jn, 1);
            }
            for (name, f) in raw_c {
                let jn = JsName::new(name);
                let v = f.into_verified::<PreAbi>(&interns_c.types).expect("c ok");
                sizes.insert(jn.clone(), 84);
                funcs.insert(jn.clone(), Ok(v));
                crate_of.insert(jn, 2);
            }

            let interns_map: BTreeMap<JsName, &Interns> = funcs
                .keys()
                .map(|n| {
                    let u = match crate_of[n] {
                        0 => &interns_a,
                        1 => &interns_b,
                        _ => &interns_c,
                    };
                    (n.clone(), u)
                })
                .collect();
            let graph = callgraph::build(&funcs, &interns_map);
            let mut metadata: BTreeMap<JsName, Metadata<'_>> = funcs
                .keys()
                .map(|n| {
                    let (u, o, h) = match crate_of[n] {
                        0 => (&interns_a, &orig_a, &header_a),
                        1 => (&interns_b, &orig_b, &header_b),
                        _ => (&interns_c, &orig_c, &header_c),
                    };
                    (
                        n.clone(),
                        Metadata {
                            universe: u,
                            interns: Cow::Borrowed(u),
                            origins: Some(Cow::Borrowed(o)),
                            header: Some(h),
                            summary: None,
                        },
                    )
                })
                .collect();

            let (stats, shared_interns) = InlineCx::new(
                InlineConfig {
                    graph: &graph,
                    items: &ItemIndex::new(),
                    measure: &|_, func, meta| {
                        let calls = func
                            .blocks
                            .iter()
                            .flat_map(|b| b.all_ops())
                            .filter(|op| matches!(op.kind, OpKind::Call { .. }))
                            .count() as u64;
                        let ops: u64 = func.blocks.iter().map(|b| b.op_count() as u64).sum();
                        let refs = func
                            .blocks
                            .iter()
                            .flat_map(|b| b.all_ops())
                            .filter_map(|op| match op.kind {
                                OpKind::Call {
                                    callee: RCallee::Direct { link_name, .. },
                                    ..
                                } => meta
                                    .interns
                                    .str(link_name)
                                    .map(|s| JsName::new(s.to_owned())),
                                _ => None,
                            })
                            .collect();
                        Some((80 + ops * 4 + calls * 80, refs))
                    },
                    sole_referrer: &|_, _| false,
                    zombie_free: &|_| true,
                    program_bytes: 2_000, // Forces SizeFirst wave-commit mode!
                    sizes: &sizes,
                    allow_std_post_repr: false,
                    profile: None,
                    call_retargets: None,
                    fat_str: false,
                },
                true,
                None,
            )
            .run_with_workers(&mut funcs, &mut metadata, workers);

            let a_uk = InternsKey::of(&interns_a).as_usize();
            let committed_a = shared_interns
                .get(&a_uk)
                .expect("crate_a promoted across waves");
            assert!(committed_a.ty(ty_b).is_some(), "Wave 1 type_b imported");
            assert!(committed_a.ty(ty_c).is_some(), "Wave 2 type_c imported");
            assert!(
                committed_a.str_id("dead_origin").is_none(),
                "dead callee origins must never pollute committed crate_a interns"
            );

            for (name, res) in &funcs {
                if crate_of[name] == 0 {
                    let f = res.as_ref().expect("ok");
                    f.verify(&committed_a.types)
                        .expect("wave-committed func verifies against committed crate_a interns");
                    let origins = metadata[name].origins.as_deref().expect("origins present");
                    // Without live-origin compaction, 12 dead origins per callee would blow up
                    // `a_l3_*` to 40+ entries; with compaction, only live origins are kept!
                    assert!(
                        origins.origins.len() <= 16,
                        "{name} had too many origins ({}), dead origins were not compacted",
                        origins.origins.len()
                    );
                }
            }

            let out_funcs: BTreeMap<JsName, Func> = funcs
                .into_iter()
                .map(|(k, v)| (k, v.expect("ok").as_func().clone()))
                .collect();
            let out_origins: BTreeMap<JsName, Option<OriginTable>> = metadata
                .into_iter()
                .map(|(k, m)| (k, m.origins.map(Cow::into_owned)))
                .collect();
            (stats, out_funcs, out_origins, (*committed_a).clone())
        };

        let (s1, f1, o1, i1) = run_once(1);
        let (s8, f8, o8, i8) = run_once(8);
        assert!(
            s1.applied >= 10,
            "expected multi-wave inlines across all 3 levels"
        );
        assert!(s1.cross_object_applied > 0);
        assert_eq!(
            s1, s8,
            "multi-wave stats must be identical for workers=1 vs 8"
        );
        assert_eq!(
            f1, f8,
            "multi-wave funcs must be identical for workers=1 vs 8"
        );
        assert_eq!(
            o1, o8,
            "multi-wave origins must be identical for workers=1 vs 8"
        );
        assert_eq!(
            i1, i8,
            "multi-wave interns must be identical for workers=1 vs 8"
        );
    }

    #[test]
    fn asymmetric_origins_inline_cleanly_across_workspace_boundary() {
        use crate::jir::origin::{Origin, OriginKind, OriginTable};

        let header_ws = make_header("ws_crate");
        let header_ext = make_header("ext_crate");

        let run_once = |workers: usize| -> (
            InlineStats,
            BTreeMap<JsName, Func>,
            BTreeMap<JsName, Option<OriginTable>>,
        ) {
            let mut interns_ws = make_i32_interns();
            let mut interns_ext = make_i32_interns();

            // `ws_caller` (origins: Some) calls `ext_leaf` (origins: None).
            // `ext_caller` (origins: None) calls `ws_leaf` (origins: Some).
            let ws_caller_fn = make_caller(&mut interns_ws, 1, &[(2, "ext_leaf")]);
            let ext_leaf_fn = make_leaf(2, 11);
            let ext_caller_fn = make_caller(&mut interns_ext, 3, &[(4, "ws_leaf")]);
            let ws_leaf_fn = make_leaf(4, 29);

            let ws_path = interns_ws.intern_str("ws_crate::fn");
            let ws_origins = OriginTable {
                origins: IndexVec::from(vec![Origin {
                    kind: OriginKind::Generated(ws_path),
                    source: None,
                    local_name: None,
                    inline_stack: Vec::new(),
                }]),
                statements: Vec::new(),
                terminators: IndexVec::new(),
                locals: IndexVec::new(),
                item_path: ws_path,
                root: None,
            };

            let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> =
                BTreeMap::new();
            let mut sizes: BTreeMap<JsName, u64> = BTreeMap::new();
            let mut metadata: BTreeMap<JsName, Metadata<'_>> = BTreeMap::new();

            for (name, func, is_ws, size) in [
                ("ws_caller", ws_caller_fn, true, 160u64),
                ("ext_leaf", ext_leaf_fn, false, 40u64),
                ("ext_caller", ext_caller_fn, false, 160u64),
                ("ws_leaf", ws_leaf_fn, true, 40u64),
            ] {
                let jname = JsName::new(name.to_owned());
                let interns = if is_ws { &interns_ws } else { &interns_ext };
                funcs.insert(
                    jname.clone(),
                    Ok(func
                        .into_verified::<PreAbi>(&interns.types)
                        .expect("valid test func")),
                );
                sizes.insert(jname.clone(), size);
                metadata.insert(
                    jname,
                    Metadata {
                        universe: interns,
                        interns: Cow::Borrowed(interns),
                        origins: is_ws.then(|| Cow::Owned(ws_origins.clone())),
                        header: Some(if is_ws { &header_ws } else { &header_ext }),
                        summary: None,
                    },
                );
            }

            let interns_map: BTreeMap<JsName, &Interns> = metadata
                .iter()
                .map(|(n, m)| (n.clone(), m.universe))
                .collect();
            let graph = crate::analysis::callgraph::build(&funcs, &interns_map);
            let items = crate::lower::js::host::ItemIndex::new();
            let (stats, _shared) = InlineCx::new(
                InlineConfig {
                    graph: &graph,
                    items: &items,
                    measure: &|_, func, meta| {
                        let calls = func
                            .blocks
                            .iter()
                            .flat_map(|b| b.all_ops())
                            .filter(|op| matches!(op.kind, OpKind::Call { .. }))
                            .count() as u64;
                        let ops: u64 = func.blocks.iter().map(|b| b.op_count() as u64).sum();
                        let refs = func
                            .blocks
                            .iter()
                            .flat_map(|b| b.all_ops())
                            .filter_map(|op| match op.kind {
                                OpKind::Call {
                                    callee: RCallee::Direct { link_name, .. },
                                    ..
                                } => meta
                                    .interns
                                    .str(link_name)
                                    .map(|s| JsName::new(s.to_owned())),
                                _ => None,
                            })
                            .collect();
                        Some((60 + ops * 4 + calls * 80, refs))
                    },
                    sole_referrer: &|_, _| false,
                    zombie_free: &|_| true,
                    program_bytes: 2_000,
                    sizes: &sizes,
                    allow_std_post_repr: false,
                    profile: None,
                    call_retargets: None,
                    fat_str: false,
                },
                true,
                None,
            )
            .run_with_workers(&mut funcs, &mut metadata, workers);

            let out_funcs = funcs
                .into_iter()
                .map(|(k, v)| (k, v.expect("ok").as_func().clone()))
                .collect();
            let out_origins = metadata
                .into_iter()
                .map(|(k, m)| (k, m.origins.map(Cow::into_owned)))
                .collect();
            (stats, out_funcs, out_origins)
        };

        let (s1, f1, o1) = run_once(1);
        let (s4, f4, o4) = run_once(4);
        assert_eq!(
            s1.applied, 2,
            "both workspace->external and external->workspace calls must inline without OriginUnavailable: {s1:?}"
        );
        assert_eq!(s1, s4);
        assert_eq!(f1, f4);
        assert_eq!(o1, o4);
        assert!(o1[&JsName::new("ws_caller".to_owned())].is_some());
        assert!(o1[&JsName::new("ext_caller".to_owned())].is_none());
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end multi-level incremental budget replay integration test"
    )]
    fn incremental_budget_replay_handles_multi_level_work_set_saturated_levels_and_budget_shift() {
        use crate::opt::inline::{run_with_shared_interns_filtered_opts, InlineRunOpts};
        use mires_jir_ssa::repr::{BlockTarget, SwitchCase};
        use mires_object::jir::types::{JsShape, PointerForm};
        use std::num::NonZeroU64;

        const REF_I32: TypeId = TypeId(2);

        // Construct a 3-level DAG under `SizeFirst` (`program_bytes = 800_000` => budget = 400):
        // - Level 0: `shared_leaf(&i32) -> i32` (non-sole loop-virtualizable callee: +96B/inline).
        // - Level 1: `keep_a`, `keep_b` (+192B combined) AND `work_l1` (+96B -> total L1 = 288B
        //   <= 400B, so `work_l1` runs at `lvl < max_keep_growth_level` WITH `keep_delta_l > 0`
        //   AND `prev_work_growth > 0`!).
        // - Level 2: `keep_l2_a` (+96B -> 384B <= 400B, saturating budget!), `keep_l2_b` (rejected
        //   at 480B > 400B, setting `min_rejected_budget_after = 480`!), `work_l2` (calls `work_l1`,
        //   no positive-growth inline of its own -> fits cleanly at `lvl == max_keep_growth_level`!).
        // - Level 3: `work_l3` (calls `work_l2` and `shared_leaf` -> runs at saturated `entry = 384`,
        //   rejects `shared_leaf` at `480 > 400`!).
        //
        // Tests ALL four upgrades simultaneously:
        //   1. Multi-level `work_set` (`work_l1` @ L1, `work_l2` @ L2, `work_l3` @ L3),
        //   2. `work_l1` @ L1 (`lvl < max_keep_growth_level`, `prev_work_growth = 96`, `keep_delta = 192`),
        //   3. `work_l2` @ L2 (`lvl == max_keep_growth_level`) + `work_l3` @ L3 (saturated!),
        //   4. Budget shift strictly inside `[max_accepted=384, min_rejected=480)` succeeding vs.
        //      crossing `min_rejected=480` failing closed!
        let header = make_header("inc_replay");

        let mk_ref_sig = || Signature {
            arguments: vec![REF_I32],
            result: I32,
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: crate::jir::InlineHint::None,
            },
        };

        let mk_loop_caller =
            |interns: &mut Interns, id: u64, callees: &[(u64, &str)], extra_ops: usize| -> Func {
                let mut b = FuncBuilder::new(make_item(id), mk_ref_sig());
                let p = b.param(REF_I32, O);
                let b_loop = b.block();
                let b_exit = b.block();
                b.terminate(FuncBuilder::ENTRY, RTerm::Goto(BlockTarget::bare(b_loop)));
                let mut last = None;
                for &(cid, cname) in callees {
                    let sym = interns.intern_str(cname);
                    let res = b.op(
                        b_loop,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: make_item(cid),
                                link_name: sym,
                            },
                            args: vec![p],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        I32,
                        O,
                    );
                    last = Some(match last {
                        None => res,
                        Some(prev) => b.op(
                            b_loop,
                            OpKind::Binary {
                                op: BinaryOp::Add,
                                l: prev,
                                r: res,
                                ty: I32,
                            },
                            I32,
                            O,
                        ),
                    });
                }
                let mut acc = last.expect("at least one callee");
                for k in 0..extra_ops {
                    let c = b.op(
                        b_loop,
                        OpKind::Const(ConstTree::Scalar {
                            bits: (k as u128) + 3,
                            width: IntWidth::W32,
                        }),
                        I32,
                        O,
                    );
                    acc = b.op(
                        b_loop,
                        OpKind::Binary {
                            op: BinaryOp::Add,
                            l: acc,
                            r: c,
                            ty: I32,
                        },
                        I32,
                        O,
                    );
                }
                b.terminate(
                    b_loop,
                    RTerm::Switch {
                        scrut: acc,
                        scrut_ty: I32,
                        cases: vec![SwitchCase::bare(0, b_exit)],
                        default: BlockTarget::bare(b_loop),
                    },
                );
                b.terminate(b_exit, RTerm::Return(Some(acc)));
                b.finish()
            };

        type BudgetReplayFixture = (
            Interns,
            BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
            BTreeMap<JsName, u64>,
        );
        let build_fixture = |work_extra_ops: usize| -> BudgetReplayFixture {
            let mut interns = make_i32_interns();
            interns.intern_type(TypeDescriptor {
                id: REF_I32,
                name: None,
                kind: TypeKind::Reference {
                    pointee: I32,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Thin),
                    ..JsFacts::plain(REF_I32)
                },
            });

            // `shared_leaf(&i32) -> i32`: dereferences `p` and performs 8 adds (+96B/inline).
            let mut lb = FuncBuilder::new(make_item(1), mk_ref_sig());
            let p = lb.param(REF_I32, O);
            let mut acc = lb.op(FuncBuilder::ENTRY, OpKind::Deref(p), I32, O);
            for k in 0..8u64 {
                let c = lb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Scalar {
                        bits: u128::from(k + 1),
                        width: IntWidth::W32,
                    }),
                    I32,
                    O,
                );
                acc = lb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Binary {
                        op: BinaryOp::Add,
                        l: acc,
                        r: c,
                        ty: I32,
                    },
                    I32,
                    O,
                );
            }
            lb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(acc)));
            let shared_leaf = lb.finish();

            let keep_a = mk_loop_caller(&mut interns, 2, &[(1, "shared_leaf")], 0);
            let keep_b = mk_loop_caller(&mut interns, 3, &[(1, "shared_leaf")], 0);
            // `keep_l2_a` and `keep_l2_b` sit at Level 2 (calling `keep_a`/`keep_b` and `shared_leaf`):
            // `keep_l2_a` takes growth 288 -> 384 (max_accepted = 384), `keep_l2_b` rejects at 480!
            let keep_l2_a =
                mk_loop_caller(&mut interns, 4, &[(2, "keep_a"), (1, "shared_leaf")], 0);
            let keep_l2_b =
                mk_loop_caller(&mut interns, 5, &[(3, "keep_b"), (1, "shared_leaf")], 0);

            // Multi-level `work_set` spanning L1 (`work_l1`), L2 (`work_l2`), L3 (`work_l3`):
            let work_l1 = mk_loop_caller(&mut interns, 6, &[(1, "shared_leaf")], work_extra_ops);
            let work_l2 = mk_loop_caller(&mut interns, 7, &[(6, "work_l1")], 0);
            let work_l3 = mk_loop_caller(&mut interns, 8, &[(7, "work_l2"), (1, "shared_leaf")], 0);

            let measure_fn = |f: &Func| -> u64 {
                let calls = f
                    .blocks
                    .iter()
                    .flat_map(|b| b.all_ops())
                    .filter(|op| matches!(op.kind, OpKind::Call { .. }))
                    .count() as u64;
                let ops: u64 = f.blocks.iter().map(|b| b.op_count() as u64).sum();
                100 + ops * 8 + calls * 32
            };

            let mut funcs = BTreeMap::new();
            let mut sizes = BTreeMap::new();
            for (name, f) in [
                ("shared_leaf", shared_leaf),
                ("keep_a", keep_a),
                ("keep_b", keep_b),
                ("keep_l2_a", keep_l2_a),
                ("keep_l2_b", keep_l2_b),
                ("work_l1", work_l1),
                ("work_l2", work_l2),
                ("work_l3", work_l3),
            ] {
                let j = JsName::new(name.to_owned());
                sizes.insert(j.clone(), measure_fn(&f));
                funcs.insert(
                    j,
                    Ok(f.into_verified::<PreAbi>(&interns.types)
                        .expect("valid test func")),
                );
            }
            (interns, funcs, sizes)
        };

        let measure_cb = |_: &JsName, func: &VerifiedFunc<PreAbi>, meta: &Metadata<'_>| {
            let calls = func
                .blocks
                .iter()
                .flat_map(|b| b.all_ops())
                .filter(|op| matches!(op.kind, OpKind::Call { .. }))
                .count() as u64;
            let ops: u64 = func.blocks.iter().map(|b| b.op_count() as u64).sum();
            let refs = func
                .blocks
                .iter()
                .flat_map(|b| b.all_ops())
                .filter_map(|op| match op.kind {
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        ..
                    } => meta
                        .interns
                        .str(link_name)
                        .map(|s| JsName::new(s.to_owned())),
                    _ => None,
                })
                .collect();
            Some((100 + ops * 8 + calls * 32, refs))
        };

        let items = crate::lower::js::host::ItemIndex::new();
        fn make_meta<'a>(
            funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
            interns: &'a Interns,
            header: &'a Header,
        ) -> BTreeMap<JsName, Metadata<'a>> {
            funcs
                .keys()
                .map(|k| {
                    (
                        k.clone(),
                        Metadata {
                            universe: interns,
                            interns: Cow::Borrowed(interns),
                            origins: None,
                            header: Some(header),
                            summary: None,
                        },
                    )
                })
                .collect()
        }

        // 1. Cold full run at `program_bytes = 800_000` => `SizeFirst` budget = `800_000 / 2_000 = 400`.
        let (interns_v1, mut funcs_v1, sizes_v1) = build_fixture(1);
        let mut meta_v1 = make_meta(&funcs_v1, &interns_v1, &header);
        let im_v1: BTreeMap<JsName, &Interns> = meta_v1
            .iter()
            .map(|(k, m)| (k.clone(), m.universe))
            .collect();
        let graph_v1 = crate::analysis::callgraph::build(&funcs_v1, &im_v1);
        let cold_out = run_with_shared_interns_filtered_opts(
            &mut funcs_v1,
            &mut meta_v1,
            InlineConfig {
                graph: &graph_v1,
                items: &items,
                measure: &measure_cb,
                sole_referrer: &|_, _| false,
                zombie_free: &|_| true,
                program_bytes: 800_000,
                sizes: &sizes_v1,
                allow_std_post_repr: false,
                profile: Some(crate::opts::Profile::ReleaseSize),
                call_retargets: None,
                fat_str: false,
            },
            InlineRunOpts {
                eligible_callers: None,
                dirty_work_set: None,
                read_only_post_sizes: None,
                read_only_callees: None,
                read_only_pre_shapes: None,
                prev_item_levels: None,
                record_budget_trace: true,
                incremental_budget: None,
                record_pre_mutation: false,
            },
        );
        let prev_trace = cold_out.budget_trace.expect("trace recorded");
        assert!(prev_trace.used_waves, "SizeFirst must use waves");
        assert!(
            prev_trace.hit_program_budget,
            "fixture must saturate SizeFirst budget: {prev_trace:?}"
        );
        assert!(
            prev_trace.min_rejected_budget_after > prev_trace.budget as i64
                && prev_trace.min_rejected_budget_after < i64::MAX,
            "expected finite min_rejected_budget_after > budget, got {:?}",
            prev_trace.min_rejected_budget_after
        );
        assert!(
            prev_trace.max_accepted_budget_after <= prev_trace.budget as i64,
            "expected max_accepted_budget_after <= budget, got {:?}",
            prev_trace.max_accepted_budget_after
        );

        let work_set: BTreeSet<JsName> = ["work_l1", "work_l2", "work_l3"]
            .into_iter()
            .map(|s| JsName::new(s.to_owned()))
            .collect();
        let keep_set: BTreeSet<JsName> = funcs_v1
            .keys()
            .filter(|k| !work_set.contains(*k))
            .cloned()
            .collect();
        let prev_work_growth: i64 = work_set
            .iter()
            .filter_map(|w| prev_trace.item_growth_delta.get(w).copied())
            .sum();

        // 2. Edit `work_l1` (1 -> 2 extra ops) and replay multi-level `work_set` at BOTH the same
        //    budget (`800_000` -> 400) AND a shifted budget strictly inside `[max_accepted, min_rejected)`.
        let shifted_budget =
            ((prev_trace.budget as i64) + 1).min(prev_trace.min_rejected_budget_after - 1) as u64;
        assert!(
            prev_trace.allows_budget(shifted_budget),
            "shifted budget {shifted_budget} must satisfy allows_budget"
        );
        for target_budget in [prev_trace.budget, shifted_budget] {
            let target_program_bytes = target_budget * 2_000;
            // Full reference run on v2:
            let (interns_ref, mut funcs_ref, sizes_ref) = build_fixture(2);
            let mut meta_ref = make_meta(&funcs_ref, &interns_ref, &header);
            let im_ref: BTreeMap<JsName, &Interns> = meta_ref
                .iter()
                .map(|(k, m)| (k.clone(), m.universe))
                .collect();
            let graph_ref = crate::analysis::callgraph::build(&funcs_ref, &im_ref);
            let _ = run_with_shared_interns_filtered_opts(
                &mut funcs_ref,
                &mut meta_ref,
                InlineConfig {
                    graph: &graph_ref,
                    items: &items,
                    measure: &measure_cb,
                    sole_referrer: &|_, _| false,
                    zombie_free: &|_| true,
                    program_bytes: target_program_bytes,
                    sizes: &sizes_ref,
                    allow_std_post_repr: false,
                    profile: Some(crate::opts::Profile::ReleaseSize),
                    call_retargets: None,
                    fat_str: false,
                },
                InlineRunOpts::default(),
            );

            // Incremental replay on v2 (with `keep_set` pre-populated from `funcs_v1` post-inline!):
            let (interns_inc, mut funcs_inc, sizes_inc) = build_fixture(2);
            for k in &keep_set {
                funcs_inc.insert(k.clone(), funcs_v1[k].clone());
            }
            let mut meta_inc = make_meta(&funcs_inc, &interns_inc, &header);
            let im_inc: BTreeMap<JsName, &Interns> = meta_inc
                .iter()
                .map(|(k, m)| (k.clone(), m.universe))
                .collect();
            let graph_inc = crate::analysis::callgraph::build(&funcs_inc, &im_inc);
            let inc_out = run_with_shared_interns_filtered_opts(
                &mut funcs_inc,
                &mut meta_inc,
                InlineConfig {
                    graph: &graph_inc,
                    items: &items,
                    measure: &measure_cb,
                    sole_referrer: &|_, _| false,
                    zombie_free: &|_| true,
                    program_bytes: target_program_bytes,
                    sizes: &sizes_inc,
                    allow_std_post_repr: false,
                    profile: Some(crate::opts::Profile::ReleaseSize),
                    call_retargets: None,
                    fat_str: false,
                },
                InlineRunOpts {
                    eligible_callers: Some(work_set.clone()),
                    dirty_work_set: None,
                    read_only_post_sizes: None,
                    read_only_callees: None,
                    read_only_pre_shapes: None,
                    prev_item_levels: None,
                    record_budget_trace: false,
                    incremental_budget: Some(InlineIncrementalBudget {
                        prev_trace: &prev_trace,
                        prev_work_growth,
                        same_partition_scope: true,
                    }),
                    record_pre_mutation: false,
                },
            );
            let outcome = inc_out.incremental_outcome.expect("outcome returned");
            assert!(
                outcome.verified_exact,
                "multi-level work_set replay at budget {target_budget} must succeed: {outcome:?}"
            );
            for name in funcs_ref.keys() {
                assert_eq!(
                    funcs_inc[name].as_ref().expect("ok").as_func(),
                    funcs_ref[name].as_ref().expect("ok").as_func(),
                    "bit-exact IR mismatch on `{name}` at budget {target_budget}"
                );
            }
        }

        // 3. Crossing `min_rejected_budget_after` MUST fail closed (`allows_budget == false` and
        //    `verified_exact == false`)!
        let crossed_budget = prev_trace.min_rejected_budget_after as u64;
        assert!(!prev_trace.allows_budget(crossed_budget));
        let (interns_bad, mut funcs_bad, sizes_bad) = build_fixture(2);
        for k in &keep_set {
            funcs_bad.insert(k.clone(), funcs_v1[k].clone());
        }
        let mut meta_bad = make_meta(&funcs_bad, &interns_bad, &header);
        let im_bad: BTreeMap<JsName, &Interns> = meta_bad
            .iter()
            .map(|(k, m)| (k.clone(), m.universe))
            .collect();
        let graph_bad = crate::analysis::callgraph::build(&funcs_bad, &im_bad);
        let bad_out = run_with_shared_interns_filtered_opts(
            &mut funcs_bad,
            &mut meta_bad,
            InlineConfig {
                graph: &graph_bad,
                items: &items,
                measure: &measure_cb,
                sole_referrer: &|_, _| false,
                zombie_free: &|_| true,
                program_bytes: crossed_budget * 2_000,
                sizes: &sizes_bad,
                allow_std_post_repr: false,
                profile: Some(crate::opts::Profile::ReleaseSize),
                call_retargets: None,
                fat_str: false,
            },
            InlineRunOpts {
                eligible_callers: Some(work_set),
                dirty_work_set: None,
                read_only_post_sizes: None,
                read_only_callees: None,
                read_only_pre_shapes: None,
                prev_item_levels: None,
                record_budget_trace: false,
                incremental_budget: Some(InlineIncrementalBudget {
                    prev_trace: &prev_trace,
                    prev_work_growth,
                    same_partition_scope: true,
                }),
                record_pre_mutation: false,
            },
        );
        assert!(
            !bad_out
                .incremental_outcome
                .expect("outcome returned")
                .verified_exact,
            "crossing min_rejected_budget_after must fail closed"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end rank-ordered wave replay integration test"
    )]
    fn exact_rank_ordered_wave_replay_handles_saturated_same_level_and_consecutive_edits() {
        use crate::opt::inline::{run_with_shared_interns_filtered_opts, InlineRunOpts};
        use mires_jir_ssa::repr::{BlockTarget, SwitchCase};
        use mires_object::jir::types::{JsShape, PointerForm};
        use std::num::NonZeroU64;

        const REF_I32: TypeId = TypeId(2);
        let header = make_header("exact_wave_replay");
        let items = ItemIndex::new();
        let measure_cb = |_: &JsName, func: &VerifiedFunc<PreAbi>, meta: &Metadata<'_>| {
            let calls = func
                .blocks
                .iter()
                .flat_map(|b| b.all_ops())
                .filter(|op| matches!(op.kind, OpKind::Call { .. }))
                .count() as u64;
            let ops: u64 = func.blocks.iter().map(|b| b.op_count() as u64).sum();
            let refs = func
                .blocks
                .iter()
                .flat_map(|b| b.all_ops())
                .filter_map(|op| match op.kind {
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        ..
                    } => meta
                        .interns
                        .str(link_name)
                        .map(|s| JsName::new(s.to_owned())),
                    _ => None,
                })
                .collect();
            Some((100 + ops * 8 + calls * 32, refs))
        };

        let mk_ref_sig = || Signature {
            arguments: vec![REF_I32],
            result: I32,
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: crate::jir::InlineHint::None,
            },
        };

        let mk_loop_caller =
            |interns: &mut Interns, id: u64, call_leaf: bool, extra_ops: usize| -> Func {
                let mut b = FuncBuilder::new(make_item(id), mk_ref_sig());
                let p = b.param(REF_I32, O);
                let b_loop = b.block();
                let b_exit = b.block();
                b.terminate(FuncBuilder::ENTRY, RTerm::Goto(BlockTarget::bare(b_loop)));
                let mut acc = if call_leaf {
                    let sym = interns.intern_str("shared_leaf");
                    b.op(
                        b_loop,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: make_item(1),
                                link_name: sym,
                            },
                            args: vec![p],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        I32,
                        O,
                    )
                } else {
                    b.op(b_loop, OpKind::Deref(p), I32, O)
                };
                for k in 0..extra_ops {
                    let c = b.op(
                        b_loop,
                        OpKind::Const(ConstTree::Scalar {
                            bits: (k as u128) + 3,
                            width: IntWidth::W32,
                        }),
                        I32,
                        O,
                    );
                    acc = b.op(
                        b_loop,
                        OpKind::Binary {
                            op: BinaryOp::Add,
                            l: acc,
                            r: c,
                            ty: I32,
                        },
                        I32,
                        O,
                    );
                }
                b.terminate(
                    b_loop,
                    RTerm::Switch {
                        scrut: acc,
                        scrut_ty: I32,
                        cases: vec![SwitchCase::bare(0, b_exit)],
                        default: BlockTarget::bare(b_loop),
                    },
                );
                b.terminate(b_exit, RTerm::Return(Some(acc)));
                b.finish()
            };

        // Construct a single saturated level-1 wave with 3 callers in canonical order:
        // - `a_keep_sat`: runs FIRST at level 1, charges +96 B (`0 -> 96`, accepted under budget 150).
        // - `m_work_mid`: runs SECOND at level 1 (`start_growth = 96`), charges +96 B -> `192 > 150`
        //   (REJECTED!).
        // - `z_keep_tail`: runs THIRD at level 1 (`start_growth = 96`), also REJECTED at `192 > 150`.
        let build_same_level_fixture = |work_extra_ops: usize, a_calls_leaf: bool| {
            let mut interns = make_i32_interns();
            interns.intern_type(TypeDescriptor {
                id: REF_I32,
                name: None,
                kind: TypeKind::Reference {
                    pointee: I32,
                    mutable: false,
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Thin),
                    ..JsFacts::plain(REF_I32)
                },
            });

            let mut lb = FuncBuilder::new(make_item(1), mk_ref_sig());
            let p = lb.param(REF_I32, O);
            let mut acc = lb.op(FuncBuilder::ENTRY, OpKind::Deref(p), I32, O);
            for k in 0..8u64 {
                let c = lb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Scalar {
                        bits: u128::from(k + 1),
                        width: IntWidth::W32,
                    }),
                    I32,
                    O,
                );
                acc = lb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Binary {
                        op: BinaryOp::Add,
                        l: acc,
                        r: c,
                        ty: I32,
                    },
                    I32,
                    O,
                );
            }
            lb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(acc)));
            let shared_leaf = lb.finish();

            let a_keep_sat = mk_loop_caller(&mut interns, 2, a_calls_leaf, 0);
            let b_keep_sat = mk_loop_caller(&mut interns, 3, true, 0);
            let c_keep_sat = mk_loop_caller(&mut interns, 4, true, 0);
            let d_keep_sat = mk_loop_caller(&mut interns, 5, true, 0);
            let m_work_mid = mk_loop_caller(&mut interns, 6, true, work_extra_ops);
            let z_keep_tail = mk_loop_caller(&mut interns, 7, true, 0);

            let measure_fn = |f: &Func| -> u64 {
                let calls = f
                    .blocks
                    .iter()
                    .flat_map(|b| b.all_ops())
                    .filter(|op| matches!(op.kind, OpKind::Call { .. }))
                    .count() as u64;
                let ops: u64 = f.blocks.iter().map(|b| b.op_count() as u64).sum();
                100 + ops * 8 + calls * 32
            };

            let mut funcs = BTreeMap::new();
            let mut sizes = BTreeMap::new();
            for (name, f) in [
                ("shared_leaf", shared_leaf),
                ("a_keep_sat", a_keep_sat),
                ("b_keep_sat", b_keep_sat),
                ("c_keep_sat", c_keep_sat),
                ("d_keep_sat", d_keep_sat),
                ("m_work_mid", m_work_mid),
                ("z_keep_tail", z_keep_tail),
            ] {
                let j = JsName::new(name.to_owned());
                sizes.insert(j.clone(), measure_fn(&f));
                funcs.insert(
                    j,
                    Ok(f.into_verified::<PreAbi>(&interns.types)
                        .expect("valid test func")),
                );
            }
            (interns, funcs, sizes)
        };

        fn make_meta<'a>(
            funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
            interns: &'a Interns,
            header: &'a Header,
        ) -> BTreeMap<JsName, Metadata<'a>> {
            funcs
                .keys()
                .map(|k| {
                    (
                        k.clone(),
                        Metadata {
                            universe: interns,
                            interns: Cow::Borrowed(interns),
                            origins: None,
                            header: Some(header),
                            summary: None,
                        },
                    )
                })
                .collect()
        }

        // Budget = `BUDGET_FLOOR` (384 B, `program_bytes = 768_000`): `a..d_keep_sat` take
        // `4 * 96 = 384` (saturating the budget!); `m_work_mid` and `z_keep_tail` BOTH sit at
        // `start_growth = 384` on the SAME level 1 and reject at `384 + 96 = 480 > 384`!
        let budget_bytes = 768_000u64;
        let (ins1, mut funcs1, sizes1) = build_same_level_fixture(1, true);
        let mut meta1 = make_meta(&funcs1, &ins1, &header);
        let im1: BTreeMap<JsName, &Interns> =
            meta1.iter().map(|(k, m)| (k.clone(), m.universe)).collect();
        let g1 = callgraph::build(&funcs1, &im1);
        let cold_out = run_with_shared_interns_filtered_opts(
            &mut funcs1,
            &mut meta1,
            InlineConfig {
                graph: &g1,
                items: &items,
                measure: &measure_cb,
                sole_referrer: &|_, _| false,
                zombie_free: &|_| true,
                program_bytes: budget_bytes,
                sizes: &sizes1,
                allow_std_post_repr: false,
                profile: Some(crate::opts::Profile::ReleaseSize),
                call_retargets: None,
                fat_str: false,
            },
            InlineRunOpts {
                eligible_callers: None,
                dirty_work_set: None,
                read_only_post_sizes: None,
                read_only_callees: None,
                read_only_pre_shapes: None,
                prev_item_levels: None,
                record_budget_trace: true,
                incremental_budget: None,
                record_pre_mutation: false,
            },
        );
        let trace1 = cold_out.budget_trace.expect("trace recorded");
        assert!(trace1.hit_program_budget, "fixture must saturate budget");
        assert!(
            !trace1.level_items.is_empty(),
            "budget-hit wave run must record per-item level_items"
        );

        let work_name = JsName::new("m_work_mid".to_owned());
        let work_set = BTreeSet::from([work_name.clone()]);
        let keep_set: BTreeSet<JsName> = funcs1
            .keys()
            .filter(|k| *k != &work_name)
            .cloned()
            .collect();

        // RUN 2: Edit `m_work_mid` (1 -> 2 extra ops). Running at `entry_growth = 0` would have
        // falsely accepted `shared_leaf` (+96 <= 150) and bailed on `WorkKeepDelta`. Exact
        // rank-ordered wave replay runs `m_work_mid` at `start_growth = 96`, rejects `shared_leaf`
        // identically to the full run, and succeeds 100% bit-exact!
        let (ins2_ref, mut funcs2_ref, sizes2_ref) = build_same_level_fixture(2, true);
        let mut meta2_ref = make_meta(&funcs2_ref, &ins2_ref, &header);
        let im2_ref: BTreeMap<JsName, &Interns> = meta2_ref
            .iter()
            .map(|(k, m)| (k.clone(), m.universe))
            .collect();
        let g2_ref = callgraph::build(&funcs2_ref, &im2_ref);
        let _ = run_with_shared_interns_filtered_opts(
            &mut funcs2_ref,
            &mut meta2_ref,
            InlineConfig {
                graph: &g2_ref,
                items: &items,
                measure: &measure_cb,
                sole_referrer: &|_, _| false,
                zombie_free: &|_| true,
                program_bytes: budget_bytes,
                sizes: &sizes2_ref,
                allow_std_post_repr: false,
                profile: Some(crate::opts::Profile::ReleaseSize),
                call_retargets: None,
                fat_str: false,
            },
            InlineRunOpts::default(),
        );

        let (ins2_inc, mut funcs2_inc, sizes2_inc) = build_same_level_fixture(2, true);
        for k in &keep_set {
            funcs2_inc.insert(k.clone(), funcs1[k].clone());
        }
        let mut meta2_inc = make_meta(&funcs2_inc, &ins2_inc, &header);
        let im2_inc: BTreeMap<JsName, &Interns> = meta2_inc
            .iter()
            .map(|(k, m)| (k.clone(), m.universe))
            .collect();
        let g2_inc = callgraph::build(&funcs2_inc, &im2_inc);
        let prev_wg1 = trace1
            .item_growth_delta
            .get(&work_name)
            .copied()
            .unwrap_or(0);
        let out2 = run_with_shared_interns_filtered_opts(
            &mut funcs2_inc,
            &mut meta2_inc,
            InlineConfig {
                graph: &g2_inc,
                items: &items,
                measure: &measure_cb,
                sole_referrer: &|_, _| false,
                zombie_free: &|_| true,
                program_bytes: budget_bytes,
                sizes: &sizes2_inc,
                allow_std_post_repr: false,
                profile: Some(crate::opts::Profile::ReleaseSize),
                call_retargets: None,
                fat_str: false,
            },
            InlineRunOpts {
                eligible_callers: Some(work_set.clone()),
                dirty_work_set: None,
                read_only_post_sizes: None,
                read_only_callees: None,
                read_only_pre_shapes: None,
                prev_item_levels: None,
                record_budget_trace: false,
                incremental_budget: Some(InlineIncrementalBudget {
                    prev_trace: &trace1,
                    prev_work_growth: prev_wg1,
                    same_partition_scope: true,
                }),
                record_pre_mutation: false,
            },
        )
        .incremental_outcome
        .expect("outcome returned");
        assert!(
            out2.verified_exact,
            "same-level saturated wave replay must succeed bit-exact: {out2:?}"
        );
        assert!(
            !out2.merged_level_items.is_empty(),
            "exact rank-ordered replay must emit merged_level_items for consecutive edits"
        );
        for name in funcs2_ref.keys() {
            assert_eq!(
                funcs2_inc[name].as_ref().expect("ok").as_func(),
                funcs2_ref[name].as_ref().expect("ok").as_func(),
                "RUN 2 bit-exact IR mismatch on `{name}`"
            );
        }

        // RUN 3: Merge `out2` into `trace2` and edit `m_work_mid` again (2 -> 3 extra ops) ->
        // consecutive replay must ALSO succeed bit-exact!
        let mut trace2 = trace1.clone();
        trace2.level_growth = out2.merged_level_growth.clone();
        trace2.level_items = out2.merged_level_items.clone();
        trace2.item_callees_hash.extend(out2.work_callees_hash);
        trace2
            .item_hard_edges_hash
            .extend(out2.work_hard_edges_hash);
        trace2.item_fn_ptrs_hash.extend(out2.work_fn_ptrs_hash);
        trace2.level_max_accepted = out2.merged_level_max_accepted;
        trace2.level_min_rejected = out2.merged_level_min_rejected;
        trace2.max_accepted_budget_after = out2.max_accepted_budget_after;
        trace2.min_rejected_budget_after = out2.min_rejected_budget_after;

        let (ins3_inc, mut funcs3_inc, sizes3_inc) = build_same_level_fixture(3, true);
        for k in &keep_set {
            funcs3_inc.insert(k.clone(), funcs2_inc[k].clone());
        }
        let mut meta3_inc = make_meta(&funcs3_inc, &ins3_inc, &header);
        let im3_inc: BTreeMap<JsName, &Interns> = meta3_inc
            .iter()
            .map(|(k, m)| (k.clone(), m.universe))
            .collect();
        let g3_inc = callgraph::build(&funcs3_inc, &im3_inc);
        let out3 = run_with_shared_interns_filtered_opts(
            &mut funcs3_inc,
            &mut meta3_inc,
            InlineConfig {
                graph: &g3_inc,
                items: &items,
                measure: &measure_cb,
                sole_referrer: &|_, _| false,
                zombie_free: &|_| true,
                program_bytes: budget_bytes,
                sizes: &sizes3_inc,
                allow_std_post_repr: false,
                profile: Some(crate::opts::Profile::ReleaseSize),
                call_retargets: None,
                fat_str: false,
            },
            InlineRunOpts {
                eligible_callers: Some(work_set),
                dirty_work_set: None,
                read_only_post_sizes: None,
                read_only_callees: None,
                read_only_pre_shapes: None,
                prev_item_levels: None,
                record_budget_trace: false,
                incremental_budget: Some(InlineIncrementalBudget {
                    prev_trace: &trace2,
                    prev_work_growth: out2.work_growth,
                    same_partition_scope: true,
                }),
                record_pre_mutation: false,
            },
        )
        .incremental_outcome
        .expect("outcome returned");
        assert!(
            out3.verified_exact && !out3.merged_level_items.is_empty(),
            "RUN 3 consecutive exact wave replay must succeed: {out3:?}"
        );

        // Adversarial case: pick `a_keep_sat` as `work_set` and drop its call so its delta
        // shrinks `96 -> 0` (`d = -96`), flipping downstream `m_work_mid` & `z_keep_tail` from
        // REJECTED (`192 > 150`) to ACCEPTED (`96 <= 150`) -> MUST fail closed with a granular
        // `BudgetReplayFail`!
        let sat_name = JsName::new("a_keep_sat".to_owned());
        let sat_ws = BTreeSet::from([sat_name.clone()]);
        let sat_keep: BTreeSet<JsName> =
            funcs1.keys().filter(|k| *k != &sat_name).cloned().collect();
        let (ins_flip, mut funcs_flip, sizes_flip) = build_same_level_fixture(1, false);
        for k in &sat_keep {
            funcs_flip.insert(k.clone(), funcs1[k].clone());
        }
        let mut meta_flip = make_meta(&funcs_flip, &ins_flip, &header);
        let im_flip: BTreeMap<JsName, &Interns> = meta_flip
            .iter()
            .map(|(k, m)| (k.clone(), m.universe))
            .collect();
        let g_flip = callgraph::build(&funcs_flip, &im_flip);
        let sat_prev_wg = trace1
            .item_growth_delta
            .get(&sat_name)
            .copied()
            .unwrap_or(0);
        assert!(
            sat_prev_wg > 0,
            "a_keep_sat must have charged positive growth"
        );
        let flip_out = run_with_shared_interns_filtered_opts(
            &mut funcs_flip,
            &mut meta_flip,
            InlineConfig {
                graph: &g_flip,
                items: &items,
                measure: &measure_cb,
                sole_referrer: &|_, _| false,
                zombie_free: &|_| true,
                program_bytes: budget_bytes,
                sizes: &sizes_flip,
                allow_std_post_repr: false,
                profile: Some(crate::opts::Profile::ReleaseSize),
                call_retargets: None,
                fat_str: false,
            },
            InlineRunOpts {
                eligible_callers: Some(sat_ws),
                dirty_work_set: None,
                read_only_post_sizes: None,
                read_only_callees: None,
                read_only_pre_shapes: None,
                prev_item_levels: None,
                record_budget_trace: false,
                incremental_budget: Some(InlineIncrementalBudget {
                    prev_trace: &trace1,
                    prev_work_growth: sat_prev_wg,
                    same_partition_scope: true,
                }),
                record_pre_mutation: false,
            },
        )
        .incremental_outcome
        .expect("outcome returned");
        assert!(
            !flip_out.verified_exact,
            "shrinking upstream growth so downstream keep rejects flip MUST fail closed"
        );
        assert!(
            flip_out.fail_reason.is_some(),
            "failed replay must report a granular BudgetReplayFail sub-reason"
        );
    }

    #[test]
    fn allows_budget_for_keep_ignores_work_set_tight_bounds() {
        let j = |s: &str| JsName::new(s.to_owned());
        let trace = InlineBudgetTrace {
            used_waves: true,
            budget: 400,
            level_growth: vec![(0, 380)],
            level_items: vec![vec![
                WaveItemEntry {
                    name: j("keep_fn"),
                    start_growth: 0,
                    delta: 300,
                    max_accepted: 300,
                    min_rejected: 500,
                },
                WaveItemEntry {
                    name: j("work_fn"),
                    start_growth: 300,
                    delta: 80,
                    max_accepted: 380,
                    min_rejected: 401,
                },
            ]],
            max_accepted_budget_after: 380,
            min_rejected_budget_after: 401,
            final_growth: 380,
            hit_program_budget: true,
            ..InlineBudgetTrace::default()
        };
        let keep_set = BTreeSet::from([j("keep_fn")]);
        // Budget 405 crosses `work_fn`'s `min_rejected = 401`, so whole-trace `allows_budget(405)`
        // is false, yet `keep_fn` (`[300, 500)`) stays 100% invariant!
        assert!(!trace.allows_budget(405));
        assert!(trace.allows_budget_for_keep(405, &keep_set));
        // Budget 500 crosses `keep_fn`'s `min_rejected = 500`, so `allows_budget_for_keep` fails closed.
        assert!(!trace.allows_budget_for_keep(500, &keep_set));
        // Budget 299 crosses `keep_fn`'s `max_accepted = 300`, so `allows_budget_for_keep` fails closed.
        assert!(!trace.allows_budget_for_keep(299, &keep_set));
    }

    type InnerWakeFixture = (
        Interns,
        BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        BTreeMap<JsName, u64>,
    );

    fn build_inner_round_wake_fixture(work_extra_ops: usize) -> InnerWakeFixture {
        use mires_jir_ssa::repr::{BlockTarget, SwitchCase};
        use mires_object::jir::types::{JsShape, PointerForm};
        use std::num::NonZeroU64;

        const REF_I32: TypeId = TypeId(2);
        let mk_ref_sig = || Signature {
            arguments: vec![REF_I32],
            result: I32,
            abi: AbiSignature {
                parameters: 1,
                spread: None,
                caller_location: false,
                inline: crate::jir::InlineHint::None,
            },
        };
        let mk_loop_caller = |interns: &mut Interns,
                              id: u64,
                              callee_name: &str,
                              callee_id: u64,
                              extra_ops: usize|
         -> Func {
            let mut b = FuncBuilder::new(make_item(id), mk_ref_sig());
            let p = b.param(REF_I32, O);
            let b_loop = b.block();
            let b_exit = b.block();
            b.terminate(FuncBuilder::ENTRY, RTerm::Goto(BlockTarget::bare(b_loop)));
            let sym = interns.intern_str(callee_name);
            let mut acc = b.op(
                b_loop,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: make_item(callee_id),
                        link_name: sym,
                    },
                    args: vec![p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                I32,
                O,
            );
            for k in 0..extra_ops {
                let c = b.op(
                    b_loop,
                    OpKind::Const(ConstTree::Scalar {
                        bits: (k as u128) + 3,
                        width: IntWidth::W32,
                    }),
                    I32,
                    O,
                );
                acc = b.op(
                    b_loop,
                    OpKind::Binary {
                        op: BinaryOp::Add,
                        l: acc,
                        r: c,
                        ty: I32,
                    },
                    I32,
                    O,
                );
            }
            b.terminate(
                b_loop,
                RTerm::Switch {
                    scrut: acc,
                    scrut_ty: I32,
                    cases: vec![SwitchCase::bare(0, b_exit)],
                    default: BlockTarget::bare(b_loop),
                },
            );
            b.terminate(b_exit, RTerm::Return(Some(acc)));
            b.finish()
        };

        let mut interns = make_i32_interns();
        interns.intern_type(TypeDescriptor {
            id: REF_I32,
            name: None,
            kind: TypeKind::Reference {
                pointee: I32,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(REF_I32)
            },
        });

        let mut lb = FuncBuilder::new(make_item(1), mk_ref_sig());
        let p = lb.param(REF_I32, O);
        let mut acc = lb.op(FuncBuilder::ENTRY, OpKind::Deref(p), I32, O);
        for k in 0..8u64 {
            let c = lb.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(k + 1),
                    width: IntWidth::W32,
                }),
                I32,
                O,
            );
            acc = lb.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: acc,
                    r: c,
                    ty: I32,
                },
                I32,
                O,
            );
        }
        lb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(acc)));
        let shared_leaf = lb.finish();

        let a_keep = mk_loop_caller(&mut interns, 2, "shared_leaf", 1, 0);
        let b_keep = mk_loop_caller(&mut interns, 3, "shared_leaf", 1, 0);
        let c_keep = mk_loop_caller(&mut interns, 4, "shared_leaf", 1, 0);
        let m_work_mid = mk_loop_caller(&mut interns, 5, "shared_leaf", 1, work_extra_ops);
        let p_keep_sat = mk_loop_caller(&mut interns, 6, "shared_leaf", 1, 0);
        let z_keep_tail = mk_loop_caller(&mut interns, 7, "shared_leaf", 1, 0);
        let w_parent = mk_loop_caller(&mut interns, 8, "m_work_mid", 5, 1);

        let measure_fn = |f: &Func| -> u64 {
            let calls = f
                .blocks
                .iter()
                .flat_map(|b| b.all_ops())
                .filter(|op| matches!(op.kind, OpKind::Call { .. }))
                .count() as u64;
            let ops: u64 = f.blocks.iter().map(|b| b.op_count() as u64).sum();
            100 + ops * 8 + calls * 32
        };

        let mut funcs = BTreeMap::new();
        let mut sizes = BTreeMap::new();
        for (name, f) in [
            ("shared_leaf", shared_leaf),
            ("a_keep", a_keep),
            ("b_keep", b_keep),
            ("c_keep", c_keep),
            ("m_work_mid", m_work_mid),
            ("p_keep_sat", p_keep_sat),
            ("z_keep_tail", z_keep_tail),
            ("w_parent", w_parent),
        ] {
            let j = JsName::new(name.to_owned());
            sizes.insert(j.clone(), measure_fn(&f));
            funcs.insert(
                j,
                Ok(f.into_verified::<PreAbi>(&interns.types)
                    .expect("valid test func")),
            );
        }
        (interns, funcs, sizes)
    }

    fn measure_inner_wake(
        _: &JsName,
        func: &VerifiedFunc<PreAbi>,
        meta: &Metadata<'_>,
    ) -> Option<(u64, BTreeSet<JsName>)> {
        let calls = func
            .blocks
            .iter()
            .flat_map(|b| b.all_ops())
            .filter(|op| matches!(op.kind, OpKind::Call { .. }))
            .count() as u64;
        let ops: u64 = func.blocks.iter().map(|b| b.op_count() as u64).sum();
        let refs = func
            .blocks
            .iter()
            .flat_map(|b| b.all_ops())
            .filter_map(|op| match op.kind {
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    ..
                } => meta
                    .interns
                    .str(link_name)
                    .map(|s| JsName::new(s.to_owned())),
                _ => None,
            })
            .collect();
        Some((100 + ops * 8 + calls * 32, refs))
    }

    fn make_inner_wake_meta<'a>(
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        interns: &'a Interns,
        header: &'a Header,
    ) -> BTreeMap<JsName, Metadata<'a>> {
        funcs
            .keys()
            .map(|k| {
                (
                    k.clone(),
                    Metadata {
                        universe: interns,
                        interns: Cow::Borrowed(interns),
                        origins: None,
                        header: Some(header),
                        summary: None,
                    },
                )
            })
            .collect()
    }

    #[test]
    fn inner_round_dynamic_wake_within_work_set_succeeds_and_external_fails_closed() {
        use crate::opt::inline::{run_with_shared_interns_filtered_opts, InlineRunOpts};

        let header = make_header("inner_round_wake");
        let items = ItemIndex::new();
        let measure_cb = measure_inner_wake;
        let build_fixture = build_inner_round_wake_fixture;
        let make_meta = make_inner_wake_meta;

        let j = |s: &str| JsName::new(s.to_owned());
        let full_inner_eligible: BTreeSet<JsName> = [
            "a_keep",
            "b_keep",
            "c_keep",
            "m_work_mid",
            "p_keep_sat",
            "z_keep_tail",
        ]
        .into_iter()
        .map(j)
        .collect();
        // Budget = `480 B` (`program_bytes = 960_000`): `a..c_keep` (288), `m_work_mid` (384,
        // commits and dynamically wakes `w_parent` at level 2), `p_keep_sat` (480, saturates
        // budget!), `z_keep_tail` (576 > 480, rejected -> `hit_program_budget = true`).
        let budget_bytes = 960_000u64;

        let (ins1, mut funcs1, sizes1) = build_fixture(1);
        let mut meta1 = make_meta(&funcs1, &ins1, &header);
        let im1: BTreeMap<JsName, &Interns> =
            meta1.iter().map(|(k, m)| (k.clone(), m.universe)).collect();
        let g1 = callgraph::build(&funcs1, &im1);
        let cold_out = run_with_shared_interns_filtered_opts(
            &mut funcs1,
            &mut meta1,
            InlineConfig {
                graph: &g1,
                items: &items,
                measure: &measure_cb,
                sole_referrer: &|_, _| false,
                zombie_free: &|_| true,
                program_bytes: budget_bytes,
                sizes: &sizes1,
                allow_std_post_repr: false,
                profile: Some(crate::opts::Profile::ReleaseSize),
                call_retargets: None,
                fat_str: false,
            },
            InlineRunOpts {
                eligible_callers: Some(full_inner_eligible.clone()),
                dirty_work_set: None,
                read_only_post_sizes: None,
                read_only_callees: None,
                read_only_pre_shapes: None,
                prev_item_levels: None,
                record_budget_trace: true,
                incremental_budget: None,
                record_pre_mutation: false,
            },
        );
        let trace1 = cold_out.budget_trace.expect("trace recorded");
        assert!(
            cold_out.stats.items.contains(&j("m_work_mid")),
            "m_work_mid must commit an inline to dynamically wake w_parent"
        );
        assert!(
            trace1.hit_program_budget,
            "fixture must saturate SizeFirst budget"
        );
        assert!(
            trace1
                .level_items
                .iter()
                .flatten()
                .any(|e| e.name == j("w_parent")),
            "w_parent must have been dynamically woken and recorded in level_items"
        );

        let work_set = BTreeSet::from([j("m_work_mid"), j("w_parent")]);
        let keep_set: BTreeSet<JsName> = funcs1
            .keys()
            .filter(|k| !work_set.contains(*k))
            .cloned()
            .collect();
        let prev_wg: i64 = work_set
            .iter()
            .filter_map(|w| trace1.item_growth_delta.get(w).copied())
            .sum();

        let (ins2_ref, mut funcs2_ref, sizes2_ref) = build_fixture(2);
        let mut meta2_ref = make_meta(&funcs2_ref, &ins2_ref, &header);
        let im2_ref: BTreeMap<JsName, &Interns> = meta2_ref
            .iter()
            .map(|(k, m)| (k.clone(), m.universe))
            .collect();
        let g2_ref = callgraph::build(&funcs2_ref, &im2_ref);
        let _ = run_with_shared_interns_filtered_opts(
            &mut funcs2_ref,
            &mut meta2_ref,
            InlineConfig {
                graph: &g2_ref,
                items: &items,
                measure: &measure_cb,
                sole_referrer: &|_, _| false,
                zombie_free: &|_| true,
                program_bytes: budget_bytes,
                sizes: &sizes2_ref,
                allow_std_post_repr: false,
                profile: Some(crate::opts::Profile::ReleaseSize),
                call_retargets: None,
                fat_str: false,
            },
            InlineRunOpts {
                eligible_callers: Some(full_inner_eligible),
                ..InlineRunOpts::default()
            },
        );

        // (a) Incremental inner round >= 1: `eligible_callers = {m_work_mid}` (strict subset of
        //     `dirty_work_set = {m_work_mid, w_parent}`). Waking `w_parent ∈ dirty_work_set` at
        //     level 2 > level 1 must succeed WITHOUT `DynamicExternal` bailout and match full IR!
        let (ins2_inc, mut funcs2_inc, sizes2_inc) = build_fixture(2);
        for k in &keep_set {
            funcs2_inc.insert(k.clone(), funcs1[k].clone());
        }
        let mut meta2_inc = make_meta(&funcs2_inc, &ins2_inc, &header);
        let im2_inc: BTreeMap<JsName, &Interns> = meta2_inc
            .iter()
            .map(|(k, m)| (k.clone(), m.universe))
            .collect();
        let g2_inc = callgraph::build(&funcs2_inc, &im2_inc);
        let out_ok = run_with_shared_interns_filtered_opts(
            &mut funcs2_inc,
            &mut meta2_inc,
            InlineConfig {
                graph: &g2_inc,
                items: &items,
                measure: &measure_cb,
                sole_referrer: &|_, _| false,
                zombie_free: &|_| true,
                program_bytes: budget_bytes,
                sizes: &sizes2_inc,
                allow_std_post_repr: false,
                profile: Some(crate::opts::Profile::ReleaseSize),
                call_retargets: None,
                fat_str: false,
            },
            InlineRunOpts {
                eligible_callers: Some(BTreeSet::from([j("m_work_mid")])),
                dirty_work_set: Some(&work_set),
                read_only_post_sizes: None,
                read_only_callees: None,
                read_only_pre_shapes: None,
                prev_item_levels: None,
                record_budget_trace: false,
                incremental_budget: Some(InlineIncrementalBudget {
                    prev_trace: &trace1,
                    prev_work_growth: prev_wg,
                    same_partition_scope: true,
                }),
                record_pre_mutation: false,
            },
        )
        .incremental_outcome
        .expect("outcome returned");
        assert!(
            out_ok.verified_exact && out_ok.fail_reason.is_none(),
            "waking parent in dirty_work_set at strictly higher wave level must succeed: {out_ok:?}"
        );
        for name in funcs2_ref.keys() {
            assert_eq!(
                funcs2_inc[name].as_ref().expect("ok").as_func(),
                funcs2_ref[name].as_ref().expect("ok").as_func(),
                "bit-exact IR mismatch on `{name}` after inner-round work_set wake"
            );
        }

        // (b) External wake (`w_parent ∉ dirty_work_set`) MUST still fail closed with
        //     `BudgetReplayFail::DynamicExternal`!
        let (ins2_ext, mut funcs2_ext, sizes2_ext) = build_fixture(2);
        for k in &keep_set {
            funcs2_ext.insert(k.clone(), funcs1[k].clone());
        }
        let mut meta2_ext = make_meta(&funcs2_ext, &ins2_ext, &header);
        let im2_ext: BTreeMap<JsName, &Interns> = meta2_ext
            .iter()
            .map(|(k, m)| (k.clone(), m.universe))
            .collect();
        let g2_ext = callgraph::build(&funcs2_ext, &im2_ext);
        let narrow_ws = BTreeSet::from([j("m_work_mid")]);
        let out_ext = run_with_shared_interns_filtered_opts(
            &mut funcs2_ext,
            &mut meta2_ext,
            InlineConfig {
                graph: &g2_ext,
                items: &items,
                measure: &measure_cb,
                sole_referrer: &|_, _| false,
                zombie_free: &|_| true,
                program_bytes: budget_bytes,
                sizes: &sizes2_ext,
                allow_std_post_repr: false,
                profile: Some(crate::opts::Profile::ReleaseSize),
                call_retargets: None,
                fat_str: false,
            },
            InlineRunOpts {
                eligible_callers: Some(narrow_ws.clone()),
                dirty_work_set: Some(&narrow_ws),
                read_only_post_sizes: None,
                read_only_callees: None,
                read_only_pre_shapes: None,
                prev_item_levels: None,
                record_budget_trace: false,
                incremental_budget: Some(InlineIncrementalBudget {
                    prev_trace: &trace1,
                    prev_work_growth: trace1
                        .item_growth_delta
                        .get(&j("m_work_mid"))
                        .copied()
                        .unwrap_or(0),
                    same_partition_scope: true,
                }),
                record_pre_mutation: false,
            },
        )
        .incremental_outcome
        .expect("outcome returned");
        assert!(
            !out_ext.verified_exact,
            "waking parent outside dirty_work_set must fail closed"
        );
        assert_eq!(
            out_ext.fail_reason,
            Some(BudgetReplayFail::DynamicExternal),
            "expected DynamicExternal fail_reason for external wake, got {out_ext:?}"
        );
    }

    #[test]
    fn scc_outcome_has_budget_conflict_detects_speed_ok_crossing_budget() {
        // When `max_speed_ok_delta` is folded into `peak_budget_checked_delta`, committing an
        // earlier SCC that pushes `current_growth` above `budget_limit` triggers a conflict rerun
        // instead of silently committing a `speed_budget_exceeded() == false` decision.
        let outcome = SccOutcome {
            members: Vec::new(),
            peak_budget_checked_delta: Some(0),
        };
        assert!(!outcome.has_budget_conflict(1_000, 1_000));
        assert!(outcome.has_budget_conflict(1_001, 1_000));
    }

    #[test]
    fn active_scc_fast_paths_and_prev_item_levels_match_full_dag_bit_identically() {
        use crate::opt::inline::{run_with_shared_interns_filtered_opts, InlineRunOpts};

        let header = make_header("active_scc_parity");
        let items = ItemIndex::new();
        let j = |s: &str| JsName::new(s.to_owned());

        // Build a 3-deep chain of read-only keep functions (`ro_0` -> `ro_1` -> `ro_2`, plus 30
        // unrelated read-only functions) and two work callers:
        // - `work_deep` calling `ro_0` (must sit at wave level 3 when `ro_0` is at level 2)
        // - `work_shallow` calling `ro_2` (sits at wave level 1)
        let build_graph_fixture = || {
            let mut ins = make_i32_interns();
            let mut raw: Vec<(String, Func)> = Vec::new();
            raw.push(("ro_2".to_owned(), make_leaf(10, 7)));
            raw.push((
                "ro_1".to_owned(),
                make_caller(&mut ins, 11, &[(10, "ro_2")]),
            ));
            raw.push((
                "ro_0".to_owned(),
                make_caller(&mut ins, 12, &[(11, "ro_1")]),
            ));
            for i in 0..30u64 {
                raw.push((format!("ro_idle_{i}"), make_leaf(100 + i, i + 1)));
            }
            raw.push((
                "work_deep".to_owned(),
                make_caller(&mut ins, 200, &[(12, "ro_0")]),
            ));
            raw.push((
                "work_shallow".to_owned(),
                make_caller(&mut ins, 201, &[(10, "ro_2")]),
            ));

            let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> =
                BTreeMap::new();
            let mut sizes: BTreeMap<JsName, u64> = BTreeMap::new();
            for (name, f) in raw {
                let jn = j(&name);
                let vf = f.into_verified::<PreAbi>(&ins.types).expect("verified");
                sizes.insert(jn.clone(), 80);
                funcs.insert(jn, Ok(vf));
            }
            (ins, funcs, sizes)
        };
        fn make_meta<'a>(
            funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
            ins: &'a Interns,
            header: &'a Header,
        ) -> BTreeMap<JsName, Metadata<'a>> {
            funcs
                .keys()
                .map(|n| {
                    (
                        n.clone(),
                        Metadata {
                            universe: ins,
                            interns: Cow::Borrowed(ins),
                            origins: None,
                            header: Some(header),
                            summary: None,
                        },
                    )
                })
                .collect()
        }
        let measure_cb = |_: &JsName, func: &VerifiedFunc<PreAbi>, _: &Metadata<'_>| {
            let ops: u64 = func.blocks.iter().map(|b| b.op_count() as u64).sum();
            Some((40 + ops * 8, BTreeSet::new()))
        };

        // 1. `SizeFirst` waves with `prev_item_levels` seeding must produce identical `work_set`
        //    wave levels and IR as scanning all 35 nodes (`skip_unreachable_ineligible = false`).
        let (ins_full, mut funcs_full, sizes_full) = build_graph_fixture();
        let im_full: BTreeMap<JsName, &Interns> =
            funcs_full.keys().map(|k| (k.clone(), &ins_full)).collect();
        let g_full = callgraph::build(&funcs_full, &im_full);
        let mut meta_full = make_meta(&funcs_full, &ins_full, &header);
        let cold_out = run_with_shared_interns_filtered_opts(
            &mut funcs_full,
            &mut meta_full,
            InlineConfig {
                graph: &g_full,
                items: &items,
                measure: &measure_cb,
                sole_referrer: &|_, _| false,
                zombie_free: &|_| true,
                program_bytes: 2_000_000,
                sizes: &sizes_full,
                allow_std_post_repr: false,
                profile: Some(crate::opts::Profile::ReleaseSize),
                call_retargets: None,
                fat_str: false,
            },
            InlineRunOpts {
                record_budget_trace: true,
                ..InlineRunOpts::default()
            },
        );
        let cold_trace = cold_out.budget_trace.expect("cold trace");
        assert!(cold_trace.used_waves && !cold_trace.hit_program_budget);

        // Now run dirty-closure wave mode with ONLY `work_set = {work_deep, work_shallow}` and
        // `prev_item_levels = Some(&cold_trace.item_level)` (pre-populating read-only callees
        // from `funcs_full`).
        let work_set = BTreeSet::from([j("work_deep"), j("work_shallow")]);
        let (ins_inc, mut funcs_inc, sizes_inc) = build_graph_fixture();
        for (name, res) in &funcs_full {
            if !work_set.contains(name) {
                funcs_inc.insert(name.clone(), res.clone());
            }
        }
        let im_inc: BTreeMap<JsName, &Interns> =
            funcs_inc.keys().map(|k| (k.clone(), &ins_inc)).collect();
        let g_inc = callgraph::build(&funcs_inc, &im_inc);
        let mut meta_inc = make_meta(&funcs_inc, &ins_inc, &header);
        let inc_out = run_with_shared_interns_filtered_opts(
            &mut funcs_inc,
            &mut meta_inc,
            InlineConfig {
                graph: &g_inc,
                items: &items,
                measure: &measure_cb,
                sole_referrer: &|_, _| false,
                zombie_free: &|_| true,
                program_bytes: 2_000_000,
                sizes: &sizes_inc,
                allow_std_post_repr: false,
                profile: Some(crate::opts::Profile::ReleaseSize),
                call_retargets: None,
                fat_str: false,
            },
            InlineRunOpts {
                eligible_callers: Some(work_set.clone()),
                dirty_work_set: Some(&work_set),
                prev_item_levels: Some(&cold_trace.item_level),
                record_budget_trace: true,
                ..InlineRunOpts::default()
            },
        );
        let inc_trace = inc_out.budget_trace.expect("inc trace");
        for w in &work_set {
            assert_eq!(
                inc_trace.level_of(w),
                cold_trace.level_of(w),
                "seeded wave level for `{w}` must match full run"
            );
            assert_eq!(
                funcs_inc[w], funcs_full[w],
                "seeded wave IR for `{w}` must match full run"
            );
        }

        // 2. `SpeedFirst` (`run_inline_dag_full`): verify BOTH singleton (`active_scc_count == 1`)
        //    and multi-SCC (`active_scc_count == 2`) active fast paths match full execution.
        for subset in [
            BTreeSet::from([j("work_deep")]),
            BTreeSet::from([j("work_deep"), j("work_shallow")]),
        ] {
            let (ins_s1, mut funcs_s1, sizes_s1) = build_graph_fixture();
            let im_s1: BTreeMap<JsName, &Interns> =
                funcs_s1.keys().map(|k| (k.clone(), &ins_s1)).collect();
            let g_s1 = callgraph::build(&funcs_s1, &im_s1);
            let mut meta_s1 = make_meta(&funcs_s1, &ins_s1, &header);
            let mut meta_s2 = make_meta(&funcs_s1, &ins_s1, &header);
            let mut funcs_s2 = funcs_s1.clone();

            let out_multi = InlineCx::new(
                InlineConfig {
                    graph: &g_s1,
                    items: &items,
                    measure: &measure_cb,
                    sole_referrer: &|_, _| false,
                    zombie_free: &|_| true,
                    program_bytes: 2_000_000,
                    sizes: &sizes_s1,
                    allow_std_post_repr: true,
                    profile: Some(crate::opts::Profile::ReleaseSpeed),
                    call_retargets: None,
                    fat_str: false,
                },
                true,
                Some(subset.clone()),
            )
            .with_dirty_work_set(Some(&subset))
            .run_with_opts(&mut funcs_s1, &mut meta_s1, 4, None, false, None, false);

            let out_single = InlineCx::new(
                InlineConfig {
                    graph: &g_s1,
                    items: &items,
                    measure: &measure_cb,
                    sole_referrer: &|_, _| false,
                    zombie_free: &|_| true,
                    program_bytes: 2_000_000,
                    sizes: &sizes_s1,
                    allow_std_post_repr: true,
                    profile: Some(crate::opts::Profile::ReleaseSpeed),
                    call_retargets: None,
                    fat_str: false,
                },
                true,
                Some(subset.clone()),
            )
            .run_with_opts(&mut funcs_s2, &mut meta_s2, 1, None, false, None, false);

            assert_eq!(out_multi.stats.applied, out_single.stats.applied);
            assert_eq!(funcs_s1, funcs_s2);
        }
    }

    #[test]
    fn speed_first_non_wave_incremental_replay_bails_when_budget_crosses_min_rejected() {
        use crate::lower::js::host::ItemEntry;
        use crate::opt::inline::{run_with_shared_interns_filtered_opts, InlineRunOpts};
        use mires_object::jir::semantic::InlineHint;

        let header = make_header("speed_first_non_wave_replay");
        let j = |s: &str| JsName::new(s.to_owned());

        let mut interns = make_i32_interns();
        let mut leaf = make_leaf(7001, 1);
        leaf.sig.abi.inline = InlineHint::Never;
        let caller_a = make_caller(&mut interns, 7002, &[(7001, "leaf_fn")]);
        let caller_b = make_caller(&mut interns, 7003, &[(7001, "leaf_fn")]);

        let mk_entry = |name: &str| ItemEntry {
            name: name.to_owned(),
            params: Some(1),
            standard: None,
            arguments: vec![I32],
            result: Some(I32),
            caller_location: false,
            caller_location_def: None,
            is_core: false,
            is_zst_closure_receiver: false,
        };
        let mut items = ItemIndex::new();
        items.insert(make_item(7001), mk_entry("leaf_fn"));
        items.insert(make_item(7002), mk_entry("work_caller_a"));
        items.insert(make_item(7003), mk_entry("work_caller_b"));

        let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
        funcs.insert(
            j("leaf_fn"),
            Ok(leaf.into_verified::<PreAbi>(&interns.types).expect("leaf")),
        );
        funcs.insert(
            j("work_caller_a"),
            Ok(caller_a
                .into_verified::<PreAbi>(&interns.types)
                .expect("caller_a")),
        );
        funcs.insert(
            j("work_caller_b"),
            Ok(caller_b
                .into_verified::<PreAbi>(&interns.types)
                .expect("caller_b")),
        );
        let sizes: BTreeMap<JsName, u64> = funcs.keys().map(|k| (k.clone(), 40)).collect();
        let im: BTreeMap<JsName, &Interns> = funcs.keys().map(|k| (k.clone(), &interns)).collect();
        let graph = callgraph::build(&funcs, &im);

        fn make_meta<'a>(
            funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
            ins: &'a Interns,
            header: &'a Header,
        ) -> BTreeMap<JsName, Metadata<'a>> {
            funcs
                .keys()
                .map(|n| {
                    (
                        n.clone(),
                        Metadata {
                            universe: ins,
                            interns: Cow::Borrowed(ins),
                            origins: None,
                            header: Some(header),
                            summary: None,
                        },
                    )
                })
                .collect()
        }
        let measure_cb =
            |_: &JsName, _: &VerifiedFunc<PreAbi>, _: &Metadata<'_>| Some((40u64, BTreeSet::new()));

        // Simulate a `SpeedFirst` (`!use_waves`, `budget >= SPEED_BUDGET_FLOOR = 24_576`) trace
        // that hit program budget in `prev` with `final_growth = 25_000` and a rejected `keep_set`
        // site needing `min_rejected = 28_000`.
        let prev_trace = InlineBudgetTrace {
            used_waves: false,
            hit_program_budget: true,
            final_growth: 25_000,
            max_accepted_budget_after: 25_000,
            min_rejected_budget_after: 28_000,
            ..InlineBudgetTrace::default()
        };

        // Verify BOTH multi-SCC (`run_inline_dag_incremental`) and singleton-SCC fast paths.
        for (label, work_set) in [
            (
                "multi_scc",
                BTreeSet::from([j("work_caller_a"), j("work_caller_b")]),
            ),
            ("singleton_scc", BTreeSet::from([j("work_caller_a")])),
        ] {
            // 1. Growing budget to `30_000` (`program_bytes = 60_000`, `>= min_rejected = 28_000`)
            //    MUST fail closed even though `final_growth (25_000) <= 30_000` and `work_growth == 0`!
            let mut funcs_grow = funcs.clone();
            let mut meta_grow = make_meta(&funcs_grow, &interns, &header);
            let out_grow = run_with_shared_interns_filtered_opts(
                &mut funcs_grow,
                &mut meta_grow,
                InlineConfig {
                    graph: &graph,
                    items: &items,
                    measure: &measure_cb,
                    sole_referrer: &|_, _| false,
                    zombie_free: &|_| true,
                    // SpeedFirst budget = max(program_bytes / 2, 24_576) -> 60_000 / 2 = 30_000.
                    program_bytes: 60_000,
                    sizes: &sizes,
                    allow_std_post_repr: true,
                    profile: Some(crate::opts::Profile::ReleaseSpeed),
                    call_retargets: None,
                    fat_str: false,
                },
                InlineRunOpts {
                    eligible_callers: Some(work_set.clone()),
                    dirty_work_set: None,
                    read_only_post_sizes: None,
                    read_only_callees: None,
                    read_only_pre_shapes: None,
                    prev_item_levels: None,
                    record_budget_trace: false,
                    incremental_budget: Some(InlineIncrementalBudget {
                        prev_trace: &prev_trace,
                        prev_work_growth: 0,
                        same_partition_scope: true,
                    }),
                    record_pre_mutation: false,
                },
            );
            let outcome_grow = out_grow.incremental_outcome.expect("incremental outcome");
            assert!(
                !outcome_grow.verified_exact,
                "{label}: SpeedFirst !use_waves replay must fail closed when budget crosses min_rejected_budget_after: {outcome_grow:?}"
            );
            assert_eq!(
                outcome_grow.fail_reason,
                Some(BudgetReplayFail::NonWaveWorkGrowth),
                "{label}: expected NonWaveWorkGrowth"
            );

            // 2. Staying strictly inside `[max_accepted (25_000), min_rejected (28_000))` at
            //    budget `26_000` (`program_bytes = 52_000`) with 0 work growth succeeds cleanly.
            let mut funcs_ok = funcs.clone();
            let mut meta_ok = make_meta(&funcs_ok, &interns, &header);
            let out_ok = run_with_shared_interns_filtered_opts(
                &mut funcs_ok,
                &mut meta_ok,
                InlineConfig {
                    graph: &graph,
                    items: &items,
                    measure: &measure_cb,
                    sole_referrer: &|_, _| false,
                    zombie_free: &|_| true,
                    // SpeedFirst budget = 52_000 / 2 = 26_000 in [25_000, 28_000).
                    program_bytes: 52_000,
                    sizes: &sizes,
                    allow_std_post_repr: true,
                    profile: Some(crate::opts::Profile::ReleaseSpeed),
                    call_retargets: None,
                    fat_str: false,
                },
                InlineRunOpts {
                    eligible_callers: Some(work_set),
                    dirty_work_set: None,
                    read_only_post_sizes: None,
                    read_only_callees: None,
                    read_only_pre_shapes: None,
                    prev_item_levels: None,
                    record_budget_trace: false,
                    incremental_budget: Some(InlineIncrementalBudget {
                        prev_trace: &prev_trace,
                        prev_work_growth: 0,
                        same_partition_scope: true,
                    }),
                    record_pre_mutation: false,
                },
            );
            let outcome_ok = out_ok.incremental_outcome.expect("incremental outcome");
            assert!(
                outcome_ok.verified_exact,
                "{label}: SpeedFirst !use_waves replay inside [25_000, 28_000) with 0 work growth should succeed: {outcome_ok:?}"
            );
        }
    }
}
