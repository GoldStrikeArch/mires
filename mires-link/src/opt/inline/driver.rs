//! Dynamic ready-queue DAG scheduling, metadata pooling, and whole-program inlining orchestration.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet};
use std::sync::{Arc, Condvar, Mutex};

use mires_object::index_vec::IndexVec;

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
use super::sites::{in_same_scc, SiteCollector};
use super::worker::CallerWorker;
use super::{
    caller_probe_budget, InlineConfig, InlineDecline, InlineStats, Site,
    IMPORTED_PREINLINE_LEAF_MAX_BYTES, IMPORTED_PREINLINE_MAX_BYTES_SIZE,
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
    was_modified: bool,
    modified: Option<ModifiedSnapshot<'m>>,
    mutual_inlined: Vec<JsName>,
}

struct MemberOutcome<'m> {
    node_i: usize,
    work_res: CallerWorkResult<'m>,
    worker_delta: Option<Arc<InternsDelta>>,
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
    funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    metadata: &'a BTreeMap<JsName, Metadata<'m>>,
    universe_overrides: &'a BTreeMap<InternsKey<'m>, &'w Interns>,
    dag: &'a InlineDag<'m>,
    scratch_pool: &'a UniverseScratchPool<'m>,
    graph_cache: &'a SameUnivGraphCache<'m>,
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
    pub(super) callers_of: BTreeMap<JsName, Vec<JsName>>,
    /// Callers whose edge to a large shared callee was speculatively omitted from the dependency
    /// DAG; re-queued into `fixup_callers` if that callee ever shrinks below the qualifying
    /// footprint.
    pub(super) deferred_callers_of: BTreeMap<JsName, Vec<JsName>>,
    pub(super) fixup_callers: BTreeSet<JsName>,
    pub(super) stats: InlineStats,
    pub(super) dce_workspace: crate::opt::dce::DceWorkspace,
}

impl<'a, 'm> InlineCx<'a, 'm> {
    pub(super) fn new(
        config: InlineConfig<'a>,
        share_interns: bool,
        eligible_callers: Option<BTreeSet<JsName>>,
    ) -> Self {
        // Run aggressive speed-first inlining only in the post-representation O pass for non-size
        // optimized profiles (`ReleaseSpeed`), keeping `ReleaseSize` on the compact size-first
        // `CostModel` (tight shared-callee cap, net <= 0 growth rule, small program budget) and
        // keeping pre-repr carrier analysis (`NativeVec`/`NativeMap`/`HostString`) clean.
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
        let mut callers_of: BTreeMap<JsName, Vec<JsName>> = BTreeMap::new();
        if eligible_callers.is_some() {
            for (caller, callees) in &config.graph.callees {
                for callee in callees {
                    callers_of
                        .entry(callee.clone())
                        .or_default()
                        .push(caller.clone());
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
            callers_of,
            deferred_callers_of: BTreeMap::new(),
            fixup_callers: BTreeSet::new(),
            stats: InlineStats::default(),
            dce_workspace: crate::opt::dce::DceWorkspace::default(),
        }
    }

    pub(super) fn collect_sites(
        &mut self,
        caller: &JsName,
        func: &Func,
        caller_metadata: &Metadata<'_>,
        lookup: SiteLookup<'_, '_>,
    ) -> Vec<Site> {
        let collector = SiteCollector {
            config: &self.config,
            policy: self.cost.policy,
            resolver: InternsResolver::Pool(&self.pool),
            recursive: &self.recursive,
            base_mutual_callees: &self.inlined_mutual_callees,
            local_mutual_callees: &[],
        };
        collector.collect_sites(
            caller,
            func,
            MetaRef::from_metadata(caller_metadata),
            lookup,
            Some(&mut self.stats),
        )
    }

    pub(super) fn collect_sites_silent(
        &self,
        caller: &JsName,
        func: &Func,
        caller_metadata: &Metadata<'_>,
        lookup: SiteLookup<'_, '_>,
    ) -> Vec<Site> {
        let collector = SiteCollector {
            config: &self.config,
            policy: self.cost.policy,
            resolver: InternsResolver::Pool(&self.pool),
            recursive: &self.recursive,
            base_mutual_callees: &self.inlined_mutual_callees,
            local_mutual_callees: &[],
        };
        collector.collect_sites(
            caller,
            func,
            MetaRef::from_metadata(caller_metadata),
            lookup,
            None,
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
        metadata: &BTreeMap<JsName, Metadata<'_>>,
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
        let caller_requires_bytes = self.config.allow_std_post_repr
            && !self.config.fat_str
            && crate::analysis::host_str_region::func_locally_requires_bytes(func, caller_interns);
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
                    caller_requires_bytes,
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
                    caller_requires_bytes,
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
                let is_hard = self.sizes.get(callee).is_none_or(|&b| b <= defer_margin)
                    || is_sole
                    || trivial_pure_leaf(callee_func)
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

    /// Builds the inlining dependency DAG over only genuinely inlinable call edges, breaking fake
    /// SCCs and sequential chains caused by indirect calls, drop glue, non-inlinable standard ops,
    /// and large shared callees.
    fn build_inline_dag(
        &mut self,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        metadata: &BTreeMap<JsName, Metadata<'m>>,
    ) -> InlineDag<'m> {
        let nodes: Vec<JsName> = self
            .config
            .graph
            .sccs
            .iter()
            .flat_map(|scc| scc.iter().cloned())
            .collect();
        if nodes.is_empty() {
            return InlineDag {
                nodes,
                hard_edges: Vec::new(),
                sccs: Vec::new(),
                scc_of: Vec::new(),
                scc_deps: Vec::new(),
                dependents: Vec::new(),
                node_ext_consumers: Vec::new(),
                scc_priority: Vec::new(),
                scc_universe: Vec::new(),
            };
        }
        let node_idx: HashMap<&str, usize> = nodes
            .iter()
            .enumerate()
            .map(|(i, name)| (name.as_str(), i))
            .collect();
        let mut hard_edges: Vec<Vec<usize>> = Vec::with_capacity(nodes.len());
        for caller in &nodes {
            hard_edges
                .push(self.collect_inline_dep_edges(caller, &nodes, &node_idx, funcs, metadata));
        }
        let sccs =
            crate::analysis::graph::tarjan_scc(nodes.len(), |i| hard_edges[i].iter().copied());
        let mut scc_of = vec![0usize; nodes.len()];
        for (scc_idx, members) in sccs.iter().enumerate() {
            for &node_i in members {
                scc_of[node_i] = scc_idx;
            }
        }
        let mut scc_deps: Vec<Vec<usize>> = vec![Vec::new(); sccs.len()];
        let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); sccs.len()];
        let mut node_ext_consumers = vec![0usize; nodes.len()];
        let mut scc_priority: Vec<(usize, usize, std::cmp::Reverse<usize>)> =
            Vec::with_capacity(sccs.len());
        let mut scc_universe: Vec<Option<InternsKey<'m>>> = Vec::with_capacity(sccs.len());
        for (scc_idx, members) in sccs.iter().enumerate() {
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
                        if seen_ext_callees.insert(callee_i) {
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
        InlineDag {
            nodes,
            hard_edges,
            sccs,
            scc_of,
            scc_deps,
            dependents,
            node_ext_consumers,
            scc_priority,
            scc_universe,
        }
    }

    pub(super) fn run_caller_fixup(
        &mut self,
        caller: &JsName,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        metadata: &mut BTreeMap<JsName, Metadata<'m>>,
    ) {
        if self.inlined_mutual_callees.contains(caller)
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
        if sites.is_empty() {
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
        mut self,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        metadata: &mut BTreeMap<JsName, Metadata<'m>>,
        workers: usize,
    ) -> (InlineStats, BTreeMap<usize, Arc<Interns>>) {
        let total_nodes: usize = self.config.graph.sccs.iter().map(Vec::len).sum();
        if total_nodes == 1 {
            if let Some(only) = self
                .config
                .graph
                .sccs
                .iter()
                .find_map(|scc| scc.first())
                .cloned()
            {
                self.run_caller_sequential(&only, funcs, metadata);
            }
        } else if total_nodes > 1 {
            let dag = crate::profile::time("inline.build_dag", || {
                self.build_inline_dag(funcs, metadata)
            });
            self.expand_eligible_for_imported_preinline(&dag, funcs, metadata);
            self.run_inline_dag(&dag, funcs, metadata, workers.max(1));
            // Soundness fixup for the rare case where a deferred >2 KB shared callee shrank below
            // the qualifying footprint and was omitted from the dependency DAG.
            for _ in 0..2 {
                if self.fixup_callers.is_empty() {
                    break;
                }
                let batch: Vec<JsName> = std::mem::take(&mut self.fixup_callers)
                    .into_iter()
                    .collect();
                for caller in &batch {
                    self.run_caller_fixup(caller, funcs, metadata);
                }
            }
        }
        let mut shared_interns: BTreeMap<usize, Arc<Interns>> = BTreeMap::new();
        if self.share_interns {
            for uk in self.committed_universes {
                if let Some(mut interns) = self.pool.finalize_universe(uk) {
                    interns.types.compact_base();
                    shared_interns.insert(uk.as_usize(), Arc::new(interns));
                }
            }
        } else if !self.committed_universes.is_empty() {
            let mut finalized: BTreeMap<InternsKey<'m>, Interns> = BTreeMap::new();
            for uk in self.committed_universes {
                if let Some(mut interns) = self.pool.finalize_universe(uk) {
                    interns.types.compact_base();
                    finalized.insert(uk, interns);
                }
            }
            for (caller, uk) in self.pool_updated_callers {
                if let (Some(meta), Some(interns)) = (metadata.get_mut(&caller), finalized.get(&uk))
                {
                    meta.interns = Cow::Owned(interns.clone());
                }
            }
        }
        self.stats.hit_program_budget |= self.cost.growth >= self.cost.budget as i64;
        (self.stats, shared_interns)
    }

    /// In filtered mode (`active_eligible = Some(own_set)`, e.g. ThinLTO Stage 2 partitions),
    /// expands `active_eligible` to also pre-inline tiny leaf/closure/`#[inline]` callees into
    /// compact imported dependencies (`<= 1,536 B` in `SpeedFirst`, `<= 1,024 B` in `SizeFirst`)
    /// bottom-up before their owned callers size or inline them (e.g. `RangeBounds::contains`
    /// folding `impl_64_le`, `slice::iter::find` folding its predicate closure, or
    /// `slice::binary_search_by` folding `partition_point`'s closure).
    fn expand_eligible_for_imported_preinline(
        &mut self,
        dag: &InlineDag<'m>,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        metadata: &BTreeMap<JsName, Metadata<'m>>,
    ) {
        let Some(eligible) = self.active_eligible.as_mut() else {
            return;
        };
        if eligible.is_empty() || dag.sccs.is_empty() {
            return;
        }
        // Mark every SCC transitively depended on by at least one originally-eligible caller.
        let mut needed_scc = vec![false; dag.sccs.len()];
        let mut work: Vec<usize> = Vec::new();
        for (scc_idx, members) in dag.sccs.iter().enumerate() {
            if members
                .iter()
                .any(|&node_i| eligible.contains(&dag.nodes[node_i]))
            {
                needed_scc[scc_idx] = true;
                work.push(scc_idx);
            }
        }
        while let Some(scc_idx) = work.pop() {
            for &dep_scc in &dag.scc_deps[scc_idx] {
                if !needed_scc[dep_scc] {
                    needed_scc[dep_scc] = true;
                    work.push(dep_scc);
                }
            }
        }

        let max_caller_bytes = if self.cost.is_speed() {
            IMPORTED_PREINLINE_MAX_BYTES_SPEED
        } else {
            IMPORTED_PREINLINE_MAX_BYTES_SIZE
        };
        let mut preinlined = vec![false; dag.nodes.len()];
        // Walk Tarjan condensation SCCs bottom-up (`0..dag.sccs.len()`, callees before callers).
        for (scc_idx, members) in dag.sccs.iter().enumerate() {
            if !needed_scc[scc_idx] || members.len() > 1 {
                continue;
            }
            let node_i = members[0];
            let caller = &dag.nodes[node_i];
            if eligible.contains(caller)
                || self.recursive.contains(caller)
                || dag.hard_edges[node_i].is_empty()
            {
                continue;
            }
            let caller_bytes = self.sizes.get(caller).copied().unwrap_or(u64::MAX);
            if caller_bytes > max_caller_bytes {
                continue;
            }
            let has_compact_callee = dag.hard_edges[node_i].iter().any(|&callee_i| {
                if preinlined[callee_i] {
                    return true;
                }
                let callee = &dag.nodes[callee_i];
                let callee_bytes = self.sizes.get(callee).copied().unwrap_or(u64::MAX);
                let (Some(Ok(cf)), Some(cm)) = (funcs.get(callee), metadata.get(callee)) else {
                    return false;
                };
                let callee_types = &self.pool.interns_of(cm).types;
                if callee_bytes <= IMPORTED_PREINLINE_LEAF_MAX_BYTES {
                    return callee_is_inline_leaf(cf)
                        || cf.sig.abi.inline.wants_inline()
                        || callee_is_closure(cf, callee_types);
                }
                self.cost.is_speed()
                    && ((callee_bytes <= SPEED_SINGLE_LOOP_CLOSURE_HELPER_FOOTPRINT
                        && cf.sig.abi.inline.wants_inline()
                        && callee_loop_shape(cf).0 <= 1
                        && callee_takes_closure_param(cf, callee_types))
                        || (callee_bytes <= SPEED_EARLY_EXIT_SINGLE_LOOP_MAX_BYTES
                            && callee_is_inline_leaf(cf)
                            && callee_loop_shape(cf).0 <= 1))
            });
            if has_compact_callee {
                preinlined[node_i] = true;
                eligible.insert(caller.clone());
            }
        }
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
    ) {
        if dag.sccs.is_empty() {
            return;
        }
        if self.cost.policy == CostPolicy::SizeFirst
            || self.cost.budget < SIZE_WAVE_BUDGET_THRESHOLD
        {
            self.run_inline_dag_waves(dag, funcs, metadata, workers);
        } else {
            self.run_inline_dag_full(dag, funcs, metadata, workers);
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
    ) {
        let mut levels: Vec<Vec<usize>> = Vec::new();
        let mut scc_level = vec![0usize; dag.sccs.len()];
        for scc_idx in 0..dag.sccs.len() {
            let lvl = dag.scc_deps[scc_idx]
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
            scc_level[scc_idx] = lvl;
            if lvl == levels.len() {
                levels.push(Vec::new());
            }
            levels[lvl].push(scc_idx);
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

        for level in &levels {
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
            for chunk in active_sccs.chunks(SIZE_WAVE_CHUNK) {
                if chunk.len() == 1 {
                    let scc_idx = chunk[0];
                    for &node_i in &dag.sccs[scc_idx] {
                        self.run_caller_sequential(&dag.nodes[node_i], funcs, metadata);
                    }
                    self.evict_stale_wave_graphs(&graph_cache);
                    continue;
                }
                let mut wave_outcomes = crate::profile::time("inline.dag_exec", || {
                    self.execute_wave_chunk(chunk, dag, funcs, metadata, workers, &caches)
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
                                    self.run_caller_sequential(&dag.nodes[node_i], funcs, metadata);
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
                self.evict_stale_wave_graphs(&graph_cache);
            }
        }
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
            funcs,
            metadata,
            universe_overrides: &universe_overrides,
            dag,
            scratch_pool: caches.scratch_pool,
            graph_cache: caches.graph_cache,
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
        let mut scc_outcomes = crate::profile::time("inline.dag_exec", || {
            let mut ready = UniverseReadyQueue::default();
            let mut remaining_deps = Vec::with_capacity(dag.sccs.len());
            for (scc_idx, deps) in dag.scc_deps.iter().enumerate() {
                remaining_deps.push(deps.len());
                if deps.is_empty() {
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
                unfinished_sccs: dag.sccs.len(),
            });
            let cvar = Condvar::new();
            let worker_count = workers.min(dag.sccs.len()).max(1);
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
                funcs: &*funcs,
                metadata: &*metadata,
                universe_overrides: &empty_overrides,
                dag,
                scratch_pool: &scratch_pool,
                graph_cache: &graph_cache,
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
                let outcome = scc_outcomes[scc_idx]
                    .take()
                    .expect("every DAG SCC produced an outcome");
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
            let mut work_res = member.work_res;
            if work_res.max_rejected_budget_delta > 0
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
            self.commit_caller_result(caller, work_res, funcs, metadata);
        }
        if let Some(start_pos) = fallback_from {
            for &node_i in &dag.sccs[scc_idx][start_pos..] {
                self.run_caller_sequential(&dag.nodes[node_i], funcs, metadata);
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
        if sites.is_empty() {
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
        let mut worker = CallerWorker {
            config: &self.config,
            sizes: &self.sizes,
            committed_universes: &self.committed_universes,
            recursive: &self.recursive,
            base_mutual_callees: &self.inlined_mutual_callees,
            cost: CostModel {
                policy: self.cost.policy,
                budget: self.cost.budget,
                growth: self.cost.growth,
                debug_func_filter: self.cost.debug_func_filter.clone(),
            },
            backend,
            stats: InlineStats::default(),
            mutual_inlined: Vec::new(),
            prepared_cache: HashMap::new(),
            multi_site_callees: HashSet::new(),
            dce_workspace: &mut self.dce_workspace,
        };
        let res = worker.process_caller(caller, func, current_metadata, sites, lookup);
        self.commit_caller_result(caller, res, funcs, metadata)
    }

    fn commit_caller_result(
        &mut self,
        caller: &JsName,
        res: CallerWorkResult<'m>,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        metadata: &mut BTreeMap<JsName, Metadata<'m>>,
    ) -> SeqCommitSummary {
        self.cost.growth += res.net_growth_charged;
        self.stats.merge(res.stats);
        let mutual_inlined = res.mutual_inlined;
        self.inlined_mutual_callees
            .extend(mutual_inlined.iter().cloned());
        if let Some(accepted) = res.accepted {
            let used_pool_interns = accepted.used_pool_interns;
            let bytes = accepted.bytes;
            if let Some(eligible) = self.active_eligible.as_mut() {
                if let Some(parents) = self.callers_of.get(caller) {
                    for parent in parents {
                        if !eligible.contains(parent) {
                            eligible.insert(parent.clone());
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
            if bytes <= shrink_threshold || trivial_pure_leaf(&accepted.func) {
                if let Some(parents) = self.deferred_callers_of.get(caller) {
                    for parent in parents {
                        if let Some(eligible) = self.active_eligible.as_mut() {
                            if !eligible.contains(parent) {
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
            let next_func = Ok(Arc::unwrap_or_clone(accepted.func));
            if let Some(slot) = funcs.get_mut(caller) {
                *slot = next_func;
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
            if dag.scc_of[callee_i] != scc_idx && seen.insert(callee_i) {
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
        any_dep_modified |= snap.was_modified;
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
        let eligible = shared
            .initial_eligible
            .is_none_or(|set| set.contains(caller))
            || any_dep_modified
            || any_member_modified;
        if !eligible || local_mutual.contains(caller) {
            if has_ext_consumers {
                node_snaps.push((
                    node_i,
                    CompletedSnapshot {
                        was_modified: false,
                        modified: None,
                        mutual_inlined: Vec::new(),
                    },
                ));
            }
            member_outcomes.push(MemberOutcome {
                node_i,
                work_res: empty_work_result(),
                worker_delta: None,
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
                        was_modified: false,
                        modified: None,
                        mutual_inlined: Vec::new(),
                    },
                ));
            }
            member_outcomes.push(MemberOutcome {
                node_i,
                work_res: empty_work_result(),
                worker_delta: None,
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
            collector.collect_sites(caller, func, orig_ref, lookup, Some(&mut collect_stats))
        };

        let (work_res, worker_delta) = if sites.is_empty() {
            let mut empty = empty_work_result();
            empty.stats = collect_stats;
            (empty, None)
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
            let mut worker = CallerWorker {
                config: shared.config,
                sizes: shared.sizes,
                committed_universes: empty_committed,
                recursive: shared.recursive,
                base_mutual_callees: &local_mutual,
                cost: CostModel {
                    policy: shared.policy,
                    budget: shared.budget,
                    growth: running_growth,
                    debug_func_filter: shared.debug_func_filter.clone(),
                },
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
            (res, delta_arc)
        };

        if let Some(peak) = work_res.peak_budget_checked_delta {
            let peak_from_base = (running_growth - shared.base_growth) + peak;
            scc_peak = Some(scc_peak.map_or(peak_from_base, |cur| cur.max(peak_from_base)));
        }
        running_growth += work_res.net_growth_charged;
        local_mutual.extend(work_res.mutual_inlined.iter().cloned());

        if let Some(acc) = &work_res.accepted {
            any_member_modified = true;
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
                            was_modified: true,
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
                    was_modified: false,
                    modified: None,
                    mutual_inlined: work_res.mutual_inlined.clone(),
                },
            ));
        }

        member_outcomes.push(MemberOutcome {
            node_i,
            work_res,
            worker_delta,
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
        let dag = cx.build_inline_dag(&funcs, &metadata);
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
}
