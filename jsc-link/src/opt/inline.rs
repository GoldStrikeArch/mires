//! The cost-guided inliner: the O group's body-splicing pass (phase 5, D6).
//!
//! Bottom-up over the callgraph's components (callees before callers), so a caller inlines the
//! already-optimized form of its callee. A call site is a candidate when it is a plain direct
//! call — [`RCallee::Direct`], [`CallSemantic::Ordinary`], no host payload, no `#[track_caller]`
//! site or callee (a `Location` substitution is not built; refusing is the sound reading of
//! "no inline without substitution") whose callee body the lane also built from a compatible
//! object. Provider metadata is imported transactionally, and one of the briefs' three
//! criteria holds: the call sits in a loop with a virtualizable argument or result
//! ([`candidates::variant_shape`] — the `next()`-in-a-loop shape whose `Some` return the escape
//! analysis then scalarizes), the caller is the callee's only live referrer, or the callee is at
//! most [`SHARED_CALLEE_FOOTPRINT`] compact bytes, because duplicating a shared body per site
//! can grow the compressed program even when the local minified count falls.
//!
//! Refused outright: a recursive callee ([`Callgraph::recursive`], which covers the caller's own
//! component), a registry-covered [`CallSemantic::Standard`] call (its registry lowering IS its
//! best form — such a call is not `Ordinary` and never matches), a coroutine body (detected by
//! its `ResumedAfter*` asserts), and a committed-carrier boundary: a callee carrying any
//! non-baseline value, or a site whose arguments or result do (labels agree only when both
//! sides are baseline).
//!
//! Budgets (D6, enforced as `cost.budget` declines, counted in [`InlineStats`]): the caller may
//! not exceed twice its size at group entry, a site may not grow the caller past its own size
//! plus the callee's, a size-criterion
//! site must not grow the measured caller/callee sum under allocated item names, and the ledger —
//! every accepted site pays at least [`MIN_SITE_CHARGE`] — may not pass the program budget (+0.5%
//! of the measured bytes, floored for small programs). The ledger is what holds the compressed-size
//! exit gates: on the idiomatic FingerprintJS port unbounded inlining shrank the minified bundle
//! while growing its brotli form past the gate, so the pass is deliberately stingy and records what
//! it declined. A declined site is reverted whole — no partial inline. Every applied site is
//! re-verified under its observed carriers; a verify failure reverts the site too.
//!
//! Everything is deterministic: components in the graph's order, sites processed back-to-front
//! within a caller, all maps `BTreeMap`.

use std::borrow::{Borrow, Cow};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::{Arc, OnceLock};

use crate::analysis::callgraph::Callgraph;
use crate::item::JsName;
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::origin::{CallerLocation, OriginId, SourceFactId};
use crate::jir::repr::{
    BlockTarget, CellId, Func, InvokeOp, Op, OpKind, PassResult, PreAbi, RAssertMessage, RBlock,
    RBlockId, RCallee, RTerm, ThrowingOpMut, ValueId, VerifiedFunc,
};
use crate::jir::semantic::{
    CallSemantic, ConstTree, DropGlue, GlobalReference, HostPayload, TypeId,
};
use crate::jir::types::{AdtKind, IntWidth, TypeKind, TypeTable};
use crate::lower::js::host::ItemIndex;

use rcgjs_object::index_vec::IndexVec;

use super::cfg::{collapse_forwarders, Cfg};
use super::{candidates, observed_carriers};

mod remap;
use remap::{InternsPool, PreImportedCallee};
pub(crate) use remap::{Metadata, UniverseKey};

/// The program growth ceiling, as a fraction denominator of the measured per-item byte sum.
///
/// The briefs' number is +0.5% of the *minified program*; the denominator here is the sum of
/// per-item measurements, which overestimates the bundle roughly 2x (per-item printing repeats
/// what minification shares). ponytail: 1/2000 (0.05% of the sum, ~0.1% of the bundle) is the
/// calibration that provably holds the idiomatic brotli gate's ~100-byte headroom — the phase-5
/// stop rule chooses the gate over deeper in-loop wins; W5g re-opens the trade with the Murmur
/// closure if it needs to.
const PROGRAM_BUDGET_DENOMINATOR: u64 = 2000;

/// A shared helper must fit within this compact declaration footprint before duplication.
const SHARED_CALLEE_FOOTPRINT: u64 = 96;
/// A `#[track_caller]` helper with an unused location parameter drops an argument at every site.
const TRACK_CALLER_SHARED_FOOTPRINT: u64 = 84;

/// The least program-ledger charge per accepted site bounds duplication even for local wins.
/// Compression can lose sharing when a body replaces repeated calls.
const MIN_SITE_CHARGE: i64 = 24;
const BUDGET_FLOOR: u64 = 384;

/// Speed-first (`js-profile=release-speed`) post-representation inlining thresholds tuned for V8
/// TurboFan (inline small hot helpers without creating giant functions that bail out of JIT).
const SPEED_SHARED_CALLEE_FOOTPRINT: u64 = 320;
const SPEED_TRACK_CALLER_SHARED_FOOTPRINT: u64 = 384;
const SPEED_LOOP_CALLEE_FOOTPRINT: u64 = 1_024;
const SPEED_INLINE_HINT_FOOTPRINT: u64 = 448;
const SPEED_INLINE_ALWAYS_FOOTPRINT: u64 = 640;
/// Hard caller size ceiling in size-first mode (`!speed`): keeps giant generated/parser functions
/// (e.g. 50+ KB `sqlparser` routines) from admitting hundreds of full-function inline probes while
/// leaving normal callers (<= 10 KB) with their full 2x headroom.
const SIZE_CALLER_CAP: u64 = 20_480;
/// Hard megafunction caller size ceiling under `ReleaseSpeed`: keeps hot callers (e.g. `long`'s
/// dispatch/arithmetic drivers) under V8 TurboFan's bytecode/register-spilling cliff while giving
/// hot parsers/scanners (`marked`, `diff`, `pulldown-cmark`) room to inline hot helpers.
const SPEED_CALLER_CAP: u64 = 20_480;
/// Modest extra ceiling reserved for hot-loop leaves and tiny leaves before hitting the hard wall.
const SPEED_HOT_LOOP_CALLER_CAP: u64 = 24_576;
/// Hard caller ceiling above which `ReleaseSpeed` small sole-caller helpers (`<= 512` B) no
/// longer bypass `SPEED_HOT_LOOP_CALLER_CAP`, preventing megafunctions from absorbing dozens of
/// cold helpers one probe at a time.
const SPEED_SMALL_SOLE_CALLER_CAP: u64 = 32_768;
/// Maximum footprint for a sole-caller (`call_count == 1`) leaf returning an indirect fixed-size
/// scalar array or small scalar struct/tuple whose inlining eliminates an aggregate call boundary
/// with ~zero net program growth.
const SPEED_REPR_SOLE_CALLEE_FOOTPRINT: u64 = 1_024;
/// Generous caller size ceiling (`128 KiB`) for representation-unlocking sole-caller leaves under
/// `ReleaseSpeed`, allowing unrolled large kernels to eliminate aggregate/BigInt-array call
/// boundaries while keeping pathological megafunctions bounded for V8 TurboFan.
const SPEED_REPR_SOLE_CALLER_CAP: u64 = 131_072;
/// Maximum JIR op count for a representation-unlocking sole-caller leaf.
const SPEED_REPR_SOLE_MAX_OPS: usize = 320;
/// Maximum fixed array length for a scalar-array return type eligible for representation-unlocking
/// sole-caller inlining (matching `i64_pair`'s pair-array ceiling).
const SPEED_REPR_SOLE_MAX_ARRAY_LEN: u64 = 256;
/// Maximum non-ZST field count for a small scalar struct/tuple return type.
const SPEED_REPR_SOLE_MAX_STRUCT_FIELDS: usize = 8;
/// Additional growth headroom allowed for `speed_tiny_exempt` leaves once a caller is already
/// past `SPEED_HOT_LOOP_CALLER_CAP`, keeping megafunctions bounded while still inlining tiny
/// leaves (e.g. `Vec::len`, `Ord::min`) into hot loops.
const SPEED_EXEMPT_GROWTH_CAP: u64 = 4_096;
const SPEED_BUDGET_FLOOR: u64 = 24_576;

/// Hard cap on full-function `measure_with_pool` (`lower_for_probe`) calls per giant caller.
/// Returns `None` (unbounded) for normal and large-hot callers (`< 512` blocks and `< 32_768` B)
/// so hot parsers/evaluators (`marked::tok_list`, scanners, algorithms) keep full v7 inlining
/// quality; truly giant parsers/dispatchers (`sqlparser` 50–60 KB routines) still get probe caps
/// to prevent quadratic probe cascades.
fn caller_probe_budget(blocks: usize, bytes: u64) -> Option<u32> {
    if blocks >= 1_024 || bytes >= 64_000 {
        Some(6)
    } else if blocks >= 768 || bytes >= 48_000 {
        Some(12)
    } else if blocks >= 512 || bytes >= 32_768 {
        Some(24)
    } else {
        None
    }
}

/// Why a candidate call site was not inlined.
///
/// Variants are ordered alphabetically by [`Self::as_code`] so `BTreeMap` iteration
/// matches `str` ordering (byte-identical JSON) and [`Borrow<str>`] satisfies its `Ord` contract.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum InlineDecline {
    AbiUnsupported,
    BodyUnavailable,
    CarrierBoundary,
    CarrierConversionUnsupported,
    CleanupInvalid,
    CoroutineUnsupported,
    CostNoOpportunity,
    CostRejected,
    CostUnavailable,
    ExceptionalControlFlow,
    HostBoundary,
    MetadataUnavailable,
    Never,
    ObjectIncompatible,
    OriginBudget,
    OriginInvalid,
    OriginUnavailable,
    RecursiveBudget,
    ReprRetarget,
    SemanticBoundary,
    SignatureInvalid,
    SourceInvalid,
    SpliceInvalid,
    StringInvalid,
    TrackCallerUnavailable,
    TypeBudget,
    TypeConflict,
    TypeOpaque,
    TypeUnavailable,
    Zombie,
}

impl InlineDecline {
    pub const fn as_code(self) -> &'static str {
        match self {
            Self::AbiUnsupported => "inline.abi-unsupported",
            Self::BodyUnavailable => "inline.body-unavailable",
            Self::CarrierBoundary => "inline.carrier-boundary",
            Self::CarrierConversionUnsupported => "inline.carrier-conversion-unsupported",
            Self::CleanupInvalid => "inline.cleanup-invalid",
            Self::CoroutineUnsupported => "inline.coroutine-unsupported",
            Self::CostNoOpportunity => "inline.cost-no-opportunity",
            Self::CostRejected => "inline.cost-rejected",
            Self::CostUnavailable => "inline.cost-unavailable",
            Self::ExceptionalControlFlow => "inline.exceptional-control-flow",
            Self::HostBoundary => "inline.host-boundary",
            Self::MetadataUnavailable => "inline.metadata-unavailable",
            Self::Never => "inline.never",
            Self::ObjectIncompatible => "inline.object-incompatible",
            Self::OriginBudget => "inline.origin-budget",
            Self::OriginInvalid => "inline.origin-invalid",
            Self::OriginUnavailable => "inline.origin-unavailable",
            Self::RecursiveBudget => "inline.recursive-budget",
            Self::ReprRetarget => "inline.repr-retarget",
            Self::SemanticBoundary => "inline.semantic-boundary",
            Self::SignatureInvalid => "inline.signature-invalid",
            Self::SourceInvalid => "inline.source-invalid",
            Self::SpliceInvalid => "inline.splice-invalid",
            Self::StringInvalid => "inline.string-invalid",
            Self::TrackCallerUnavailable => "inline.track-caller-unavailable",
            Self::TypeBudget => "inline.type-budget",
            Self::TypeConflict => "inline.type-conflict",
            Self::TypeOpaque => "inline.type-opaque",
            Self::TypeUnavailable => "inline.type-unavailable",
            Self::Zombie => "inline.zombie",
        }
    }
}

impl Borrow<str> for InlineDecline {
    fn borrow(&self) -> &str {
        self.as_code()
    }
}

impl Hash for InlineDecline {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_code().hash(state);
    }
}

/// What the pass did, for the sidecar's `inline` block and the driver's accounting.
#[derive(Clone, Debug, Default)]
pub struct InlineStats {
    /// Call sites inlined.
    pub applied: u32,
    /// Accepted sites whose provider has a different object universe.
    pub cross_object_applied: u32,
    /// Candidate sites refused by a budget: the `cost.budget` declines.
    pub declined_budget: u32,
    /// Candidate refusals, including metadata, semantic, verification, and cost boundaries.
    pub declined: BTreeMap<InlineDecline, u32>,
    /// The summed entry bytes of every caller that took at least one inline.
    pub bytes_before: u64,
    /// The summed final bytes of those same callers.
    pub bytes_after: u64,
    /// Witnesses recorded, and the ones whose independent check failed (each failure reverted
    /// its site).
    pub witnesses_recorded: u32,
    pub witnesses_failed: u32,
    /// The callers that changed.
    pub items: BTreeSet<JsName>,
    /// Modified callers that either inlined a non-leaf callee (possibly introducing new direct
    /// call sites) or shrank (possibly unlocking cap headroom) and should be revisited in a
    /// follow-up round.
    pub recheck_next_round: BTreeSet<JsName>,
    /// Whether any site or caller hit the whole-program growth budget during this run.
    pub hit_program_budget: bool,
    /// Fresh `(compact_bytes, refs)` measurements for every modified caller, returned so `o_group`
    /// can update its cache directly without re-measuring already-measured callers.
    pub(crate) measurements: BTreeMap<JsName, (u64, BTreeSet<JsName>)>,
}

impl InlineStats {
    fn decline(&mut self, reason: InlineDecline) {
        *self.declined.entry(reason).or_default() += 1;
    }

    fn merge(&mut self, other: Self) {
        self.applied += other.applied;
        self.cross_object_applied += other.cross_object_applied;
        self.declined_budget += other.declined_budget;
        for (reason, count) in other.declined {
            *self.declined.entry(reason).or_default() += count;
        }
        self.bytes_before += other.bytes_before;
        self.bytes_after += other.bytes_after;
        self.witnesses_recorded += other.witnesses_recorded;
        self.witnesses_failed += other.witnesses_failed;
        self.items.extend(other.items);
        self.recheck_next_round.extend(other.recheck_next_round);
        self.hit_program_budget |= other.hit_program_budget;
        self.measurements.extend(other.measurements);
    }

    pub fn declines_json(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::from("{");
        for (index, (reason, count)) in self.declined.iter().enumerate() {
            if index != 0 {
                out.push(',');
            }
            crate::lane_report::push_string(&mut out, reason.as_code());
            let _ = write!(out, ":{count}");
        }
        out.push('}');
        out
    }
}

/// One candidate call site, located before any splice moves it.
struct Site {
    block: RBlockId,
    op: usize,
    callee: JsName,
    has_track_caller: bool,
    host_boundary: bool,
}

enum SpeedBatchOutcome {
    Committed,
    CapOverflow,
    Failed,
}

struct SameCalleeBatchCx<'a> {
    processed: &'a mut [bool],
    failed_callees: &'a mut BTreeSet<JsName>,
    pre_blocked_blocks: &'a BTreeSet<RBlockId>,
}

struct SiteCapQuery<'a> {
    callee_func: &'a Func,
    callee_bytes: u64,
    is_sole: bool,
    in_loop: bool,
    has_track_caller: bool,
    trivial_leaf: bool,
    repr_sole_exempt: bool,
}

/// Protects candidate native map/set/iterator methods and drop glues from being inlined before
/// Phase B1 (`plan::native_types::plan_and_commit`), keeping collection call boundaries intact.
fn is_pre_repr_protected_map_callee(
    callee: &JsName,
    callee_func: &Func,
    callee_interns: &Interns,
) -> bool {
    use rcgjs_object::jir::types::{BoundaryKind, RepresentationCandidate};

    let table = &callee_interns.types;
    let is_candidate_desc = |ty: TypeId| -> Option<u64> {
        let mut target = ty;
        if let Some(d) = table.get(table.peeled(ty)) {
            if let TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } =
                d.kind
            {
                target = pointee;
            }
        }
        // Check unpeeled first for `#[repr(transparent)]` `HostHashMap`.
        let desc = table
            .get(target)
            .filter(|d| d.boundary_kind() == BoundaryKind::HostHashMap)
            .or_else(|| table.get(table.peeled(target)))?;
        let is_map_or_iter = matches!(desc.candidate(), RepresentationCandidate::BTreeMap)
            || matches!(
                desc.boundary_kind(),
                BoundaryKind::StdHashMap | BoundaryKind::StdHashSet | BoundaryKind::HostHashMap
            );
        if !is_map_or_iter {
            return None;
        }
        match &desc.kind {
            TypeKind::Adt { def, .. } => Some(def.crate_id),
            _ => None,
        }
    };

    if callee.as_str().starts_with("core$ptr$drop_glue$") {
        return callee_func
            .sig
            .arguments
            .first()
            .and_then(|&arg_ty| is_candidate_desc(arg_ty))
            .is_some();
    }

    let callee_crate = callee_func.item.definition.crate_id;
    let recv_match = callee_func
        .sig
        .arguments
        .first()
        .and_then(|&arg_ty| is_candidate_desc(arg_ty))
        .is_some_and(|cid| cid == callee_crate);
    let ret_match =
        is_candidate_desc(callee_func.sig.result).is_some_and(|cid| cid == callee_crate);
    recv_match || ret_match
}

/// Whether a callee qualifies for the `ReleaseSpeed` cap- and budget-exempt tiny-leaf fast path.
fn is_speed_tiny_exempt(callee_func: &Func, callee_bytes: u64, trivial_leaf: bool) -> bool {
    trivial_leaf
        || (callee_is_inline_leaf(callee_func)
            && (callee_bytes <= 120
                || (callee_func.blocks.len() <= 2
                    && callee_func
                        .blocks
                        .iter()
                        .map(|b| b.op_count())
                        .sum::<usize>()
                        <= 8
                    && callee_bytes <= 256)))
}

/// Whether `ty` (after peeling transparent wrappers) is a direct, non-ZST scalar leaf value
/// (integer, float, bool, char, primitive enum, reference, or raw pointer).
fn is_scalar_leaf_ty(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    let Some(desc) = table.get(peeled) else {
        return false;
    };
    desc.layout.is_sized()
        && !desc.layout.is_zst()
        && !desc.js.is_indirect
        && (table.is_primitive_enum(peeled)
            || matches!(
                desc.kind,
                TypeKind::Integer { .. }
                    | TypeKind::Float(_)
                    | TypeKind::Bool
                    | TypeKind::Char
                    | TypeKind::Reference { .. }
                    | TypeKind::RawPointer { .. }
            ))
}

/// Whether `ty` (after peeling transparent wrappers) is an indirect fixed-size array `[T; N]` of
/// direct scalar elements within [`SPEED_REPR_SOLE_MAX_ARRAY_LEN`].
fn is_fixed_scalar_array_ty(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    let Some(desc) = table.get(peeled) else {
        return false;
    };
    desc.js.is_indirect
        && !desc.layout.needs_drop()
        && matches!(
            desc.kind,
            TypeKind::Array { element, length }
                if (1..=SPEED_REPR_SOLE_MAX_ARRAY_LEN).contains(&length)
                    && is_scalar_leaf_ty(table, element)
        )
}

/// Whether `ret_ty` is an indirect, non-Drop fixed-size scalar array `[T; N]` or small scalar
/// struct/tuple whose call boundary prevents scalarization / paired-`i64` array lowering.
fn returns_repr_unlocking_aggregate(table: &TypeTable, ret_ty: TypeId) -> bool {
    let peeled = table.peeled(ret_ty);
    let Some(desc) = table.get(peeled) else {
        return false;
    };
    if !desc.js.is_indirect || desc.layout.is_zst() || desc.layout.needs_drop() {
        return false;
    }
    let field_ok = |ty: TypeId| is_scalar_leaf_ty(table, ty) || is_fixed_scalar_array_ty(table, ty);
    match &desc.kind {
        TypeKind::Array { element, length } => {
            (1..=SPEED_REPR_SOLE_MAX_ARRAY_LEN).contains(length)
                && is_scalar_leaf_ty(table, *element)
        }
        TypeKind::Tuple(elems) => {
            let mut live = 0usize;
            for &elem in elems {
                if table.is_zst(elem) {
                    continue;
                }
                live += 1;
                if live > SPEED_REPR_SOLE_MAX_STRUCT_FIELDS || !field_ok(elem) {
                    return false;
                }
            }
            live >= 1
        }
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => {
            let mut live = 0usize;
            for field in fields {
                if table.is_zst(field.ty) {
                    continue;
                }
                live += 1;
                if live > SPEED_REPR_SOLE_MAX_STRUCT_FIELDS || !field_ok(field.ty) {
                    return false;
                }
            }
            live >= 1
        }
        _ => false,
    }
}

/// Whether `callee_func` is a small sole-caller candidate returning an indirect scalar array or
/// small scalar struct/tuple whose inlining unlocks downstream representation lowering.
fn is_repr_unlocking_sole_leaf(callee_func: &Func, table: &TypeTable) -> bool {
    callee_func
        .blocks
        .iter()
        .map(RBlock::op_count)
        .sum::<usize>()
        <= SPEED_REPR_SOLE_MAX_OPS
        && returns_repr_unlocking_aggregate(table, callee_func.sig.result)
}

type Measurement = (u64, BTreeSet<JsName>);

/// Cached `RCGJS_O_DEBUG_FUNC` filter, read once per process.
fn debug_func_filter() -> Option<&'static str> {
    static FILTER: OnceLock<Option<String>> = OnceLock::new();
    FILTER
        .get_or_init(|| std::env::var("RCGJS_O_DEBUG_FUNC").ok())
        .as_deref()
}

/// Cost measurement callback used by [`InlineConfig`].
pub(crate) type MeasureFn<'a> =
    &'a (dyn Fn(&JsName, &VerifiedFunc<PreAbi>, &Metadata<'_>) -> Option<Measurement> + Sync);

/// Inputs and policy configuration for one run of the cost-guided inliner.
pub(crate) struct InlineConfig<'a> {
    pub graph: &'a Callgraph,
    pub items: &'a ItemIndex,
    pub measure: MeasureFn<'a>,
    pub sole_referrer: &'a (dyn Fn(&JsName, &JsName) -> bool + Sync),
    pub zombie_free: &'a (dyn Fn(&JsName) -> bool + Sync),
    pub program_bytes: u64,
    pub sizes: &'a BTreeMap<JsName, u64>,
    pub allow_std_post_repr: bool,
    pub profile: Option<crate::opts::Profile>,
    pub call_retargets: Option<&'a BTreeMap<JsName, crate::lower::CallRetargets>>,
    pub fat_str: bool,
    pub str_repr: crate::opts::StrRepr,
}

/// Runs the inliner over every `Ok` func in place using `config`.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "convenience entry point used by unit tests; o_group calls run_with_shared_interns"
    )
)]
pub(crate) fn run_with_config(
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    metadata: &mut BTreeMap<JsName, Metadata<'_>>,
    config: InlineConfig<'_>,
) -> InlineStats {
    InlineCx::new(config, false, None).run(funcs, metadata).0
}

/// Runs the inliner over every `Ok` func in place, returning one shared `Arc<Interns>` per
/// modified caller universe pointer instead of duplicating `Interns` per caller.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "convenience entry point; o_group calls run_with_shared_interns_filtered"
    )
)]
pub(crate) fn run_with_shared_interns(
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    metadata: &mut BTreeMap<JsName, Metadata<'_>>,
    config: InlineConfig<'_>,
) -> (InlineStats, BTreeMap<usize, Arc<Interns>>) {
    InlineCx::new(config, true, None).run(funcs, metadata)
}

/// Runs the inliner over `Ok` funcs in place, restricting initial caller evaluation to
/// `eligible_callers` when `Some` (and dynamically propagating eligibility upward to callers of
/// any function modified during this round).
pub(crate) fn run_with_shared_interns_filtered(
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    metadata: &mut BTreeMap<JsName, Metadata<'_>>,
    config: InlineConfig<'_>,
    eligible_callers: Option<BTreeSet<JsName>>,
) -> (InlineStats, BTreeMap<usize, Arc<Interns>>) {
    InlineCx::new(config, true, eligible_callers).run(funcs, metadata)
}

/// Inlining cost policy: compact size-first vs TurboFan speed-first.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CostPolicy {
    SizeFirst,
    SpeedFirst,
}

impl CostPolicy {
    const fn is_speed(self) -> bool {
        matches!(self, Self::SpeedFirst)
    }
}

/// Budget and growth-ledger evaluator for candidate inline sites.
struct CostModel {
    policy: CostPolicy,
    budget: u64,
    /// Growth spent so far, signed: a site that shrinks its caller gives headroom back.
    growth: i64,
}

struct SiteCostInput<'a> {
    caller: &'a JsName,
    site: &'a Site,
    criterion: Criterion,
    is_sole: bool,
    caller_recursive: bool,
    in_loop: bool,
    limit: u64,
    bytes: u64,
    after: u64,
    callee_bytes: u64,
    removed: u64,
    trivial_leaf: bool,
    iterator_step: bool,
    repr_sole_exempt: bool,
    callee_func: &'a Func,
}

/// How an accepted inline affects the whole-program growth ledger and parallel-commit check.
///
/// The impossible `(charge_growth = false, used_budget_check = true)` combination is
/// unrepresentable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ChargeKind {
    /// Exempt from both growth-ledger accumulation and program-budget gating.
    Exempt,
    /// Accumulates into the growth ledger while bypassing the program-budget cap check.
    GrowthOnly(i64),
    /// Gated against the program-budget cap and accumulates into the growth ledger.
    BudgetChecked(i64),
}

/// Capability token issued by [`CostModel`] when a site or batch passes cost checks; must be
/// consumed by [`CostModel::commit`] when applying the inline.
#[must_use = "BudgetTicket must be committed to CostModel when accepting an inline"]
struct BudgetTicket {
    kind: ChargeKind,
}

impl CostModel {
    fn new(policy: CostPolicy, program_bytes: u64) -> Self {
        let budget = match policy {
            CostPolicy::SpeedFirst => (program_bytes / 2).max(SPEED_BUDGET_FLOOR),
            CostPolicy::SizeFirst => (program_bytes / PROGRAM_BUDGET_DENOMINATOR).max(BUDGET_FLOOR),
        };
        Self {
            policy,
            budget,
            growth: 0,
        }
    }

    const fn is_speed(&self) -> bool {
        self.policy.is_speed()
    }

    fn caller_limit(&self, entry_bytes: u64) -> u64 {
        match self.policy {
            CostPolicy::SpeedFirst => entry_bytes.saturating_mul(2).clamp(4_096, SPEED_CALLER_CAP),
            CostPolicy::SizeFirst => entry_bytes.saturating_mul(2).min(SIZE_CALLER_CAP),
        }
    }

    fn evaluate_site(&self, input: &SiteCostInput<'_>) -> Result<BudgetTicket, InlineDecline> {
        let speed = self.is_speed();
        let delta = input.after as i64 - input.bytes as i64;
        let net = delta.saturating_sub(input.removed.min(i64::MAX as u64) as i64);
        let tiny_accessor_slack = if matches!(input.criterion, Criterion::SmallCallee)
            && input.callee_bytes <= 36
            && net > 0
            && net <= 2
        {
            net
        } else {
            0
        };
        let trivial_leaf_slack = if !input.site.host_boundary
            && input.trivial_leaf
            && matches!(
                input.criterion,
                Criterion::SmallCallee | Criterion::SoleCaller
            )
            && net > 0
            && net <= 16
        {
            net
        } else {
            0
        };
        let charge = if speed {
            net.max(0)
        } else if net <= 0 || trivial_leaf_slack > 0 {
            0
        } else if tiny_accessor_slack > 0 {
            tiny_accessor_slack
        } else {
            net.max(MIN_SITE_CHARGE)
        };
        if debug_func_filter().is_some_and(|filter| input.caller.as_str().contains(filter)) {
            eprintln!(
                "inline {:?} <- {:?}: {:?}, before={}, after={}, callee={}, delta={delta}, removed={}, net={net}, limit={}, growth={}, charge={charge}, budget={}",
                input.caller,
                input.site.callee,
                input.criterion,
                input.bytes,
                input.after,
                input.callee_bytes,
                input.removed,
                input.limit,
                self.growth,
                self.budget,
            );
        }
        // Only loop virtualization (or <=2B tiny accessors, or <=16B trivial pure leaves) may spend
        // temporary net growth in pre-representation mode. Post-representation speed mode permits
        // bounded growth for every qualifying criterion.
        let growth_allowed = speed
            || matches!(input.criterion, Criterion::LoopVirtualizable)
            || tiny_accessor_slack > 0
            || trivial_leaf_slack > 0;
        // A small loop helper may expose enough scalar replacement to repay a modest
        // pre-cleanup growth in the later per-item pipeline. Bound both the duplicated body
        // and that temporary growth; this is the iterator-state case, not a general license
        // to spend the whole-program compression budget.
        let bounded_loop_virtualization = matches!(input.criterion, Criterion::LoopVirtualizable)
            && input.iterator_step
            && input.callee_bytes <= 560
            && input.after <= input.bytes.saturating_add(360);
        // Under speed-first mode, never let earlier cold callees starve tiny leaf helpers
        // called inside loops (e.g., `Word::add` inside SHA-512's 80-round compression loop,
        // `Range::into_iter`, `Ord::min`, `Vec::len`, `Vec::index`, `compare$closure_1`).
        let callee_is_leaf = callee_is_inline_leaf(input.callee_func);
        let speed_tiny_exempt = speed
            && is_speed_tiny_exempt(input.callee_func, input.callee_bytes, input.trivial_leaf);
        let speed_hot_loop = speed
            && input.in_loop
            && callee_is_leaf
            && input.callee_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT;
        let speed_tiny_leaf = speed_tiny_exempt
            || (speed
                && callee_is_leaf
                && (input.callee_bytes <= 180
                    || ((input.callee_func.sig.abi.inline.wants_inline()
                        || input.site.has_track_caller)
                        && input.callee_bytes <= 384)));
        const SPEED_SOLE_RECURSIVE_FOOTPRINT: u64 = 1_024;
        let speed_sole_loop = speed
            && input.is_sole
            && ((input.in_loop && input.callee_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT)
                || (input.caller_recursive
                    && input.callee_bytes <= SPEED_SOLE_RECURSIVE_FOOTPRINT));
        let repr_sole_exempt = speed
            && input.repr_sole_exempt
            && input.is_sole
            && input.callee_bytes <= SPEED_REPR_SOLE_CALLEE_FOOTPRINT
            && input.bytes <= SPEED_REPR_SOLE_CALLER_CAP;
        let speed_budget_free =
            speed_hot_loop || speed_tiny_leaf || speed_sole_loop || repr_sole_exempt;
        // Inlining a `#[track_caller]` callee substitutes a `{filename,line,col}` literal
        // (~70-96 B pre-hoist) before `hoist_consts` shrinks it, and inlining a sole-caller,
        // loop-virtualizable, or tiny leaf helper into a large caller may add temporary
        // local-renaming / `try/catch` scaffolding before downstream cleanup.
        // Account for that pre-cleanup slack under `ReleaseSpeed`.
        let effective_callee_bytes = if speed_sole_loop || repr_sole_exempt {
            input.callee_bytes.saturating_add(256)
        } else if speed
            && (input.site.has_track_caller
                || input.is_sole
                || speed_tiny_leaf
                || matches!(input.criterion, Criterion::LoopVirtualizable))
        {
            input.callee_bytes.saturating_add(96)
        } else {
            input.callee_bytes
        };
        let small_sole_exempt = speed
            && input.is_sole
            && input.callee_bytes <= 512
            && input.bytes <= SPEED_SMALL_SOLE_CALLER_CAP;
        let size_limit = if speed_tiny_exempt || small_sole_exempt || repr_sole_exempt {
            input
                .limit
                .max(SPEED_HOT_LOOP_CALLER_CAP)
                .max(input.bytes.saturating_add(effective_callee_bytes))
        } else if speed_budget_free {
            input.limit.max(SPEED_HOT_LOOP_CALLER_CAP)
        } else if input.is_sole && net <= 0 {
            if speed {
                input.limit.max(SPEED_CALLER_CAP)
            } else {
                input.limit.max(16_384)
            }
        } else if speed && input.is_sole && input.callee_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT {
            input.limit.max(SPEED_CALLER_CAP)
        } else {
            input.limit
        };
        if input.after > size_limit
            || input.after > input.bytes.saturating_add(effective_callee_bytes)
            || (!bounded_loop_virtualization
                && !speed_budget_free
                && self.growth + charge > self.budget as i64)
            || (!growth_allowed && net > 0)
        {
            return Err(InlineDecline::CostRejected);
        }
        let kind = if bounded_loop_virtualization || speed_tiny_leaf {
            ChargeKind::Exempt
        } else if speed_budget_free {
            ChargeKind::GrowthOnly(charge)
        } else {
            ChargeKind::BudgetChecked(charge)
        };
        Ok(BudgetTicket { kind })
    }

    /// Evaluates a multi-site batch against the program budget and issues a [`BudgetTicket`] when
    /// accepted.
    fn try_batch_ticket(
        &self,
        charge: i64,
        exempt_growth: bool,
        budget_free: bool,
    ) -> Option<BudgetTicket> {
        debug_assert!(
            !exempt_growth || budget_free,
            "growth-exempt batches must also bypass the program budget check"
        );
        if !budget_free && self.growth + charge > self.budget as i64 {
            return None;
        }
        let kind = if exempt_growth {
            ChargeKind::Exempt
        } else if budget_free {
            ChargeKind::GrowthOnly(charge)
        } else {
            ChargeKind::BudgetChecked(charge)
        };
        Some(BudgetTicket { kind })
    }

    /// Consumes a [`BudgetTicket`], charging the growth ledger and returning whether the ticket
    /// depended on the program-budget cap check.
    fn commit(&mut self, ticket: BudgetTicket) -> bool {
        match ticket.kind {
            ChargeKind::Exempt => false,
            ChargeKind::GrowthOnly(charge) => {
                self.growth += charge;
                false
            }
            ChargeKind::BudgetChecked(charge) => {
                self.growth += charge;
                true
            }
        }
    }
}

/// Read-only view of the function and metadata tables shared across site collection and splicing.
#[derive(Clone, Copy)]
struct SiteLookup<'a, 'm> {
    funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    metadata: &'a BTreeMap<JsName, Metadata<'m>>,
}

/// ABI facts of one call site passed to `body_decline` and `prepare_callee_for_site`.
#[derive(Clone, Copy)]
struct CallSiteAbi {
    args_len: usize,
    caller_caller_location: bool,
    track_caller: CallerLocation,
}

/// Mutable state for the caller currently being processed.
struct CallerState<'a, 'm> {
    caller: &'a JsName,
    current: Func,
    initial_metadata: Metadata<'m>,
    entry_bytes: u64,
    limit: u64,
    looping: IndexVec<RBlockId, bool>,
    probes: u32,
    used_budget_check: bool,
    accepted: Option<AcceptedCaller<'m>>,
}

struct AcceptedUpdate<'m> {
    current: Func,
    func: VerifiedFunc<PreAbi>,
    metadata: Metadata<'m>,
    bytes: u64,
    refs: BTreeSet<JsName>,
    sites_applied: u32,
    used_pool_interns: bool,
    inlined_non_leaf: bool,
}

impl<'m> CallerState<'_, 'm> {
    fn metadata(&self) -> &Metadata<'m> {
        self.accepted
            .as_ref()
            .map_or(&self.initial_metadata, |acc| &acc.metadata)
    }

    fn bytes(&self) -> u64 {
        self.accepted
            .as_ref()
            .map_or(self.entry_bytes, |acc| acc.bytes)
    }

    fn applied_here(&self) -> u32 {
        self.accepted.as_ref().map_or(0, |acc| acc.applied_here)
    }

    fn used_pool_interns(&self) -> bool {
        self.accepted
            .as_ref()
            .is_some_and(|acc| acc.used_pool_interns)
    }

    fn is_looping(&self, block: RBlockId) -> bool {
        self.looping.get(block).copied().unwrap_or(false)
    }

    fn probe_budget_exhausted(&self) -> bool {
        caller_probe_budget(self.current.blocks.len(), self.bytes())
            .is_some_and(|cap| self.probes >= cap)
    }

    fn speed_exempt_limit(&self) -> u64 {
        self.entry_bytes
            .max(SPEED_HOT_LOOP_CALLER_CAP)
            .saturating_add(SPEED_EXEMPT_GROWTH_CAP)
    }

    fn record_accepted(&mut self, update: AcceptedUpdate<'m>) {
        let (prev_applied, prev_pool, prev_non_leaf) =
            self.accepted.as_ref().map_or((0, false, false), |acc| {
                (
                    acc.applied_here,
                    acc.used_pool_interns,
                    acc.inlined_non_leaf,
                )
            });
        self.current = update.current;
        self.accepted = Some(AcceptedCaller {
            func: update.func,
            metadata: update.metadata,
            bytes: update.bytes,
            refs: update.refs,
            used_pool_interns: prev_pool || update.used_pool_interns,
            applied_here: prev_applied + update.sites_applied,
            inlined_non_leaf: prev_non_leaf || update.inlined_non_leaf,
        });
    }
}

/// Verified result of atomically inlining every remaining call site to a sole-caller callee.
struct InlinedBatch<'m> {
    candidate: VerifiedFunc<PreAbi>,
    metadata: Metadata<'m>,
    after_bytes: u64,
    refs: BTreeSet<JsName>,
    sites_applied: u32,
    cross_object: u32,
    used_pool_interns: bool,
}

type PreImportMap =
    BTreeMap<UniverseKey, BTreeMap<JsName, Result<Option<PreImportedCallee>, InlineDecline>>>;

enum ImportBackend<'p> {
    Mutable(&'p mut InternsPool),
    PreImported {
        pool: &'p InternsPool,
        preimported: &'p PreImportMap,
    },
}

impl ImportBackend<'_> {
    fn pool(&self) -> &InternsPool {
        match self {
            Self::Mutable(pool) => pool,
            Self::PreImported { pool, .. } => pool,
        }
    }

    fn interns_of<'a>(&'a self, meta: &'a Metadata<'_>) -> &'a Interns {
        self.pool().interns_of(meta)
    }

    fn import<'m>(
        &mut self,
        caller: &Metadata<'m>,
        provider: &Metadata<'m>,
        callee: &JsName,
        body: &Func,
        call: OriginId,
    ) -> Result<(Func, Metadata<'m>, bool), InlineDecline> {
        match self {
            Self::Mutable(pool) => pool.import_into(caller, provider, body, call),
            Self::PreImported { pool, preimported } => {
                let caller_uk = InternsPool::universe_key(caller);
                let pre = preimported.get(&caller_uk).and_then(|map| map.get(callee));
                pool.import_with_preimported(caller, provider, body, call, pre)
            }
        }
    }
}

struct AcceptedCaller<'m> {
    func: VerifiedFunc<PreAbi>,
    metadata: Metadata<'m>,
    bytes: u64,
    refs: BTreeSet<JsName>,
    used_pool_interns: bool,
    applied_here: u32,
    inlined_non_leaf: bool,
}

struct CallerWorkResult<'m> {
    accepted: Option<AcceptedCaller<'m>>,
    entry_bytes: u64,
    net_growth_charged: i64,
    used_budget_check: bool,
    stats: InlineStats,
    mutual_inlined: Vec<JsName>,
}

struct PreparedCaller {
    caller: JsName,
    sites: Vec<Site>,
    weight: (usize, usize),
}

/// Shared execution context across callers for one inliner pass.
struct InlineCx<'a> {
    config: InlineConfig<'a>,
    sizes: BTreeMap<JsName, u64>,
    cost: CostModel,
    /// Precomputed set of recursive call-graph nodes (`O(1)` lookup replacing `Callgraph::recursive`'s
    /// linear scan over all SCCs).
    recursive: HashSet<JsName>,
    /// Mutually-recursive sole-caller helpers already spliced into their sole caller (now dead).
    inlined_mutual_callees: BTreeSet<JsName>,
    pool: InternsPool,
    share_interns: bool,
    committed_universes: BTreeSet<UniverseKey>,
    pool_updated_callers: Vec<(JsName, UniverseKey)>,
    /// Same-universe `(universe_key, callee)` pairs already verified by `validate_same_universe`,
    /// invalidated whenever a caller is modified and committed.
    validated_same_universe: BTreeSet<(UniverseKey, JsName)>,
    /// Optional round-2 caller filter: when `Some`, only callers in this set are evaluated, and
    /// committing a modified caller dynamically inserts its direct callers from `callers_of`.
    active_eligible: Option<BTreeSet<JsName>>,
    callers_of: BTreeMap<JsName, Vec<JsName>>,
    /// Callers whose edge to a large shared callee was speculatively omitted from the dependency
    /// wavefront DAG; re-queued into `fixup_callers` if that callee ever shrinks below the
    /// qualifying footprint.
    deferred_callers_of: BTreeMap<JsName, Vec<JsName>>,
    processed_nodes: HashSet<JsName>,
    fixup_callers: BTreeSet<JsName>,
    stats: InlineStats,
}

impl<'a> InlineCx<'a> {
    fn new(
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
            validated_same_universe: BTreeSet::new(),
            active_eligible: eligible_callers,
            callers_of,
            deferred_callers_of: BTreeMap::new(),
            processed_nodes: HashSet::new(),
            fixup_callers: BTreeSet::new(),
            stats: InlineStats::default(),
        }
    }

    fn collect_sites(
        &mut self,
        caller: &JsName,
        func: &Func,
        caller_metadata: &Metadata<'_>,
        lookup: SiteLookup<'_, '_>,
    ) -> Vec<Site> {
        let collector = SiteCollector {
            config: &self.config,
            policy: self.cost.policy,
            pool: &self.pool,
            recursive: &self.recursive,
            base_mutual_callees: &self.inlined_mutual_callees,
            local_mutual_callees: &[],
        };
        collector.collect_sites(caller, func, caller_metadata, lookup, Some(&mut self.stats))
    }

    fn collect_sites_silent(
        &self,
        caller: &JsName,
        func: &Func,
        caller_metadata: &Metadata<'_>,
        lookup: SiteLookup<'_, '_>,
    ) -> Vec<Site> {
        let collector = SiteCollector {
            config: &self.config,
            policy: self.cost.policy,
            pool: &self.pool,
            recursive: &self.recursive,
            base_mutual_callees: &self.inlined_mutual_callees,
            local_mutual_callees: &[],
        };
        collector.collect_sites(caller, func, caller_metadata, lookup, None)
    }

    /// Collects hard inlining dependency edges for `caller` (filtering out non-inlinable indirect,
    /// drop, standard-op, recursive, and `#[inline(never)]` edges) and records speculatively
    /// deferred large-shared edges into `self.deferred_callers_of`.
    fn collect_inline_dep_edges(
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
        let defer_margin: u64 = if speed { 2_048 } else { 512 };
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
        let collector = SiteCollector {
            config: &self.config,
            policy: self.cost.policy,
            pool: &self.pool,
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
                    if !speed || unwind_uses_result {
                        continue;
                    }
                }
                if !collector.call_semantic_allowed(func, caller_interns, semantic, args) {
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
                if self.recursive.contains(callee)
                    && !(speed
                        && is_sole
                        && direct_site_counts.get(callee_str).copied().unwrap_or(0) == 1)
                {
                    continue;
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
                let callee_interns = self.pool.interns_of(callee_meta);
                if collector.is_protected_callee(callee, callee_func, callee_interns)
                    || collector.is_protected_const_encode_utf8_site(
                        func,
                        block_id,
                        callee.as_str(),
                        callee_func,
                        args,
                    )
                {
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

    /// Builds bottom-up parallel wavefronts over only the genuinely inlinable call-dependency DAG,
    /// breaking fake SCCs and sequential chains caused by indirect calls, drop glue, non-inlinable
    /// standard ops, and large shared callees.
    fn build_inline_wavefronts(
        &mut self,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        metadata: &BTreeMap<JsName, Metadata<'_>>,
    ) -> (Vec<JsName>, Vec<Vec<usize>>, Vec<Vec<usize>>) {
        let nodes: Vec<JsName> = self
            .config
            .graph
            .sccs
            .iter()
            .flat_map(|scc| scc.iter().cloned())
            .collect();
        if nodes.is_empty() {
            return (nodes, Vec::new(), Vec::new());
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
        let mut levels = vec![0usize; sccs.len()];
        let mut max_level = 0usize;
        for (scc_idx, members) in sccs.iter().enumerate() {
            let mut level = 0usize;
            for &node_i in members {
                for &callee_i in &hard_edges[node_i] {
                    let callee_scc = scc_of[callee_i];
                    if callee_scc != scc_idx {
                        level = level.max(levels[callee_scc] + 1);
                    }
                }
            }
            levels[scc_idx] = level;
            max_level = max_level.max(level);
        }
        let mut waves = vec![Vec::new(); max_level + 1];
        for (scc_idx, &level) in levels.iter().enumerate() {
            waves[level].push(scc_idx);
        }
        (nodes, sccs, waves)
    }

    fn run_caller_fixup<'m>(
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
        let lookup = SiteLookup { funcs, metadata };
        let sites = self.collect_sites_silent(caller, func, current_metadata, lookup);
        if sites.is_empty() {
            return;
        }
        self.run_prepared_caller_sequential(caller, &sites, None, funcs, metadata);
    }

    fn run<'m>(
        mut self,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        metadata: &mut BTreeMap<JsName, Metadata<'m>>,
    ) -> (InlineStats, BTreeMap<usize, Arc<Interns>>) {
        let graph = self.config.graph;
        if graph.sccs.len() <= 1 {
            let wavefronts = graph.scc_wavefronts();
            for level in wavefronts {
                for scc_idx in level {
                    let scc = &graph.sccs[scc_idx];
                    if scc.len() == 1 {
                        self.run_caller_sequential(&scc[0], funcs, metadata);
                    } else if !scc.is_empty() {
                        self.run_cyclic_scc(scc, funcs, metadata);
                    }
                }
            }
        } else {
            let (nodes, sccs, wavefronts) = crate::profile::time("inline.build_wavefronts", || {
                self.build_inline_wavefronts(funcs, metadata)
            });
            for level_sccs in wavefronts {
                let mut singleton_indices: Vec<usize> = Vec::new();
                let mut cyclics: Vec<usize> = Vec::new();
                for scc_idx in level_sccs {
                    let scc = &sccs[scc_idx];
                    if scc.len() == 1 {
                        singleton_indices.push(scc[0]);
                    } else if !scc.is_empty() {
                        cyclics.push(scc_idx);
                    }
                }
                if !singleton_indices.is_empty() {
                    singleton_indices.sort_unstable();
                    for &i in &singleton_indices {
                        self.processed_nodes.insert(nodes[i].clone());
                    }
                    let singletons: Vec<&JsName> =
                        singleton_indices.iter().map(|&i| &nodes[i]).collect();
                    self.run_singleton_wave(&singletons, funcs, metadata);
                }
                for scc_idx in cyclics {
                    let members: Vec<JsName> =
                        sccs[scc_idx].iter().map(|&i| nodes[i].clone()).collect();
                    for name in &members {
                        self.processed_nodes.insert(name.clone());
                    }
                    crate::profile::time("inline.cyclic_scc", || {
                        self.run_cyclic_scc(&members, funcs, metadata);
                    });
                }
            }
            // Soundness fixup for the rare case where a deferred >2 KB shared callee shrank below
            // the qualifying footprint after an earlier-wave caller already ran.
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
                if let Some(interns) = self.pool.finalize_universe(uk) {
                    shared_interns.insert(uk.as_raw(), Arc::new(interns));
                }
            }
        } else if !self.committed_universes.is_empty() {
            let mut finalized: BTreeMap<UniverseKey, Interns> = BTreeMap::new();
            for uk in self.committed_universes {
                if let Some(interns) = self.pool.finalize_universe(uk) {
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

    fn run_singleton_wave<'m>(
        &mut self,
        singletons: &[&JsName],
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        metadata: &mut BTreeMap<JsName, Metadata<'m>>,
    ) {
        let filtered: Vec<&JsName>;
        let singletons: &[&JsName] = if let Some(eligible) = &self.active_eligible {
            filtered = singletons
                .iter()
                .copied()
                .filter(|caller| eligible.contains(*caller))
                .collect();
            if filtered.is_empty() {
                return;
            }
            &filtered
        } else {
            singletons
        };
        if singletons.len() == 1 || crate::par::num_threads() <= 1 {
            crate::profile::time("inline.singleton_seq", || {
                for &caller in singletons {
                    self.run_caller_sequential(caller, funcs, metadata);
                }
            });
            return;
        }

        // 1. Deterministic serial pre-step: collect sites and collect-time declines in exact
        //    ascending `scc_idx` order.
        let prepared: Vec<PreparedCaller> = crate::profile::time("inline.wave_serial_pre", || {
            let mut prepared: Vec<PreparedCaller> = Vec::new();
            for &caller in singletons {
                if self.inlined_mutual_callees.contains(caller) {
                    continue;
                }
                let Some(current_metadata) = metadata.get(caller) else {
                    continue;
                };
                let Some(Ok(func)) = funcs.get(caller) else {
                    continue;
                };
                let lookup = SiteLookup { funcs, metadata };
                let sites = self.collect_sites(caller, func, current_metadata, lookup);
                if sites.is_empty() {
                    continue;
                }
                prepared.push(PreparedCaller {
                    caller: caller.clone(),
                    weight: (func.blocks.len(), sites.len()),
                    sites,
                });
            }
            prepared
        });
        if prepared.is_empty() {
            return;
        }
        if prepared.len() == 1 {
            crate::profile::time("inline.singleton_seq", || {
                let item = &prepared[0];
                self.run_prepared_caller_sequential(
                    &item.caller,
                    &item.sites,
                    None,
                    funcs,
                    metadata,
                );
            });
            return;
        }

        // 2. Deterministic pre-import pass: pre-validate same-universe callees and pre-remap each
        //    distinct cross-universe `(caller_uk, callee)` pair once before spawning workers,
        //    skipping callees that cannot possibly pass `qualifies()` for any site in this wave.
        let preimported: PreImportMap = crate::profile::time("inline.wave_pre_import", || {
            let max_footprint = if self.cost.is_speed() {
                SPEED_INLINE_ALWAYS_FOOTPRINT
            } else {
                SHARED_CALLEE_FOOTPRINT
            };
            let mut preimported: PreImportMap = BTreeMap::new();
            for item in &prepared {
                let Some(caller_meta) = metadata.get(&item.caller) else {
                    continue;
                };
                let Some(Ok(caller_func)) = funcs.get(&item.caller) else {
                    continue;
                };
                let caller_uk = InternsPool::universe_key(caller_meta);
                let mut lazy_looping: Option<IndexVec<RBlockId, bool>> = None;
                for site in &item.sites {
                    let entry = preimported.entry(caller_uk).or_default();
                    if entry.contains_key(&site.callee) {
                        continue;
                    }
                    let (Some(provider), Some(Ok(callee_func))) =
                        (metadata.get(&site.callee), funcs.get(&site.callee))
                    else {
                        continue;
                    };
                    let callee_bytes = self.sizes.get(&site.callee).copied().unwrap_or(u64::MAX);
                    let may_qualify = if site.host_boundary {
                        (self.config.sole_referrer)(&site.callee, &item.caller)
                    } else {
                        callee_bytes <= max_footprint
                            || (self.config.sole_referrer)(&site.callee, &item.caller)
                            || trivial_pure_leaf(callee_func)
                            || {
                                let looping = lazy_looping.get_or_insert_with(|| {
                                    IndexVec::from(Cfg::of(caller_func).looping_blocks())
                                });
                                looping.get(site.block).copied().unwrap_or(false)
                            }
                    };
                    if !may_qualify {
                        continue;
                    }
                    let same_interns = std::ptr::eq(
                        self.pool.interns_of(caller_meta),
                        self.pool.interns_of(provider),
                    );
                    if same_interns
                        && caller_meta.compatible(provider)
                        && self
                            .validated_same_universe
                            .contains(&(caller_uk, site.callee.clone()))
                    {
                        entry.insert(site.callee.clone(), Ok(None));
                        continue;
                    }
                    let res = self
                        .pool
                        .pre_import_callee(caller_meta, provider, callee_func);
                    if same_interns && matches!(res, Ok(None)) {
                        self.validated_same_universe
                            .insert((caller_uk, site.callee.clone()));
                    }
                    entry.insert(site.callee.clone(), res);
                }
            }
            preimported
        });

        // 3. Parallel per-caller execution sorted heaviest-first to eliminate straggler stalls,
        //    then reassembled in exact original `scc_idx` order.
        let base_growth = self.cost.growth;
        let mut work_order: Vec<usize> = (0..prepared.len()).collect();
        work_order.sort_by(|&a, &b| {
            prepared[b]
                .weight
                .cmp(&prepared[a].weight)
                .then_with(|| a.cmp(&b))
        });
        let par_results: Vec<CallerWorkResult<'m>> =
            crate::profile::time("inline.wave_par", || {
                let lookup = SiteLookup {
                    funcs: &*funcs,
                    metadata: &*metadata,
                };
                let config = &self.config;
                let sizes = &self.sizes;
                let committed_universes = &self.committed_universes;
                let recursive = &self.recursive;
                let base_mutual_callees = &self.inlined_mutual_callees;
                let pool = &self.pool;
                let preimported_ref = &preimported;
                let policy = self.cost.policy;
                let budget = self.cost.budget;
                crate::par::map(&work_order, |&orig_idx| {
                    let item = &prepared[orig_idx];
                    let caller = &item.caller;
                    let func = lookup
                        .funcs
                        .get(caller)
                        .and_then(|r| r.as_ref().ok())
                        .expect("prepared caller has Ok func");
                    let current_metadata = lookup
                        .metadata
                        .get(caller)
                        .cloned()
                        .expect("prepared caller has metadata");
                    let worker = CallerWorker {
                        config,
                        sizes,
                        committed_universes,
                        recursive,
                        base_mutual_callees,
                        cost: CostModel {
                            policy,
                            budget,
                            growth: base_growth,
                        },
                        backend: ImportBackend::PreImported {
                            pool,
                            preimported: preimported_ref,
                        },
                        stats: InlineStats::default(),
                        mutual_inlined: Vec::new(),
                    };
                    worker.process_caller(caller, func, current_metadata, &item.sites, lookup)
                })
            });
        let mut ordered_results: Vec<Option<CallerWorkResult<'m>>> =
            (0..prepared.len()).map(|_| None).collect();
        for (orig_idx, res) in work_order.into_iter().zip(par_results) {
            ordered_results[orig_idx] = Some(res);
        }

        // 4. Deterministic commit barrier in exact original `scc_idx` order.
        crate::profile::time("inline.wave_commit", || {
            let budget_limit = self.cost.budget as i64;
            for (item, maybe_res) in prepared.into_iter().zip(ordered_results) {
                let work_res = maybe_res.expect("every prepared caller produced a result");
                let budget_conflict = work_res.used_budget_check
                    && self.cost.growth + work_res.net_growth_charged > budget_limit;
                if budget_conflict {
                    crate::profile::time("inline.wave_conflict_rerun", || {
                        self.run_prepared_caller_sequential(
                            &item.caller,
                            &item.sites,
                            Some(&preimported),
                            funcs,
                            metadata,
                        );
                    });
                } else {
                    self.commit_caller_result(&item.caller, work_res, funcs, metadata);
                }
            }
        });
    }

    /// Processes a cyclic SCC in bottom-up parallel wavefronts over its intra-SCC
    /// `can_inline_recursive_callee` dependency graph, keeping only true mutual sole-referrer
    /// cycles sequential.
    ///
    /// Every callee in `scc` has `graph.recursive(callee) == true`, so `SiteCollector` can only
    /// inline an intra-SCC edge `caller -> callee` when `self.cost.speed`,
    /// `(self.config.sole_referrer)(callee, caller)`, `direct_site_count == 1`, and
    /// `!directly_calls_self(callee)` all hold. Because `sole_referrer` bounds every vertex's
    /// in-degree to at most 1, peeling vertices with zero remaining outgoing intra-SCC inline
    /// edges runs almost the entire cyclic SCC (e.g. recursive-descent parser SCCs) in parallel
    /// across all cores with exact callee-before-caller ordering.
    fn run_cyclic_scc<'m>(
        &mut self,
        scc: &[JsName],
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        metadata: &mut BTreeMap<JsName, Metadata<'m>>,
    ) {
        if let Some(eligible) = &self.active_eligible {
            if !scc.iter().any(|caller| eligible.contains(caller)) {
                return;
            }
        }
        if scc.len() <= 1 || crate::par::num_threads() <= 1 {
            for caller in scc {
                self.run_caller_sequential(caller, funcs, metadata);
            }
            return;
        }
        if !self.cost.is_speed() {
            let refs: Vec<&JsName> = scc.iter().collect();
            self.run_singleton_wave(&refs, funcs, metadata);
            return;
        }
        let scc_idx_by_str: BTreeMap<&str, usize> = scc
            .iter()
            .enumerate()
            .map(|(i, n)| (n.as_str(), i))
            .collect();
        let self_recursive: Vec<bool> = scc
            .iter()
            .map(|name| {
                matches!(
                    (funcs.get(name), metadata.get(name)),
                    (Some(Ok(f)), Some(m)) if directly_calls_self(f, self.pool.interns_of(m), name)
                )
            })
            .collect();
        let mut out_edges: Vec<Vec<usize>> = vec![Vec::new(); scc.len()];
        for (caller_i, caller) in scc.iter().enumerate() {
            let (Some(Ok(func)), Some(meta)) = (funcs.get(caller), metadata.get(caller)) else {
                continue;
            };
            let interns = self.pool.interns_of(meta);
            let mut site_counts: BTreeMap<usize, u32> = BTreeMap::new();
            for block in &func.blocks {
                for op in block.all_ops() {
                    if let OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        ..
                    } = &op.kind
                    {
                        if let Some(callee_str) = interns.str(*link_name) {
                            if let Some(&callee_i) = scc_idx_by_str.get(callee_str) {
                                if callee_i != caller_i {
                                    *site_counts.entry(callee_i).or_default() += 1;
                                }
                            }
                        }
                    }
                }
            }
            for (callee_i, count) in site_counts {
                if count == 1
                    && !self_recursive[callee_i]
                    && (self.config.sole_referrer)(&scc[callee_i], caller)
                {
                    out_edges[caller_i].push(callee_i);
                }
            }
        }
        let mut remaining: Vec<bool> = vec![true; scc.len()];
        loop {
            let wave_indices: Vec<usize> = (0..scc.len())
                .filter(|&i| remaining[i] && out_edges[i].iter().all(|&j| !remaining[j]))
                .collect();
            if wave_indices.is_empty() {
                break;
            }
            for &i in &wave_indices {
                remaining[i] = false;
            }
            let wave: Vec<&JsName> = wave_indices.iter().map(|&i| &scc[i]).collect();
            self.run_singleton_wave(&wave, funcs, metadata);
        }
        for (i, caller) in scc.iter().enumerate() {
            if remaining[i] {
                self.run_caller_sequential(caller, funcs, metadata);
            }
        }
    }

    fn run_caller_sequential<'m>(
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
        let lookup = SiteLookup { funcs, metadata };
        let sites = self.collect_sites(caller, func, current_metadata, lookup);
        if sites.is_empty() {
            return;
        }
        self.run_prepared_caller_sequential(caller, &sites, None, funcs, metadata);
    }

    fn run_prepared_caller_sequential<'m>(
        &mut self,
        caller: &JsName,
        sites: &[Site],
        preimported: Option<&PreImportMap>,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        metadata: &mut BTreeMap<JsName, Metadata<'m>>,
    ) {
        let Some(current_metadata) = metadata.get(caller).cloned() else {
            return;
        };
        let Some(Ok(func)) = funcs.get(caller) else {
            return;
        };
        let lookup = SiteLookup {
            funcs: &*funcs,
            metadata: &*metadata,
        };
        let backend = match preimported {
            Some(preimported) => ImportBackend::PreImported {
                pool: &self.pool,
                preimported,
            },
            None => ImportBackend::Mutable(&mut self.pool),
        };
        let worker = CallerWorker {
            config: &self.config,
            sizes: &self.sizes,
            committed_universes: &self.committed_universes,
            recursive: &self.recursive,
            base_mutual_callees: &self.inlined_mutual_callees,
            cost: CostModel {
                policy: self.cost.policy,
                budget: self.cost.budget,
                growth: self.cost.growth,
            },
            backend,
            stats: InlineStats::default(),
            mutual_inlined: Vec::new(),
        };
        let res = worker.process_caller(caller, func, current_metadata, sites, lookup);
        self.commit_caller_result(caller, res, funcs, metadata);
    }

    fn commit_caller_result<'m>(
        &mut self,
        caller: &JsName,
        res: CallerWorkResult<'m>,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        metadata: &mut BTreeMap<JsName, Metadata<'m>>,
    ) {
        self.cost.growth += res.net_growth_charged;
        self.stats.merge(res.stats);
        self.inlined_mutual_callees.extend(res.mutual_inlined);
        if let Some(accepted) = res.accepted {
            if let Some(eligible) = self.active_eligible.as_mut() {
                if let Some(parents) = self.callers_of.get(caller) {
                    for parent in parents {
                        eligible.insert(parent.clone());
                    }
                }
            }
            let caller_uk = InternsPool::universe_key(&accepted.metadata);
            self.validated_same_universe
                .remove(&(caller_uk, caller.clone()));
            if accepted.used_pool_interns || self.committed_universes.contains(&caller_uk) {
                self.committed_universes.insert(caller_uk);
                self.pool_updated_callers.push((caller.clone(), caller_uk));
            }
            self.stats.applied += accepted.applied_here;
            self.stats.bytes_before += res.entry_bytes;
            self.stats.bytes_after += accepted.bytes;
            self.stats.items.insert(caller.clone());
            self.stats
                .measurements
                .insert(caller.clone(), (accepted.bytes, accepted.refs));
            if accepted.inlined_non_leaf || accepted.bytes < res.entry_bytes {
                self.stats.recheck_next_round.insert(caller.clone());
            }
            let shrink_threshold = if self.cost.is_speed() {
                SPEED_LOOP_CALLEE_FOOTPRINT
            } else {
                SHARED_CALLEE_FOOTPRINT
            };
            if accepted.bytes <= shrink_threshold || trivial_pure_leaf(&accepted.func) {
                if let Some(parents) = self.deferred_callers_of.get(caller) {
                    for parent in parents {
                        if let Some(eligible) = self.active_eligible.as_mut() {
                            eligible.insert(parent.clone());
                        }
                        if self.processed_nodes.contains(parent) {
                            self.fixup_callers.insert(parent.clone());
                            self.stats.recheck_next_round.insert(parent.clone());
                        }
                    }
                }
            }
            self.sizes.insert(caller.clone(), accepted.bytes);
            funcs.insert(caller.clone(), Ok(accepted.func));
            metadata.insert(caller.clone(), accepted.metadata);
        }
    }
}

/// Per-caller execution context shared by sequential runs and parallel wavefront workers.
struct CallerWorker<'a, 'p> {
    config: &'a InlineConfig<'a>,
    sizes: &'a BTreeMap<JsName, u64>,
    committed_universes: &'a BTreeSet<UniverseKey>,
    recursive: &'a HashSet<JsName>,
    base_mutual_callees: &'a BTreeSet<JsName>,
    cost: CostModel,
    backend: ImportBackend<'p>,
    stats: InlineStats,
    mutual_inlined: Vec<JsName>,
}

impl CallerWorker<'_, '_> {
    fn measure_with_pool(
        &self,
        name: &JsName,
        func: &VerifiedFunc<PreAbi>,
        meta: &Metadata<'_>,
    ) -> Option<Measurement> {
        let view = Metadata {
            universe: meta.universe,
            interns: Cow::Borrowed(self.backend.interns_of(meta)),
            origins: meta.origins.as_deref().map(Cow::Borrowed),
            header: meta.header,
            summary: meta.summary.as_deref().map(Cow::Borrowed),
        };
        (self.config.measure)(name, func, &view)
    }

    fn collect_sites_silent(
        &self,
        caller: &JsName,
        func: &Func,
        caller_metadata: &Metadata<'_>,
        lookup: SiteLookup<'_, '_>,
    ) -> Vec<Site> {
        let collector = SiteCollector {
            config: self.config,
            policy: self.cost.policy,
            pool: self.backend.pool(),
            recursive: self.recursive,
            base_mutual_callees: self.base_mutual_callees,
            local_mutual_callees: &self.mutual_inlined,
        };
        collector.collect_sites(caller, func, caller_metadata, lookup, None)
    }

    fn process_caller<'m>(
        mut self,
        caller: &JsName,
        func: &VerifiedFunc<PreAbi>,
        current_metadata: Metadata<'m>,
        sites: &[Site],
        lookup: SiteLookup<'_, 'm>,
    ) -> CallerWorkResult<'m> {
        let start_growth = self.cost.growth;
        let looping: IndexVec<RBlockId, bool> = IndexVec::from(Cfg::of(func).looping_blocks());
        let criteria: Vec<Option<Criterion>> = sites
            .iter()
            .map(|site| {
                self.qualifies_on(
                    caller,
                    func,
                    &current_metadata,
                    &looping,
                    site,
                    lookup.funcs,
                )
            })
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
                used_budget_check: false,
                stats: self.stats,
                mutual_inlined: self.mutual_inlined,
            };
        }
        let entry_bytes = match self.sizes.get(caller).copied() {
            Some(bytes) => bytes,
            None => match self.measure_with_pool(caller, func, &current_metadata) {
                Some((bytes, _)) => bytes,
                None => {
                    return CallerWorkResult {
                        accepted: None,
                        entry_bytes: 0,
                        net_growth_charged: 0,
                        used_budget_check: false,
                        stats: self.stats,
                        mutual_inlined: self.mutual_inlined,
                    };
                }
            },
        };
        let current = func.as_func().clone();
        let mut state = CallerState {
            caller,
            current,
            initial_metadata: current_metadata,
            entry_bytes,
            limit: self.cost.caller_limit(entry_bytes),
            looping,
            probes: 0,
            used_budget_check: false,
            accepted: None,
        };
        // Back to front within each block, so an earlier splice never moves a later site in
        // the same block (splicing only splits `site.block` and appends new blocks). Under
        // speed-first mode, prioritize sites inside loops before cold pre/post-loop sites so
        // cold callees cannot consume the caller size cap before inner-loop leaf helpers (e.g.
        // SHA-512's `Word::{ror,add}` inside the 80-round compression loop) get inlined for
        // PEA.
        let mut site_order: Vec<usize> = (0..sites.len()).rev().collect();
        if self.cost.is_speed() {
            site_order.sort_by_key(|&idx| {
                let s = &sites[idx];
                (
                    !state.is_looping(s.block),
                    std::cmp::Reverse(s.block),
                    std::cmp::Reverse(s.op),
                )
            });
        }
        let mut batch_failed_callees: BTreeSet<JsName> = BTreeSet::new();
        let first_cold = if self.cost.is_speed() {
            site_order
                .iter()
                .position(|&idx| !state.is_looping(sites[idx].block))
                .unwrap_or(site_order.len())
        } else {
            0
        };
        let empty_blocked = BTreeSet::new();
        // Under ReleaseSpeed, batch cap- and budget-exempt tiny leaf sites inside loops first so
        // callers with 2+ loop sites inline them in one lowering instead of N.
        if self.cost.is_speed() && first_cold >= 2 {
            let _ = self.try_speed_exempt_batch(
                &mut state,
                sites,
                &site_order[..first_cold],
                &mut processed,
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
                sites,
                &criteria,
                &site_order[pos..first_cold],
                SameCalleeBatchCx {
                    processed: &mut processed,
                    failed_callees: &mut batch_failed_callees,
                    pre_blocked_blocks: &empty_blocked,
                },
                lookup,
            ) {
                continue;
            }
            processed[site_idx] = true;
            let criterion = criteria[site_idx].expect("unprocessed site qualified");
            self.try_inline_site(&mut state, &sites[site_idx], criterion, lookup);
        }
        // Under ReleaseSpeed, resolve repeated cold callees first (committing or
        // fast-declining them in O(1) lowerings instead of bisecting heterogeneous chunks
        // full of one rejecting callee), then batch remaining heterogeneous cold sites.
        let cold_len = site_order.len().saturating_sub(first_cold);
        if self.cost.is_speed() && cold_len >= 2 {
            let cold_slice = &site_order[first_cold..];
            if cold_len >= 4 {
                let mut cold_counts: BTreeMap<&JsName, usize> = BTreeMap::new();
                for &idx in cold_slice {
                    if !processed[idx] {
                        *cold_counts.entry(&sites[idx].callee).or_default() += 1;
                    }
                }
                let mut pre_blocked: BTreeSet<RBlockId> = BTreeSet::new();
                for pos in 0..cold_slice.len() {
                    let site_idx = cold_slice[pos];
                    if processed[site_idx] {
                        continue;
                    }
                    let site = &sites[site_idx];
                    if !pre_blocked.contains(&site.block)
                        && cold_counts.get(&site.callee).copied().unwrap_or(0) >= 4
                        && self.try_same_callee_batch_at(
                            &mut state,
                            sites,
                            &criteria,
                            &cold_slice[pos..],
                            SameCalleeBatchCx {
                                processed: &mut processed,
                                failed_callees: &mut batch_failed_callees,
                                pre_blocked_blocks: &pre_blocked,
                            },
                            lookup,
                        )
                    {
                        continue;
                    }
                    if !processed[site_idx] {
                        pre_blocked.insert(site.block);
                    }
                }
            }
            self.try_speed_cold_batches(&mut state, sites, cold_slice, &mut processed, lookup);
        }
        for pos in first_cold..site_order.len() {
            let site_idx = site_order[pos];
            if processed[site_idx] {
                continue;
            }
            if self.try_same_callee_batch_at(
                &mut state,
                sites,
                &criteria,
                &site_order[pos..],
                SameCalleeBatchCx {
                    processed: &mut processed,
                    failed_callees: &mut batch_failed_callees,
                    pre_blocked_blocks: &empty_blocked,
                },
                lookup,
            ) {
                continue;
            }
            processed[site_idx] = true;
            let criterion = criteria[site_idx].expect("unprocessed site qualified");
            self.try_inline_site(&mut state, &sites[site_idx], criterion, lookup);
        }

        self.try_sole_caller_batches(&mut state, sites, lookup);

        CallerWorkResult {
            accepted: state.accepted,
            entry_bytes: state.entry_bytes,
            net_growth_charged: self.cost.growth - start_growth,
            used_budget_check: state.used_budget_check,
            stats: self.stats,
            mutual_inlined: self.mutual_inlined,
        }
    }

    /// Multi-site sole-caller batching: when a callee has `K > 1` sites in its sole referrer and
    /// intermediate sites left `removed == 0` with `net > 0`, tries splicing all remaining sites to
    /// that callee as one atomic transaction.
    fn try_sole_caller_batches<'m>(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        sites: &[Site],
        lookup: SiteLookup<'_, 'm>,
    ) {
        let mut sole_site_counts: BTreeMap<JsName, usize> = BTreeMap::new();
        for site in sites {
            if !site.host_boundary && (self.config.sole_referrer)(&site.callee, state.caller) {
                *sole_site_counts.entry(site.callee.clone()).or_default() += 1;
            }
        }
        let batch_callees: Vec<JsName> = sole_site_counts
            .into_iter()
            .filter_map(|(callee, count)| (count > 1).then_some(callee))
            .collect();
        let sole_batch_limit = state.limit.max(16_384).saturating_add(512);
        if batch_callees.is_empty()
            || state.bytes() > sole_batch_limit
            || state.probe_budget_exhausted()
        {
            return;
        }
        if let Some(acc) = state.accepted.as_ref() {
            state.current = acc.func.as_func().clone();
        }
        for callee in batch_callees {
            if state.bytes() > sole_batch_limit || state.probe_budget_exhausted() {
                self.stats.declined_budget += 1;
                self.stats.decline(InlineDecline::CostRejected);
                continue;
            }
            let remaining: Vec<Site> = self
                .collect_sites_silent(state.caller, &state.current, state.metadata(), lookup)
                .into_iter()
                .filter(|site| site.callee == callee)
                .collect();
            if remaining.is_empty()
                || remaining.iter().any(|site| site.host_boundary)
                || count_item_refs(
                    &state.current,
                    self.backend.interns_of(state.metadata()),
                    callee.as_str(),
                ) != remaining.len()
            {
                continue;
            }
            let Some(Ok(callee_func)) = lookup.funcs.get(&callee) else {
                continue;
            };
            let Some(provider) = lookup.metadata.get(&callee) else {
                continue;
            };
            match crate::profile::time("inline.sole_batch", || {
                self.try_inline_sole_caller_batch(state, &callee, &remaining, callee_func, provider)
            }) {
                Ok(batch) => {
                    self.stats.cross_object_applied += batch.cross_object;
                    let current = batch.candidate.as_func().clone();
                    state.record_accepted(AcceptedUpdate {
                        current,
                        func: batch.candidate,
                        metadata: batch.metadata,
                        bytes: batch.after_bytes,
                        refs: batch.refs,
                        sites_applied: batch.sites_applied,
                        used_pool_interns: batch.used_pool_interns,
                        inlined_non_leaf: !callee_is_inline_leaf(callee_func),
                    });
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

    /// Under `ReleaseSpeed`, commits all cap- and budget-exempt `speed_tiny_exempt` sites in
    /// `slice_order` in one shot (bisecting only on rare verification failures), respecting
    /// same-block descending `op` ordering. Returns the blocks deferred by bisection.
    fn try_speed_exempt_batch<'m>(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        sites: &[Site],
        slice_order: &[usize],
        processed: &mut [bool],
        lookup: SiteLookup<'_, 'm>,
    ) -> BTreeSet<RBlockId> {
        let mut deferred_blocks: BTreeSet<RBlockId> = BTreeSet::new();
        if state.probe_budget_exhausted() {
            return deferred_blocks;
        }
        let exempt_headroom = state.speed_exempt_limit().saturating_sub(state.bytes());
        if exempt_headroom == 0 {
            return deferred_blocks;
        }
        let mut exempt: Vec<usize> = Vec::new();
        let mut blocked_blocks: BTreeSet<RBlockId> = BTreeSet::new();
        let mut est_bytes = 0u64;
        for &idx in slice_order {
            if processed[idx] {
                continue;
            }
            let site = &sites[idx];
            let cb = self.sizes.get(&site.callee).copied().unwrap_or(u64::MAX);
            let is_small_sole = state.bytes() <= SPEED_SMALL_SOLE_CALLER_CAP
                && cb <= 512
                && (self.config.sole_referrer)(&site.callee, state.caller);
            let ok_exempt = !site.host_boundary
                && !self.recursive.contains(&site.callee)
                && !blocked_blocks.contains(&site.block)
                && (is_small_sole
                    || lookup.funcs.get(&site.callee).is_some_and(|res| {
                        res.as_ref()
                            .is_ok_and(|cf| is_speed_tiny_exempt(cf, cb, trivial_pure_leaf(cf)))
                    }));
            if ok_exempt && est_bytes.saturating_add(cb) <= exempt_headroom {
                est_bytes = est_bytes.saturating_add(cb);
                exempt.push(idx);
            } else {
                blocked_blocks.insert(site.block);
            }
        }
        if exempt.len() >= 2 {
            self.apply_speed_exempt_bisect(
                state,
                sites,
                &exempt,
                processed,
                &mut deferred_blocks,
                lookup,
            );
        }
        deferred_blocks
    }

    /// Under `ReleaseSpeed`, batches cold sites in callers with `>= 2` cold sites: first commits
    /// all cap-exempt tiny leaf sites in one shot (bisecting only on rare verification failures),
    /// then packs non-exempt cold sites into headroom-bounded chunks and stops re-lowering once
    /// the caller's hard size cap is saturated.
    fn try_speed_cold_batches<'m>(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        sites: &[Site],
        cold_order: &[usize],
        processed: &mut [bool],
        lookup: SiteLookup<'_, 'm>,
    ) {
        // Phase 1: commit all cold `speed_tiny_exempt` sites (no caller-cap or global-budget
        // limit), respecting same-block descending `op` ordering.
        let mut deferred_blocks =
            self.try_speed_exempt_batch(state, sites, cold_order, processed, lookup);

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
                if site.host_boundary
                    || self.recursive.contains(&site.callee)
                    || blocked_blocks.contains(&site.block)
                    || !matches!(lookup.funcs.get(&site.callee), Some(Ok(_)))
                {
                    blocked_blocks.insert(site.block);
                    continue;
                }
                cold_capped.push(idx);
            }
        }
        if cold_capped.len() < 2 {
            return;
        }
        let max_cold_limit = state.limit.max(SPEED_HOT_LOOP_CALLER_CAP);
        let mut cursor = 0usize;
        let mut cap_saturated = state.bytes() > max_cold_limit.saturating_add(512);
        while cursor < cold_capped.len() {
            if state.probe_budget_exhausted() {
                for &idx in &cold_capped[cursor..] {
                    processed[idx] = true;
                    self.stats.declined_budget += 1;
                    self.stats.decline(InlineDecline::CostRejected);
                }
                break;
            }
            let headroom = max_cold_limit.saturating_sub(state.bytes());
            if cap_saturated {
                let idx = cold_capped[cursor];
                let cb = self
                    .sizes
                    .get(&sites[idx].callee)
                    .copied()
                    .unwrap_or(u64::MAX);
                let is_small_sole = state.bytes() <= SPEED_SMALL_SOLE_CALLER_CAP
                    && cb <= 512
                    && (self.config.sole_referrer)(&sites[idx].callee, state.caller);
                let is_repr_sole = self.site_is_repr_sole_exempt(state, &sites[idx], lookup);
                if !is_small_sole && !is_repr_sole && cb > headroom.saturating_add(128) {
                    processed[idx] = true;
                    self.stats.declined_budget += 1;
                    self.stats.decline(InlineDecline::CostRejected);
                } else {
                    deferred_blocks.insert(sites[idx].block);
                }
                cursor += 1;
                continue;
            }
            if deferred_blocks.contains(&sites[cold_capped[cursor]].block) {
                cursor += 1;
                continue;
            }
            let first_cb = self
                .sizes
                .get(&sites[cold_capped[cursor]].callee)
                .copied()
                .unwrap_or(u64::MAX);
            if headroom == 0 || first_cb > headroom.saturating_add(128) {
                let mut end = cursor;
                while end < cold_capped.len() && end - cursor < 32 {
                    let s = &sites[cold_capped[end]];
                    let cb = self.sizes.get(&s.callee).copied().unwrap_or(u64::MAX);
                    let is_small_sole = state.bytes() <= SPEED_SMALL_SOLE_CALLER_CAP
                        && cb <= 512
                        && (self.config.sole_referrer)(&s.callee, state.caller);
                    let is_repr_sole = self.site_is_repr_sole_exempt(state, s, lookup);
                    if deferred_blocks.contains(&s.block)
                        || is_small_sole
                        || is_repr_sole
                        || cb <= headroom.saturating_add(128)
                    {
                        break;
                    }
                    end += 1;
                }
                let slice = &cold_capped[cursor..end];
                if slice.len() >= 4 {
                    match self.try_commit_speed_slice(state, sites, slice, processed, lookup, false)
                    {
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
                                deferred_blocks.insert(sites[idx].block);
                            }
                        }
                    }
                } else {
                    for &idx in slice {
                        deferred_blocks.insert(sites[idx].block);
                    }
                }
                cursor = end.max(cursor + 1);
                continue;
            }

            // Pack a chunk whose estimated callee bytes fit within `headroom`, keeping same-block
            // sites together so a failed prefix never leaves an earlier op unprocessed.
            let mut end = cursor;
            let mut est = 0u64;
            while end < cold_capped.len() && end - cursor < 64 {
                let s = &sites[cold_capped[end]];
                if deferred_blocks.contains(&s.block) {
                    break;
                }
                let cb = self.sizes.get(&s.callee).copied().unwrap_or(u64::MAX);
                if end > cursor
                    && sites[cold_capped[end - 1]].block != s.block
                    && est.saturating_add(cb) > headroom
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
                    deferred_blocks.insert(sites[idx].block);
                }
            }
            cursor = end.max(cursor + 1);
        }
    }

    fn apply_speed_exempt_bisect<'m>(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        sites: &[Site],
        slice: &[usize],
        processed: &mut [bool],
        deferred_blocks: &mut BTreeSet<RBlockId>,
        lookup: SiteLookup<'_, 'm>,
    ) {
        if slice.len() < 2
            || state.probe_budget_exhausted()
            || slice
                .iter()
                .any(|&idx| deferred_blocks.contains(&sites[idx].block))
        {
            for &idx in slice {
                deferred_blocks.insert(sites[idx].block);
            }
            return;
        }
        if matches!(
            self.try_commit_speed_slice(state, sites, slice, processed, lookup, true),
            SpeedBatchOutcome::Committed
        ) {
            return;
        }
        if slice.len() < 4 || state.probe_budget_exhausted() {
            for &idx in slice {
                deferred_blocks.insert(sites[idx].block);
            }
            return;
        }
        let mid = slice.len() / 2;
        self.apply_speed_exempt_bisect(
            state,
            sites,
            &slice[..mid],
            processed,
            deferred_blocks,
            lookup,
        );
        self.apply_speed_exempt_bisect(
            state,
            sites,
            &slice[mid..],
            processed,
            deferred_blocks,
            lookup,
        );
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "recursive bisection shares mutable caller state, processed mask, and cap saturation flag"
    )]
    fn apply_speed_capped_bisect<'m>(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        sites: &[Site],
        slice: &[usize],
        processed: &mut [bool],
        deferred_blocks: &mut BTreeSet<RBlockId>,
        cap_saturated: &mut bool,
        max_cold_limit: u64,
        lookup: SiteLookup<'_, 'm>,
    ) {
        if slice.len() < 2
            || state.probe_budget_exhausted()
            || slice
                .iter()
                .any(|&idx| deferred_blocks.contains(&sites[idx].block))
        {
            for &idx in slice {
                deferred_blocks.insert(sites[idx].block);
            }
            return;
        }
        match self.try_commit_speed_slice(state, sites, slice, processed, lookup, false) {
            SpeedBatchOutcome::Committed => return,
            SpeedBatchOutcome::CapOverflow => {
                let headroom = max_cold_limit.saturating_sub(state.bytes());
                if slice.iter().all(|&idx| {
                    let cb = self
                        .sizes
                        .get(&sites[idx].callee)
                        .copied()
                        .unwrap_or(u64::MAX);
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
                deferred_blocks.insert(sites[idx].block);
            }
            return;
        }
        let mid = slice.len() / 2;
        self.apply_speed_capped_bisect(
            state,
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
            sites,
            &slice[mid..],
            processed,
            deferred_blocks,
            cap_saturated,
            max_cold_limit,
            lookup,
        );
    }

    fn try_commit_speed_slice<'m>(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        sites: &[Site],
        slice: &[usize],
        processed: &mut [bool],
        lookup: SiteLookup<'_, 'm>,
        all_exempt: bool,
    ) -> SpeedBatchOutcome {
        let caller_uk = InternsPool::universe_key(state.metadata());
        let caller_universe = state.metadata().universe;
        let current_bytes = state.bytes();
        let mut trial_spliced = state.current.clone();
        let mut trial_meta = state.metadata().clone();
        let mut sentinel_origin: Option<OriginId> = None;
        let mut batch_used_pool = state.used_pool_interns();
        let mut sum_effective: u64 = 0;
        let mut all_tiny_leaf = true;
        let mut all_budget_free = true;
        let mut all_sole = true;
        let mut any_non_leaf = false;
        let mut cross_count = 0u32;
        let mut sole_callees: BTreeMap<JsName, u64> = BTreeMap::new();

        for &idx in slice {
            let site = &sites[idx];
            let Some(Ok(callee_func)) = lookup.funcs.get(&site.callee) else {
                return SpeedBatchOutcome::Failed;
            };
            let Some(provider) = lookup.metadata.get(&site.callee) else {
                return SpeedBatchOutcome::Failed;
            };
            let callee_bytes = self.sizes.get(&site.callee).copied().unwrap_or(u64::MAX);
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
            let speed_tiny_leaf = speed_tiny_exempt
                || (callee_is_leaf
                    && (callee_bytes <= 180
                        || ((callee_func.sig.abi.inline.wants_inline() || site.has_track_caller)
                            && callee_bytes <= 384)));
            all_tiny_leaf &= speed_tiny_leaf;
            all_budget_free &= speed_tiny_leaf;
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
            let Ok((prepared, next_meta, site_sentinel, site_cross)) =
                crate::profile::time("inline.prepare_callee", || {
                    self.prepare_callee_for_site(
                        &trial_meta,
                        provider,
                        &site.callee,
                        callee_func,
                        origin,
                        site_abi,
                    )
                })
            else {
                return SpeedBatchOutcome::Failed;
            };
            batch_used_pool |= site_cross || self.committed_universes.contains(&caller_uk);
            cross_count += u32::from(!std::ptr::eq(caller_universe, provider.universe));
            if sentinel_origin.is_none() {
                sentinel_origin = site_sentinel;
            }
            splice(&mut trial_spliced, site.block, site.op, &prepared);
            trial_meta = next_meta;
        }

        let max_growth_bound = current_bytes.saturating_add(sum_effective);
        let size_limit = if all_exempt {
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

        let table = &self.backend.interns_of(&trial_meta).types;
        if crate::profile::time("inline.splice_verify", || {
            trial_spliced
                .verify_carriers(table, observed_carriers(&trial_spliced))
                .is_err()
        }) {
            return SpeedBatchOutcome::Failed;
        }
        let Ok(candidate) = crate::profile::time("inline.clean_candidate", || {
            clean_candidate(trial_spliced.clone(), table, sentinel_origin)
        }) else {
            return SpeedBatchOutcome::Failed;
        };
        state.probes = state.probes.saturating_add(1);
        let Some((after, refs)) = crate::profile::time("inline.measure", || {
            self.measure_with_pool(state.caller, &candidate, &trial_meta)
        }) else {
            return SpeedBatchOutcome::Failed;
        };
        let removed: u64 = sole_callees
            .iter()
            .filter(|(callee, _)| !refs.contains(*callee))
            .map(|(_, bytes)| *bytes)
            .sum();
        let delta = after as i64 - current_bytes as i64;
        let net = delta.saturating_sub(removed.min(i64::MAX as u64) as i64);
        let charge = net.max(0);
        let ticket = self
            .cost
            .try_batch_ticket(charge, all_tiny_leaf, all_budget_free);
        if ticket.is_none() {
            self.stats.hit_program_budget = true;
        }
        if after <= size_limit && after <= max_growth_bound {
            if let Some(ticket) = ticket {
                let count = slice.len() as u32;
                for &idx in slice {
                    processed[idx] = true;
                }
                state.used_budget_check |= self.cost.commit(ticket);
                self.stats.cross_object_applied += cross_count;
                state.record_accepted(AcceptedUpdate {
                    current: trial_spliced,
                    func: candidate,
                    metadata: trial_meta,
                    bytes: after,
                    refs,
                    sites_applied: count,
                    used_pool_interns: batch_used_pool,
                    inlined_non_leaf: any_non_leaf,
                });
                return SpeedBatchOutcome::Committed;
            }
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
    #[allow(
        clippy::too_many_lines,
        reason = "atomic batch collect, pre-check, splice, clean, measure, cost-check, and fast-decline"
    )]
    fn try_same_callee_batch_at<'m>(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        sites: &[Site],
        criteria: &[Option<Criterion>],
        remaining_order: &[usize],
        batch_cx: SameCalleeBatchCx<'_>,
        lookup: SiteLookup<'_, 'm>,
    ) -> bool {
        let SameCalleeBatchCx {
            processed,
            failed_callees: batch_failed_callees,
            pre_blocked_blocks,
        } = batch_cx;
        let first_idx = remaining_order[0];
        let first = &sites[first_idx];
        if first.host_boundary
            || self.recursive.contains(&first.callee)
            || batch_failed_callees.contains(&first.callee)
            || pre_blocked_blocks.contains(&first.block)
        {
            return false;
        }
        let callee = &first.callee;
        let is_sole = (self.config.sole_referrer)(callee, state.caller);
        let first_in_loop = state.is_looping(first.block);
        let mut blocked_blocks: BTreeSet<RBlockId> = pre_blocked_blocks.clone();
        let mut batch_indices: Vec<usize> = Vec::new();
        for &idx in remaining_order {
            if processed[idx] {
                continue;
            }
            let s = &sites[idx];
            let s_in_loop = state.is_looping(s.block);
            if s.callee != *callee || s.host_boundary || s_in_loop != first_in_loop {
                blocked_blocks.insert(s.block);
                continue;
            }
            if blocked_blocks.contains(&s.block) {
                continue;
            }
            batch_indices.push(idx);
        }
        let min_batch = if is_sole { 2 } else { 3 };
        if batch_indices.len() < min_batch {
            return false;
        }
        let Some(Ok(callee_func)) = lookup.funcs.get(callee) else {
            return false;
        };
        let Some(provider) = lookup.metadata.get(callee) else {
            return false;
        };
        let callee_bytes = self.sizes.get(callee).copied().unwrap_or(u64::MAX);
        let trivial_leaf = trivial_pure_leaf(callee_func);
        // Fast pre-splice cap and probe-budget check matching `evaluate_site`: reject the
        // entire same-callee batch in O(1) without cloning/lowering oversized callers.
        let all_track_caller = batch_indices.iter().all(|&idx| sites[idx].has_track_caller);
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
            },
        );
        if blocked_by_cap || state.probe_budget_exhausted() {
            for &idx in &batch_indices {
                processed[idx] = true;
                self.stats.declined_budget += 1;
                self.stats.decline(InlineDecline::CostRejected);
            }
            return true;
        }
        let caller_uk = InternsPool::universe_key(state.metadata());
        let caller_universe = state.metadata().universe;
        let current_bytes = state.bytes();
        let mut trial_spliced = state.current.clone();
        let mut trial_meta = state.metadata().clone();
        let mut sentinel_origin: Option<OriginId> = None;
        let mut batch_used_pool = state.used_pool_interns();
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
            let Ok((prepared, next_meta, site_sentinel, site_cross)) =
                crate::profile::time("inline.prepare_callee", || {
                    self.prepare_callee_for_site(
                        &trial_meta,
                        provider,
                        callee,
                        callee_func,
                        origin,
                        site_abi,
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
            splice(&mut trial_spliced, site.block, site.op, &prepared);
            trial_meta = next_meta;
        }
        let table = &self.backend.interns_of(&trial_meta).types;
        let splice_ok = crate::profile::time("inline.splice_verify", || {
            trial_spliced
                .verify_carriers(table, observed_carriers(&trial_spliced))
                .is_ok()
        });
        if !splice_ok {
            batch_failed_callees.insert(callee.clone());
            return false;
        }
        let Ok(candidate) = crate::profile::time("inline.clean_candidate", || {
            clean_candidate(trial_spliced.clone(), table, sentinel_origin)
        }) else {
            batch_failed_callees.insert(callee.clone());
            return false;
        };
        state.probes = state.probes.saturating_add(1);
        let Some((after, refs)) = crate::profile::time("inline.measure", || {
            self.measure_with_pool(state.caller, &candidate, &trial_meta)
        }) else {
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
            let speed_hot_loop =
                first_in_loop && callee_is_leaf && callee_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT;
            let speed_tiny_leaf = speed_tiny_exempt
                || (callee_is_leaf
                    && (callee_bytes <= 180
                        || ((callee_func.sig.abi.inline.wants_inline() || all_track_caller)
                            && callee_bytes <= 384)));
            let speed_budget_free = speed_hot_loop || speed_tiny_leaf;
            let size_limit = if speed_tiny_exempt {
                state
                    .limit
                    .max(SPEED_HOT_LOOP_CALLER_CAP)
                    .max(max_growth_bound)
            } else if speed_budget_free {
                state.limit.max(SPEED_HOT_LOOP_CALLER_CAP)
            } else if is_sole && (net <= 0 || callee_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT) {
                state.limit.max(SPEED_CALLER_CAP)
            } else {
                state.limit
            };
            let charge = net.max(0);
            let ticket = self
                .cost
                .try_batch_ticket(charge, speed_tiny_leaf, speed_budget_free);
            if ticket.is_none() {
                self.stats.hit_program_budget = true;
            }
            if after <= size_limit && after <= max_growth_bound {
                ticket
            } else {
                None
            }
        } else {
            let size_limit = if is_sole && net <= 0 {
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
            let count = batch_indices.len() as u32;
            let cross = count * u32::from(!std::ptr::eq(caller_universe, provider.universe));
            for &idx in &batch_indices {
                processed[idx] = true;
            }
            state.used_budget_check |= self.cost.commit(ticket);
            self.stats.cross_object_applied += cross;
            state.record_accepted(AcceptedUpdate {
                current: trial_spliced,
                func: candidate,
                metadata: trial_meta,
                bytes: after,
                refs,
                sites_applied: count,
                used_pool_interns: batch_used_pool,
                inlined_non_leaf: !callee_is_inline_leaf(callee_func),
            });
            return true;
        }

        // Batch grew: for large cold callers with many calls to a growing callee, probe one
        // representative site; if it also fails cost rejection, avoid re-lowering the entire
        // giant caller O(K) times.
        batch_failed_callees.insert(callee.clone());
        let allow_fast_decline = if self.cost.is_speed() {
            !first_in_loop
                && !is_speed_tiny_exempt(callee_func, callee_bytes, trivial_leaf)
                && batch_indices.len() >= 4
                && state.current.blocks.len() >= 32
                && delta > 0
        } else {
            !is_sole
                && !first_in_loop
                && !trivial_leaf
                && callee_bytes > 36
                && batch_indices.len() >= 4
                && state.current.blocks.len() >= 64
                && delta > 0
        };
        if allow_fast_decline {
            let before_applied = state.applied_here();
            processed[first_idx] = true;
            let criterion = criteria[first_idx].expect("batch head site qualified");
            self.try_inline_site(state, first, criterion, lookup);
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
    fn site_is_repr_sole_exempt(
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
        let callee_bytes = self.sizes.get(&site.callee).copied().unwrap_or(u64::MAX);
        if callee_bytes > SPEED_REPR_SOLE_CALLEE_FOOTPRINT
            || !(self.config.sole_referrer)(&site.callee, state.caller)
        {
            return false;
        }
        let (Some(Ok(callee_func)), Some(provider)) = (
            lookup.funcs.get(&site.callee),
            lookup.metadata.get(&site.callee),
        ) else {
            return false;
        };
        is_repr_unlocking_sole_leaf(callee_func, &self.backend.interns_of(provider).types)
            && count_item_refs(
                &state.current,
                self.backend.interns_of(state.metadata()),
                site.callee.as_str(),
            ) == 1
    }

    /// Exact pre-splice size-cap check matching [`CostModel::evaluate_site`], rejecting oversized
    /// sites before cloning, cleaning, and lowering the caller.
    fn site_blocked_by_cap(&self, state: &CallerState<'_, '_>, q: &SiteCapQuery<'_>) -> bool {
        let speed = self.cost.is_speed();
        let current_bytes = state.bytes();
        if speed && q.repr_sole_exempt {
            return current_bytes > SPEED_REPR_SOLE_CALLER_CAP;
        }
        let speed_tiny_exempt =
            speed && is_speed_tiny_exempt(q.callee_func, q.callee_bytes, q.trivial_leaf);
        let small_sole_exempt = speed
            && q.is_sole
            && q.callee_bytes <= 512
            && current_bytes <= SPEED_SMALL_SOLE_CALLER_CAP;
        if speed_tiny_exempt || small_sole_exempt {
            return current_bytes > state.speed_exempt_limit();
        }
        let max_size_limit = if speed {
            let callee_is_leaf = callee_is_inline_leaf(q.callee_func);
            let speed_hot_loop =
                q.in_loop && callee_is_leaf && q.callee_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT;
            let speed_tiny_leaf = callee_is_leaf
                && (q.callee_bytes <= 180
                    || ((q.callee_func.sig.abi.inline.wants_inline() || q.has_track_caller)
                        && q.callee_bytes <= 384));
            let speed_sole_loop = q.is_sole
                && ((q.in_loop && q.callee_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT)
                    || (self.recursive.contains(state.caller) && q.callee_bytes <= 1_024));
            if speed_hot_loop || speed_tiny_leaf || speed_sole_loop {
                state.limit.max(SPEED_HOT_LOOP_CALLER_CAP)
            } else if q.is_sole {
                state.limit.max(SPEED_CALLER_CAP)
            } else {
                state.limit
            }
        } else if q.is_sole {
            state.limit.max(16_384)
        } else {
            state.limit
        };
        current_bytes > max_size_limit.saturating_add(512)
    }

    /// Evaluates, splices, cleans, measures, and cost-checks one candidate call site.
    ///
    /// Leaves `state` untouched on any decline so no manual rollback is needed.
    fn try_inline_site<'m>(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        site: &Site,
        criterion: Criterion,
        lookup: SiteLookup<'_, 'm>,
    ) {
        let is_sole = (self.config.sole_referrer)(&site.callee, state.caller);
        if site.host_boundary
            && count_item_refs(
                &state.current,
                self.backend.interns_of(state.metadata()),
                site.callee.as_str(),
            ) != 1
        {
            self.stats.decline(InlineDecline::HostBoundary);
            return;
        }
        let Some(Ok(callee_func)) = lookup.funcs.get(&site.callee) else {
            return;
        };
        let callee_bytes = self.sizes.get(&site.callee).copied().unwrap_or(u64::MAX);
        let trivial_leaf = trivial_pure_leaf(callee_func);
        let in_loop = state.is_looping(site.block);
        let repr_sole_exempt = self.site_is_repr_sole_exempt(state, site, lookup);
        // Fast pre-splice cap and probe-budget check: if this site is over the exact
        // `size_limit` `evaluate_site` can grant (leaving 512 B headroom in case constant folding
        // shrinks the caller below the cap), or if a large caller exhausted its probe budget,
        // reject immediately without cloning, cleaning, lowering, and pretty-printing the caller.
        let over_cap = self.site_blocked_by_cap(
            state,
            &SiteCapQuery {
                callee_func,
                callee_bytes,
                is_sole,
                in_loop,
                has_track_caller: site.has_track_caller,
                trivial_leaf,
                repr_sole_exempt,
            },
        );
        if over_cap || state.probe_budget_exhausted() {
            self.stats.declined_budget += 1;
            self.stats.decline(InlineDecline::CostRejected);
            return;
        }
        let iterator_step = lookup.metadata.get(&site.callee).is_some_and(|meta| {
            bounded_iterator_step(callee_func, &self.backend.interns_of(meta).types)
        });
        let Some(provider) = lookup.metadata.get(&site.callee) else {
            return;
        };
        let Some(call_op) = state.current.blocks[site.block].op(site.op) else {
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
            caller_caller_location: state.current.sig.abi.caller_location,
            track_caller: site_track_caller,
        };
        let (callee_func, imported, sentinel_assert_origin, cross_universe) =
            match crate::profile::time("inline.prepare_callee", || {
                self.prepare_callee_for_site(
                    state.metadata(),
                    provider,
                    &site.callee,
                    callee_func,
                    origin,
                    site_abi,
                )
            }) {
                Ok(value) => value,
                Err(reason) => {
                    self.stats.decline(reason);
                    return;
                }
            };
        let table = &self.backend.interns_of(&imported).types;
        let mut spliced = state.current.clone();
        let splice_ok = crate::profile::time("inline.splice_verify", || {
            splice(&mut spliced, site.block, site.op, &callee_func);
            spliced
                .verify_carriers(table, observed_carriers(&spliced))
                .is_ok()
        });
        if !splice_ok {
            self.stats.decline(InlineDecline::SpliceInvalid);
            return;
        }
        // Clean a clone so the remaining collected sites keep their block/op positions.
        // Price and retain the same verified shape, including merges, cell unboxing, and DCE cleanup.
        let candidate = match crate::profile::time("inline.clean_candidate", || {
            clean_candidate(spliced.clone(), table, sentinel_assert_origin)
        }) {
            Ok(candidate) => candidate,
            Err(reason) => {
                self.stats.decline(reason);
                return;
            }
        };
        state.probes = state.probes.saturating_add(1);
        let Some((after, refs)) = crate::profile::time("inline.measure", || {
            self.measure_with_pool(state.caller, &candidate, &imported)
        }) else {
            self.stats.decline(InlineDecline::CostUnavailable);
            return;
        };
        if site.host_boundary && refs.contains(&site.callee) {
            self.stats.decline(InlineDecline::HostBoundary);
            return;
        }
        // The sole-referrer oracle excludes public and explicitly rooted items. Credit deletion
        // only after the emitted caller also lost every reference to the callee, including
        // function-pointer constants and retained indirect uses in this caller.
        let removed = if is_sole && !refs.contains(&site.callee) {
            self.sizes.get(&site.callee).copied().unwrap_or_default()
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
            in_loop: state.is_looping(site.block),
            limit: state.limit,
            bytes: current_bytes,
            after,
            callee_bytes,
            removed,
            trivial_leaf,
            iterator_step,
            repr_sole_exempt: repr_sole_exempt && !refs.contains(&site.callee),
            callee_func: &callee_func,
        }) {
            Ok(ticket) => ticket,
            Err(reason) => {
                // `cost.budget`: the whole site is reverted, never a partial inline.
                let delta = after as i64 - current_bytes as i64;
                if self.cost.growth + delta.max(MIN_SITE_CHARGE) > self.cost.budget as i64 {
                    self.stats.hit_program_budget = true;
                }
                self.stats.declined_budget += 1;
                self.stats.decline(reason);
                return;
            }
        };
        state.used_budget_check |= self.cost.commit(ticket);
        if self.recursive.contains(&site.callee) {
            self.mutual_inlined.push(site.callee.clone());
        }
        self.stats.cross_object_applied +=
            u32::from(!std::ptr::eq(state.metadata().universe, provider.universe));
        let caller_uk = InternsPool::universe_key(state.metadata());
        let used_pool = cross_universe || self.committed_universes.contains(&caller_uk);
        state.record_accepted(AcceptedUpdate {
            current: spliced,
            func: candidate,
            metadata: imported,
            bytes: after,
            refs,
            sites_applied: 1,
            used_pool_interns: used_pool,
            inlined_non_leaf: !callee_is_inline_leaf(&callee_func),
        });
    }

    /// Atomically splices all `remaining` sites of sole-caller `callee` into a cloned trial copy
    /// of `state`, returning [`InlinedBatch`] only if verification, cleanup, and cost all pass.
    fn try_inline_sole_caller_batch<'m>(
        &mut self,
        state: &mut CallerState<'_, 'm>,
        callee: &JsName,
        remaining: &[Site],
        callee_func: &Func,
        provider: &Metadata<'m>,
    ) -> Result<InlinedBatch<'m>, InlineDecline> {
        let callee_bytes = self.sizes.get(callee).copied().unwrap_or(u64::MAX);
        let current_bytes = state.bytes();
        let caller_universe = state.metadata().universe;
        let mut trial_func = state.current.clone();
        let mut trial_meta = state.metadata().clone();
        let mut sentinel_origin: Option<OriginId> = None;
        let caller_uk = InternsPool::universe_key(state.metadata());
        let mut batch_used_pool = state.used_pool_interns();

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
            let (prepared, next_meta, site_sentinel, site_cross) = self.prepare_callee_for_site(
                &trial_meta,
                provider,
                callee,
                callee_func,
                origin,
                site_abi,
            )?;
            batch_used_pool |= site_cross || self.committed_universes.contains(&caller_uk);
            if sentinel_origin.is_none() {
                sentinel_origin = site_sentinel;
            }
            splice(&mut trial_func, site.block, site.op, &prepared);
            trial_meta = next_meta;
        }
        if trial_func
            .verify_carriers(
                &self.backend.interns_of(&trial_meta).types,
                observed_carriers(&trial_func),
            )
            .is_err()
        {
            return Err(InlineDecline::SpliceInvalid);
        }

        let candidate = clean_candidate(
            trial_func,
            &self.backend.interns_of(&trial_meta).types,
            sentinel_origin,
        )?;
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
        let size_limit = state.limit.max(16_384);
        if debug_func_filter().is_some_and(|filter| state.caller.as_str().contains(filter)) {
            eprintln!(
                "inline-batch {:?} <- {callee:?} ({} sites): before={current_bytes}, after={after}, callee={callee_bytes}, delta={delta}, removed={removed}, net={net}, limit={size_limit}",
                state.caller,
                remaining.len(),
            );
        }
        if net > 0 || after > size_limit || after > current_bytes.saturating_add(callee_bytes) {
            return Err(InlineDecline::CostRejected);
        }
        let cross_object =
            (remaining.len() as u32) * u32::from(!std::ptr::eq(caller_universe, provider.universe));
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
    fn prepare_callee_for_site<'m>(
        &mut self,
        current_metadata: &Metadata<'m>,
        provider: &Metadata<'m>,
        callee: &JsName,
        callee_func: &Func,
        origin: OriginId,
        site_abi: CallSiteAbi,
    ) -> Result<(Func, Metadata<'m>, Option<OriginId>, bool), InlineDecline> {
        let (mut callee_func, mut imported, cross_universe) =
            self.backend
                .import(current_metadata, provider, callee, callee_func, origin)?;
        let mut sentinel_assert_origin = None;
        if callee_func.sig.abi.caller_location
            && callee_func.params().len() == site_abi.args_len + 1
        {
            for block in &mut callee_func.blocks {
                for mut op in block.all_ops_mut() {
                    let needs_sentinel = match &op.kind {
                        OpKind::Assert { msg, .. } if !is_optional_assert(&op.kind) => {
                            !try_import_assert_panic_dep(&mut imported, provider, msg)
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
                let imported_interns = self.backend.interns_of(&imported);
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
            for block in &callee_func.blocks {
                for op in block.all_ops() {
                    if let OpKind::Assert { msg, .. } = &op.kind {
                        if !is_optional_assert(&op.kind) {
                            let _ = try_import_assert_panic_dep(&mut imported, provider, msg);
                        }
                    }
                }
            }
        }
        Ok((
            callee_func,
            imported,
            sentinel_assert_origin,
            cross_universe,
        ))
    }

    /// The criterion one located site meets, if any (the checks that need the graph and interns
    /// were made when the site was collected). The loop shape is checked first: it is the one that
    /// may grow, so a site meeting it and a size criterion keeps the wider allowance.
    fn qualifies_on(
        &self,
        caller: &JsName,
        func: &Func,
        metadata: &Metadata<'_>,
        looping: &IndexVec<RBlockId, bool>,
        site: &Site,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    ) -> Option<Criterion> {
        let callee = &site.callee;
        let table = &self.backend.interns_of(metadata).types;
        let speed = self.cost.is_speed();
        if site.host_boundary {
            return (self.config.sole_referrer)(callee, caller).then_some(Criterion::SoleCaller);
        }
        let callee_bytes = self.sizes.get(callee).copied().unwrap_or(u64::MAX);
        if speed {
            // Check loop sites BEFORE `#[inline]` hints so hot-loop helpers (e.g. `Ord::min`,
            // `Vec::len`, `Vec::index`, `Range::into_iter`, `compare$closure_1`) receive the wider
            // `LoopVirtualizable` budget and slack instead of being shadowed by `InlineHint`.
            if looping.get(site.block).copied().unwrap_or(false)
                && callee_bytes <= SPEED_LOOP_CALLEE_FOOTPRINT
            {
                return Some(Criterion::LoopVirtualizable);
            }
            if let Some(Ok(callee_func)) = funcs.get(callee) {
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
            || funcs
                .get(callee)
                .and_then(|res| res.as_ref().ok())
                .is_some_and(|f| trivial_pure_leaf(f))
        {
            return Some(Criterion::SmallCallee);
        }
        // Under `ReleaseSpeed` + `js-str=bytes`, inline leaf callees (up to the `#[inline(always)]`
        // footprint, e.g. `Vec<u8>::extend_from_slice`) at sites passing a `&str`-derived `&[u8]`
        // (`s.as_bytes()`), exposing `copy_nonoverlapping` to `ByteView` so `__rt.bstr_bytes(s)`
        // collapses directly into `__rt.bstr_copy_to(s, ...)`. Cold literal `&[u8; N]` sites stay
        // outlined.
        if speed
            && self.config.allow_std_post_repr
            && !self.config.fat_str
            && self.config.str_repr == crate::opts::StrRepr::Bytes
            && callee_bytes <= SPEED_INLINE_ALWAYS_FOOTPRINT
            && funcs
                .get(callee)
                .and_then(|res| res.as_ref().ok())
                .is_some_and(|f| callee_is_inline_leaf(f))
            && site_has_str_derived_byte_slice_arg(func, table, site)
        {
            return Some(Criterion::InlineHint);
        }
        None
    }
}

/// Read-only site-collection context shared by [`InlineCx`] (serial pre-step) and
/// [`CallerWorker`] (silent re-collection for multi-site sole-caller batching).
struct SiteCollector<'a> {
    config: &'a InlineConfig<'a>,
    policy: CostPolicy,
    pool: &'a InternsPool,
    recursive: &'a HashSet<JsName>,
    base_mutual_callees: &'a BTreeSet<JsName>,
    local_mutual_callees: &'a [JsName],
}

impl SiteCollector<'_> {
    const fn is_speed(&self) -> bool {
        self.policy.is_speed()
    }

    fn is_mutual_callee_inlined(&self, callee: &JsName) -> bool {
        self.base_mutual_callees.contains(callee) || self.local_mutual_callees.contains(callee)
    }

    /// The candidate call sites of one caller, in block-and-op order.
    fn collect_sites(
        &self,
        caller: &JsName,
        func: &Func,
        caller_metadata: &Metadata<'_>,
        lookup: SiteLookup<'_, '_>,
        mut stats: Option<&mut InlineStats>,
    ) -> Vec<Site> {
        let caller_interns = self.pool.interns_of(caller_metadata);
        let cx = CollectSiteCx {
            caller,
            func,
            caller_metadata,
            caller_interns,
            lookup,
            caller_retargets: self.config.call_retargets.and_then(|map| map.get(caller)),
            direct_site_counts: if self.is_speed() {
                count_direct_sites(func, caller_interns)
            } else {
                BTreeMap::new()
            },
        };
        let mut sites = Vec::new();
        for (block_id, block) in func.blocks.iter_enumerated() {
            for op_index in 0..block.op_count() {
                match self.evaluate_call_site(&cx, block_id, op_index) {
                    Some(Ok(site)) => sites.push(site),
                    Some(Err(reason)) => {
                        if let Some(stats) = stats.as_deref_mut() {
                            stats.decline(reason);
                        }
                    }
                    None => {}
                }
            }
        }
        sites
    }

    /// Evaluates one op in `cx.func` as a candidate inline call site.
    ///
    /// Returns `None` for non-direct-call ops (or unresolved link names) that do not record an
    /// inline decline, `Some(Err(reason))` for declined direct call sites, and `Some(Ok(site))`
    /// for accepted candidates.
    fn evaluate_call_site(
        &self,
        cx: &CollectSiteCx<'_, '_>,
        block_id: RBlockId,
        op_index: usize,
    ) -> Option<Result<Site, InlineDecline>> {
        let speed = self.is_speed();
        let block = &cx.func.blocks[block_id];
        let op = block.op(op_index)?;
        let OpKind::Call {
            callee: RCallee::Direct { item, link_name },
            args,
            track_caller,
            semantic,
        } = &op.kind
        else {
            return None;
        };
        if cx
            .caller_retargets
            .is_some_and(|retargets| retargets.contains_key(item))
        {
            return Some(Err(InlineDecline::ReprRetarget));
        }
        let is_invoke = block.is_invoke_op(op_index);
        if is_invoke {
            let unwind_uses_result = matches!(
                &block.term,
                RTerm::Invoke { unwind, .. }
                    if op.result.is_some_and(|r| unwind.args.contains(&r))
            );
            if !speed || unwind_uses_result {
                return Some(Err(InlineDecline::ExceptionalControlFlow));
            }
        }
        if !self.call_semantic_allowed(cx.func, cx.caller_interns, semantic, args)
            || semantic.is_host()
        {
            return Some(Err(InlineDecline::SemanticBoundary));
        }
        let name = cx.caller_interns.str(*link_name)?;
        if self
            .config
            .call_retargets
            .and_then(|map| map.get(name))
            .is_some_and(|retargets| !retargets.is_empty())
        {
            return Some(Err(InlineDecline::ReprRetarget));
        }
        if name == cx.caller.as_str() {
            return Some(Err(InlineDecline::RecursiveBudget));
        }
        let callee = JsName::new(name.to_owned());
        if self.recursive.contains(&callee) && !self.can_inline_recursive_callee(cx, &callee, name)
        {
            return Some(Err(InlineDecline::RecursiveBudget));
        }
        // An item with recorded zombies owes the link step its compile-time diagnostic chain;
        // splicing its body would drop the item and silence the errors.
        if !(self.config.zombie_free)(&callee) {
            return Some(Err(InlineDecline::Zombie));
        }
        let Some(callee_metadata) = cx.lookup.metadata.get(&callee) else {
            return Some(Err(InlineDecline::MetadataUnavailable));
        };
        if !cx.caller_metadata.compatible(callee_metadata) {
            return Some(Err(InlineDecline::ObjectIncompatible));
        }
        let Some(Ok(callee_func)) = cx.lookup.funcs.get(&callee) else {
            return Some(Err(InlineDecline::BodyUnavailable));
        };
        let callee_interns = self.pool.interns_of(callee_metadata);
        if is_invoke && !callee_invoke_safe(callee_func, callee_interns) {
            return Some(Err(InlineDecline::ExceptionalControlFlow));
        }
        if cx
            .caller_retargets
            .is_some_and(|retargets| callee_retargets_collide(callee_func, retargets))
        {
            return Some(Err(InlineDecline::ReprRetarget));
        }
        if callee_func.sig.abi.inline.is_never() {
            return Some(Err(InlineDecline::Never));
        }
        if self.is_protected_callee(&callee, callee_func, callee_interns)
            || self.is_protected_const_encode_utf8_site(
                cx.func,
                block_id,
                callee.as_str(),
                callee_func,
                args,
            )
        {
            return Some(Err(InlineDecline::SemanticBoundary));
        }
        let is_sole_caller = (self.config.sole_referrer)(&callee, cx.caller);
        let allow_host_boundary =
            is_sole_caller && count_item_refs(cx.func, cx.caller_interns, callee.as_str()) == 1;
        let site_abi = CallSiteAbi {
            args_len: args.len(),
            caller_caller_location: cx.func.sig.abi.caller_location,
            track_caller: *track_caller,
        };
        if let Some(reason) = Self::body_decline(
            self.config,
            speed,
            callee_func,
            callee_interns,
            cx.caller_interns,
            site_abi,
            allow_host_boundary,
        ) {
            return Some(Err(reason));
        }
        if has_non_baseline_carrier(cx.func, callee_func, args, op.result) {
            return Some(Err(InlineDecline::CarrierConversionUnsupported));
        }
        Some(Ok(Site {
            block: block_id,
            op: op_index,
            callee,
            has_track_caller: track_caller.is_tracked()
                || (callee_func.sig.abi.caller_location && unused_caller_location(callee_func)),
            host_boundary: callee_has_host_boundary(callee_func, callee_interns, speed),
        }))
    }

    /// Whether a direct call's [`CallSemantic`] is eligible for inlining in this phase.
    fn call_semantic_allowed(
        &self,
        func: &Func,
        caller_interns: &Interns,
        semantic: &CallSemantic,
        args: &[ValueId],
    ) -> bool {
        let speed = self.is_speed();
        match semantic {
            CallSemantic::Ordinary => true,
            CallSemantic::Standard(std_op) if std_op.is_type_id_cmp() => true,
            CallSemantic::RawParts if self.config.allow_std_post_repr => true,
            // A `str` identity (`js-str=bytes` only) stays a call: `lower/js/call.rs` spells it as
            // the string operation it is, which inlining its body would take away.
            CallSemantic::Standard(std_op)
                if (!self.config.fat_str
                    && (std_op.is_str()
                        || std_op.is_native_string()
                        || std_op.is_fast_str_op()))
                    || std_op.is_typed_heap()
                    || std_op.is_native_vec() =>
            {
                false
            }
            CallSemantic::Standard(std_op) if self.config.allow_std_post_repr => {
                !crate::lower::semantic_ops::fmt_kernel::is_format_machinery(*std_op)
                    && !matches!(
                        std_op,
                        crate::jir::semantic::StandardOperation::F64FromStr
                            | crate::jir::semantic::StandardOperation::F32FromStr
                            | crate::jir::semantic::StandardOperation::SliceSort
                            | crate::jir::semantic::StandardOperation::SliceSortCmp
                    )
                    && !(!self.config.fat_str
                        && self.config.str_repr == crate::opts::StrRepr::Bytes
                        && matches!(
                            std_op,
                            crate::jir::semantic::StandardOperation::StringAsStr
                                | crate::jir::semantic::StandardOperation::StrToLowercase
                                | crate::jir::semantic::StandardOperation::StrToUppercase
                        ))
                    && !(speed
                        && *std_op == crate::jir::semantic::StandardOperation::VecResize
                        && args.first().is_some_and(|&recv| {
                            is_ta_vec_resize_receiver(caller_interns, func.values[recv].ty)
                        }))
            }
            _ => false,
        }
    }

    /// Under `ReleaseSpeed`, allows inlining a single-callsite sole-caller mutually recursive
    /// helper when `callee` is not directly self-recursive. Splicing eliminates `callee`, converts
    /// its back-edge into direct self-recursion on `caller`, and prevents downstream minifiers
    /// from turning `callee` into a hot closure IIFE.
    fn can_inline_recursive_callee(
        &self,
        cx: &CollectSiteCx<'_, '_>,
        callee: &JsName,
        name: &str,
    ) -> bool {
        self.is_speed()
            && (self.config.sole_referrer)(callee, cx.caller)
            && !self.is_mutual_callee_inlined(callee)
            && cx.direct_site_counts.get(name).copied().unwrap_or(0) == 1
            && cx
                .lookup
                .funcs
                .get(callee)
                .and_then(|r| r.as_ref().ok())
                .is_some_and(|cf| {
                    cx.lookup.metadata.get(callee).is_some_and(|cm| {
                        !directly_calls_self(cf, self.pool.interns_of(cm), callee)
                    })
                })
    }

    /// Whether `callee` is a protected container drop glue or standard operation whose identity
    /// must remain intact as a direct call boundary.
    fn is_protected_callee(
        &self,
        callee: &JsName,
        callee_func: &Func,
        callee_interns: &Interns,
    ) -> bool {
        let speed = self.is_speed();
        let is_nonempty_drop_glue = speed
            && callee.as_str().starts_with("core$ptr$drop_glue$")
            && callee_func.sig.arguments.len() == 1
            && !(callee_func.blocks.len() == 1
                && callee_func.blocks[RBlockId(0)].plain_ops.is_empty()
                && matches!(
                    callee_func.blocks[RBlockId(0)].term,
                    mires_jir_ssa::repr::RTerm::Return(None)
                ));
        let is_protected_drop_glue = is_nonempty_drop_glue
            && callee_func
                .sig
                .arguments
                .first()
                .and_then(|&arg_ty| callee_interns.types.pointee(arg_ty))
                .and_then(|pt| callee_interns.types.get(pt))
                .is_some_and(|d| {
                    (!self.config.fat_str
                        && self.config.str_repr == crate::opts::StrRepr::Bytes
                        && d.candidate()
                            == rcgjs_object::jir::types::RepresentationCandidate::String)
                        || (d.candidate() == rcgjs_object::jir::types::RepresentationCandidate::Vec
                            && d.allocator() == rcgjs_object::jir::types::AllocatorIdentity::Global)
                });
        let is_pre_repr_map_callee = !self.config.allow_std_post_repr
            && is_pre_repr_protected_map_callee(callee, callee_func, callee_interns);
        is_protected_drop_glue
            || is_pre_repr_map_callee
            || self.is_static_protected_standard_callee(callee_func, callee_interns)
            || self.is_protected_core_slice_op(callee.as_str(), callee_func, callee_interns)
    }

    /// Protects authenticated `core` slice/pointer operations lowered directly by `lower/js/call/slice_ops.rs`
    /// (`slice::reverse`, `slice::reverse::revswap`, `ptr::swap_nonoverlapping`, and non-`u8` primitive
    /// `slice::cmp` / `SliceOrd::compare`) so bottom-up inlining does not splice their slow generic bodies
    /// before direct lowering runs.
    fn is_protected_core_slice_op(
        &self,
        callee_name: &str,
        callee_func: &Func,
        callee_interns: &Interns,
    ) -> bool {
        if callee_func.sig.abi.caller_location
            || !self
                .config
                .items
                .get(&callee_func.item)
                .is_some_and(|e| e.is_core)
        {
            return false;
        }
        is_core_slice_reverse_link_name(callee_name)
            || is_core_slice_revswap_link_name(callee_name)
            || is_core_ptr_swap_nonoverlapping_link_name(callee_name)
            || (is_core_slice_cmp_link_name(callee_name)
                && is_protected_primitive_slice_cmp(callee_func, &callee_interns.types))
    }

    /// Keeps constant-char `core::char::methods::{encode_utf8_raw,encode_utf8}` sites intact under
    /// `js-str=bytes` so `str_ops::try_lower_encode_utf8_raw` can fold and elide the `[0u8; 4]`
    /// scratch buffer, while still allowing dynamic-char sites to inline normally.
    fn is_protected_const_encode_utf8_site(
        &self,
        caller_func: &Func,
        block_id: RBlockId,
        callee_name: &str,
        callee_func: &Func,
        args: &[ValueId],
    ) -> bool {
        if self.config.fat_str
            || self.config.str_repr != crate::opts::StrRepr::Bytes
            || callee_func.sig.abi.caller_location
            || !self
                .config
                .items
                .get(&callee_func.item)
                .is_some_and(|e| e.is_core)
            || !is_core_encode_utf8_const_link_name(callee_name)
        {
            return false;
        }
        args.first()
            .is_some_and(|&ch| is_const_char_arg(caller_func, block_id, ch))
    }

    fn is_static_protected_standard_callee(
        &self,
        callee_func: &Func,
        callee_interns: &Interns,
    ) -> bool {
        let speed = self.is_speed();
        self.config
            .items
            .get(&callee_func.item)
            .and_then(|entry| entry.standard)
            .is_some_and(|op| {
                crate::lower::semantic_ops::fmt_kernel::is_format_machinery(op)
                    || crate::lower::semantic_ops::num::is_float_from_str(op)
                    || matches!(
                        op,
                        crate::jir::semantic::StandardOperation::SliceSort
                            | crate::jir::semantic::StandardOperation::SliceSortCmp
                    )
                    || op.is_typed_heap()
                    || (!self.config.fat_str && op.is_native_string())
                    || op.is_native_vec()
                    || (!self.config.fat_str && op.is_fast_str_op())
                    || (!self.config.fat_str
                        && self.config.str_repr == crate::opts::StrRepr::Bytes
                        && matches!(
                            op,
                            crate::jir::semantic::StandardOperation::StrToLowercase
                                | crate::jir::semantic::StandardOperation::StrToUppercase
                        ))
                    || (speed
                        && op == crate::jir::semantic::StandardOperation::VecResize
                        && callee_func.sig.arguments.first().is_some_and(|&arg_ty| {
                            is_ta_vec_resize_receiver(callee_interns, arg_ty)
                        }))
            })
    }

    /// The semantic boundary preventing a callee body from being spliced at this site.
    fn body_decline(
        config: &InlineConfig<'_>,
        speed: bool,
        callee: &Func,
        interns: &Interns,
        caller_interns: &Interns,
        site_abi: CallSiteAbi,
        allow_host_boundary: bool,
    ) -> Option<InlineDecline> {
        let items = config.items;
        let args = site_abi.args_len;
        let caller_caller_location = site_abi.caller_caller_location;
        let site_track_caller = site_abi.track_caller;

        let site_concrete = site_track_caller.site();
        let site_forwards = site_track_caller.is_forward()
            || (caller_caller_location && site_track_caller.is_none());
        let site_is_not_tracked = site_track_caller.is_not_tracked();

        if callee.has_invoke() && !(speed && callee_has_only_noop_invokes(callee)) {
            return Some(InlineDecline::ExceptionalControlFlow);
        }
        let expected_params = if callee.sig.abi.caller_location {
            if site_is_not_tracked {
                return Some(InlineDecline::TrackCallerUnavailable);
            }
            let can_bind_used_loc = site_concrete.is_some_and(|fact| {
                caller_interns.source_fact(fact).is_some()
                    && callee
                        .params()
                        .last()
                        .and_then(|p| location_param_fields(&interns.types, callee.values[*p].ty))
                        .is_some()
            });
            if callee.params().len() == args + 1
                && (unused_caller_location(callee) || can_bind_used_loc)
            {
                args + 1
            } else {
                return Some(InlineDecline::TrackCallerUnavailable);
            }
        } else if site_track_caller.is_tracked() {
            return Some(InlineDecline::TrackCallerUnavailable);
        } else {
            args
        };
        if (!speed && callee.sig.abi.spread.is_some())
            || callee.blocks.is_empty()
            || callee.params().len() != expected_params
        {
            return Some(InlineDecline::AbiUnsupported);
        }
        let forwards_caller_location = site_forwards;
        callee
            .blocks
            .iter()
            .flat_map(|block| block.all_ops())
            .find_map(|op| match &op.kind {
                // Resume assertions identify coroutine bodies until JIR-R carries a dedicated flag.
                OpKind::Assert {
                    msg:
                        RAssertMessage::ResumedAfterReturn(_)
                        | RAssertMessage::ResumedAfterPanic(_)
                        | RAssertMessage::ResumedAfterDrop(_),
                    ..
                } => Some(InlineDecline::CoroutineUnsupported),
                OpKind::Assert { .. }
                    if callee.sig.abi.caller_location
                        && !forwards_caller_location
                        && site_concrete.is_none() =>
                {
                    Some(InlineDecline::TrackCallerUnavailable)
                }
                // The original item owes the linker its compile-time required-by diagnostic.
                OpKind::Zombie(_) => Some(InlineDecline::Zombie),
                OpKind::Intrinsic {
                    name,
                    track_caller: inner_tc,
                    ..
                } if interns.str(*name) == Some("caller_location") => {
                    let ok = speed
                        && (inner_tc.site().is_some()
                            || (callee.sig.abi.caller_location
                                && (site_concrete.is_some() || forwards_caller_location)));
                    (!ok).then_some(InlineDecline::TrackCallerUnavailable)
                }
                // Host and template lowering may own item-local bindings and observable ordering.
                _ if !allow_host_boundary && is_host_boundary_op(&op.kind, interns, speed) => {
                    Some(InlineDecline::HostBoundary)
                }
                // Do not inline bodies that call the raw global allocator directly: splicing a
                // stdlib allocator call into a non-stdlib user function triggers `byte_views`'s
                // conservative `direct_alloc` fallback and forces the ES6 Proxy byte-view shim
                // across the whole program.
                OpKind::Call {
                    callee: inner_callee,
                    ..
                } if is_direct_alloc_call(inner_callee, interns) => {
                    Some(InlineDecline::SemanticBoundary)
                }
                OpKind::Call {
                    track_caller: CallerLocation::NotTracked,
                    ..
                } => None,
                OpKind::Call {
                    track_caller: CallerLocation::Forward,
                    ..
                } if callee.sig.abi.caller_location => (site_concrete.is_none()
                    && !forwards_caller_location)
                    .then_some(InlineDecline::TrackCallerUnavailable),
                OpKind::Call {
                    callee: inner_callee,
                    args: inner_args,
                    track_caller: CallerLocation::None,
                    ..
                } if callee.sig.abi.caller_location => match inner_callee {
                    RCallee::Direct { item, .. } => {
                        let Some(entry) = items.get(item) else {
                            return Some(InlineDecline::TrackCallerUnavailable);
                        };
                        if entry.params
                            != Some(inner_args.len() + usize::from(entry.caller_location))
                            || (entry.caller_location
                                && site_concrete.is_none()
                                && !forwards_caller_location)
                        {
                            Some(InlineDecline::TrackCallerUnavailable)
                        } else {
                            None
                        }
                    }
                    RCallee::Foreign { .. }
                    | RCallee::Runtime { .. }
                    | RCallee::Indirect { .. } => None,
                    _ => Some(InlineDecline::TrackCallerUnavailable),
                },
                _ => None,
            })
    }
}

/// Shared caller-level inputs for [`InlineCx::collect_sites`] and its helper checks.
struct CollectSiteCx<'a, 'm> {
    caller: &'a JsName,
    func: &'a Func,
    caller_metadata: &'a Metadata<'m>,
    caller_interns: &'a Interns,
    lookup: SiteLookup<'a, 'm>,
    caller_retargets: Option<&'a crate::lower::CallRetargets>,
    direct_site_counts: BTreeMap<&'a str, usize>,
}

/// Counts direct non-host call sites per callee link name inside `func`.
fn count_direct_sites<'a>(func: &Func, interns: &'a Interns) -> BTreeMap<&'a str, usize> {
    let mut counts: BTreeMap<&'a str, usize> = BTreeMap::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                semantic,
                ..
            } = &op.kind
            {
                if !semantic.is_host() {
                    if let Some(name) = interns.str(*link_name) {
                        *counts.entry(name).or_default() += 1;
                    }
                }
            }
        }
    }
    counts
}

/// Whether `callee_func` directly invokes or drops any item retargeted by its caller.
fn callee_retargets_collide(
    callee_func: &Func,
    caller_retargets: &crate::lower::CallRetargets,
) -> bool {
    callee_func.blocks.iter().any(|b| {
        b.all_ops().any(|op| match &op.kind {
            OpKind::Call {
                callee: RCallee::Direct { item, .. },
                semantic,
                ..
            } if !semantic.is_host() => caller_retargets.contains_key(item),
            OpKind::Drop {
                glue: DropGlue::Direct(target),
                ..
            } => caller_retargets.contains_key(&target.item),
            _ => false,
        })
    })
}

fn has_param_carrier_mismatch(func: &Func, callee_func: &Func, args: &[ValueId]) -> bool {
    use crate::jir::repr::Carrier;

    let callee_params = callee_func.params();
    if args.len() > callee_params.len() {
        return true;
    }
    for (&arg, &param) in args.iter().zip(callee_params.iter()) {
        if func.values[arg].carrier != callee_func.values[param].carrier {
            return true;
        }
    }
    for &extra_param in &callee_params[args.len()..] {
        if callee_func.values[extra_param].carrier != Carrier::Baseline {
            return true;
        }
    }
    false
}

/// Whether the callee body or call-site arguments/result cross an incompatible carrier boundary.
///
/// Splicing is allowed across matching committed representation carriers (`Baseline`, `HostString`,
/// `NativeBox`, `NativeMap`) while strictly refusing mismatched carrier edges.
fn has_non_baseline_carrier(
    func: &Func,
    callee_func: &Func,
    args: &[ValueId],
    result: Option<ValueId>,
) -> bool {
    use crate::jir::repr::Carrier;

    let callee_params = callee_func.params();
    if args.len() > callee_params.len() {
        return true;
    }
    for (&arg, &param) in args.iter().zip(callee_params.iter()) {
        if func.values[arg].carrier != callee_func.values[param].carrier {
            return true;
        }
    }
    // Any implicit trailing parameter (e.g. `#[track_caller]` location) must remain baseline.
    for &extra_param in &callee_params[args.len()..] {
        if callee_func.values[extra_param].carrier != Carrier::Baseline {
            return true;
        }
    }
    if let Some(res) = result {
        let expected = func.values[res].carrier;
        for block in &callee_func.blocks {
            if let RTerm::Return(Some(ret_v)) = block.term {
                if callee_func.values[ret_v].carrier != expected {
                    return true;
                }
            }
        }
    }
    false
}

/// Whether a callee is the narrow iterator step whose inlining exposes scalar pointer state.
///
/// This recognizes `nth`-shaped methods structurally: `&mut` to a small struct with two live
/// fields, one integer step, and a two-variant single-payload result. It deliberately excludes
/// general iterator adapters and arbitrary ADTs; those belong to the physical ABI rather than the
/// compression-budget exception above.
fn bounded_iterator_step(func: &Func, table: &TypeTable) -> bool {
    let self_param = match func.params() {
        [self_param] | [self_param, _] => *self_param,
        _ => return false,
    };
    let self_ty = func.values[self_param].ty;
    let Some(TypeKind::Reference {
        pointee,
        mutable: true,
    }) = table
        .get(table.peeled(self_ty))
        .map(|descriptor| &descriptor.kind)
    else {
        return false;
    };
    let Some(TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    }) = table
        .get(table.peeled(*pointee))
        .map(|descriptor| &descriptor.kind)
    else {
        return false;
    };
    if fields
        .iter()
        .filter(|field| !table.is_zst(field.ty))
        .count()
        != 2
    {
        return false;
    }
    let Some(TypeKind::Adt {
        kind: AdtKind::Enum { variants, .. },
        ..
    }) = table
        .get(table.peeled(func.sig.result))
        .map(|descriptor| &descriptor.kind)
    else {
        return false;
    };
    variants.len() == 2
        && variants.iter().all(|variant| {
            variant
                .fields
                .iter()
                .filter(|field| !table.is_zst(field.ty))
                .count()
                <= 1
        })
}

const SENTINEL_ASSERT_ORIGIN: OriginId = OriginId(u32::MAX - 1);

/// Optional overflow checks are dropped at JIR encode time when `-Coverflow-checks=off`, so every
/// `OpKind::Assert` remaining in JIR is active and resolves its panic lang item from `summary.deps`.
fn is_optional_assert(_kind: &OpKind) -> bool {
    false
}

/// Merges the panic lang-item dependency required by a callee `Assert` into the caller's
/// `ItemSummary::deps` when both sides have summaries and the lang item resolves unambiguously.
fn try_import_assert_panic_dep(
    imported: &mut Metadata<'_>,
    provider: &Metadata<'_>,
    msg: &RAssertMessage,
) -> bool {
    let lang_fn = crate::lower::js::emit::panic_function(msg);
    let (Some(provider_summary), Some(caller_summary)) =
        (provider.summary.as_deref(), imported.summary.as_deref())
    else {
        return false;
    };
    let mut provider_matches = provider_summary
        .deps
        .iter()
        .filter(|dep| crate::lower::js::emit::names_lang_fn(dep.as_str(), lang_fn));
    let (Some(provider_dep), None) = (provider_matches.next(), provider_matches.next()) else {
        return false;
    };
    let caller_matches: Vec<&JsName> = caller_summary
        .deps
        .iter()
        .filter(|dep| crate::lower::js::emit::names_lang_fn(dep.as_str(), lang_fn))
        .collect();
    match caller_matches.as_slice() {
        [existing] => *existing == provider_dep,
        [] => {
            let dep = provider_dep.clone();
            let deps = &mut imported
                .summary
                .as_mut()
                .expect("checked Some")
                .to_mut()
                .deps;
            if !deps.contains(&dep) {
                deps.push(dep);
                deps.sort();
            }
            true
        }
        _ => false,
    }
}

fn clean_candidate(
    mut candidate: Func,
    table: &TypeTable,
    sentinel_assert_origin: Option<OriginId>,
) -> Result<VerifiedFunc<PreAbi>, InlineDecline> {
    let has_sentinel_assert = |func: &Func| {
        sentinel_assert_origin.is_some_and(|sentinel| {
            func.blocks.iter().any(|block| {
                block
                    .all_ops()
                    .any(|op| matches!(op.kind, OpKind::Assert { .. }) && op.origin == sentinel)
            })
        })
    };
    crate::profile::time("clean.collapse", || collapse_forwarders(&mut candidate));
    if !candidate.cells.is_empty() {
        crate::profile::time("clean.promote_cell", || {
            super::partial_escape::promote_cell_borrows(&mut candidate, table)
        });
    }
    let dce_opts = crate::opt::dce::Options::with_policy(true, true, None);
    let mut candidate_dce = candidate.clone();
    let verified_dce = if crate::profile::time("clean.dce", || {
        crate::opt::dce::run_with(&mut candidate_dce, table, &dce_opts, &mut Vec::new())
    }) {
        let carriers = observed_carriers(&candidate_dce);
        crate::profile::time("clean.verify", || {
            candidate_dce.into_verified_carriers::<PreAbi>(table, carriers)
        })
        .ok()
    } else {
        None
    };
    if let Some(verified) = verified_dce {
        if has_sentinel_assert(&verified) {
            return Err(InlineDecline::TrackCallerUnavailable);
        }
        if verified.cells.is_empty() {
            return Ok(verified);
        }
        let (verified, ()) = verified.try_pass(
            table,
            observed_carriers,
            |raw| {
                let unboxed = crate::profile::time("clean.unbox", || {
                    super::partial_escape::unbox_cells(raw, table)
                });
                if unboxed {
                    PassResult::Changed(())
                } else {
                    PassResult::Unchanged(())
                }
            },
            |_| InlineDecline::CleanupInvalid,
        )?;
        return Ok(verified);
    }
    if has_sentinel_assert(&candidate) {
        return Err(InlineDecline::TrackCallerUnavailable);
    }
    if !candidate.cells.is_empty() {
        crate::profile::time("clean.unbox", || {
            super::partial_escape::unbox_cells(&mut candidate, table)
        });
    }
    let carriers = observed_carriers(&candidate);
    crate::profile::time("clean.verify", || {
        candidate
            .into_verified_carriers::<PreAbi>(table, carriers)
            .map_err(|_| InlineDecline::CleanupInvalid)
    })
}

/// Whether a `StandardOperation` is lowered inline at the call site without emitting a JS call.
fn is_inline_lowered_std_op(op: crate::jir::semantic::StandardOperation) -> bool {
    use crate::jir::semantic::StandardOperation as Std;
    op.is_native_vec()
        || op.is_native_string()
        || op.is_fast_str_op()
        || op.is_str()
        || matches!(
            op,
            Std::StringAsStr | Std::VecAsSlice | Std::VecAsMutSlice | Std::VecLen | Std::VecIsEmpty
        )
}

/// Whether a `StandardOperation` is both lowered inline at the call site and provably non-throwing.
fn is_pure_inline_lowered_std_op(op: crate::jir::semantic::StandardOperation) -> bool {
    use crate::jir::semantic::StandardOperation as Std;
    op.is_fast_str_op()
        || matches!(
            op,
            Std::StringAsStr
                | Std::NativeStrAsStr
                | Std::NativeStrNew
                | Std::NativeStrFromStr
                | Std::NativeStrLen
                | Std::NativeStrCapacity
                | Std::NativeStrClear
                | Std::NativeVecNew
                | Std::NativeVecCapacity
                | Std::NativeVecAsPtr
                | Std::NativeVecAsMutPtr
                | Std::NativeVecAsSlice
                | Std::NativeVecAsMutSlice
                | Std::VecAsSlice
                | Std::VecAsMutSlice
                | Std::VecLen
                | Std::VecIsEmpty
                | Std::StrLen
                | Std::StrIsCharBoundary
                | Std::StrEq
                | Std::StrCmp
                | Std::StrPartialCmp
                | Std::StrIsAscii
                | Std::SliceIsAscii
        )
}

/// Whether `callee_func` is a leaf body (no non-cold JS calls outside inline-lowered std ops, and
/// no non-noop `Invoke` terminators).
fn callee_is_inline_leaf(callee_func: &Func) -> bool {
    callee_func.blocks.iter().all(|b| {
        let cold_diverging = matches!(b.term, RTerm::Unreachable);
        let ops_leaf = cold_diverging
            || b.all_ops().all(|op| {
                !matches!(op.kind, OpKind::Call { .. })
                    || matches!(
                        op.kind,
                        OpKind::Call {
                            semantic: CallSemantic::Standard(std_op),
                            ..
                        } if is_inline_lowered_std_op(std_op)
                    )
            });
        let term_leaf = match &b.term {
            RTerm::Invoke { unwind, .. } => is_noop_rethrow_block(callee_func, unwind.block),
            _ => true,
        };
        ops_leaf && term_leaf
    })
}

/// Whether `func` is a trivial single-block pure scalar/field wrapper (`<= 4` pure ops, no calls,
/// no invokes, no aggregates, no asserts) whose inlining reduces to inline JS operators or field reads.
fn trivial_pure_leaf(func: &Func) -> bool {
    if func.blocks.len() != 1 || func.has_invoke() {
        return false;
    }
    let block = &func.blocks[RBlockId(0)];
    if block.plain_ops.len() > 4 || !matches!(block.term, RTerm::Return(_)) {
        return false;
    }
    block.plain_ops.iter().all(|op| {
        matches!(
            op.kind,
            OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Const(ConstTree::Unit | ConstTree::Scalar { .. })
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::Deref(_)
                | OpKind::Field { .. }
                | OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                }
        )
    })
}

/// Returns the number of fields if `ty` is `&Location` (`file: &str | NonNull<str>, line: u32, col: u32, ZST...`).
fn location_param_fields(table: &TypeTable, ty: TypeId) -> Option<usize> {
    let TypeKind::Reference { pointee, .. } = table.get(table.peeled(ty))?.kind else {
        return None;
    };
    let TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    } = &table.get(table.peeled(pointee))?.kind
    else {
        return None;
    };
    if fields.len() < 3 {
        return None;
    }
    let file_pointee = table.pointee(fields[0].ty)?;
    if !matches!(table.get(table.peeled(file_pointee))?.kind, TypeKind::Str) {
        return None;
    }
    for field in &fields[1..3] {
        if table.int_info(field.ty) != Some((false, 32)) {
            return None;
        }
    }
    for field in &fields[3..] {
        if !table.is_zst(field.ty) {
            return None;
        }
    }
    Some(fields.len())
}

fn bind_caller_location_param(
    callee: &mut Func,
    site_fact: SourceFactId,
    interns: &Interns,
    origin: OriginId,
) -> Result<(), InlineDecline> {
    let Some(&last_param) = callee.params().last() else {
        return Err(InlineDecline::TrackCallerUnavailable);
    };
    let last_def = callee.values[last_param];
    let Some(field_count) = location_param_fields(&interns.types, last_def.ty) else {
        return Err(InlineDecline::TrackCallerUnavailable);
    };
    let Some(fact) = interns.source_fact(site_fact) else {
        return Err(InlineDecline::TrackCallerUnavailable);
    };
    let mut fields = Vec::with_capacity(field_count);
    fields.push(ConstTree::Str(fact.file));
    fields.push(ConstTree::Scalar {
        bits: u128::from(fact.line),
        bytes: 4,
    });
    fields.push(ConstTree::Scalar {
        bits: u128::from(fact.col + 1),
        bytes: 4,
    });
    fields.resize_with(field_count, || ConstTree::Unit);
    let tree = ConstTree::Reference(Box::new(ConstTree::Aggregate(fields)));
    let const_val = callee.push_value(last_def.ty, last_def.carrier, last_def.origin);
    for block in &mut callee.blocks {
        block.visit_values_mut(|v| {
            if *v == last_param {
                *v = const_val;
            }
        });
    }
    if let Some(entry) = callee.blocks.first_mut() {
        entry.plain_ops.insert(
            0,
            Op {
                result: Some(const_val),
                origin,
                kind: OpKind::Const(tree),
            },
        );
    }
    Ok(())
}

/// Which of D6's criteria admitted a site: the in-loop virtualizable shape may pay for growth
/// (the escape analysis cashes it), the size plays may not.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Criterion {
    SmallCallee,
    SoleCaller,
    LoopVirtualizable,
    InlineHint,
}

fn is_noop_rethrow_block(callee: &Func, mut blk_id: RBlockId) -> bool {
    for _ in 0..4 {
        let Some(ub) = callee.blocks.get(blk_id) else {
            return false;
        };
        let ops_noop = ub.all_ops().all(|op| {
            matches!(
                op.kind,
                OpKind::Drop {
                    glue: crate::jir::semantic::DropGlue::None,
                    ..
                } | OpKind::BorrowView { .. }
                    | OpKind::RawView { .. }
                    | OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::CellLoad(_)
                    | OpKind::Const(_)
                    | OpKind::Field { .. }
                    | OpKind::Cast { .. }
            )
        });
        if !ops_noop {
            return false;
        }
        match &ub.term {
            RTerm::Throw(None) => return true,
            RTerm::Goto(target) if target.block != blk_id => blk_id = target.block,
            _ => return false,
        }
    }
    false
}

/// True when every `Invoke`/`Throw` inside `callee` unwinds only through a no-op cleanup pad
/// (`DropGlue::None` + `Throw(None)`), so splicing can safely redirect unwind edges to the caller
/// (at an `Invoke` site) or strip them to `Goto(normal)` (at a non-`Invoke` site).
fn callee_has_only_noop_invokes(callee: &Func) -> bool {
    callee
        .blocks
        .iter_enumerated()
        .all(|(block_id, b)| match &b.term {
            RTerm::Throw(Some(_)) => false,
            RTerm::Throw(None) => {
                block_id != RBlockId(0) && is_noop_rethrow_block(callee, block_id)
            }
            RTerm::Invoke { unwind, .. } => is_noop_rethrow_block(callee, unwind.block),
            _ => true,
        })
}

/// Whether `callee` can be safely spliced at an `RTerm::Invoke` call site: no `Assert`, `Zombie`,
/// value-throwing `Throw(Some(_))`, or non-trivial `Drop`/`Host` outside cold diverging blocks;
/// at most one non-cold `Call` (so splicing 1 `Invoke` yields at most 1 non-cold `Invoke`, e.g.
/// `Option::get_or_insert_with` / `Option::map` / `Option::and_then`), and any inner `Invoke`
/// unwinds only through a no-op cleanup pad (`DropGlue::None` + `Throw(None)`) that can redirect
/// straight to the caller's unwind edge.
fn callee_invoke_safe(callee: &Func, interns: &Interns) -> bool {
    if !callee_has_only_noop_invokes(callee) {
        return false;
    }
    let mut non_cold_calls = 0usize;
    for b in &callee.blocks {
        let cold_diverging = matches!(b.term, RTerm::Unreachable);
        for op in b.all_ops() {
            let ok = match &op.kind {
                OpKind::Assert { .. } | OpKind::Zombie(_) => false,
                OpKind::Drop {
                    glue: crate::jir::semantic::DropGlue::None,
                    ..
                } => true,
                OpKind::Drop { .. } | OpKind::Host { .. } => cold_diverging,
                OpKind::Call {
                    semantic: CallSemantic::Standard(std_op),
                    ..
                } if is_pure_inline_lowered_std_op(*std_op) => true,
                OpKind::Call { .. } => {
                    if cold_diverging {
                        true
                    } else {
                        non_cold_calls += 1;
                        non_cold_calls <= 1
                    }
                }
                OpKind::Intrinsic { name, .. } => {
                    cold_diverging
                        || matches!(
                            interns.str(*name).unwrap_or(""),
                            "compare_bytes"
                                | "three_way_compare"
                                | "copy_nonoverlapping"
                                | "copy"
                                | "write_bytes"
                                | "raw_eq"
                                | "ptr_metadata"
                                | "offset"
                                | "arith_offset"
                                | "slice_get_unchecked"
                                | "read_via_copy"
                                | "transmute"
                                | "transmute_unchecked"
                                | "cttz"
                                | "cttz_nonzero"
                                | "ctlz"
                                | "ctlz_nonzero"
                                | "ctpop"
                                | "bswap"
                                | "bitreverse"
                                | "rotate_left"
                                | "rotate_right"
                                | "likely"
                                | "unlikely"
                                | "select_unpredictable"
                                | "wrapping_add"
                                | "wrapping_sub"
                                | "wrapping_mul"
                                | "saturating_add"
                                | "saturating_sub"
                                | "add_with_overflow"
                                | "sub_with_overflow"
                                | "mul_with_overflow"
                                | "unchecked_add"
                                | "unchecked_sub"
                                | "unchecked_mul"
                                | "black_box"
                                | "size_of_val"
                                | "align_of_val"
                        )
                }
                _ => true,
            };
            if !ok {
                return false;
            }
        }
    }
    true
}

fn directly_calls_self(func: &Func, interns: &Interns, self_name: &JsName) -> bool {
    func.blocks.iter().any(|block| {
        block.all_ops().any(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    ..
                } if interns.str(*link_name) == Some(self_name.as_str())
            )
        })
    })
}

/// Whether `callee`'s implicit trailing `Location` parameter has zero uses in its body.
fn unused_caller_location(callee: &Func) -> bool {
    let Some(&last_param) = callee.params().last() else {
        return false;
    };
    !callee.blocks.iter().any(|block| {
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

/// Strips the dead trailing `Location` parameter from an imported `#[track_caller]` callee before splicing.
fn strip_unused_last_param(callee: &mut Func) {
    let Some(removed) = callee.params_mut().pop() else {
        return;
    };
    callee.sig.abi.parameters = callee.sig.abi.parameters.saturating_sub(1);
    callee.sig.abi.caller_location = false;
    let mut values = std::mem::take(&mut callee.values).into_vec();
    values.remove(removed.0 as usize);
    callee.values = values.into();
    let remap_val = |v: ValueId| {
        if v.0 > removed.0 {
            ValueId(v.0 - 1)
        } else {
            v
        }
    };
    for block in &mut callee.blocks {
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
}

/// Whether `recv_ty` (`&mut Vec<T, Global>`) has a `Copy` primitive element whose `Vec::resize`
/// is intercepted directly by `call/native_vec.rs` (`grow-once + .fill()`).
fn is_ta_vec_resize_receiver(interns: &Interns, recv_ty: TypeId) -> bool {
    let table = &interns.types;
    let Some(vec_ty) = table.pointee(recv_ty) else {
        return false;
    };
    let Some(elem_ty) = crate::analysis::heap::global_vec_elem_ty(table, vec_ty) else {
        return false;
    };
    if crate::analysis::heap::native_vec_ta_kind(table, interns, elem_ty).is_some() {
        return true;
    }
    let Some(desc) = table.get(elem_ty) else {
        return false;
    };
    if desc.layout.is_zst()
        || desc.layout.needs_drop()
        || desc.js.is_indirect
        || desc.js.needs_clone
    {
        return false;
    }
    let peeled = table.peeled(elem_ty);
    let Some(pdesc) = table.get(peeled) else {
        return false;
    };
    table.is_primitive_enum(peeled)
        || matches!(
            pdesc.kind,
            TypeKind::Bool | TypeKind::Char | TypeKind::Float(_) | TypeKind::Integer { .. }
        )
}

fn has_16_hex_hash_or_clone(s: &str) -> bool {
    if s.len() < 16 || !s.as_bytes()[..16].iter().all(u8::is_ascii_hexdigit) {
        return false;
    }
    let tail = &s[16..];
    tail.is_empty()
        || tail == "$fstr"
        || tail
            .strip_prefix("$n")
            .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
}

fn is_impl_method_tail(rest: &str, suffix: &str) -> bool {
    if let Some(hash) = rest.strip_prefix(suffix) {
        return has_16_hex_hash_or_clone(hash);
    }
    let Some((digits, hash)) = rest.split_once(suffix) else {
        return false;
    };
    let Some(digits) = digits.strip_suffix('_') else {
        return false;
    };
    !digits.is_empty()
        && digits.bytes().all(|b| b.is_ascii_digit())
        && has_16_hex_hash_or_clone(hash)
}

fn is_core_slice_reverse_link_name(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("core$slice$impl_") else {
        return false;
    };
    if let Some(hash) = rest.strip_prefix("reverse$h") {
        return has_16_hex_hash_or_clone(hash);
    }
    for sep in ["_reverse$h", "$reverse$h"] {
        if let Some((digits, hash)) = rest.split_once(sep) {
            if !digits.is_empty()
                && digits.bytes().all(|b| b.is_ascii_digit())
                && has_16_hex_hash_or_clone(hash)
            {
                return true;
            }
        }
    }
    false
}

fn is_core_slice_revswap_link_name(name: &str) -> bool {
    if let Some(rest) = name.strip_prefix("core$slice$reverse$revswap$h") {
        return has_16_hex_hash_or_clone(rest);
    }
    let Some(rest) = name.strip_prefix("core$slice$impl_") else {
        return false;
    };
    is_impl_method_tail(rest, "reverse$revswap$h")
}

fn is_core_ptr_swap_nonoverlapping_link_name(name: &str) -> bool {
    name.strip_prefix("core$ptr$swap_nonoverlapping$h")
        .is_some_and(has_16_hex_hash_or_clone)
}

fn is_core_slice_cmp_link_name(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("core$slice$cmp$impl_") else {
        return false;
    };
    is_impl_method_tail(rest, "cmp$h") || is_impl_method_tail(rest, "compare$h")
}

fn is_core_encode_utf8_const_link_name(name: &str) -> bool {
    for prefix in [
        "core$char$methods$encode_utf8_raw$h",
        "core$char$encode_utf8_raw$h",
        "core$char$methods$encode_utf8$h",
    ] {
        if name
            .strip_prefix(prefix)
            .is_some_and(has_16_hex_hash_or_clone)
        {
            return true;
        }
    }
    name.strip_prefix("core$char$methods$impl_")
        .is_some_and(|rest| is_impl_method_tail(rest, "encode_utf8$h"))
}

/// Whether `callee_func` is a non-`u8` primitive `slice::cmp` / `SliceOrd::compare` whose direct
/// lowering in `slice_ops.rs` beats inlining `core`'s generic `chaining_impl` closure wrapper.
fn is_protected_primitive_slice_cmp(callee_func: &Func, table: &TypeTable) -> bool {
    let [a_ty, b_ty] = callee_func.sig.arguments.as_slice() else {
        return false;
    };
    let slice_elem = |ty: TypeId| -> Option<TypeId> {
        let TypeKind::Reference {
            pointee,
            mutable: false,
        } = &table.get(table.peeled(ty))?.kind
        else {
            return None;
        };
        match &table.get(table.peeled(*pointee))?.kind {
            TypeKind::Slice(elem) => Some(*elem),
            _ => None,
        }
    };
    let (Some(elem_a), Some(elem_b)) = (slice_elem(*a_ty), slice_elem(*b_ty)) else {
        return false;
    };
    // Never peel `elem_a`: a transparent newtype over a primitive integer may define custom `Ord`.
    if elem_a != elem_b {
        return false;
    }
    let Some(desc) = table.get(elem_a) else {
        return false;
    };
    desc.layout.is_sized()
        && !desc.layout.is_zst()
        && !desc.js.is_indirect
        && matches!(
            desc.kind,
            TypeKind::Char
                | TypeKind::Integer {
                    signed: true,
                    width: IntWidth::W8 | IntWidth::W16 | IntWidth::W32,
                }
                | TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W16 | IntWidth::W32,
                }
        )
        && (!matches!(desc.kind, TypeKind::Integer { .. })
            || desc
                .js
                .int
                .is_some_and(|i| i.repr() == crate::jir::types::IntRepr::Number))
}

fn find_value_def(func: &Func, hint_block: RBlockId, target: ValueId) -> Option<&Op> {
    if let Some(block) = func.blocks.get(hint_block) {
        if let Some(op) = block.all_ops().find(|op| op.result == Some(target)) {
            return Some(op);
        }
    }
    func.blocks
        .iter()
        .flat_map(RBlock::all_ops)
        .find(|op| op.result == Some(target))
}

fn is_const_char_arg(func: &Func, hint_block: RBlockId, mut v: ValueId) -> bool {
    for _ in 0..8 {
        let Some(op) = find_value_def(func, hint_block, v) else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind:
                    crate::jir::semantic::CastKind::Subtype | crate::jir::semantic::CastKind::IntToInt,
                v: src,
                ..
            } => v = *src,
            OpKind::BorrowView {
                root: crate::jir::repr::Root::Value(src),
                path,
                ..
            } if path.is_empty() => v = *src,
            OpKind::Const(ConstTree::Scalar { bits, bytes: 4 }) => {
                return u32::try_from(*bits).ok().and_then(char::from_u32).is_some();
            }
            _ => return false,
        }
    }
    false
}

fn is_str_ptr_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. })
            if matches!(
                table.get(table.peeled(*pointee)).map(|d| &d.kind),
                Some(TypeKind::Str)
            )
    )
}

fn is_immut_byte_slice_ref_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Reference {
            pointee,
            mutable: false,
        }) if matches!(
            table.get(table.peeled(*pointee)).map(|d| &d.kind),
            Some(TypeKind::Slice(elem)) if table.byte_element(*elem)
        )
    )
}

fn traces_to_str_ptr(func: &Func, table: &TypeTable, hint_block: RBlockId, mut v: ValueId) -> bool {
    for _ in 0..8 {
        if is_str_ptr_ty(table, func.values[v].ty) {
            return true;
        }
        let Some(op) = find_value_def(func, hint_block, v) else {
            return false;
        };
        match &op.kind {
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind:
                    crate::jir::semantic::CastKind::Transmute
                    | crate::jir::semantic::CastKind::PointerCoercion
                    | crate::jir::semantic::CastKind::PtrToPtr
                    | crate::jir::semantic::CastKind::Subtype,
                v: src,
                ..
            } => v = *src,
            OpKind::BorrowView {
                root: crate::jir::repr::Root::Value(src),
                ..
            }
            | OpKind::RawView {
                root: crate::jir::repr::Root::Value(src),
                ..
            } => v = *src,
            OpKind::SliceView { ptr, .. } => v = *ptr,
            OpKind::Binary {
                op: crate::jir::semantic::BinaryOp::Offset,
                l: src,
                ..
            } => v = *src,
            _ => return false,
        }
    }
    is_str_ptr_ty(table, func.values[v].ty)
}

fn site_has_str_derived_byte_slice_arg(func: &Func, table: &TypeTable, site: &Site) -> bool {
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
    args.iter().any(|&arg| {
        is_immut_byte_slice_ref_ty(table, func.values[arg].ty)
            && traces_to_str_ptr(func, table, site.block, arg)
    })
}

/// Rewrites implicit `#[track_caller]` forwarding ops in `callee` to the call-site
/// `SourceFactId`.
fn rewrite_forwarded_track_caller(
    callee: &mut Func,
    site_fact: SourceFactId,
    items: &ItemIndex,
    interns: &Interns,
) {
    for block in &mut callee.blocks {
        for mut op in block.all_ops_mut() {
            let Some(throwing) = op.as_throwing_mut() else {
                continue;
            };
            match throwing {
                ThrowingOpMut::Call {
                    track_caller: tc @ CallerLocation::Forward,
                    ..
                } => {
                    *tc = CallerLocation::Site(site_fact);
                }
                ThrowingOpMut::Call {
                    callee: RCallee::Direct { item, .. },
                    track_caller: tc @ CallerLocation::None,
                    ..
                } => {
                    if items.get(item).is_some_and(|entry| entry.caller_location) {
                        *tc = CallerLocation::Site(site_fact);
                    }
                }
                ThrowingOpMut::Intrinsic {
                    name,
                    track_caller: tc @ (CallerLocation::None | CallerLocation::Forward),
                    ..
                } if interns.str(*name) == Some("caller_location") => {
                    *tc = CallerLocation::Site(site_fact);
                }
                ThrowingOpMut::Assert {
                    track_caller: tc @ (CallerLocation::None | CallerLocation::Forward),
                    ..
                } => {
                    *tc = CallerLocation::Site(site_fact);
                }
                _ => {}
            }
        }
    }
}

fn const_item_refs(tree: &ConstTree, interns: &Interns, target: &str) -> usize {
    match tree {
        ConstTree::Aggregate(fields)
        | ConstTree::Variant { fields, .. }
        | ConstTree::Slice(fields)
        | ConstTree::ConstSlot {
            elements: fields, ..
        } => fields
            .iter()
            .map(|field| const_item_refs(field, interns, target))
            .sum(),
        ConstTree::Reference(inner) => const_item_refs(inner, interns, target),
        ConstTree::Dyn { data, vtable, .. } => {
            const_item_refs(data, interns, target)
                + usize::from(interns.str(*vtable) == Some(target))
        }
        ConstTree::Global {
            target: GlobalReference::Function(item),
            ..
        } => usize::from(interns.str(item.link_name) == Some(target)),
        ConstTree::Global {
            target: GlobalReference::Static(stat),
            ..
        }
        | ConstTree::StaticField { target: stat, .. }
        | ConstTree::StaticSlice { target: stat, .. } => {
            usize::from(interns.str(stat.link_name) == Some(target))
        }
        ConstTree::Unit
        | ConstTree::Scalar { .. }
        | ConstTree::Str(_)
        | ConstTree::Address(_)
        | ConstTree::SliceAddress { .. }
        | ConstTree::Global {
            target: GlobalReference::Type(_),
            ..
        } => 0,
    }
}

fn count_item_refs(func: &Func, interns: &Interns, target: &str) -> usize {
    func.blocks
        .iter()
        .flat_map(|block| block.all_ops())
        .map(|op| match &op.kind {
            OpKind::Const(tree) => const_item_refs(tree, interns, target),
            OpKind::Drop {
                glue: DropGlue::Direct(d),
                ..
            } => usize::from(interns.str(d.link_name) == Some(target)),
            OpKind::Intrinsic {
                fallback: Some(d), ..
            } => usize::from(interns.str(d.link_name) == Some(target)),
            OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                ..
            } => usize::from(interns.str(*link_name) == Some(target)),
            _ => 0,
        })
        .sum()
}

fn is_host_boundary_op(kind: &OpKind, interns: &Interns, speed: bool) -> bool {
    match kind {
        OpKind::Host { payload, .. }
        | OpKind::Call {
            semantic: CallSemantic::Host(payload),
            ..
        } => !independent_host(payload, interns, speed),
        _ => false,
    }
}

fn callee_has_host_boundary(callee: &Func, interns: &Interns, speed: bool) -> bool {
    callee
        .blocks
        .iter()
        .flat_map(|block| block.all_ops())
        .any(|op| is_host_boundary_op(&op.kind, interns, speed))
}

/// Whether `callee` invokes the raw allocator directly (`__rust_alloc`/`__rust_realloc`,
/// `__rt.{alloc,alloc_zeroed,realloc}`, or `alloc::alloc::{alloc,alloc_zeroed,realloc,Global::*}`).
fn is_direct_alloc_call(callee: &RCallee, interns: &Interns) -> bool {
    match callee {
        RCallee::Runtime { member, .. } => matches!(
            interns.str(*member).unwrap_or(""),
            "alloc" | "alloc_zeroed" | "realloc"
        ),
        RCallee::Foreign { symbol, .. } => {
            let sym = interns.str(*symbol).unwrap_or("");
            (sym.contains("__rust_alloc") && !sym.contains("__rust_alloc_error_handler"))
                || sym.contains("__rust_realloc")
        }
        RCallee::Direct { link_name, .. } => {
            let name = interns.str(*link_name).unwrap_or("");
            (name.contains("__rust_alloc") && !name.contains("__rust_alloc_error_handler"))
                || name.contains("__rust_realloc")
                || name.starts_with("alloc$alloc$alloc$")
                || name.starts_with("alloc$alloc$alloc_zeroed$")
                || name.starts_with("alloc$alloc$realloc$")
                || (name.starts_with("alloc$alloc$")
                    && (name.contains("alloc_impl")
                        || name.contains("grow_impl")
                        || name.contains("_allocate$")
                        || name.contains("_grow$")))
        }
        _ => false,
    }
}

/// These dynamic markers have no item-owned template, helper bindings, or scheduling state.
fn independent_host(payload: &HostPayload, interns: &Interns, speed: bool) -> bool {
    match payload {
        HostPayload::Marker {
            section, helpers, ..
        } if helpers.is_empty() => {
            let Some(marker) = interns
                .str(*section)
                .and_then(|section| section.strip_prefix("rcgjs.host."))
            else {
                return false;
            };
            mires_jsast::host::HostOperation::from_marker(marker).is_some()
                || matches!(
                    marker,
                    "objlit"
                        | "arrlit"
                        | "slotget"
                        | "slotset"
                        | "propget"
                        | "propset"
                        | "rawtojs"
                        | "rawfromjs"
                )
                || (speed
                    && matches!(
                        marker,
                        "read"
                            | "add"
                            | "iserror"
                            | "throw"
                            | "badread"
                            | "base64url"
                            | "base64urlnative"
                            | "base64urlsupported"
                            | "boxval"
                            | "vecarr"
                    ))
        }
        HostPayload::Block(_) | HostPayload::Map { .. } if speed => true,
        HostPayload::Extern(bytes_id) if speed => interns
            .bytes(*bytes_id)
            .and_then(|bytes| std::str::from_utf8(bytes).ok())
            .and_then(|text| crate::descriptor::Descriptor::decode(text).ok())
            .is_some_and(|desc| desc.root() != crate::descriptor::Root::Module),
        _ => false,
    }
}

/// Whether a value of `ty` is something the escape analysis could scalarize at some variant —
/// the briefs' "virtualizable" (an `Option` return counts through its `Some`), or a reference
/// `&T`/`&mut T` to a scalar or virtualizable target.
fn virtualizable(table: &crate::jir::TypeTable, ty: crate::jir::semantic::TypeId) -> bool {
    let mut cur = table.peeled(ty);
    let mut is_ref = false;
    for _ in 0..8 {
        if let Some(TypeKind::Reference { pointee, .. }) =
            table.get(cur).map(|descriptor| &descriptor.kind)
        {
            is_ref = true;
            cur = table.peeled(*pointee);
        } else {
            break;
        }
    }
    if candidates::variant_shape(table, cur, 0).is_some()
        || candidates::variant_shape(table, cur, 1).is_some()
    {
        return true;
    }
    if is_ref {
        if let Some(descriptor) = table.get(cur) {
            return descriptor.layout.is_sized()
                && !descriptor.layout.is_zst()
                && matches!(
                    descriptor.kind,
                    TypeKind::Integer { .. }
                        | TypeKind::Bool
                        | TypeKind::Float { .. }
                        | TypeKind::Char
                        | TypeKind::RawPointer { .. }
                );
        }
    }
    false
}

/// Splices `callee`'s body over the call at logical op index `at` of `func.blocks[block]`.
///
/// The call's block keeps the ops before the call and jumps into the mapped callee entry with
/// the call's arguments; the ops after the call and the old terminator move to a fresh
/// continuation block, whose parameter is the call's result value; every callee `Return`
/// becomes an edge into it. Callee values, cells and blocks are appended with their ids offset;
/// spliced definitions retain the provider origins imported into the caller's metadata.
fn splice(func: &mut Func, block_id: RBlockId, at: usize, callee: &Func) {
    let value_offset = func.values.len() as u32;
    let cell_offset = func.cells.len() as u32;
    let block_offset = func.blocks.len() as u32;
    let continuation = RBlockId(block_offset + callee.blocks.len() as u32);

    let is_invoke_site = func.blocks[block_id].is_invoke_op(at);
    let call = func.blocks[block_id]
        .op(at)
        .expect("splice is only called on a valid collected call site")
        .clone();
    let OpKind::Call { args, .. } = &call.kind else {
        unreachable!("splice is only called on a collected call site");
    };
    let call_args = args.clone();
    for def in &callee.values {
        func.values.push(*def);
    }
    for cell in &callee.cells {
        func.cells.push(*cell);
    }

    let map_value = |v: ValueId| ValueId(v.0 + value_offset);
    let map_cell = |c: CellId| CellId(c.0 + cell_offset);
    let map_block = |b: RBlockId| RBlockId(b.0 + block_offset);
    let remap_op = |op: &Op| -> Op {
        let mut kind = op.kind.clone();
        kind.visit_values_mut(|v| *v = map_value(*v));
        kind.visit_cells_mut(|c| *c = map_cell(*c));
        Op {
            result: op.result.map(map_value),
            origin: op.origin,
            kind,
        }
    };

    let remap_invoke = |op: &InvokeOp| -> InvokeOp {
        let mut cloned = op.clone();
        if let Some(res) = cloned.result_mut() {
            *res = map_value(*res);
        }
        cloned.visit_values_mut(|v| *v = map_value(*v));
        cloned.visit_cells_mut(|c| *c = map_cell(*c));
        cloned
    };

    // The callee's blocks, remapped, with every `Return` turned into the continuation edge.
    let returns_value = call.result.is_some();
    for source in &callee.blocks {
        let plain_ops: Vec<Op> = source.plain_ops.iter().map(remap_op).collect();
        let term = match &source.term {
            RTerm::Return(v) => {
                let args = match (returns_value, v) {
                    (true, Some(v)) => vec![map_value(*v)],
                    // An unused result: the callee's value is dropped on the edge.
                    _ => Vec::new(),
                };
                RTerm::Goto(BlockTarget::new(continuation, args))
            }
            RTerm::Invoke { op, normal, unwind } => RTerm::Invoke {
                op: Box::new(remap_invoke(op)),
                normal: BlockTarget::new(
                    map_block(normal.block),
                    normal.args.iter().copied().map(map_value).collect(),
                ),
                unwind: BlockTarget::new(
                    map_block(unwind.block),
                    unwind.args.iter().copied().map(map_value).collect(),
                ),
            },
            other => {
                let mut term = other.clone();
                term.visit_values_mut(|v| *v = map_value(*v));
                term.targets_mut(|b| *b = map_block(*b));
                term
            }
        };
        func.blocks.push(RBlock {
            params: source.params.iter().copied().map(map_value).collect(),
            plain_ops,
            term,
        });
    }

    // The continuation: the rest of the split block, parameterized on the call's result.
    let (rest, cont_term, invoke_unwind) = if is_invoke_site {
        let old_term = std::mem::replace(
            &mut func.blocks[block_id].term,
            RTerm::Goto(BlockTarget::new(map_block(RBlockId(0)), call_args)),
        );
        let RTerm::Invoke { normal, unwind, .. } = old_term else {
            unreachable!("is_invoke_site requires RTerm::Invoke");
        };
        (Vec::new(), RTerm::Goto(normal), Some(unwind))
    } else {
        let rest = func.blocks[block_id].plain_ops.split_off(at + 1);
        func.blocks[block_id].plain_ops.pop();
        let old_term = std::mem::replace(
            &mut func.blocks[block_id].term,
            RTerm::Goto(BlockTarget::new(map_block(RBlockId(0)), call_args)),
        );
        (rest, old_term, None)
    };
    func.blocks.push(RBlock {
        params: call.result.into_iter().collect(),
        plain_ops: rest,
        term: cont_term,
    });
    // When splicing a callee at an `RTerm::Invoke` site, redirect any potentially-throwing op
    // inside the spliced callee blocks to the caller's original `unwind` cleanup edge.
    if let Some(unwind) = invoke_unwind {
        let mut idx = block_offset as usize;
        while idx < func.blocks.len() {
            let cur_id = RBlockId(idx as u32);
            if cur_id == continuation {
                idx += 1;
                continue;
            }
            let throwing_pos = func.blocks[cur_id].plain_ops.iter().position(|op| {
                matches!(
                    op.kind,
                    OpKind::Call { .. }
                        | OpKind::Drop {
                            glue: crate::jir::semantic::DropGlue::Direct(_)
                                | crate::jir::semantic::DropGlue::Dynamic,
                            ..
                        }
                        | OpKind::Host { .. }
                        | OpKind::Intrinsic { .. }
                )
            });
            if let Some(pos) = throwing_pos {
                let fresh_next = func.blocks.next_idx();
                let cur_block = &mut func.blocks[cur_id];
                let tail_ops = cur_block.plain_ops.split_off(pos + 1);
                let throwing_op = cur_block
                    .plain_ops
                    .pop()
                    .expect("throwing_pos is inside plain_ops");
                let invoke_op =
                    InvokeOp::try_from_op(throwing_op).expect("throwing_pos matched a throwing op");
                let tail_term = std::mem::replace(
                    &mut cur_block.term,
                    RTerm::Invoke {
                        op: Box::new(invoke_op),
                        normal: BlockTarget::bare(fresh_next),
                        unwind: unwind.clone(),
                    },
                );
                func.blocks.push(RBlock {
                    params: Vec::new(),
                    plain_ops: tail_ops,
                    term: tail_term,
                });
                idx += 1;
                continue;
            }
            match &mut func.blocks[cur_id].term {
                RTerm::Invoke {
                    unwind: inner_unwind,
                    ..
                } => {
                    *inner_unwind = unwind.clone();
                }
                RTerm::Throw(None) => {
                    func.blocks[cur_id].term = RTerm::Goto(unwind.clone());
                }
                _ => {}
            }
            idx += 1;
        }
    } else {
        // Non-Invoke call site: any no-op `Invoke` admitted under speed mode unwinds straight out
        // of the caller, so move its protected op into `plain_ops` and lower to `Goto(normal)`.
        for idx in (block_offset as usize)..func.blocks.len() {
            let cur_id = RBlockId(idx as u32);
            if cur_id == continuation {
                continue;
            }
            let cur_block = &mut func.blocks[cur_id];
            if matches!(cur_block.term, RTerm::Invoke { .. }) {
                let RTerm::Invoke { op, normal, .. } =
                    std::mem::replace(&mut cur_block.term, RTerm::Unreachable)
                else {
                    unreachable!("checked Invoke above");
                };
                cur_block.plain_ops.push(op.into_op());
                cur_block.term = RTerm::Goto(normal);
            }
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod v6_2d_tests {
    use super::*;
    use crate::jir::repr::{Carrier, FuncBuilder};
    use crate::jir::semantic::{AbiSignature, DefinitionId, InlineHint, ItemId, Signature};

    fn make_sig(params: usize, ty: TypeId) -> Signature {
        Signature {
            abi: AbiSignature {
                parameters: params as u16,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments: vec![ty; params],
            result: ty,
        }
    }

    #[test]
    fn matching_committed_carriers_are_accepted_while_mismatched_and_virtual_are_refused() {
        let ty = TypeId(1);
        let item_f = ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 1,
            },
            instantiation: 0,
        };
        let item_g = ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 2,
            },
            instantiation: 0,
        };

        let mut g_b = FuncBuilder::new(item_g, make_sig(1, ty));
        let gp = g_b.param(ty, OriginId(0));
        g_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(gp)));
        let mut g = g_b.finish();
        g.values[gp].carrier = Carrier::NativeBox;

        let mut f_b = FuncBuilder::new(item_f, make_sig(1, ty));
        let fp = f_b.param(ty, OriginId(0));
        let call_res = f_b.op(FuncBuilder::ENTRY, OpKind::Copy(fp), ty, OriginId(0));
        f_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(call_res)));
        let mut f = f_b.finish();

        // 1. Matching NativeBox -> NativeBox boundary is allowed!
        f.values[fp].carrier = Carrier::NativeBox;
        f.values[call_res].carrier = Carrier::NativeBox;
        assert!(
            !has_non_baseline_carrier(&f, &g, &[fp], Some(call_res)),
            "matching committed NativeBox carriers must be spliceable"
        );

        // 2. Matching HostString -> HostString boundary is allowed!
        f.values[fp].carrier = Carrier::HostString;
        f.values[call_res].carrier = Carrier::HostString;
        g.values[gp].carrier = Carrier::HostString;
        assert!(
            !has_non_baseline_carrier(&f, &g, &[fp], Some(call_res)),
            "matching committed HostString carriers must be spliceable"
        );

        // 3. Mismatched Baseline -> NativeBox boundary is refused!
        f.values[fp].carrier = Carrier::Baseline;
        g.values[gp].carrier = Carrier::NativeBox;
        assert!(
            has_non_baseline_carrier(&f, &g, &[fp], Some(call_res)),
            "mismatched carrier edge must be refused"
        );
    }

    #[test]
    fn megafunction_caller_cap_blocks_bloating_past_speed_cap() {
        let speed_cost = CostModel::new(CostPolicy::SpeedFirst, 100_000);
        // A 15 KB caller has `caller_limit` capped at `SPEED_CALLER_CAP` (20_480 B), NOT 32 KB.
        assert_eq!(speed_cost.caller_limit(15_000), SPEED_CALLER_CAP);
        assert_eq!(speed_cost.caller_limit(25_000), SPEED_CALLER_CAP);
        const { assert!(SPEED_CALLER_CAP <= 24_576) };

        let size_cost = CostModel::new(CostPolicy::SizeFirst, 100_000);
        // Normal callers keep 2x headroom in size mode; giant callers cap at `SIZE_CALLER_CAP`.
        assert_eq!(size_cost.caller_limit(5_000), 10_000);
        assert_eq!(size_cost.caller_limit(15_000), SIZE_CALLER_CAP);
        assert_eq!(size_cost.caller_limit(50_000), SIZE_CALLER_CAP);
        const { assert!(SIZE_CALLER_CAP <= 24_576) };

        // Normal and hot-parser callers have unbounded probes; giant callers get progressively tighter probe caps.
        assert_eq!(caller_probe_budget(12, 2_000), None);
        assert_eq!(caller_probe_budget(256, 18_000), None);
        assert_eq!(caller_probe_budget(512, 18_000), Some(24));
        assert_eq!(caller_probe_budget(768, 18_000), Some(12));
        assert_eq!(caller_probe_budget(1_024, 18_000), Some(6));
        assert_eq!(caller_probe_budget(600, 64_000), Some(6));
    }

    #[test]
    fn v8_invoke_safe_accepts_three_way_compare_and_mem_copy_intrinsics() {
        let ty = TypeId(1);
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 99,
            },
            instantiation: 0,
        };
        for intrinsic in [
            "three_way_compare",
            "copy_nonoverlapping",
            "copy",
            "write_bytes",
        ] {
            let mut interns = Interns::new();
            let sym = interns.intern_str(intrinsic);
            let mut b = FuncBuilder::new(item, make_sig(2, ty));
            let p0 = b.param(ty, OriginId(0));
            let p1 = b.param(ty, OriginId(0));
            let res = b.op(
                FuncBuilder::ENTRY,
                OpKind::Intrinsic {
                    name: sym,
                    types: Vec::new(),
                    args: vec![p0, p1],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                ty,
                OriginId(0),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
            let func = b.finish();
            assert!(
                callee_invoke_safe(&func, &interns),
                "expected `{intrinsic}` to be invoke-safe"
            );
        }
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "self-contained TypeTable fixture covering protected slice ops and bstr tracing"
    )]
    fn v8_protected_core_slice_ops_and_str_derived_byte_slice_helpers() {
        use crate::jir::repr::Root;
        use crate::jir::semantic::CastKind;
        use crate::jir::types::{IntFacts, JsFacts, LayoutFacts, TypeDescriptor};

        let mk_td = |id: u128, kind: TypeKind, size: u64| -> TypeDescriptor {
            let tid = TypeId(id);
            let int = match kind {
                TypeKind::Integer { signed, width } => Some(IntFacts { signed, width }),
                _ => None,
            };
            let is_indirect = matches!(kind, TypeKind::Array { .. });
            let byte_element = matches!(
                kind,
                TypeKind::Integer {
                    width: rcgjs_object::jir::types::IntWidth::W8,
                    ..
                }
            );
            TypeDescriptor {
                id: tid,
                name: None,
                kind,
                layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
                js: JsFacts {
                    int,
                    is_indirect,
                    needs_clone: false,
                    peeled: tid,
                    transparent: None,
                    crosses_transparent_union: false,
                    enum_repr: None,
                    unsized_tail: None,
                    byte_element,
                    pointer_form: None,
                    fields: Vec::new(),
                },
            }
        };

        let mut table = TypeTable::new();
        let (t_u8, t_u16, t_str, t_ref_str) = (TypeId(1), TypeId(2), TypeId(3), TypeId(4));
        let (t_slice_u8, t_ref_slice_u8, t_slice_u16, t_ref_slice_u16) =
            (TypeId(5), TypeId(6), TypeId(7), TypeId(8));
        let (t_arr2, t_ref_arr2, t_newtype_u16, t_slice_nt, t_ref_slice_nt) =
            (TypeId(9), TypeId(10), TypeId(11), TypeId(12), TypeId(13));
        let t_unit = TypeId(14);
        let t_char = TypeId(15);
        table.insert(mk_td(
            1,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W8,
            },
            1,
        ));
        table.insert(mk_td(
            2,
            TypeKind::Integer {
                signed: false,
                width: rcgjs_object::jir::types::IntWidth::W16,
            },
            2,
        ));
        let mut str_d = mk_td(3, TypeKind::Str, 0);
        str_d.layout = rcgjs_object::jir::types::LayoutFacts::unknown(false);
        table.insert(str_d);
        table.insert(mk_td(
            4,
            TypeKind::Reference {
                pointee: t_str,
                mutable: false,
            },
            8,
        ));
        for (id, elem) in [(5, t_u8), (7, t_u16), (12, t_newtype_u16)] {
            let mut sd = mk_td(id, TypeKind::Slice(elem), 0);
            sd.layout = rcgjs_object::jir::types::LayoutFacts::unknown(false);
            table.insert(sd);
        }
        table.insert(mk_td(
            6,
            TypeKind::Reference {
                pointee: t_slice_u8,
                mutable: false,
            },
            8,
        ));
        table.insert(mk_td(
            8,
            TypeKind::Reference {
                pointee: t_slice_u16,
                mutable: false,
            },
            8,
        ));
        table.insert(mk_td(
            9,
            TypeKind::Array {
                element: t_u8,
                length: 2,
            },
            2,
        ));
        table.insert(mk_td(
            10,
            TypeKind::Reference {
                pointee: t_arr2,
                mutable: false,
            },
            4,
        ));
        let mut nt_d = mk_td(
            11,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 1,
                },
                args: Vec::new(),
                kind: rcgjs_object::jir::types::AdtKind::Struct {
                    name: rcgjs_object::jir::StrId(0),
                    fields: Vec::new(),
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
            },
            2,
        );
        nt_d.js.peeled = t_u16;
        nt_d.js.transparent = Some(crate::jir::types::TransparentField {
            field: 0,
            ty: t_u16,
        });
        table.insert(nt_d);
        table.insert(mk_td(
            13,
            TypeKind::Reference {
                pointee: t_slice_nt,
                mutable: false,
            },
            8,
        ));
        table.insert(mk_td(14, TypeKind::Tuple(Vec::new()), 0));
        table.insert(mk_td(15, TypeKind::Char, 4));

        // Protected slice::cmp: protects &[u16], does NOT protect &[u8] or newtype &[Rev(u16)].
        let mk_cmp = |slice_ty: TypeId| {
            let item = ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                instantiation: 0,
            };
            let mut b = FuncBuilder::new(item, make_sig(2, slice_ty));
            let p0 = b.param(slice_ty, OriginId(0));
            let _ = b.param(slice_ty, OriginId(0));
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p0)));
            b.finish()
        };
        assert!(is_protected_primitive_slice_cmp(
            &mk_cmp(t_ref_slice_u16),
            &table
        ));
        assert!(!is_protected_primitive_slice_cmp(
            &mk_cmp(t_ref_slice_u8),
            &table
        ));
        assert!(!is_protected_primitive_slice_cmp(
            &mk_cmp(t_ref_slice_nt),
            &table
        ));

        // Link name helpers match real rustc manglings.
        assert!(is_core_slice_reverse_link_name(
            "core$slice$impl_0_reverse$h0123456789abcdef"
        ));
        assert!(is_core_slice_reverse_link_name(
            "core$slice$impl_reverse$h0123456789abcdef"
        ));
        assert!(is_core_slice_cmp_link_name(
            "core$slice$cmp$impl_0_compare$h0123456789abcdef"
        ));
        assert!(is_core_encode_utf8_const_link_name(
            "core$char$methods$impl_encode_utf8$h0123456789abcdef"
        ));
        assert!(!is_core_encode_utf8_const_link_name(
            "core$char$methods$encode_utf8_raw_unchecked$h0123456789abcdef"
        ));

        // `traces_to_str_ptr`: true for `&str` -> `&[u8]` transmute, false for `&[u8; 2]` coercion.
        let caller_item = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 1,
            },
            instantiation: 0,
        };
        let mut fb = FuncBuilder::new(caller_item, make_sig(2, t_unit));
        let p_str = fb.param(t_ref_str, OriginId(0));
        let p_arr = fb.param(t_ref_arr2, OriginId(0));
        let bytes_from_str = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: p_str,
                from: t_ref_str,
                to: t_ref_slice_u8,
            },
            t_ref_slice_u8,
            OriginId(0),
        );
        let bytes_from_arr = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: p_arr,
                from: t_ref_arr2,
                to: t_ref_slice_u8,
            },
            t_ref_slice_u8,
            OriginId(0),
        );
        let reborrowed_str_bytes = fb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(bytes_from_str),
                path: Vec::new(),
                mutable: false,
            },
            t_ref_slice_u8,
            OriginId(0),
        );
        let ch_const = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar { bits: 46, bytes: 4 }),
            t_char,
            OriginId(0),
        );
        fb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let caller = fb.finish();
        assert!(traces_to_str_ptr(
            &caller,
            &table,
            RBlockId(0),
            bytes_from_str
        ));
        assert!(traces_to_str_ptr(
            &caller,
            &table,
            RBlockId(0),
            reborrowed_str_bytes
        ));
        assert!(!traces_to_str_ptr(
            &caller,
            &table,
            RBlockId(0),
            bytes_from_arr
        ));
        assert!(is_const_char_arg(&caller, RBlockId(0), ch_const));
        assert!(!is_const_char_arg(&caller, RBlockId(0), p_str));
    }
}
