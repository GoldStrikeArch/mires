//! Bottom-up, cost-guided JIR-R function inliner.
//!
//! Walks callgraph SCCs bottom-up (callees before callers) so callers inline already-optimized
//! callees. Splicing imports provider metadata transactionally ([`remap`]), enforces size/speed
//! budgets ([`cost::CostModel`]), and re-verifies every accepted rewrite under its observed
//! carriers, rolling back declined or invalid sites atomically.
//!
//! Everything is deterministic: SCCs follow callgraph order, sites splice back-to-front within a
//! caller, and output maps use `BTreeMap`.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use crate::analysis::callgraph::Callgraph;
use crate::item::JsName;
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::repr::{Func, OpKind, PreAbi, RBlock, RBlockId, VerifiedFunc};
use crate::jir::semantic::TypeId;
use crate::jir::types::{AdtKind, TypeKind, TypeTable};
use crate::lower::js::host::ItemIndex;

mod cost;
mod driver;
mod eligibility;
mod remap;
mod scratch;
mod sites;
mod splice;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod v6_2d_tests;
mod worker;

use driver::InlineCx;
use eligibility::callee_is_inline_leaf;
pub(crate) use remap::Metadata;

/// Program growth ceiling as a fraction denominator of the measured per-item byte sum (~0.05% of
/// the sum, ~0.1% of the minified bundle since per-item printing repeats shared structure).
pub(super) const PROGRAM_BUDGET_DENOMINATOR: u64 = 2000;

/// A shared helper must fit within this compact declaration footprint before duplication.
pub(super) const SHARED_CALLEE_FOOTPRINT: u64 = 96;
/// A `#[track_caller]` helper with an unused location parameter drops an argument at every site.
pub(super) const TRACK_CALLER_SHARED_FOOTPRINT: u64 = 84;

/// The least program-ledger charge per accepted site bounds duplication even for local wins.
/// Compression can lose sharing when a body replaces repeated calls.
pub(super) const MIN_SITE_CHARGE: i64 = 24;
pub(super) const BUDGET_FLOOR: u64 = 384;

/// Speed-first (`js-profile=release-speed`) post-representation inlining thresholds tuned for V8
/// TurboFan (inline small hot helpers without creating giant functions that bail out of JIT).
pub(super) const SPEED_SHARED_CALLEE_FOOTPRINT: u64 = 320;
pub(super) const SPEED_TRACK_CALLER_SHARED_FOOTPRINT: u64 = 384;
pub(super) const SPEED_LOOP_CALLEE_FOOTPRINT: u64 = 1_280;
/// Wider hot-loop footprint for compact single-loop inline leaves (`callee_loop_shape == (1, 1)`
/// and `callee_is_inline_leaf`, e.g. an inlined binary search leaf) under `ReleaseSpeed`.
pub(super) const SPEED_SINGLE_LOOP_LEAF_IN_LOOP_FOOTPRINT: u64 = 2_048;
/// Maximum JS byte footprint for a tiny single-block `#[inline(always)]` wrapper (e.g. a 1–2 op
/// host block forwarding wrapper) exempt from caller-size caps via [`is_speed_tiny_exempt`].
pub(super) const SPEED_TINY_INLINE_ALWAYS_WRAPPER_FOOTPRINT: u64 = 96;
/// Wider sizing-probe ceiling for a straight-line `#[inline(always)]` `HostPayload::Extern`
/// forwarding wrapper (e.g. `Object.assign(b, a); return b;`, preceded by zero-cost host markers)
/// whose unminified probe name alone exceeds [`SPEED_TINY_INLINE_ALWAYS_WRAPPER_FOOTPRINT`].
pub(super) const SPEED_TINY_INLINE_ALWAYS_EXTERN_WRAPPER_FOOTPRINT: u64 = 384;
/// Maximum JS byte footprint for a small call-free acyclic leaf called inside a loop, protected
/// from being stranded out-of-line by recursive caller-size caps after outer inlining.
pub(super) const SPEED_SMALL_IN_LOOP_LEAF_FOOTPRINT: u64 = 256;
/// Wider hot-loop footprint for acyclic loop-nested helpers (sole-caller, intra-SCC, or
/// closure-taking helpers such as `OnceCell::get_or_init`) under `ReleaseSpeed`.
pub(super) const SPEED_LOOP_ACYCLIC_HELPER_FOOTPRINT: u64 = 1_536;
/// Wider hot-loop footprint for leaf callees whose return type flattens across `$r1..` spill
/// registers (`&[T]`, `i64`, small structs/tuples, 2-variant enums), avoiding loop spill reads.
pub(super) const SPEED_MULTI_RET_LOOP_FOOTPRINT: u64 = 1_536;
/// Compact footprint for acyclic single-call wrappers returning a multi-lane flat type in a loop.
pub(super) const SPEED_MULTI_RET_WRAPPER_FOOTPRINT: u64 = 256;
pub(super) const SPEED_INLINE_HINT_FOOTPRINT: u64 = 448;
pub(super) const SPEED_INLINE_ALWAYS_FOOTPRINT: u64 = 640;
pub(super) const SPEED_STR_BYTE_COPY_FOOTPRINT: u64 = 1_024;
/// Hard caller size ceiling in size-first mode (`!speed`): keeps giant generated/parser functions
/// (e.g. 50+ KB `sqlparser` routines) from admitting hundreds of full-function inline probes while
/// leaving normal callers (<= 10 KB) with their full 2x headroom.
pub(super) const SIZE_CALLER_CAP: u64 = 20_480;
/// Hard megafunction caller size ceiling under `ReleaseSpeed`: keeps hot callers (e.g. `long`'s
/// dispatch/arithmetic drivers) under V8 TurboFan's bytecode/register-spilling cliff while giving
/// hot parsers/scanners (`marked`, `diff`, `pulldown-cmark`) room to inline hot helpers.
pub(super) const SPEED_CALLER_CAP: u64 = 16_384;
/// Modest extra ceiling reserved for hot-loop leaves and tiny leaves before hitting the hard wall.
pub(super) const SPEED_HOT_LOOP_CALLER_CAP: u64 = 18_432;
/// Maximum JS byte footprint for a tiny `#[inline]` acyclic non-recursive leaf taking
/// reference/slot arguments (e.g. `RangeBounds::contains(&RangeInclusive<u8>, &u8)`) allowed to
/// inline at loop sites past `SPEED_CALLER_CAP` / `SPEED_HOT_LOOP_CALLER_CAP` to eliminate
/// per-iteration `{ $b, $o }` slot allocations.
pub(super) const SPEED_IN_LOOP_TINY_REF_LEAF_FOOTPRINT: u64 = 160;
/// Hard caller size ceiling for [`SPEED_IN_LOOP_TINY_REF_LEAF_FOOTPRINT`] in-loop inlines past
/// `SPEED_CALLER_CAP`, keeping megafunctions bounded.
pub(super) const SPEED_TINY_REF_LEAF_CALLER_CAP: u64 = 24_576;
/// Hard caller size ceiling under `ReleaseSpeed` for recursive callers (self-recursive or
/// mutual-recursion SCC members) when inlining non-tiny callees outside loops, keeping recursive
/// dispatchers lean for V8 TurboFan register allocation and stack-frame pressure.
pub(super) const SPEED_RECURSIVE_CALLER_CAP: u64 = 4_096;
/// Caller size ceiling under `ReleaseSpeed` for loop-nested small acyclic callees
/// (`<= SPEED_LOOP_ACYCLIC_HELPER_FOOTPRINT`) or compact single-loop leaves
/// (`<= SPEED_RECURSIVE_COMPACT_LOOP_LEAF_FOOTPRINT`) inside a recursive or mutual-recursion SCC
/// caller, so hot iterative loops in SCC members avoid per-iteration call overhead without
/// bloating giant recursive dispatchers.
pub(super) const SPEED_RECURSIVE_LOOP_CALLER_CAP: u64 = 8_192;
/// Maximum JS byte footprint for a non-recursive compact single-loop inline leaf (e.g.
/// `slice::iter::find`) eligible for [`SPEED_RECURSIVE_LOOP_CALLER_CAP`] at loop sites inside a
/// recursive / mutual-SCC caller.
pub(super) const SPEED_RECURSIVE_COMPACT_LOOP_LEAF_FOOTPRINT: u64 = 512;
/// Maximum JS byte footprint for a single-loop `#[inline]` closure-taking helper (e.g.
/// `slice::binary_search_by`, `slice::partition_point`) allowed to inline into a compact
/// non-recursive caller under `ReleaseSpeed` to scalarize closure captures.
pub(super) const SPEED_SINGLE_LOOP_CLOSURE_HELPER_FOOTPRINT: u64 = 1_536;
/// Maximum caller JS byte size for non-loop inlining of a compact single-loop `#[inline]`
/// closure-taking helper under `ReleaseSpeed`.
pub(super) const SPEED_SINGLE_LOOP_CLOSURE_CALLER_CAP: u64 = 2_048;
/// Maximum JS byte footprint for a sole-caller or tiny-fanout (`<= 2` callers) non-recursive
/// multi-loop iterator-style callee (`<= 3` loops, taking `&mut Struct` state) allowed to inline
/// under `ReleaseSpeed` so PEA can scalarize the mutable iterator state.
pub(super) const SPEED_SOLE_ITER_MULTI_LOOP_MAX_BYTES: u64 = 2_048;
/// Maximum JIR op count for a sole-caller/tiny-fanout multi-loop iterator-style callee.
pub(super) const SPEED_SOLE_ITER_MULTI_LOOP_MAX_OPS: usize = 320;
/// Maximum natural loop count and nesting depth for a sole-caller/tiny-fanout multi-loop
/// iterator-style callee.
pub(super) const SPEED_SOLE_ITER_MULTI_LOOP_MAX_LOOPS: usize = 3;
/// Strict caller + callee post-inline size budget for sole-caller/tiny-fanout multi-loop
/// iterator-style inlining under `ReleaseSpeed`.
pub(super) const SPEED_SOLE_ITER_CALLER_CAP: u64 = 8_192;
/// Maximum JS byte footprint for a small non-recursive 2-loop callee with a loop-free, call-free
/// entry early-exit path allowed at conditional loop sites under `ReleaseSpeed`.
pub(super) const SPEED_EARLY_EXIT_MULTI_LOOP_MAX_BYTES: u64 = 896;
/// Maximum JS byte footprint for a compact non-recursive single-loop inline leaf with a
/// loop-free, call-free entry early-exit path (e.g. an empty-slice fast path guarding a binary
/// search) allowed into compact non-recursive callers under `ReleaseSpeed`.
pub(super) const SPEED_EARLY_EXIT_SINGLE_LOOP_MAX_BYTES: u64 = 896;
/// Strict caller size ceiling for non-loop inlining of a compact entry-early-exit single-loop
/// leaf under `ReleaseSpeed`.
pub(super) const SPEED_EARLY_EXIT_SINGLE_LOOP_CALLER_CAP: u64 = 2_048;
/// Maximum JS byte footprint for a compact non-recursive single-loop inline leaf called with a
/// small constant integer argument (`0..=SPEED_CONST_BOUND_MAX_VAL`, e.g. `equal_same_length`
/// with `N = 0, 1, 2`), exposing zero-trip elimination and small-array scalarization.
pub(super) const SPEED_CONST_BOUND_SINGLE_LOOP_MAX_BYTES: u64 = 1_536;
/// Caller size ceiling for non-loop inlining of a compact single-loop inline leaf invoked with a
/// small constant integer argument under `ReleaseSpeed`.
pub(super) const SPEED_CONST_BOUND_SINGLE_LOOP_CALLER_CAP: u64 = 8_192;
/// Maximum constant integer argument value qualifying a compact single-loop leaf for
/// constant-bound specialization under `ReleaseSpeed`.
pub(super) const SPEED_CONST_BOUND_MAX_VAL: u128 = 4;
/// Maximum JS byte footprint for an acyclic, loop-free, low-fanout aggregate constructor
/// (returning a PEA-eligible indirect struct/tuple/enum) whose return value is consumed by a loop
/// in the caller, allowing expansion past `SPEED_NON_LOOP_GROWTH_CAP` up to `SPEED_CALLER_CAP`.
pub(super) const SPEED_LOOP_AGG_CTOR_MAX_BYTES: u64 = 1_280;
/// Maximum direct caller fanout for [`SPEED_LOOP_AGG_CTOR_MAX_BYTES`] aggregate constructors.
pub(super) const SPEED_LOOP_AGG_CTOR_MAX_CALLERS: u8 = 4;
/// Maximum JS byte footprint for a shared acyclic closure-taking helper with a fast-exit branch
/// allowed to inline under `ReleaseSpeed` to eliminate per-call closure-capture allocation.
pub(super) const SPEED_FAST_EXIT_CLOSURE_HELPER_FOOTPRINT: u64 = 1_280;
/// Maximum JS byte footprint for a sole-caller acyclic closure-taking helper with a fast-exit
/// branch allowed to inline under `ReleaseSpeed` (including into recursive callers up to
/// `SPEED_SOLE_CLOSURE_RECURSIVE_CALLER_CAP`) with ~zero net program growth.
pub(super) const SPEED_SOLE_CLOSURE_HELPER_FOOTPRINT: u64 = 2_560;
/// Caller size ceiling under `ReleaseSpeed` for sole-caller acyclic fast-exit closure-taking
/// wrappers inlined into a recursive caller (~zero net program growth because the sole-caller
/// callee is deleted after inlining, eliminating per-call closure-capture allocation).
pub(super) const SPEED_SOLE_CLOSURE_RECURSIVE_CALLER_CAP: u64 = 12_288;
/// Maximum JIR op count for an intra-SCC acyclic fast-exit closure-taking helper unfolded along
/// strict DAG rank order.
pub(super) const SPEED_FAST_EXIT_CLOSURE_INTRA_SCC_MAX_OPS: usize = 160;
/// Maximum JS byte footprint for an imported (non-eligible) callee pre-inlined bottom-up inside
/// a filtered partition DAG (`SpeedFirst`) so tiny leaf/closure calls fold before callers size it.
pub(super) const IMPORTED_PREINLINE_MAX_BYTES_SPEED: u64 = 1_536;
/// Tighter byte footprint cap for imported-callee pre-inlining in `SizeFirst` mode.
pub(super) const IMPORTED_PREINLINE_MAX_BYTES_SIZE: u64 = 1_024;
/// Maximum byte footprint for a leaf/closure/`#[inline]` callee that triggers bottom-up
/// pre-inlining into a compact imported wrapper.
pub(super) const IMPORTED_PREINLINE_LEAF_MAX_BYTES: u64 = 512;
/// Maximum JIR op count for a tiny acyclic helper/wrapper exempt from `SPEED_RECURSIVE_CALLER_CAP`
/// and `SPEED_RECURSIVE_CALLEE_CAP`.
pub(super) const SPEED_RECURSIVE_TINY_OPS: usize = 25;
/// Maximum basic-block count for a tiny acyclic helper/wrapper exempt from recursive caller caps.
pub(super) const SPEED_RECURSIVE_TINY_BLOCKS: usize = 3;
/// Maximum footprint for a non-tiny non-`#[inline]` callee inlined outside loops into a recursive
/// caller, preventing recursive dispatchers from absorbing large multi-block variant handlers.
pub(super) const SPEED_RECURSIVE_CALLEE_CAP: u64 = 1_024;
/// Maximum footprint for a non-tiny `#[inline]` / `#[inline(always)]` callee inlined outside loops
/// into a recursive caller while staying under `SPEED_RECURSIVE_CALLER_CAP`.
pub(super) const SPEED_RECURSIVE_HINT_CALLEE_CAP: u64 = 1_536;
/// Maximum footprint for small acyclic intra-SCC helper unfolding along a strict DAG order.
pub(super) const SPEED_INTRA_SCC_SMALL_FOOTPRINT: u64 = 1_280;
/// Maximum JIR op count for non-loop small acyclic intra-SCC helper unfolding.
pub(super) const SPEED_INTRA_SCC_SMALL_MAX_OPS: usize = 96;
/// Maximum JIR op count for loop-nested small acyclic intra-SCC helper unfolding along strict DAG
/// rank order (bounded alongside `SPEED_INTRA_SCC_SMALL_FOOTPRINT`, accommodating bounds-checked
/// container/indexing ops in compact helpers).
pub(super) const SPEED_INTRA_SCC_LOOP_MAX_OPS: usize = 128;
/// Maximum footprint for external (non-SCC) unfolding of a non-self-recursive SCC wrapper called
/// inside a hot loop.
pub(super) const SPEED_LOOP_SCC_WRAPPER_FOOTPRINT: u64 = 1_024;
/// Maximum footprint for external (non-SCC) unfolding of a non-self-recursive SCC entry function
/// with a call-free fast path (e.g. cached lookup) called inside a hot loop.
pub(super) const SPEED_FAST_PATH_SCC_LOOP_FOOTPRINT: u64 = 2_048;
/// Maximum footprint for an acyclic fast-path accessor (call-free path from entry to `Return`) or
/// small acyclic closure qualified for `ReleaseSpeed` inlining at shared non-loop sites.
pub(super) const SPEED_FAST_PATH_ACCESSOR_FOOTPRINT: u64 = 768;
/// Maximum footprint for a compact acyclic leaf (`<= 25` ops, `<= 6` blocks) at shared sites under
/// `ReleaseSpeed`.
pub(super) const SPEED_COMPACT_LEAF_FOOTPRINT: u64 = 512;
/// Maximum footprint for an acyclic call-free `&mut SmallFlatStruct` mutator leaf whose inlining
/// eliminates escaping `&mut parent.field` borrows and unlocks `FlatFieldsPlan`.
pub(super) const SPEED_FLAT_MUTATOR_FOOTPRINT: u64 = 640;
/// Maximum JIR op count for an acyclic call-free `&mut SmallFlatStruct` mutator leaf.
pub(super) const SPEED_FLAT_MUTATOR_MAX_OPS: usize = 48;
/// Maximum basic-block count for an acyclic call-free `&mut SmallFlatStruct` mutator leaf.
pub(super) const SPEED_FLAT_MUTATOR_MAX_BLOCKS: usize = 16;
/// Maximum footprint for a hot-loop closure (`Fn`/`FnMut` visitor body) under `ReleaseSpeed`.
pub(super) const SPEED_HOT_LOOP_CLOSURE_FOOTPRINT: u64 = 6_144;
/// Caller size ceiling for hot-loop closure inlining under `ReleaseSpeed` (strictly below
/// `SPEED_CALLER_CAP` to keep hot loops bounded for V8 TurboFan).
pub(super) const SPEED_HOT_LOOP_CLOSURE_CALLER_CAP: u64 = 12_288;
/// Maximum caller size for a tiny sole-caller forwarding trampoline (e.g. sort comparator or
/// `FnMut` adapter) allowed to collapse into its sole callee past `SPEED_NON_LOOP_GROWTH_CAP`
/// when total program bytes shrink (`net <= 0`) and `after <= SPEED_CALLER_CAP`.
pub(super) const SPEED_SOLE_WRAPPER_CALLER_CAP: u64 = 512;
/// Hard caller ceiling above which `ReleaseSpeed` small sole-caller helpers (`<= 512` B) no
/// longer bypass `SPEED_HOT_LOOP_CALLER_CAP`, preventing megafunctions from absorbing dozens of
/// cold helpers one probe at a time.
pub(super) const SPEED_SMALL_SOLE_CALLER_CAP: u64 = 32_768;
/// Maximum footprint for a sole-caller (`call_count == 1`) leaf returning an indirect fixed-size
/// scalar array or small scalar struct/tuple whose inlining eliminates an aggregate call boundary
/// with ~zero net program growth (accounting for unhoisted panic `Location` literals in sizing
/// probes that shrink after `hoist_consts`).
pub(super) const SPEED_REPR_SOLE_CALLEE_FOOTPRINT: u64 = 2_048;
/// Generous caller size ceiling (`128 KiB`) for representation-unlocking sole-caller leaves under
/// `ReleaseSpeed`, allowing unrolled large kernels to eliminate aggregate/BigInt-array call
/// boundaries while keeping pathological megafunctions bounded for V8 TurboFan.
pub(super) const SPEED_REPR_SOLE_CALLER_CAP: u64 = 131_072;
/// Maximum JIR op count for a representation-unlocking sole-caller leaf.
pub(super) const SPEED_REPR_SOLE_MAX_OPS: usize = 320;
/// Maximum fixed array length for a scalar-array return type eligible for representation-unlocking
/// sole-caller inlining (matching `i64_pair`'s pair-array ceiling).
pub(super) const SPEED_REPR_SOLE_MAX_ARRAY_LEN: u64 = 256;
/// Maximum non-ZST field count for a small scalar struct/tuple return type.
pub(super) const SPEED_REPR_SOLE_MAX_STRUCT_FIELDS: usize = 8;
/// Additional growth headroom allowed for `speed_tiny_exempt` leaves once a caller is already
/// past `SPEED_HOT_LOOP_CALLER_CAP`, keeping megafunctions bounded while still inlining tiny
/// leaves (e.g. `Vec::len`, `Ord::min`) into hot loops.
pub(super) const SPEED_EXEMPT_GROWTH_CAP: u64 = 4_096;
pub(super) const SPEED_BUDGET_FLOOR: u64 = 24_576;

/// Hard cap on full-function `measure_with_pool` (`lower_for_probe`) calls per giant caller.
/// Returns `None` (unbounded) for normal and large-hot callers (`< 512` blocks and `< 32_768` B)
/// so hot parsers/evaluators (`marked::tok_list`, scanners, algorithms) keep full v7 inlining
/// quality; truly giant parsers/dispatchers (`sqlparser` 50–60 KB routines) still get probe caps
/// to prevent quadratic probe cascades.
pub(super) fn caller_probe_budget(blocks: usize, bytes: u64) -> Option<u32> {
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
#[derive(Clone, Debug, Default, Eq, PartialEq)]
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
    /// Peak `CostModel::growth` reached across inlining rounds in this run (monotonic sum of
    /// non-negative site charges; sound upper bound for incremental budget checks).
    pub max_round_growth: i64,
    /// Fresh `(compact_bytes, refs)` measurements for every modified caller, returned so `o_group`
    /// can update its cache directly without re-measuring already-measured callers.
    pub(crate) measurements: BTreeMap<JsName, (u64, BTreeSet<JsName>)>,
}

impl InlineStats {
    pub(super) fn decline(&mut self, reason: InlineDecline) {
        *self.declined.entry(reason).or_default() += 1;
    }

    pub(crate) fn merge(&mut self, other: Self) {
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
        self.max_round_growth = self.max_round_growth.max(other.max_round_growth);
        self.measurements.extend(other.measurements);
    }

    pub fn declines_json(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::from("{");
        for (index, (reason, count)) in self.declined.iter().enumerate() {
            if index != 0 {
                out.push(',');
            }
            mires_object::ident::push_json_string(&mut out, reason.as_code());
            let _ = write!(out, ":{count}");
        }
        out.push('}');
        out
    }
}

/// One candidate call site, located before any splice moves it.
pub(super) struct Site {
    pub(super) block: RBlockId,
    pub(super) op: usize,
    pub(super) callee: JsName,
    pub(super) has_track_caller: bool,
    pub(super) host_boundary: bool,
}

pub(super) enum SpeedBatchOutcome {
    Committed,
    CapOverflow,
    Failed,
}

/// Lifecycle state of one collected call site inside a caller.
///
/// Couples whether a site is still unprocessed with the [`eligibility::Criterion`] proving it
/// qualified, eliminating parallel `processed: Vec<bool>` + `criteria: Vec<Option<Criterion>>`
/// arrays and `.expect("unprocessed site qualified")` panics.
#[derive(Clone, Copy, Debug)]
enum SiteState {
    Pending(eligibility::Criterion),
    Done,
}

impl SiteState {
    #[inline]
    const fn is_done(self) -> bool {
        matches!(self, Self::Done)
    }

    #[inline]
    const fn is_pending(self) -> bool {
        matches!(self, Self::Pending(_))
    }

    #[inline]
    fn take_pending(&mut self) -> Option<eligibility::Criterion> {
        match std::mem::replace(self, Self::Done) {
            Self::Pending(c) => Some(c),
            Self::Done => None,
        }
    }
}

struct SameCalleeBatchCx<'a> {
    site_states: &'a mut [SiteState],
    pub(super) failed_callees: &'a mut BTreeSet<JsName>,
    pub(super) sole_full_batch_tried: &'a mut BTreeSet<JsName>,
    pub(super) pre_blocked_blocks: &'a [bool],
}

struct SiteCapQuery<'a> {
    callee_func: &'a Func,
    callee_bytes: u64,
    flags: cost::SiteFlags,
}

/// Protects candidate native map/set/iterator, `Rc`/`Arc`, and `RefCell` methods and drop glues
/// from being inlined before Phase B1 (`plan::native_types::plan_and_commit`), keeping call
/// boundaries intact until whole-type legality planning completes.
pub(super) fn is_pre_repr_protected_map_callee(
    callee: &JsName,
    callee_func: &Func,
    callee_interns: &Interns,
    callee_standard: Option<mires_object::jir::semantic::StandardOperation>,
) -> bool {
    use mires_object::jir::semantic::StandardOperation;
    use mires_object::jir::types::{BoundaryKind, RepresentationCandidate};

    if matches!(
        callee_standard,
        Some(
            StandardOperation::RcNew
                | StandardOperation::RcClone
                | StandardOperation::RcDeref
                | StandardOperation::RcDrop
                | StandardOperation::RcFromVec
                | StandardOperation::RcFromSliceCopy
                | StandardOperation::RcFromBox
                | StandardOperation::RcFromStr
                | StandardOperation::RcFromString
                | StandardOperation::RcSameAlloc
                | StandardOperation::RcPtrEq
                | StandardOperation::RcStrongCount
                | StandardOperation::RcGetMut
                | StandardOperation::RcMakeMut
                | StandardOperation::RcTryUnwrap
                | StandardOperation::RefCellNew
                | StandardOperation::RefCellBorrow
                | StandardOperation::RefCellBorrowMut
                | StandardOperation::RefCellIntoInner
                | StandardOperation::RefCellGetMut
                | StandardOperation::RefCellReplace
                | StandardOperation::RefCellRefDeref
                | StandardOperation::RefCellRefMutDeref
                | StandardOperation::RefCellRefMutDerefMut
                | StandardOperation::MutexNew
                | StandardOperation::MutexLock
                | StandardOperation::MutexTryLock
                | StandardOperation::MutexIntoInner
                | StandardOperation::MutexGetMut
                | StandardOperation::MutexIsPoisoned
                | StandardOperation::MutexClearPoison
                | StandardOperation::MutexGuardDeref
                | StandardOperation::MutexGuardDerefMut
                | StandardOperation::RwLockNew
                | StandardOperation::RwLockRead
                | StandardOperation::RwLockTryRead
                | StandardOperation::RwLockWrite
                | StandardOperation::RwLockTryWrite
                | StandardOperation::RwLockIntoInner
                | StandardOperation::RwLockGetMut
                | StandardOperation::RwLockIsPoisoned
                | StandardOperation::RwLockClearPoison
                | StandardOperation::RwLockReadGuardDeref
                | StandardOperation::RwLockWriteGuardDeref
                | StandardOperation::RwLockWriteGuardDerefMut
        )
    ) {
        return true;
    }

    let table = &callee_interns.types;
    if callee.as_str().starts_with("core$ptr$drop_glue$") {
        let drops_rc_cell = callee_func
            .sig
            .arguments
            .first()
            .and_then(|&arg_ty| table.pointee(arg_ty))
            .and_then(|pt| table.get(pt))
            .is_some_and(|d| {
                matches!(
                    d.candidate(),
                    RepresentationCandidate::Rc
                        | RepresentationCandidate::Arc
                        | RepresentationCandidate::RefCell
                        | RepresentationCandidate::RefCellRef
                        | RepresentationCandidate::RefCellRefMut
                        | RepresentationCandidate::Mutex
                        | RepresentationCandidate::MutexGuard
                        | RepresentationCandidate::RwLock
                        | RepresentationCandidate::RwLockReadGuard
                        | RepresentationCandidate::RwLockWriteGuard
                )
            });
        if drops_rc_cell {
            return true;
        }
    }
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
        let Some(&arg0) = callee_func.sig.arguments.first() else {
            return false;
        };
        if is_candidate_desc(arg0).is_some() {
            return true;
        }
        return table
            .pointee(arg0)
            .and_then(|pt| table.get(table.peeled(pt)))
            .is_some_and(|desc| match &desc.kind {
                TypeKind::Adt {
                    args,
                    kind: AdtKind::Struct { name, .. },
                    ..
                } => match callee_interns.str(*name) {
                    Some("OccupiedEntry" | "VacantEntry" | "IntoKeys" | "IntoValues") => true,
                    Some("IntoIter") => args.get(1).is_some_and(|&a1| {
                        table
                            .get(table.peeled(a1))
                            .and_then(|d| d.name)
                            .and_then(|n| callee_interns.str(n))
                            != Some("Global")
                    }),
                    _ => false,
                },
                _ => false,
            });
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
    if recv_match || ret_match {
        return true;
    }
    // Protect `RandomState::{new, default}` from pre-repr Phase O inlining so Phase B1 can
    // eliminate dead/discarded hasher constructors cleanly after HashMap/HashSet commit.
    if callee_func.sig.arguments.is_empty() {
        let ret_peeled = table.peeled(callee_func.sig.result);
        if let Some(desc) = table.get(ret_peeled) {
            if desc.layout.is_sized() && !desc.layout.needs_drop() {
                if let TypeKind::Adt {
                    def,
                    args,
                    kind: AdtKind::Struct { name, .. },
                    ..
                } = &desc.kind
                {
                    if def.crate_id == callee_crate
                        && args.is_empty()
                        && callee_interns.str(*name) == Some("RandomState")
                    {
                        return true;
                    }
                }
            }
        }
    }
    // Also protect auxiliary collection Entry/iterator methods during pre-repr Phase O so
    // `OccupiedEntry`/`VacantEntry`/`Iter`/`IntoIter` bodies stay intact for `plan/native_types.rs`
    // (including `impl` methods whose mangled names omit the struct name, such as
    // `mires::collections::map::VacantEntry::insert`).
    let name = callee.as_str();
    let in_collection_module = name.contains("$hash_map$")
        || name.contains("$hash_set$")
        || name.contains("$btree$map$")
        || name.contains("$collections$map$");
    if !in_collection_module {
        return false;
    }
    if name.contains("Entry")
        || name.contains("Iter")
        || name.contains("Keys")
        || name.contains("Values")
        || name.contains("_next$")
        || name.contains("_size_hint$")
    {
        return true;
    }
    let is_collection_aux_ty = |ty: TypeId| -> bool {
        let mut target = ty;
        if let Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) =
            table.get(table.peeled(ty)).map(|d| &d.kind)
        {
            target = *pointee;
        }
        let Some(desc) = table
            .get(target)
            .or_else(|| table.get(table.peeled(target)))
        else {
            return false;
        };
        matches!(
            &desc.kind,
            TypeKind::Adt {
                def,
                kind: AdtKind::Struct { name: adt_name, .. },
                ..
            } if def.crate_id == callee_crate
                && matches!(
                    callee_interns.str(*adt_name),
                    Some(
                        "OccupiedEntry"
                            | "VacantEntry"
                            | "Iter"
                            | "IterMut"
                            | "Keys"
                            | "Values"
                            | "ValuesMut"
                            | "IntoIter"
                            | "IntoKeys"
                            | "IntoValues"
                    )
                )
        )
    };
    callee_func
        .sig
        .arguments
        .first()
        .is_some_and(|&arg_ty| is_collection_aux_ty(arg_ty))
        || is_collection_aux_ty(callee_func.sig.result)
}

/// Whether `callee_func` is a compact acyclic `OpKind::NativeMap` leaf wrapper (`<= 4` blocks,
/// `<= 16` ops, `<= 512` B) performing `Get` / `Insert` / `Remove` / `Len` / `IsEmpty` so
/// `HashMap`/`HashSet` wrappers remain tiny-exempt and inline cleanly under `ReleaseSpeed`.
fn is_tiny_native_map_leaf(callee_func: &Func, callee_bytes: u64) -> bool {
    use mires_jir_ssa::repr::NativeMapAction as A;
    if callee_bytes > 512 || callee_func.blocks.len() > 4 || !callee_is_inline_leaf(callee_func) {
        return false;
    }
    let total_ops: usize = callee_func.blocks.iter().map(|b| b.op_count()).sum();
    if total_ops > 16 || eligibility::callee_has_loop(callee_func) {
        return false;
    }
    callee_func.blocks.iter().any(|b| {
        b.all_ops().any(|op| {
            matches!(
                &op.kind,
                OpKind::NativeMap(m)
                    if matches!(
                        m.action,
                        A::Len { .. }
                            | A::IsEmpty { .. }
                            | A::Has { .. }
                            | A::Probe { .. }
                            | A::SlotReadVal { .. }
                            | A::SlotReadRef { .. }
                            | A::SlotWriteVal { .. }
                            | A::Insert { .. }
                            | A::SetInsert { .. }
                            | A::Remove { .. }
                    )
            )
        })
    })
}

/// Whether `callee_func` is a tiny straight-line acyclic `#[inline(always)]` wrapper (`<= 4` real
/// ops, `<= 1` non-marker call, no branches/invokes — either `<= 96 B` for any tiny wrapper or
/// `<= 384 B` for a single `HostPayload::Extern` forwarding wrapper like `Object.assign(b, a);
/// return b` with zero-cost `HostPayload::Marker` setup blocks) that should bypass
/// `SPEED_CALLER_CAP` / `SPEED_HOT_LOOP_CALLER_CAP` / `SPEED_NON_LOOP_GROWTH_CAP` via
/// [`is_speed_tiny_exempt`].
fn is_tiny_inline_always_wrapper(callee_func: &Func, callee_bytes: u64) -> bool {
    use crate::jir::repr::RTerm;
    use crate::jir::semantic::{CallSemantic, HostPayload};
    use mires_object::jir::semantic::DropGlue;

    if !callee_func.sig.abi.inline.is_always()
        || callee_bytes > SPEED_TINY_INLINE_ALWAYS_EXTERN_WRAPPER_FOOTPRINT
        || callee_func.blocks.is_empty()
        || callee_func.blocks.len() > 16
        || callee_func.has_invoke()
    {
        return false;
    }
    let mut visited = vec![false; callee_func.blocks.len()];
    let mut cur = RBlockId(0);
    let mut non_nop_ops = 0usize;
    let mut call_ops = 0usize;
    let mut extern_host_ops = 0usize;
    let mut has_non_extern_call = false;
    loop {
        let idx = cur.0 as usize;
        if idx >= visited.len() || visited[idx] {
            return false;
        }
        visited[idx] = true;
        let block = &callee_func.blocks[cur];
        if block.plain_ops.len() > 16 {
            return false;
        }
        for op in &block.plain_ops {
            if matches!(
                op.kind,
                OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Field { .. }
                    | OpKind::Cast { .. }
                    | OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                    | OpKind::Call {
                        semantic: CallSemantic::Host(HostPayload::Marker { .. }),
                        ..
                    }
                    | OpKind::Host {
                        payload: HostPayload::Marker { .. },
                        ..
                    }
            ) {
                continue;
            }
            non_nop_ops += 1;
            if non_nop_ops > 4 {
                return false;
            }
            match &op.kind {
                OpKind::Call {
                    semantic: CallSemantic::Host(HostPayload::Extern(_)),
                    ..
                }
                | OpKind::Host {
                    payload: HostPayload::Extern(_),
                    ..
                } => {
                    call_ops += 1;
                    extern_host_ops += 1;
                }
                OpKind::Call { .. } | OpKind::Host { .. } => {
                    call_ops += 1;
                    has_non_extern_call = true;
                }
                _ => {}
            }
            if call_ops > 1 {
                return false;
            }
        }
        match &block.term {
            RTerm::Goto(target) => cur = target.block,
            RTerm::Return(_) => break,
            _ => return false,
        }
    }
    if callee_bytes <= SPEED_TINY_INLINE_ALWAYS_WRAPPER_FOOTPRINT {
        true
    } else {
        extern_host_ops == 1 && call_ops == 1 && !has_non_extern_call
    }
}

/// Whether a callee qualifies for the `ReleaseSpeed` cap- and budget-exempt tiny-leaf fast path.
pub(super) fn is_speed_tiny_exempt(
    callee_func: &Func,
    callee_bytes: u64,
    trivial_leaf: bool,
) -> bool {
    trivial_leaf
        || is_tiny_native_map_leaf(callee_func, callee_bytes)
        || is_tiny_inline_always_wrapper(callee_func, callee_bytes)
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
pub(super) fn is_scalar_leaf_ty(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    let Some(desc) = table.get(peeled) else {
        return false;
    };
    desc.layout.is_sized()
        && !desc.layout.is_zst()
        && !desc.js.is_indirect
        && (table.is_primitive_enum(peeled)
            || matches!(
                table.enum_repr(peeled),
                Some(mires_object::jir::types::EnumRepr::Specialized(
                    mires_object::jir::types::SpecializedEnumRepr::ZeroNicheU32 { .. }
                        | mires_object::jir::types::SpecializedEnumRepr::TaggedInt(_)
                ))
            )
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
pub(super) fn is_fixed_scalar_array_ty(table: &TypeTable, ty: TypeId) -> bool {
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
pub(super) fn returns_repr_unlocking_aggregate(table: &TypeTable, ret_ty: TypeId) -> bool {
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
pub(super) fn is_repr_unlocking_sole_leaf(callee_func: &Func, table: &TypeTable) -> bool {
    callee_func
        .blocks
        .iter()
        .map(RBlock::op_count)
        .sum::<usize>()
        <= SPEED_REPR_SOLE_MAX_OPS
        && returns_repr_unlocking_aggregate(table, callee_func.sig.result)
}

pub(super) type Measurement = (u64, BTreeSet<JsName>);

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
}

/// Runs the inliner over every `Ok` func in place using `config`.
#[cfg_attr(
    not(test),
    expect(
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

#[cfg(test)]
pub(super) fn run_with_config_workers(
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    metadata: &mut BTreeMap<JsName, Metadata<'_>>,
    config: InlineConfig<'_>,
    workers: usize,
) -> InlineStats {
    InlineCx::new(config, false, None)
        .run_with_workers(funcs, metadata, workers)
        .0
}

/// Runs the inliner over every `Ok` func in place, returning one shared `Arc<Interns>` per
/// modified caller universe pointer instead of duplicating `Interns` per caller.
#[cfg_attr(
    not(test),
    expect(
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

/// Per-item canonical wave commit record for exact rank-ordered incremental budget replay.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct WaveItemEntry {
    pub(crate) name: JsName,
    pub(crate) start_growth: i64,
    pub(crate) delta: i64,
    /// Maximum post-site `growth_after` of any accepted `BudgetChecked` (or `SpeedFirst`
    /// non-exceeded) check committed in this item, or `i64::MIN` if none.
    pub(crate) max_accepted: i64,
    /// Minimum post-site `growth_after` of any `ProgramBudget` rejection evaluated in this item,
    /// or `i64::MAX` if none.
    pub(crate) min_rejected: i64,
}

/// Specific branch that caused [`InlineIncrementalOutcome::verified_exact`] to fail closed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BudgetReplayFail {
    FixupHit,
    EmptyTraceBudget,
    NonWaveWorkGrowth,
    NonWaveBudget,
    NotWaves,
    SingleNodeMismatch,
    KeepDeltaNeg,
    EntryGrowth,
    KeepLvlMaxAcc,
    KeepLvlMinRej,
    KeepLvlGrowth,
    WorkKeepDelta,
    WorkLvlMaxAcc,
    WorkLvlMinRej,
    WorkLvlGrowth,
    NewFixup,
    DynamicExternal,
    PostWave,
    FixupEnv,
}

impl BudgetReplayFail {
    pub(crate) const fn as_profile_key(self) -> &'static str {
        match self {
            Self::FixupHit => "daemon.phase_o_bail.budget_replay.fixup_hit",
            Self::EmptyTraceBudget => "daemon.phase_o_bail.budget_replay.empty_trace_budget",
            Self::NonWaveWorkGrowth => "daemon.phase_o_bail.budget_replay.non_wave_work_growth",
            Self::NonWaveBudget => "daemon.phase_o_bail.budget_replay.non_wave_budget",
            Self::NotWaves => "daemon.phase_o_bail.budget_replay.not_waves",
            Self::SingleNodeMismatch => "daemon.phase_o_bail.budget_replay.single_node_mismatch",
            Self::KeepDeltaNeg => "daemon.phase_o_bail.budget_replay.keep_delta_neg",
            Self::EntryGrowth => "daemon.phase_o_bail.budget_replay.entry_growth",
            Self::KeepLvlMaxAcc => "daemon.phase_o_bail.budget_replay.keep_lvl_max_acc",
            Self::KeepLvlMinRej => "daemon.phase_o_bail.budget_replay.keep_lvl_min_rej",
            Self::KeepLvlGrowth => "daemon.phase_o_bail.budget_replay.keep_lvl_growth",
            Self::WorkKeepDelta => "daemon.phase_o_bail.budget_replay.work_keep_delta",
            Self::WorkLvlMaxAcc => "daemon.phase_o_bail.budget_replay.work_lvl_max_acc",
            Self::WorkLvlMinRej => "daemon.phase_o_bail.budget_replay.work_lvl_min_rej",
            Self::WorkLvlGrowth => "daemon.phase_o_bail.budget_replay.work_lvl_growth",
            Self::NewFixup => "daemon.phase_o_bail.budget_replay.new_fixup",
            Self::DynamicExternal => "daemon.phase_o_bail.budget_replay.dynamic_external",
            Self::PostWave => "daemon.phase_o_bail.budget_replay.post_wave",
            Self::FixupEnv => "daemon.phase_o_bail.budget_replay.fixup_env",
        }
    }
}

/// Per-round topological-level growth ledger recorded during full-partition Phase-O inlining so
/// dirty-closure incremental Phase O can replay `work_set` at each level's exact `cost.growth`
/// even when the partition saturated its program growth budget (`ReleaseSize`) or shifted its
/// program budget within proven accepted/rejected headroom bounds.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct InlineBudgetTrace {
    /// True iff `run_inline_dag_waves` executed (bounded level-by-level commits).
    pub(crate) used_waves: bool,
    /// Program growth budget active when this trace was recorded.
    pub(crate) budget: u64,
    /// Per topological level `L`: `(start_growth, end_growth)` observed in canonical commit order.
    pub(crate) level_growth: Vec<(i64, i64)>,
    /// Per topological level `L`: exact canonical commit sequence of [`WaveItemEntry`]s (populated
    /// ONLY when `used_waves && hit_program_budget`).
    pub(crate) level_items: Vec<Vec<WaveItemEntry>>,
    /// Per-item digest of in-graph `Callgraph::callees` (populated ONLY when `used_waves &&
    /// hit_program_budget` so exact rank-ordered replay proves `Callgraph::sccs` invariance).
    pub(crate) item_callees_hash: BTreeMap<JsName, mires_object::jir::hash::Hash128>,
    /// Per-item digest of sorted `InlineDag::hard_edges` target names (populated ONLY when
    /// `used_waves && hit_program_budget` so exact rank-ordered replay proves `levels` invariance).
    pub(crate) item_hard_edges_hash: BTreeMap<JsName, mires_object::jir::hash::Hash128>,
    /// Per-item digest of `(func.item, reified fn pointers)` (populated ONLY when `used_waves &&
    /// hit_program_budget` so `Callgraph::fn_pointer_targets` invariance is proven for `keep_set`).
    pub(crate) item_fn_ptrs_hash: BTreeMap<JsName, mires_object::jir::hash::Hash128>,
    /// Per topological level `L`: maximum post-site `growth_after` of any accepted
    /// `BudgetChecked` site (or `SpeedFirst` non-exceeded check) committed at level `L`.
    pub(crate) level_max_accepted: BTreeMap<u32, i64>,
    /// Per topological level `L`: minimum post-site `growth_after` of any program-budget
    /// rejected site evaluated at level `L`.
    pub(crate) level_min_rejected: BTreeMap<u32, i64>,
    /// Maximum post-site `growth_after` of any accepted `BudgetChecked` site during
    /// post-wave `fixup_callers`.
    pub(crate) fixup_max_accepted: Option<i64>,
    /// Minimum post-site `growth_after` of any program-budget rejected site during
    /// post-wave `fixup_callers`.
    pub(crate) fixup_min_rejected: Option<i64>,
    /// Maximum post-site `growth_after` across all accepted `BudgetChecked` sites in this round
    /// (`0` if none).
    pub(crate) max_accepted_budget_after: i64,
    /// Minimum post-site `growth_after` across all program-budget rejected sites in this round
    /// (`i64::MAX` if none).
    pub(crate) min_rejected_budget_after: i64,
    /// Topological level (`> 0` only; absent implies level `0`) of every DAG node (`own_fn_set` +
    /// callees/imports present in `InlineDag::nodes`).
    pub(crate) item_level: BTreeMap<JsName, u32>,
    /// Exact positive `net_growth_charged` (`> 0` only; absent implies `0`) committed per caller.
    pub(crate) item_growth_delta: BTreeMap<JsName, i64>,
    /// `CostModel::growth` immediately after all DAG waves finished (before any post-wave
    /// `fixup_callers` loop ran).
    pub(crate) post_wave_growth: i64,
    /// Final `CostModel::growth` after the round (and any `fixup_callers` loop) completed.
    pub(crate) final_growth: i64,
    /// Whether any site or the final growth hit the program budget in this round.
    pub(crate) hit_program_budget: bool,
    /// Exact callers evaluated in the post-wave `fixup_callers` loop (empty when no deferred
    /// callee shrank below the qualifying footprint).
    pub(crate) fixup_callers: BTreeSet<JsName>,
    /// Exact deferred callees whose shrink populated `fixup_callers` in this round.
    pub(crate) fixup_shrunk_callees: BTreeSet<JsName>,
}

impl Default for InlineBudgetTrace {
    fn default() -> Self {
        Self {
            used_waves: false,
            budget: 0,
            level_growth: Vec::new(),
            level_items: Vec::new(),
            item_callees_hash: BTreeMap::new(),
            item_hard_edges_hash: BTreeMap::new(),
            item_fn_ptrs_hash: BTreeMap::new(),
            level_max_accepted: BTreeMap::new(),
            level_min_rejected: BTreeMap::new(),
            fixup_max_accepted: None,
            fixup_min_rejected: None,
            max_accepted_budget_after: 0,
            min_rejected_budget_after: i64::MAX,
            item_level: BTreeMap::new(),
            item_growth_delta: BTreeMap::new(),
            post_wave_growth: 0,
            final_growth: 0,
            hit_program_budget: false,
            fixup_callers: BTreeSet::new(),
            fixup_shrunk_callees: BTreeSet::new(),
        }
    }
}

impl InlineBudgetTrace {
    /// Returns `true` iff every budget decision recorded in this trace is proven invariant under
    /// `new_budget` (every accepted `BudgetChecked` site stays `<= new_budget`, every rejected
    /// site stays `> new_budget`, and a non-budget-hit round stays `<= new_budget`).
    #[inline]
    pub(crate) fn allows_budget(&self, new_budget: u64) -> bool {
        let nb = new_budget as i64;
        self.max_accepted_budget_after <= nb
            && nb < self.min_rejected_budget_after
            && (self.hit_program_budget || self.final_growth <= nb)
    }

    /// Returns `true` iff every budget decision of `keep_set` items (and post-wave `fixup_callers`)
    /// recorded in this trace stays invariant under `new_budget` (assuming zero growth shift `d = 0`),
    /// excluding stale `work_set` bounds when per-item `level_items` were captured.
    pub(crate) fn allows_budget_for_keep(
        &self,
        new_budget: u64,
        keep_set: &BTreeSet<JsName>,
    ) -> bool {
        if self.level_items.is_empty() {
            return self.allows_budget(new_budget);
        }
        let nb = new_budget as i64;
        for level in &self.level_items {
            for entry in level {
                if !keep_set.contains(&entry.name) {
                    continue;
                }
                if entry.start_growth + entry.delta > nb {
                    return false;
                }
                if entry.max_accepted != i64::MIN && entry.max_accepted > nb {
                    return false;
                }
                if entry.min_rejected != i64::MAX && entry.min_rejected <= nb {
                    return false;
                }
            }
        }
        !(self.had_fixup_callers()
            && (self.final_growth > nb
                || self.fixup_max_accepted.is_some_and(|m| m > nb)
                || self.fixup_min_rejected.is_some_and(|r| r <= nb)))
    }

    #[inline]
    pub(crate) fn had_fixup_callers(&self) -> bool {
        !self.fixup_callers.is_empty()
    }

    #[inline]
    pub(crate) fn level_of(&self, name: &JsName) -> u32 {
        self.item_level.get(name).copied().unwrap_or(0)
    }

    #[inline]
    pub(crate) fn level_start_growth(&self, level: u32) -> i64 {
        self.level_growth
            .get(level as usize)
            .map_or(self.post_wave_growth, |&(start, _)| start)
    }

    #[inline]
    pub(crate) fn level_end_growth(&self, level: u32) -> i64 {
        self.level_growth
            .get(level as usize)
            .map_or(self.post_wave_growth, |&(_, end)| end)
    }
}

/// Optional incremental budget-replay context passed into `opt::inline` during dirty-closure
/// Phase O when the cached baseline hit its program budget.
pub(crate) struct InlineIncrementalBudget<'a> {
    pub(crate) prev_trace: &'a InlineBudgetTrace,
    pub(crate) prev_work_growth: i64,
    /// True iff `own_fn_set` and `inline_imports` keys are identical to `prev` and no `work_set`
    /// item flipped `Ok`/`Err` (enabling exact rank-ordered wave replay when call edges match).
    pub(crate) same_partition_scope: bool,
}

/// Exact verification outcome from running `opt::inline` under [`InlineIncrementalBudget`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct InlineIncrementalOutcome {
    /// True iff every topological level's growth bounds and intra-level sensitivity checks proved
    /// 100% bit-exact equivalence with a full-partition run.
    pub(crate) verified_exact: bool,
    /// Specific branch that rejected replay when `verified_exact == false`.
    pub(crate) fail_reason: Option<BudgetReplayFail>,
    /// Total positive growth charged by `work_set` during this round.
    pub(crate) work_growth: i64,
    /// Exact full-partition topological level (`> 0` only) computed for each `work_set` item.
    pub(crate) work_item_levels: BTreeMap<JsName, u32>,
    /// Positive growth delta (`> 0` only) committed by each `work_set` item.
    pub(crate) work_item_growth_delta: BTreeMap<JsName, i64>,
    /// Reconstructed exact per-level `(start, end)` growth when `verified_exact && used_waves`.
    pub(crate) merged_level_growth: Vec<(i64, i64)>,
    /// Reconstructed exact per-level canonical [`WaveItemEntry`] list when exact rank-ordered
    /// replay succeeded (empty when conservative interval fallback was used).
    pub(crate) merged_level_items: Vec<Vec<WaveItemEntry>>,
    /// Fresh per-item call-edge digests for `work_set` when `merged_level_items` is non-empty.
    pub(crate) work_callees_hash: BTreeMap<JsName, mires_object::jir::hash::Hash128>,
    /// Fresh per-item hard-edge digests for `work_set` when `merged_level_items` is non-empty.
    pub(crate) work_hard_edges_hash: BTreeMap<JsName, mires_object::jir::hash::Hash128>,
    /// Fresh per-item fn-pointer digests for `work_set` when `merged_level_items` is non-empty.
    pub(crate) work_fn_ptrs_hash: BTreeMap<JsName, mires_object::jir::hash::Hash128>,
    /// Conservatively merged per-level `max_accepted` envelope when `verified_exact && used_waves`.
    pub(crate) merged_level_max_accepted: BTreeMap<u32, i64>,
    /// Conservatively merged per-level `min_rejected` envelope when `verified_exact && used_waves`.
    pub(crate) merged_level_min_rejected: BTreeMap<u32, i64>,
    /// Conservatively shifted post-wave `fixup_callers` `max_accepted` envelope.
    pub(crate) merged_fixup_max_accepted: Option<i64>,
    /// Conservatively shifted post-wave `fixup_callers` `min_rejected` envelope.
    pub(crate) merged_fixup_min_rejected: Option<i64>,
    /// Round-wide maximum accepted `BudgetChecked` `growth_after` (`0` if none).
    pub(crate) max_accepted_budget_after: i64,
    /// Round-wide minimum rejected program-budget `growth_after` (`i64::MAX` if none).
    pub(crate) min_rejected_budget_after: i64,
}

impl Default for InlineIncrementalOutcome {
    fn default() -> Self {
        Self {
            verified_exact: false,
            fail_reason: None,
            work_growth: 0,
            work_item_levels: BTreeMap::new(),
            work_item_growth_delta: BTreeMap::new(),
            merged_level_growth: Vec::new(),
            merged_level_items: Vec::new(),
            work_callees_hash: BTreeMap::new(),
            work_hard_edges_hash: BTreeMap::new(),
            work_fn_ptrs_hash: BTreeMap::new(),
            merged_level_max_accepted: BTreeMap::new(),
            merged_level_min_rejected: BTreeMap::new(),
            merged_fixup_max_accepted: None,
            merged_fixup_min_rejected: None,
            max_accepted_budget_after: 0,
            min_rejected_budget_after: i64::MAX,
        }
    }
}

/// Pre-inline structural DAG facts captured from a `read_only_callee`'s pre-round body so
/// `build_inline_dag` produces bit-for-bit identical hard edges and imported pre-inline
/// eligibility even when `funcs` already holds the callee's post-round-0 body for workers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct PreInlineCalleeShape {
    pub(crate) trivial_pure_leaf: bool,
    pub(crate) is_inline_leaf: bool,
    pub(crate) max_loop_depth_le_1: bool,
}

/// Computes the pre-inline structural DAG facts inspected by `build_inline_dag` for `func`.
#[must_use]
pub(crate) fn pre_inline_callee_shape(func: &Func) -> PreInlineCalleeShape {
    PreInlineCalleeShape {
        trivial_pure_leaf: eligibility::trivial_pure_leaf(func),
        is_inline_leaf: eligibility::callee_is_inline_leaf(func),
        max_loop_depth_le_1: cost::callee_loop_shape(func).0 <= 1,
    }
}

/// Extended execution options for [`run_with_shared_interns_filtered_opts`].
#[derive(Default)]
pub(crate) struct InlineRunOpts<'a> {
    pub(crate) eligible_callers: Option<BTreeSet<JsName>>,
    /// Full upward-closed `work_set` during dirty-closure incremental Phase O (superset of
    /// `eligible_callers` in inner rounds >= 1 where `eligible_callers` holds only
    /// `recheck_next_round`). When `Some`, waking a `parent ∈ dirty_work_set` during wave replay
    /// does not trigger a false `dynamic_external_eligible` bailout when wave ordering is proven
    /// identical to full-partition execution.
    pub(crate) dirty_work_set: Option<&'a BTreeSet<JsName>>,
    /// Post-inline byte sizes for read-only `keep_set` callees already optimized in `prev`
    /// (applied to mutable `self.sizes` right after `build_inline_dag` while `config.sizes`
    /// keeps pre-inline sizes for recursive-callee eligibility checks).
    pub(crate) read_only_post_sizes: Option<&'a BTreeMap<JsName, u64>>,
    /// Complete set of read-only `keep_set` callees loaded into `funcs` during incremental
    /// dirty-closure Phase O (including those whose post-inline byte size equals their
    /// pre-inline size), which must never be promoted into `active_eligible` or mutated.
    pub(crate) read_only_callees: Option<&'a BTreeSet<JsName>>,
    /// Pre-inline structural DAG shapes for read-only `keep_set` callees loaded at post-round-0
    /// before `build_inline_dag`, preserving exact `trivial_pure_leaf` / `callee_is_inline_leaf`
    /// / `callee_loop_shape` decisions.
    pub(crate) read_only_pre_shapes: Option<&'a BTreeMap<JsName, PreInlineCalleeShape>>,
    /// Cached full-partition wave levels (`prev_trace.item_level`) for read-only `keep_set`
    /// nodes when `same_partition_scope && prev_trace.used_waves` on a non-budget-hit wave round,
    /// allowing `build_inline_dag` to skip unreachable read-only nodes while preserving exact
    /// topological wave levels for every `work_set` node.
    pub(crate) prev_item_levels: Option<&'a BTreeMap<JsName, u32>>,
    /// Record an [`InlineBudgetTrace`] for this round.
    pub(crate) record_budget_trace: bool,
    /// Replay `work_set` against `prev_trace`'s exact per-level growth ledger.
    pub(crate) incremental_budget: Option<InlineIncrementalBudget<'a>>,
    /// Move each mutated caller's pre-mutation `VerifiedFunc<PreAbi>` out of `funcs` via
    /// `std::mem::replace` (zero clones) into [`InlineRunOutput::pre_mutation_funcs`].
    pub(crate) record_pre_mutation: bool,
}

/// Output of [`run_with_shared_interns_filtered_opts`].
pub(crate) struct InlineRunOutput {
    pub(crate) stats: InlineStats,
    pub(crate) shared_interns: BTreeMap<usize, Arc<Interns>>,
    pub(crate) budget_trace: Option<InlineBudgetTrace>,
    pub(crate) incremental_outcome: Option<InlineIncrementalOutcome>,
    /// Pre-mutation `VerifiedFunc<PreAbi>`s moved out of `funcs` for callers mutated during this
    /// round (populated only when [`InlineRunOpts::record_pre_mutation`] is `true`).
    pub(crate) pre_mutation_funcs: BTreeMap<JsName, VerifiedFunc<PreAbi>>,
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

/// Runs the inliner with extended ThinLTO dirty-closure options (read-only post-inline callee
/// sizes, per-level budget trace recording, and exact per-level incremental budget replay).
pub(crate) fn run_with_shared_interns_filtered_opts(
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    metadata: &mut BTreeMap<JsName, Metadata<'_>>,
    config: InlineConfig<'_>,
    opts: InlineRunOpts<'_>,
) -> InlineRunOutput {
    InlineCx::new(config, true, opts.eligible_callers)
        .with_dirty_work_set(opts.dirty_work_set)
        .with_read_only_callees(opts.read_only_callees)
        .with_read_only_pre_shapes(opts.read_only_pre_shapes)
        .with_prev_item_levels(opts.prev_item_levels)
        .run_with_opts(
            funcs,
            metadata,
            crate::par::num_threads(),
            opts.read_only_post_sizes,
            opts.record_budget_trace,
            opts.incremental_budget.as_ref(),
            opts.record_pre_mutation,
        )
}
