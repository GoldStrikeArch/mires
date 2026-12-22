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
use crate::jir::repr::{Func, PreAbi, RBlock, RBlockId, VerifiedFunc};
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
pub(super) const SPEED_LOOP_CALLEE_FOOTPRINT: u64 = 1_024;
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
/// Caller size ceiling above which `ReleaseSpeed` refuses to inline unconditionally-diverging
/// callees (zero `RTerm::Return`) or sites in cold diverging caller blocks, preventing panic
/// formatting bloat from hurting V8 warmup and Bun FTL tier-up.
pub(super) const SPEED_COLD_DIVERGING_CALLER_CAP: u64 = 4_096;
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
    // `OccupiedEntry`/`VacantEntry`/`Iter` bodies stay intact for `plan/native_types.rs`.
    let name = callee.as_str();
    (name.contains("$hash_map$")
        || name.contains("$hash_set$")
        || name.contains("$btree$map$")
        || name.contains("$collections$map$"))
        && (name.contains("Entry")
            || name.contains("Iter")
            || name.contains("Keys")
            || name.contains("Values")
            || name.contains("_next$")
            || name.contains("_size_hint$"))
}

/// Whether a callee qualifies for the `ReleaseSpeed` cap- and budget-exempt tiny-leaf fast path.
pub(super) fn is_speed_tiny_exempt(
    callee_func: &Func,
    callee_bytes: u64,
    trivial_leaf: bool,
) -> bool {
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
