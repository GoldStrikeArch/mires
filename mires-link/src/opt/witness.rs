//! Independent checks for optimizer claims. Replay rejects an invalid candidate even when
//! the driver can recover the original function. [`strict_zero_failures`] also makes a
//! nonzero failure count a link error.

use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::num::NonZeroU128;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::OnceLock;

use crate::analysis::arena::{ArenaFieldKind, ProgramBoundsFacts};
use crate::analysis::effects::Summaries as EffectsSummaries;
use crate::analysis::heap::{global_vec_elem_ty, is_global_vec_ty, is_vec_len_field};
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::repr::{Carrier, CellId, Func, OpKind, Proj, RBlockId, RTerm, Root, ValueId};
use crate::jir::semantic::{
    BinaryOp, Body, CallSemantic, CastKind, ConstTree, DefinitionId, GlobalReference, ItemId,
    StandardOperation, TypeId, UnaryOp, VtableMethod,
};
use crate::jir::types::TypeKind;
use crate::jir::TypeTable;

use super::cfg::{mask, mask_bits, sign_extend, Cfg, DefUse};
use super::prune_invoke;

/// Comparison operator carried by [`ClosedWitness::ConstFold`] and
/// [`AnchoredWitness::AlignedPrefix`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl CmpOp {
    /// Converts a JIR [`BinaryOp`] into a [`CmpOp`] when it is an ordered/equality comparison.
    pub const fn from_binary(op: BinaryOp) -> Option<Self> {
        match op {
            BinaryOp::Eq => Some(Self::Eq),
            BinaryOp::Ne => Some(Self::Ne),
            BinaryOp::Lt => Some(Self::Lt),
            BinaryOp::Le => Some(Self::Le),
            BinaryOp::Gt => Some(Self::Gt),
            BinaryOp::Ge => Some(Self::Ge),
            _ => None,
        }
    }
}

/// Pure wrapping integer arithmetic operator carried by [`ClosedWitness::ConstArithFold`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConstArithOp {
    Add,
    Sub,
    Mul,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Div,
    Rem,
}

impl ConstArithOp {
    /// Converts a JIR [`BinaryOp`] into a [`ConstArithOp`] when it is a supported wrapping
    /// arithmetic or bitwise op.
    pub const fn from_binary(op: BinaryOp) -> Option<Self> {
        match op {
            BinaryOp::Add | BinaryOp::AddUnchecked => Some(Self::Add),
            BinaryOp::Sub | BinaryOp::SubUnchecked => Some(Self::Sub),
            BinaryOp::Mul | BinaryOp::MulUnchecked => Some(Self::Mul),
            BinaryOp::BitAnd => Some(Self::BitAnd),
            BinaryOp::BitOr => Some(Self::BitOr),
            BinaryOp::BitXor => Some(Self::BitXor),
            BinaryOp::Shl | BinaryOp::ShlUnchecked => Some(Self::Shl),
            BinaryOp::Shr | BinaryOp::ShrUnchecked => Some(Self::Shr),
            BinaryOp::Div => Some(Self::Div),
            BinaryOp::Rem => Some(Self::Rem),
            _ => None,
        }
    }
}

/// Valid scalar integer byte width (`1`, `2`, `4`, `8`, or `16`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum IntBytes {
    B1 = 1,
    B2 = 2,
    B4 = 4,
    B8 = 8,
    B16 = 16,
}

impl IntBytes {
    /// Converts a raw byte count into [`IntBytes`] when it is a power-of-two width in `1..=16`.
    pub const fn from_bytes(bytes: u8) -> Option<Self> {
        match bytes {
            1 => Some(Self::B1),
            2 => Some(Self::B2),
            4 => Some(Self::B4),
            8 => Some(Self::B8),
            16 => Some(Self::B16),
            _ => None,
        }
    }

    /// Converts a bit width (`8`, `16`, `32`, `64`, or `128`) into [`IntBytes`].
    pub const fn from_bits(bits: u32) -> Option<Self> {
        match bits {
            8 => Some(Self::B1),
            16 => Some(Self::B2),
            32 => Some(Self::B4),
            64 => Some(Self::B8),
            128 => Some(Self::B16),
            _ => None,
        }
    }

    /// Raw byte width (`1`, `2`, `4`, `8`, or `16`).
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Dominating condition site establishing a runtime guard at `block` on boolean/scrutinee `cond`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GuardSite {
    pub block: RBlockId,
    pub cond: ValueId,
}

/// Raw scalar constant bits paired with their byte width for [`ClosedWitness::ConstFold`] and
/// [`ClosedWitness::ConstArithFold`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScalarBits {
    pub bits: u128,
    pub bytes: IntBytes,
}

/// Sentinel value paired with the dominating guard that ruled it out.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SentinelGuard {
    pub value: u128,
    pub guard: GuardSite,
}

/// Constant subtraction offset on a [`BoundsFact::LocalBoundedVec`] index.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SubOffset {
    Zero,
    Guarded {
        offset: NonZeroU128,
        guard: GuardSite,
    },
}

/// Interval-proven numeric separation `index_hi < length_lo` for [`BoundsFact::Numeric`].
///
/// The private fields and checked [`Self::try_new`] constructor make inverted or equal bounds
/// unrepresentable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NumericBound {
    index_hi: u128,
    length_lo: u128,
}

impl NumericBound {
    /// Constructs a [`NumericBound`] if and only if `index_hi < length_lo`.
    pub const fn try_new(index_hi: u128, length_lo: u128) -> Option<Self> {
        if index_hi < length_lo {
            Some(Self {
                index_hi,
                length_lo,
            })
        } else {
            None
        }
    }

    /// Inclusive upper bound proven for the index operand.
    pub const fn index_hi(self) -> u128 {
        self.index_hi
    }

    /// Inclusive lower bound proven for the length operand.
    pub const fn length_lo(self) -> u128 {
        self.length_lo
    }
}

/// Top-level batch verification failure pairing the failing [`Witness`] with its non-recursive
/// [`WitnessFailure`] cause.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecordedWitnessError {
    pub witness: Box<Witness>,
    pub cause: WitnessFailure,
}

impl fmt::Display for RecordedWitnessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.witness, self.cause)
    }
}

impl std::error::Error for RecordedWitnessError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.cause)
    }
}

/// Non-recursive failure cause returned by single-witness verification.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum WitnessFailure {
    ConstFold(&'static str),
    ConstArithFold(&'static str),
    BranchFoldMismatch {
        selected: RBlockId,
        claimed: RBlockId,
    },
    MissingBlock(RBlockId),
    OperandsOutOfRange,
    GuardInvalid {
        role: &'static str,
        guard: GuardSite,
        detail: &'static str,
    },
    BoundsInvalid(&'static str),
    AlignedPrefix(&'static str),
    SliceCursorInvalid(&'static str),
    LoopVersioned(&'static str),
    HashCapacityCheck(&'static str),
    InvokePrune(String),
    VtablePicGuard(String),
}

impl fmt::Display for WitnessFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ConstFold(msg) => write!(f, "ConstFold: {msg}"),
            Self::ConstArithFold(msg) => write!(f, "ConstArithFold: {msg}"),
            Self::BranchFoldMismatch { selected, claimed } => {
                write!(
                    f,
                    "BranchFold selected bb{}, not bb{}",
                    selected.0, claimed.0
                )
            }
            Self::MissingBlock(block) => write!(f, "block bb{} is gone", block.0),
            Self::OperandsOutOfRange => f.write_str("witness operands are out of range"),
            Self::GuardInvalid {
                role,
                guard,
                detail,
            } => write!(
                f,
                "{role} guard bb{} v{}: {detail}",
                guard.block.0, guard.cond.0
            ),
            Self::BoundsInvalid(msg) => write!(f, "BoundsRemoved: {msg}"),
            Self::AlignedPrefix(msg) => write!(f, "AlignedPrefix: {msg}"),
            Self::SliceCursorInvalid(msg) => write!(f, "SliceCursorLoop: {msg}"),
            Self::LoopVersioned(msg) => write!(f, "LoopVersioned: {msg}"),
            Self::HashCapacityCheck(msg) => write!(f, "HashCapacityCheckElided: {msg}"),
            Self::InvokePrune(msg) => f.write_str(msg),
            Self::VtablePicGuard(msg) => write!(f, "VtablePicGuard: {msg}"),
        }
    }
}

impl std::error::Error for WitnessFailure {}

/// Self-contained, renumber-safe witness whose validity depends only on [`TypeTable`] (and its own
/// recorded case table), never on surviving [`Func`] block or value IDs.
///
/// Passes that renumber or compact blocks/values internally (such as `dce` and `gvn`) may only
/// emit [`ClosedWitness`] entries, making renumber-unsafe witness recording a compile-time error.
#[derive(Clone, Debug, Eq, PartialEq)]
#[expect(
    clippy::enum_variant_names,
    reason = "variant names match WitnessFailure and diagnostic spellings for constant/branch folds"
)]
pub enum ClosedWitness {
    /// A comparison of two integer/bool constants was folded to a boolean constant.
    ConstFold {
        op: CmpOp,
        ty: TypeId,
        l: ScalarBits,
        r: ScalarBits,
        result: bool,
    },
    /// A pure wrapping integer binary arithmetic op of two constants was folded to a scalar
    /// constant.
    ConstArithFold {
        op: ConstArithOp,
        ty: TypeId,
        l: ScalarBits,
        r: ScalarBits,
        result: ScalarBits,
    },
    /// A `Switch` on a known scrutinee took one edge.
    BranchFold {
        scrut: u128,
        bytes: IntBytes,
        cases: Vec<(u128, RBlockId)>,
        default: RBlockId,
        taken: RBlockId,
    },
}

/// IR-anchored witness tied to specific surviving [`Func`] blocks, values, or CFG structure.
///
/// Must be verified inside a [`WitnessedPass`] epoch *before* any pass that can renumber blocks
/// or values (such as DCE cleanup or value compaction).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AnchoredWitness {
    /// A bounds-check `Assert` was deleted because a dominating or whole-program fact implies it.
    BoundsRemoved {
        block: RBlockId,
        index: ValueId,
        length: ValueId,
        fact: BoundsFact,
    },
    /// An unsigned aligned-prefix comparison was folded from `prefix = length - (length % k)`.
    AlignedPrefix {
        left: ValueId,
        right: ValueId,
        op: CmpOp,
        result: bool,
    },
    /// A raw-pointer slice iterator loop was lowered into a bounded integer cursor loop.
    SliceCursorLoop {
        preheader: RBlockId,
        header: RBlockId,
        direct: RBlockId,
        body: RBlockId,
        exit: RBlockId,
        source: ValueId,
        len: ValueId,
        bound_len: ValueId,
        cursor: ValueId,
        body_cursor: ValueId,
        next: ValueId,
    },
    /// A natural loop was versioned behind a pure invariant precondition chain into isomorphic
    /// `(fast_header, slow_header)` clones before `range` specializes the fast clone.
    LoopVersioned {
        guard_blocks: Vec<RBlockId>,
        fast_entry: RBlockId,
        fast_header: RBlockId,
        slow_entry: RBlockId,
        slow_header: RBlockId,
        block_pairs: Vec<(RBlockId, RBlockId)>,
    },
    /// A `NativeMapAction::WithCapacity` capacity-overflow check was elided because `cap <= 0x2fff_ffff`.
    HashCapacityCheckElided {
        block: RBlockId,
        cap: ValueId,
        cap_hi: u128,
    },
}

/// Program-level devirtualization/PIC guard witness verifying that `vtable`'s `slot` (`0` for
/// `drop_in_place`, `>= 3` for trait method slots) dispatches directly to `target` (`None` =
/// no-op drop) against the item table's `Body::Vtable`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VtablePicGuard {
    pub vtable: JsName,
    pub slot: u32,
    pub target: Option<JsName>,
}

/// One recorded semantic rewrite whose claim can be checked before committing the pass.
///
/// Categorized explicitly so renumber-unsafe [`AnchoredWitness`] entries cannot be silently
/// confused with renumber-safe [`ClosedWitness`] entries or item-table [`VtablePicGuard`] entries.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Witness {
    /// Renumber-safe, self-contained witness verifiable against [`TypeTable`] alone.
    Closed(ClosedWitness),
    /// IR-anchored witness tied to surviving [`Func`] block and value IDs.
    Anchored(AnchoredWitness),
    /// Program-level devirtualization/PIC guard verified against `Body::Vtable` in the item table.
    VtablePic(VtablePicGuard),
}

impl Witness {
    /// Whether this witness's validity is unaffected by renumbering [`Func`] blocks or values.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "explicit category predicate exercised by witness classification tests"
        )
    )]
    pub const fn is_renumber_safe(&self) -> bool {
        matches!(self, Self::Closed(_) | Self::VtablePic(_))
    }

    /// Whether this witness references surviving [`Func`] block/value IDs and must be verified
    /// before any renumbering pass.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "explicit category predicate exercised by witness classification tests"
        )
    )]
    pub const fn is_anchored(&self) -> bool {
        matches!(self, Self::Anchored(_))
    }
}

impl From<ClosedWitness> for Witness {
    fn from(witness: ClosedWitness) -> Self {
        Self::Closed(witness)
    }
}

impl From<AnchoredWitness> for Witness {
    fn from(witness: AnchoredWitness) -> Self {
        Self::Anchored(witness)
    }
}

impl From<VtablePicGuard> for Witness {
    fn from(witness: VtablePicGuard) -> Self {
        Self::VtablePic(witness)
    }
}

/// Per-function witness collection partitioning renumber-safe [`ClosedWitness`] entries from
/// IR-anchored [`AnchoredWitness`] entries.
///
/// Program-level [`VtablePicGuard`] entries cannot be placed in a [`WitnessBatch`], eliminating
/// cross-category runtime mismatches.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct WitnessBatch {
    pub closed: Vec<ClosedWitness>,
    pub anchored: Vec<AnchoredWitness>,
}

impl WitnessBatch {
    /// Creates an empty [`WitnessBatch`].
    pub const fn new() -> Self {
        Self {
            closed: Vec::new(),
            anchored: Vec::new(),
        }
    }

    /// Total number of recorded witnesses (`closed.len() + anchored.len()`).
    pub fn len(&self) -> usize {
        self.closed.len() + self.anchored.len()
    }

    /// Whether neither closed nor anchored witnesses have been recorded.
    pub fn is_empty(&self) -> bool {
        self.closed.is_empty() && self.anchored.is_empty()
    }

    /// Whether this batch contains any renumber-unsafe [`AnchoredWitness`] entries.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "explicit anchored-presence query exercised by witness batch tests"
        )
    )]
    pub fn has_anchored(&self) -> bool {
        !self.anchored.is_empty()
    }

    /// Removes all recorded witnesses from this batch.
    pub fn clear(&mut self) {
        self.closed.clear();
        self.anchored.clear();
    }

    /// Records a renumber-safe [`ClosedWitness`].
    pub fn record_closed(&mut self, witness: ClosedWitness) {
        self.closed.push(witness);
    }

    /// Records an IR-anchored [`AnchoredWitness`].
    pub fn record_anchored(&mut self, witness: AnchoredWitness) {
        self.anchored.push(witness);
    }

    /// Appends an iterator of [`ClosedWitness`] entries.
    pub fn extend_closed(&mut self, iter: impl IntoIterator<Item = ClosedWitness>) {
        self.closed.extend(iter);
    }

    /// Appends an iterator of [`AnchoredWitness`] entries.
    pub fn extend_anchored(&mut self, iter: impl IntoIterator<Item = AnchoredWitness>) {
        self.anchored.extend(iter);
    }

    /// Falsifies recorded witnesses matching `target` for transactional fault-injection tests.
    pub(crate) fn corrupt(&mut self, target: WitnessFaultTarget) {
        corrupt_closed(&mut self.closed, target);
        corrupt_anchored(&mut self.anchored, target);
    }

    /// Verifies every witness in this batch against `func` and `table`.
    #[cfg(test)]
    pub fn check(&self, func: &Func, table: &TypeTable) -> Result<(), RecordedWitnessError> {
        self.check_with_effects(func, table, None, None, None)
    }

    /// Verifies every witness in this batch with optional whole-program [`ProgramBoundsFacts`].
    #[cfg(test)]
    pub fn check_with_context(
        &self,
        func: &Func,
        table: &TypeTable,
        arena_facts: Option<&ProgramBoundsFacts>,
    ) -> Result<(), RecordedWitnessError> {
        self.check_with_effects(func, table, None, arena_facts, None)
    }

    /// Verifies every witness in this batch with optional [`Interns`] and [`ProgramBoundsFacts`].
    #[cfg(test)]
    pub fn check_with_interns(
        &self,
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
        arena_facts: Option<&ProgramBoundsFacts>,
    ) -> Result<(), RecordedWitnessError> {
        self.check_with_effects(func, table, interns, arena_facts, None)
    }

    /// Verifies every witness in this batch with optional [`Interns`], [`ProgramBoundsFacts`], and
    /// interprocedural [`EffectsSummaries`].
    pub fn check_with_effects(
        &self,
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
        arena_facts: Option<&ProgramBoundsFacts>,
        effects: Option<&EffectsSummaries>,
    ) -> Result<(), RecordedWitnessError> {
        check_closed(&self.closed, table)?;
        check_anchored_with_effects(&self.anchored, func, table, interns, arena_facts, effects)
    }
}

/// The evidence an [`AnchoredWitness::BoundsRemoved`] carries.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BoundsFact {
    /// Intervals prove `index <= bound.index_hi() < bound.length_lo() <= length`.
    Numeric(NumericBound),
    /// A dominating comparison proves `base + offset_index < length` from `base + offset_fact`.
    Dominating {
        guard: GuardSite,
        offset_index: u128,
        offset_fact: u128,
        strict: bool,
    },
    /// A downward-monotone loop induction parameter proves `param - sub_offset < length`.
    DownwardLoop {
        header: RBlockId,
        param: ValueId,
        guard: GuardSite,
        sub_offset: u128,
        strict: bool,
    },
    /// Symbolic bitmask bound: `index` is `x & mask`, where `mask == len - 1` (`len >= 1`).
    Bitmask {
        and_val: ValueId,
        mask_val: ValueId,
        len_val: ValueId,
        nonzero_guard: Option<GuardSite>,
    },
    /// Whole-program monotone-arena invariant proves `index < length` via [`ProgramBoundsFacts`].
    MonotoneArena {
        elem_def: DefinitionId,
        sentinel: Option<SentinelGuard>,
        source: ArenaIndexSource,
    },
    /// Local non-escaping bounded-element `Vec` invariant proves `load_val - sub_offset < length`.
    LocalBoundedVec {
        vec_root: LocalVecRoot,
        load_val: ValueId,
        sub_offset: SubOffset,
    },
    /// Bounded transitive relational chain `index <=_0 v_1 <=_1 ... <_k length`, where each step is
    /// independently checked by `witness::check_bounds_chain`.
    Chain(Vec<ChainStep>),
}

/// Certified `mid <= rhs` bridge inside a [`ChainStep`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MinBridge {
    /// Merge-parameter diamond `mid = min(a, b)` certified by `guard`.
    Param { mid: ValueId, guard: GuardSite },
    /// Unsigned `integer_min(a, b)` intrinsic where `rhs` is one of the two operands.
    Intrinsic { mid: ValueId },
}

/// Relation connecting `base` in `lhs = base + x` to `sub_base` in `diff = rhs - sub_base`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SumBaseRel {
    /// `base` and `sub_base` are the same SSA value.
    Same,
    /// Dominating guard proving `base <= sub_base`.
    LeGuard { sub_base: ValueId, guard: GuardSite },
    /// Non-underflowing subtraction `base = sub_base - d` with `d <= sub_base`.
    SubMonotone {
        sub_base: ValueId,
        dist_guard: GuardSite,
    },
}

/// One checked relational inequality step inside [`BoundsFact::Chain`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChainStep {
    /// Dominating comparison guard proving `lhs < rhs` (`strict`) or `lhs <= rhs` (`!strict`),
    /// with optional non-wrapping affine shift from current value to `lhs`.
    Guard {
        guard: GuardSite,
        lhs: ValueId,
        rhs: ValueId,
        strict: bool,
    },
    /// Unsigned bitwise AND `lhs = x & mask` (or `mask & x`) implies `lhs <= mask`.
    BitAndMask { lhs: ValueId, mask: ValueId },
    /// Two-predecessor merge block parameter `lhs = min(a, b)` implies `lhs <= rhs` (`rhs` is one
    /// incoming arg, and `other_guard` proves `other <= rhs` on the other predecessor).
    MinParam {
        lhs: ValueId,
        rhs: ValueId,
        other_guard: GuardSite,
    },
    /// Unsigned `integer_min(a, b)` intrinsic implies `lhs <= rhs` where `rhs` is `a` or `b`.
    MinIntrinsic { lhs: ValueId, rhs: ValueId },
    /// Non-underflowing unsigned subtraction `lhs = minuend - subtrahend` implies `lhs <= minuend`
    /// when `subtrahend <= minuend` (certified by `sub_guard`, optionally bridged through a
    /// `MinBridge` `J` with `subtrahend <= J <= base` where `base` is `minuend` or a non-wrapping
    /// addend of `minuend`).
    SubMonotone {
        lhs: ValueId,
        minuend: ValueId,
        sub_guard: GuardSite,
        bridge_min: Option<MinBridge>,
    },
    /// Non-underflowing subtraction followed by non-wrapping constant addition:
    /// `lhs = (base - d) + offset` implies `lhs <= base + offset` when `d <= base`
    /// (`sub_guard`, optionally bridged through a `MinBridge`) and `base <= width_max(bits) - offset`.
    AddSubMonotone {
        lhs: ValueId,
        base: ValueId,
        offset: u128,
        sub_guard: GuardSite,
        bridge_min: Option<MinBridge>,
    },
    /// Non-wrapping sum cancellation `lhs = base + x`, where `base <= sub_base` (`base_rel`),
    /// `diff = rhs - sub_base`, `sub_base <= rhs` (`base_guard`, optional `base_bridge_min`), and
    /// `x < diff` (`x_strict`) or `x <= diff` (`!x_strict`), optionally bridged through a
    /// [`MinBridge`] `z <= diff`.
    SumCancel {
        lhs: ValueId,
        base: ValueId,
        base_rel: SumBaseRel,
        x: ValueId,
        diff: ValueId,
        rhs: ValueId,
        x_guard: GuardSite,
        x_strict: bool,
        base_guard: GuardSite,
        base_bridge_min: Option<MinBridge>,
        bridge_min: Option<MinBridge>,
    },
}

/// Storage root of a local non-escaping `Vec` certified by [`BoundsFact::LocalBoundedVec`].
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum LocalVecRoot {
    Cell(CellId),
    Value(ValueId),
}

/// Provenance of an arena index verified by [`BoundsFact::MonotoneArena`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ArenaIndexSource {
    Field(u32),
    VecField(u32),
    Param { idx_param: usize },
    CallReturn { callee: ItemId },
    ReturnVecElem { callee: ItemId },
    BlockParam { param: ValueId },
}

/// Reason an `RTerm::Invoke` terminator was lowered to `RTerm::Goto`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum InvokePruneReason {
    NoopUnwindChain,
    ProtectedOpCannotThrow,
}

/// One pre-DCE `RTerm::Invoke` block pruned by `prune_invoke`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct InvokePrunedSite {
    pub block: RBlockId,
    pub reason: InvokePruneReason,
}

/// Move-consumed owning witness epoch pairing a target `T` (a pipeline target, [`VerifiedFunc`],
/// or `&mut Func`) with the [`WitnessBatch`] recorded while `T` is mutated.
///
/// Owning `T` prevents any subsequent pass — in particular a renumbering pass such as DCE — from
/// accessing `T` until the epoch is explicitly closed by [`Self::finish_and_check`],
/// [`Self::finish_unchanged`], or [`Self::abort`]. Dropping an unclosed epoch trips a
/// `debug_assert!`, even when no witnesses were recorded.
#[must_use = "WitnessedPass must be closed via finish_and_check, finish_unchanged, or abort"]
pub(crate) struct WitnessedPass<T> {
    target: Option<T>,
    witnesses: WitnessBatch,
}

impl<T> WitnessedPass<T> {
    /// Starts a new witness epoch owning `target`.
    pub(crate) fn begin(target: T) -> Self {
        Self {
            target: Some(target),
            witnesses: WitnessBatch::new(),
        }
    }

    /// Exclusive reference to the owned target inside this active epoch.
    pub(crate) fn target_mut(&mut self) -> &mut T {
        self.target
            .as_mut()
            .expect("active WitnessedPass always owns its target")
    }

    /// Records a renumber-safe [`ClosedWitness`] into this epoch.
    pub(crate) fn record_closed(&mut self, witness: ClosedWitness) {
        self.witnesses.record_closed(witness);
    }

    /// Records an IR-anchored [`AnchoredWitness`] into this epoch.
    pub(crate) fn record_anchored(&mut self, witness: AnchoredWitness) {
        self.witnesses.record_anchored(witness);
    }

    /// Splits exclusive borrows of the owned target and this epoch's [`WitnessBatch`].
    pub(crate) fn split_mut(&mut self) -> (&mut T, &mut WitnessBatch) {
        let target = self
            .target
            .as_mut()
            .expect("active WitnessedPass always owns its target");
        (target, &mut self.witnesses)
    }

    /// Runs a value-consuming step over the owned target (such as `PipelineTarget::run_step`) and
    /// transfers ownership into the returned epoch. On `Err`, the epoch is automatically closed so
    /// the error path does not trip the `Drop` invariant.
    pub(crate) fn try_step<U, Out, E>(
        mut self,
        step: impl FnOnce(T, &mut WitnessBatch) -> Result<(U, Out), E>,
    ) -> Result<(WitnessedPass<U>, Out), E> {
        let target = self
            .target
            .take()
            .expect("active WitnessedPass always owns its target");
        let mut witnesses = std::mem::take(&mut self.witnesses);
        let (next, out) = step(target, &mut witnesses)?;
        Ok((
            WitnessedPass {
                target: Some(next),
                witnesses,
            },
            out,
        ))
    }

    /// Consumes the epoch, checks all recorded witnesses against `&T`, and releases `T` only if
    /// verification succeeds.
    pub(crate) fn finish_and_check<E>(
        mut self,
        check: impl FnOnce(&mut WitnessBatch, &T) -> Result<(), E>,
    ) -> Result<T, E> {
        let target = self
            .target
            .take()
            .expect("active WitnessedPass always owns its target");
        check(&mut self.witnesses, &target)?;
        Ok(target)
    }

    /// Closes an epoch where no witnesses were recorded (e.g. unchanged pass or disabled witness
    /// mode) and returns `T`.
    ///
    /// Asserts in debug builds that no unchecked witnesses remain in the batch.
    pub(crate) fn finish_unchanged(mut self) -> T {
        debug_assert!(
            self.witnesses.is_empty(),
            "WitnessedPass::finish_unchanged called with {} closed and {} anchored unchecked witnesses",
            self.witnesses.closed.len(),
            self.witnesses.anchored.len(),
        );
        self.target
            .take()
            .expect("active WitnessedPass always owns its target")
    }

    /// Explicitly aborts and discards an epoch (for rollback/error paths) without releasing `T`.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "explicit abort transition exercised by WitnessedPass lifecycle tests"
        )
    )]
    pub(crate) fn abort(mut self) {
        let _ = self.target.take();
        self.witnesses.clear();
    }
}

impl<T> Drop for WitnessedPass<T> {
    fn drop(&mut self) {
        debug_assert!(
            self.target.is_none() || std::thread::panicking(),
            "WitnessedPass dropped without calling finish_and_check, finish_unchanged, or abort \
             ({} closed, {} anchored witnesses)",
            self.witnesses.closed.len(),
            self.witnesses.anchored.len(),
        );
    }
}

impl ClosedWitness {
    /// Checks this renumber-safe witness's claim against `table` alone (no [`Func`] required).
    pub fn check(&self, table: &TypeTable) -> Result<(), WitnessFailure> {
        match self {
            Self::ConstFold {
                op,
                ty,
                l,
                r,
                result,
            } => check_const_fold(*op, *ty, *l, *r, *result, table),
            Self::ConstArithFold {
                op,
                ty,
                l,
                r,
                result,
            } => check_const_arith_fold(*op, *ty, *l, *r, *result, table),
            Self::BranchFold {
                scrut,
                bytes,
                cases,
                default,
                taken,
            } => check_branch_fold(*scrut, *bytes, cases, *default, *taken),
        }
    }
}

impl AnchoredWitness {
    /// Checks this IR-anchored witness's claim against `func`.
    #[cfg(test)]
    pub fn check(&self, func: &Func, table: &TypeTable) -> Result<(), WitnessFailure> {
        self.check_with_context(func, table, None)
    }

    /// Checks this IR-anchored witness's claim with optional whole-program [`ProgramBoundsFacts`].
    #[cfg(test)]
    pub fn check_with_context(
        &self,
        func: &Func,
        table: &TypeTable,
        arena_facts: Option<&ProgramBoundsFacts>,
    ) -> Result<(), WitnessFailure> {
        self.check_with_cx(&WitnessCheckCx::new(func, table, None), arena_facts)
    }

    fn check_with_cx(
        &self,
        cx: &WitnessCheckCx<'_>,
        arena_facts: Option<&ProgramBoundsFacts>,
    ) -> Result<(), WitnessFailure> {
        match self {
            Self::BoundsRemoved {
                block,
                index,
                length,
                fact,
            } => check_bounds(cx, arena_facts, *block, *index, *length, fact),
            Self::AlignedPrefix {
                left,
                right,
                op,
                result,
            } => check_aligned_prefix(cx, *left, *right, *op, *result),
            Self::SliceCursorLoop { .. } => check_slice_cursor_loop(cx, self),
            Self::LoopVersioned { .. } => check_loop_versioned(cx, self),
            Self::HashCapacityCheckElided { block, cap, cap_hi } => {
                check_hash_capacity_check_elided(cx, arena_facts, *block, *cap, *cap_hi)
            }
        }
    }
}

impl VtablePicGuard {
    /// Verifies this single vtable/PIC guard claim against `items`'s `Body::Vtable`.
    pub fn check(&self, items: &BTreeMap<JsName, LinkItem>) -> Result<(), WitnessFailure> {
        check_vtable_pic_guard(&self.vtable, self.slot, self.target.as_ref(), items)
    }
}

/// Checks every renumber-safe [`ClosedWitness`] against `table` alone.
pub fn check_closed(
    witnesses: &[ClosedWitness],
    table: &TypeTable,
) -> Result<(), RecordedWitnessError> {
    for witness in witnesses {
        witness.check(table).map_err(|cause| RecordedWitnessError {
            witness: Box::new(Witness::Closed(witness.clone())),
            cause,
        })?;
    }
    Ok(())
}

/// Checks every IR-anchored [`AnchoredWitness`] against `func` and `table`.
pub fn check_anchored(
    witnesses: &[AnchoredWitness],
    func: &Func,
    table: &TypeTable,
) -> Result<(), RecordedWitnessError> {
    check_anchored_with_effects(witnesses, func, table, None, None, None)
}

/// Checks every IR-anchored [`AnchoredWitness`] with optional whole-program [`ProgramBoundsFacts`].
#[cfg(test)]
pub fn check_anchored_with_context(
    witnesses: &[AnchoredWitness],
    func: &Func,
    table: &TypeTable,
    arena_facts: Option<&ProgramBoundsFacts>,
) -> Result<(), RecordedWitnessError> {
    check_anchored_with_effects(witnesses, func, table, None, arena_facts, None)
}

/// Checks every IR-anchored [`AnchoredWitness`] with optional `Interns`, whole-program
/// [`ProgramBoundsFacts`], and interprocedural [`EffectsSummaries`].
pub fn check_anchored_with_effects(
    witnesses: &[AnchoredWitness],
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    arena_facts: Option<&ProgramBoundsFacts>,
    _effects: Option<&EffectsSummaries>,
) -> Result<(), RecordedWitnessError> {
    if witnesses.is_empty() {
        return Ok(());
    }
    let cx = WitnessCheckCx::new(func, table, interns);
    for witness in witnesses {
        witness
            .check_with_cx(&cx, arena_facts)
            .map_err(|cause| RecordedWitnessError {
                witness: Box::new(Witness::Anchored(witness.clone())),
                cause,
            })?;
    }
    Ok(())
}

/// Falsifies renumber-safe [`ClosedWitness`] entries matching `target` for transactional fallback
/// tests.
pub(crate) fn corrupt_closed(witnesses: &mut [ClosedWitness], target: WitnessFaultTarget) {
    if !target.general {
        return;
    }
    for witness in witnesses.iter_mut() {
        match witness {
            ClosedWitness::ConstFold { result, .. } => {
                *result = !*result;
            }
            ClosedWitness::ConstArithFold { result, .. } => {
                result.bits ^= 1;
            }
            ClosedWitness::BranchFold { taken, .. } => {
                *taken = RBlockId(u32::MAX);
            }
        }
    }
}

/// Falsifies IR-anchored [`AnchoredWitness`] entries matching `target` for transactional fallback
/// tests.
pub(crate) fn corrupt_anchored(witnesses: &mut [AnchoredWitness], target: WitnessFaultTarget) {
    if !target.general && !target.slice_iter {
        return;
    }
    for witness in witnesses.iter_mut() {
        match witness {
            AnchoredWitness::SliceCursorLoop { header, .. } => {
                if target.slice_iter {
                    *header = RBlockId(u32::MAX);
                }
            }
            AnchoredWitness::BoundsRemoved { block, .. } => {
                if target.general {
                    *block = RBlockId(u32::MAX);
                }
            }
            AnchoredWitness::AlignedPrefix { result, .. } => {
                if target.general {
                    *result = !*result;
                }
            }
            AnchoredWitness::LoopVersioned { fast_header, .. } => {
                if target.general {
                    *fast_header = RBlockId(u32::MAX);
                }
            }
            AnchoredWitness::HashCapacityCheckElided { cap_hi, .. } => {
                if target.general {
                    *cap_hi = 0x3000_0000;
                }
            }
        }
    }
}

/// Three-state policy for strict zero-witness-failure enforcement.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum WitnessStrictness {
    /// Defer to environment variables (`MIRES_WITNESS_STRICT` / `MIRES_ASSERT_ZERO_WITNESS_FAILURES`).
    #[default]
    Inherit = 0,
    /// Disable strict failure enforcement regardless of environment variables.
    Relaxed = 1,
    /// Fail the link on any witness verification failure.
    Strict = 2,
}

impl WitnessStrictness {
    /// Converts a legacy CLI/plan `Option<bool>` override into [`WitnessStrictness`].
    pub const fn from_override(override_strict: Option<bool>) -> Self {
        match override_strict {
            None => Self::Inherit,
            Some(false) => Self::Relaxed,
            Some(true) => Self::Strict,
        }
    }

    const fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::Relaxed,
            2 => Self::Strict,
            _ => Self::Inherit,
        }
    }

    fn load() -> Self {
        Self::from_u8(STRICT_CLI_OVERRIDE.load(Ordering::Relaxed))
    }

    fn swap(self) -> Self {
        Self::from_u8(STRICT_CLI_OVERRIDE.swap(self as u8, Ordering::Relaxed))
    }

    fn store(self) {
        STRICT_CLI_OVERRIDE.store(self as u8, Ordering::Relaxed);
    }
}

/// Process-wide override set by `--assert-zero-witness-failures` /
/// `--no-assert-zero-witness-failures`, encoded as [`WitnessStrictness`].
static STRICT_CLI_OVERRIDE: AtomicU8 = AtomicU8::new(WitnessStrictness::Inherit as u8);

/// RAII guard that temporarily overrides strict zero-witness-failure mode for the duration of a
/// link call and restores the prior override on drop.
pub struct StrictZeroFailuresGuard {
    previous: Option<WitnessStrictness>,
}

impl StrictZeroFailuresGuard {
    /// Installs `strictness` when non-[`WitnessStrictness::Inherit`], or returns a no-op guard.
    pub fn scoped_strictness(strictness: WitnessStrictness) -> Self {
        if strictness == WitnessStrictness::Inherit {
            return Self { previous: None };
        }
        Self {
            previous: Some(strictness.swap()),
        }
    }

    /// Installs `override_strict` when `Some`, or returns a no-op guard when `None`.
    pub fn scoped(override_strict: Option<bool>) -> Self {
        Self::scoped_strictness(WitnessStrictness::from_override(override_strict))
    }
}

impl Drop for StrictZeroFailuresGuard {
    fn drop(&mut self) {
        if let Some(prev) = self.previous {
            prev.store();
        }
    }
}

/// Whether a non-zero `witnesses.failed` count must fail the link with a diagnostic error.
pub fn strict_zero_failures() -> bool {
    if env_witness_fault().is_some() {
        return false;
    }
    match WitnessStrictness::load() {
        WitnessStrictness::Relaxed => return false,
        WitnessStrictness::Strict => return true,
        WitnessStrictness::Inherit => {}
    }
    static STRICT_ENV: OnceLock<bool> = OnceLock::new();
    *STRICT_ENV.get_or_init(|| {
        crate::env::read_knob(crate::env::EnvKnob::WitnessStrict)
            .or_else(|| crate::env::read_knob(crate::env::EnvKnob::AssertZeroWitnessFailures))
            .is_some_and(|v| crate::env::is_truthy_or_selector(&v))
    })
}

/// Whether witness verification runs: always in debug builds, whenever strict zero-witness
/// enforcement is active, and wherever `MIRES_WITNESS_CHECK` is truthy.
pub fn enabled() -> bool {
    if cfg!(debug_assertions) || strict_zero_failures() {
        return true;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| crate::env::knob_enabled(crate::env::EnvKnob::WitnessCheck))
}

/// Once-parsed `MIRES_WITNESS_FAULT` fault-injection selector.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct WitnessFaultTarget {
    pub(crate) general: bool,
    pub(crate) slice_iter: bool,
    pub(crate) prune_invoke: bool,
}

impl WitnessFaultTarget {
    /// Parses a comma/whitespace-separated `MIRES_WITNESS_FAULT` specification.
    pub(crate) fn parse(raw: &str) -> Option<Self> {
        let mut has_any = false;
        let mut all = false;
        let mut slice_iter = false;
        let mut prune_invoke = false;
        let mut other = false;
        for tok in raw
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|tok| !tok.is_empty())
        {
            has_any = true;
            match tok {
                "all" | "1" => all = true,
                "slice-iterator" => slice_iter = true,
                "prune-invoke" => prune_invoke = true,
                _ => other = true,
            }
        }
        if !has_any {
            return None;
        }
        Some(Self {
            general: all || (!slice_iter && other),
            slice_iter: all || slice_iter,
            prune_invoke: all || prune_invoke,
        })
    }
}

/// Cached process-wide `MIRES_WITNESS_FAULT` target, if set and non-empty.
pub(crate) fn env_witness_fault() -> Option<WitnessFaultTarget> {
    static FAULT: OnceLock<Option<WitnessFaultTarget>> = OnceLock::new();
    *FAULT.get_or_init(|| {
        crate::env::read_knob(crate::env::EnvKnob::WitnessFault)
            .and_then(|v| WitnessFaultTarget::parse(&v))
    })
}

#[cfg(test)]
std::thread_local! {
    static TEST_WITNESS_FAULT: std::cell::RefCell<Option<WitnessFaultTarget>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(crate) struct ScopedWitnessFault {
    prev: Option<WitnessFaultTarget>,
}

#[cfg(test)]
impl ScopedWitnessFault {
    pub(crate) fn new(val: &str) -> Self {
        let parsed = WitnessFaultTarget::parse(val);
        let prev =
            TEST_WITNESS_FAULT.with(|cell| std::mem::replace(&mut *cell.borrow_mut(), parsed));
        Self { prev }
    }
}

#[cfg(test)]
impl Drop for ScopedWitnessFault {
    fn drop(&mut self) {
        let prev = self.prev.take();
        TEST_WITNESS_FAULT.with(|cell| *cell.borrow_mut() = prev);
    }
}

fn current_witness_fault() -> Option<WitnessFaultTarget> {
    #[cfg(test)]
    if let Some(val) = TEST_WITNESS_FAULT.with(|cell| *cell.borrow()) {
        return Some(val);
    }
    env_witness_fault()
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum GuardPolarity {
    Bool(bool),
    IntCase,
    IntDefault,
}

fn width_max(bits: u32) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

/// Lazily computed per-function indices shared across a batch of witness checks.
struct WitnessCheckCx<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    interns: Option<&'a Interns>,
    cfg: OnceCell<Cfg>,
    def_use: OnceCell<DefUse>,
}

impl<'a> WitnessCheckCx<'a> {
    fn new(func: &'a Func, table: &'a TypeTable, interns: Option<&'a Interns>) -> Self {
        Self {
            func,
            table,
            interns,
            cfg: OnceCell::new(),
            def_use: OnceCell::new(),
        }
    }

    fn cfg(&self) -> &Cfg {
        self.cfg.get_or_init(|| Cfg::of(self.func))
    }

    fn def_use(&self) -> &DefUse {
        self.def_use.get_or_init(|| DefUse::of(self.func))
    }

    fn def_kind(&self, v: ValueId) -> Option<&'a OpKind> {
        self.def_use().def_kind(self.func, v)
    }

    fn unsigned_bits(&self, v: ValueId) -> Option<u32> {
        match self
            .table
            .int_info(self.table.peeled(self.func.values.get(v)?.ty))
        {
            Some((false, bits)) => Some(bits),
            _ => None,
        }
    }

    fn peel(&self, mut v: ValueId) -> ValueId {
        for _ in 0..8 {
            match self.def_kind(v) {
                Some(OpKind::Copy(src) | OpKind::Move(src)) => v = *src,
                Some(OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v: src,
                    from,
                    to,
                }) if matches!(
                    (self.table.int_info(*from), self.table.int_info(*to)),
                    (Some((false, a)), Some((false, b))) if a == b
                ) =>
                {
                    v = *src;
                }
                None => {
                    let Some((blk, pos)) = self.def_use().param_site(v).filter(|(b, _)| b.0 != 0)
                    else {
                        break;
                    };
                    let mut incoming = self.cfg().preds[blk]
                        .iter()
                        .flat_map(|&p| self.func.blocks[p].term.edges())
                        .filter(|&(t, _)| t == blk)
                        .map(|(_, args)| args.get(pos).copied());
                    let Some(Some(first)) = incoming.find(|a| *a != Some(v)) else {
                        break;
                    };
                    if incoming.all(|a| a == Some(first) || a == Some(v)) {
                        v = first;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        v
    }

    fn const_unsigned(&self, v: ValueId) -> Option<u128> {
        let peeled = self.peel(v);
        let bits = self.unsigned_bits(peeled)?;
        let OpKind::Const(ConstTree::Scalar { bits: raw, bytes }) = self.def_kind(peeled)? else {
            return None;
        };
        Some(mask_bits(mask(*raw, *bytes), bits))
    }

    fn established_polarities(&self, guard_block: RBlockId, cond: ValueId) -> Vec<GuardPolarity> {
        let mut out = Vec::new();
        let Some(block) = self.func.blocks.get(guard_block) else {
            return out;
        };
        for op in block.all_ops() {
            if let OpKind::Assert {
                cond: c, expected, ..
            } = &op.kind
            {
                if *c == cond {
                    out.push(GuardPolarity::Bool(*expected));
                }
            }
        }
        if guard_block.0 == 0 {
            return out;
        }
        let [pred] = self.cfg().preds[guard_block].as_slice() else {
            return out;
        };
        let RTerm::Switch {
            scrut,
            cases,
            default,
            ..
        } = &self.func.blocks[*pred].term
        else {
            return out;
        };
        if *scrut != cond {
            return out;
        }
        let mut entering: Vec<Option<u128>> = cases
            .iter()
            .filter(|case| case.target.block == guard_block)
            .map(|case| Some(case.value))
            .collect();
        if default.block == guard_block {
            entering.push(None);
        }
        match entering.as_slice() {
            [Some(0)] => out.push(GuardPolarity::Bool(false)),
            [Some(1)] => out.push(GuardPolarity::Bool(true)),
            [None] if cases.iter().all(|case| case.value == 0) => {
                out.push(GuardPolarity::Bool(true));
            }
            [Some(_)] => out.push(GuardPolarity::IntCase),
            [None] => out.push(GuardPolarity::IntDefault),
            _ => {}
        }
        out
    }

    fn check_dominating_guard(
        &self,
        role: &'static str,
        guard: GuardSite,
        target_block: RBlockId,
    ) -> Result<Vec<GuardPolarity>, WitnessFailure> {
        if self.func.blocks.get(guard.block).is_none() {
            return Err(WitnessFailure::MissingBlock(guard.block));
        }
        let invalid = |detail| WitnessFailure::GuardInvalid {
            role,
            guard,
            detail,
        };
        if !self.cfg().doms.dominates(guard.block, target_block) {
            return Err(invalid("guard block does not dominate target block"));
        }
        let polarities = self.established_polarities(guard.block, guard.cond);
        if polarities.is_empty() {
            return Err(invalid("condition is not established at guard block"));
        }
        Ok(polarities)
    }
}

/// `ConstFold`: directly evaluates the folded integer/bool comparison.
fn check_const_fold(
    op: CmpOp,
    ty: TypeId,
    l: ScalarBits,
    r: ScalarBits,
    result: bool,
    table: &TypeTable,
) -> Result<(), WitnessFailure> {
    let ordering = if let Some((signed, bits)) = table.int_info(ty) {
        let (ml, mr) = (mask_bits(l.bits, bits), mask_bits(r.bits, bits));
        if signed {
            sign_extend(ml, bits).cmp(&sign_extend(mr, bits))
        } else {
            ml.cmp(&mr)
        }
    } else if matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Bool)
    ) {
        (mask(l.bits, l.bytes.as_u8()) != 0).cmp(&(mask(r.bits, r.bytes.as_u8()) != 0))
    } else {
        return Err(WitnessFailure::ConstFold("unsupported operand type"));
    };
    let computed = match op {
        CmpOp::Eq => ordering.is_eq(),
        CmpOp::Ne => ordering.is_ne(),
        CmpOp::Lt => ordering.is_lt(),
        CmpOp::Le => ordering.is_le(),
        CmpOp::Gt => ordering.is_gt(),
        CmpOp::Ge => ordering.is_ge(),
    };
    (computed == result)
        .then_some(())
        .ok_or(WitnessFailure::ConstFold("comparison result mismatch"))
}

/// `ConstArithFold`: directly evaluates a folded pure wrapping integer binary op.
fn check_const_arith_fold(
    op: ConstArithOp,
    ty: TypeId,
    l: ScalarBits,
    r: ScalarBits,
    result: ScalarBits,
    table: &TypeTable,
) -> Result<(), WitnessFailure> {
    let req = |ok: bool, msg| ok.then_some(()).ok_or(WitnessFailure::ConstArithFold(msg));
    let (signed, bits) = table
        .int_info(ty)
        .ok_or(WitnessFailure::ConstArithFold("unsupported operand type"))?;
    let out_bytes = IntBytes::from_bits(bits)
        .ok_or(WitnessFailure::ConstArithFold("unsupported integer width"))?;
    let (ml, mr) = (mask_bits(l.bits, bits), mask_bits(r.bits, bits));
    let out_bits = match op {
        ConstArithOp::Add => mask_bits(ml.wrapping_add(mr), bits),
        ConstArithOp::Sub => mask_bits(ml.wrapping_sub(mr), bits),
        ConstArithOp::Mul => mask_bits(ml.wrapping_mul(mr), bits),
        ConstArithOp::BitAnd => mask_bits(ml & mr, bits),
        ConstArithOp::BitOr => mask_bits(ml | mr, bits),
        ConstArithOp::BitXor => mask_bits(ml ^ mr, bits),
        ConstArithOp::Shl | ConstArithOp::Shr => {
            let shift = (mask(r.bits, r.bytes.as_u8()) as u32) & (bits - 1);
            match op {
                ConstArithOp::Shl => mask_bits(ml.wrapping_shl(shift), bits),
                _ if signed => mask_bits((sign_extend(ml, bits) >> shift) as u128, bits),
                _ => mask_bits(ml >> shift, bits),
            }
        }
        ConstArithOp::Div | ConstArithOp::Rem => {
            let is_div = matches!(op, ConstArithOp::Div);
            if signed {
                let (sl, sr) = (sign_extend(ml, bits), sign_extend(mr, bits));
                let min = if bits == 128 {
                    i128::MIN
                } else {
                    -(1i128 << (bits - 1))
                };
                req(
                    sr != 0 && !(sl == min && sr == -1),
                    "trapping signed div/rem",
                )?;
                mask_bits((if is_div { sl / sr } else { sl % sr }) as u128, bits)
            } else {
                req(mr != 0, "unsigned div/rem by zero")?;
                mask_bits(if is_div { ml / mr } else { ml % mr }, bits)
            }
        }
    };
    let computed = ScalarBits {
        bits: out_bits,
        bytes: out_bytes,
    };
    req(computed == result, "arithmetic result mismatch")
}

/// `BranchFold`: re-runs case selection over the recorded scrutinee and case table.
fn check_branch_fold(
    scrut: u128,
    bytes: IntBytes,
    cases: &[(u128, RBlockId)],
    default: RBlockId,
    taken: RBlockId,
) -> Result<(), WitnessFailure> {
    let raw_bytes = bytes.as_u8();
    let value = mask(scrut, raw_bytes);
    let selected = cases
        .iter()
        .find(|(case, _)| mask(*case, raw_bytes) == value)
        .map_or(default, |(_, target)| *target);
    (selected == taken)
        .then_some(())
        .ok_or(WitnessFailure::BranchFoldMismatch {
            selected,
            claimed: taken,
        })
}

/// Lightweight structural and guard verification for [`AnchoredWitness::BoundsRemoved`].
fn check_bounds(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    block: RBlockId,
    index: ValueId,
    length: ValueId,
    fact: &BoundsFact,
) -> Result<(), WitnessFailure> {
    let func = cx.func;
    let req = |ok: bool, msg| ok.then_some(()).ok_or(WitnessFailure::BoundsInvalid(msg));
    if func.blocks.get(block).is_none() {
        return Err(WitnessFailure::MissingBlock(block));
    }
    if (index.0 as usize) >= func.values.len() || (length.0 as usize) >= func.values.len() {
        return Err(WitnessFailure::OperandsOutOfRange);
    }
    let (Some(idx_bits), Some(len_bits)) = (cx.unsigned_bits(index), cx.unsigned_bits(length))
    else {
        return Err(WitnessFailure::BoundsInvalid(
            "operands are not unsigned integers",
        ));
    };

    match *fact {
        BoundsFact::Numeric(bound) => {
            let index_hi = bound.index_hi();
            let length_lo = bound.length_lo();
            req(
                index_hi < length_lo
                    && index_hi <= width_max(idx_bits)
                    && length_lo <= width_max(len_bits),
                "numeric bounds invalid for operand widths",
            )?;
            req(
                !cx.const_unsigned(index).is_some_and(|c| c > index_hi),
                "constant index exceeds index_hi",
            )?;
            req(
                !cx.const_unsigned(length).is_some_and(|c| c < length_lo),
                "constant length below length_lo",
            )
        }
        BoundsFact::Dominating {
            guard,
            offset_index,
            offset_fact,
            strict,
        } => check_bounds_dominating(
            cx,
            arena_facts,
            DominatingBoundsSite {
                block,
                index,
                length,
                guard,
                offset_index,
                offset_fact,
                strict,
            },
        ),
        BoundsFact::DownwardLoop {
            header,
            param,
            guard,
            sub_offset,
            strict,
        } => {
            req(
                strict || sub_offset > 0,
                "non-strict downward loop requires sub_offset >= 1",
            )?;
            if func.blocks.get(header).is_none() {
                return Err(WitnessFailure::MissingBlock(header));
            }
            req(
                cx.cfg().doms.dominates(header, block),
                "downward loop header does not dominate site",
            )?;
            req(
                cx.def_use()
                    .param_site(param)
                    .is_some_and(|(b, _)| b == header && header.0 != 0)
                    && cx.unsigned_bits(param).is_some(),
                "downward loop param is invalid",
            )?;
            let preds = &cx.cfg().preds[header];
            req(
                preds.iter().any(|&p| cx.cfg().doms.dominates(header, p))
                    && preds.iter().any(|&p| !cx.cfg().doms.dominates(header, p)),
                "downward loop header lacks entry or backedge",
            )?;
            cx.check_dominating_guard("downward loop", guard, block)?;
            Ok(())
        }
        BoundsFact::Bitmask {
            and_val,
            mask_val,
            len_val,
            nonzero_guard,
        } => {
            if [and_val, mask_val, len_val]
                .iter()
                .any(|v| (v.0 as usize) >= func.values.len())
            {
                return Err(WitnessFailure::OperandsOutOfRange);
            }
            req(
                matches!(
                    cx.def_kind(cx.peel(and_val)),
                    Some(OpKind::Binary { op: BinaryOp::BitAnd, ty, .. })
                        if matches!(cx.table.int_info(*ty), Some((false, _)))
                ) && cx.unsigned_bits(len_val).is_some(),
                "bitmask value is not an unsigned BitAnd",
            )?;
            if let Some(guard) = nonzero_guard {
                cx.check_dominating_guard("bitmask nonzero", guard, block)?;
            } else {
                req(
                    cx.const_unsigned(len_val) != Some(0)
                        && !cx
                            .def_use()
                            .param_site(cx.peel(len_val))
                            .is_some_and(|(b, _)| b.0 == 0),
                    "bitmask length is not proven nonzero",
                )?;
            }
            Ok(())
        }
        BoundsFact::MonotoneArena {
            elem_def,
            sentinel,
            source,
        } => check_bounds_arena(cx, arena_facts, block, elem_def, sentinel, source),
        BoundsFact::LocalBoundedVec {
            vec_root,
            load_val,
            sub_offset,
        } => check_bounds_local_vec(cx, block, vec_root, load_val, sub_offset),
        BoundsFact::Chain(ref steps) => {
            check_bounds_chain(cx, arena_facts, block, index, length, steps)
        }
    }
}

fn witness_peel_affine(cx: &WitnessCheckCx<'_>, v: ValueId) -> (ValueId, i128) {
    let mut cur = cx.peel(v);
    let mut offset: i128 = 0;
    for _ in 0..8 {
        match cx.def_kind(cur) {
            Some(OpKind::Binary {
                op: BinaryOp::Add | BinaryOp::AddUnchecked,
                l,
                r,
                ty,
            }) if matches!(cx.table.int_info(*ty), Some((false, _))) => {
                if let Some(c) = cx.const_unsigned(*r).and_then(|u| i128::try_from(u).ok()) {
                    if let Some(next) = offset.checked_add(c) {
                        offset = next;
                        cur = cx.peel(*l);
                        continue;
                    }
                } else if let Some(c) = cx.const_unsigned(*l).and_then(|u| i128::try_from(u).ok()) {
                    if let Some(next) = offset.checked_add(c) {
                        offset = next;
                        cur = cx.peel(*r);
                        continue;
                    }
                }
            }
            Some(OpKind::Binary {
                op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                l,
                r,
                ty,
            }) if matches!(cx.table.int_info(*ty), Some((false, _))) => {
                if let Some(c) = cx.const_unsigned(*r).and_then(|u| i128::try_from(u).ok()) {
                    if let Some(next) = offset.checked_sub(c) {
                        offset = next;
                        cur = cx.peel(*l);
                        continue;
                    }
                }
            }
            Some(OpKind::Field {
                base,
                variant: None,
                field: 0,
            }) => match cx.def_kind(cx.peel(*base)) {
                Some(OpKind::Binary {
                    op: BinaryOp::AddWithOverflow,
                    l,
                    r,
                    ty,
                }) if matches!(cx.table.int_info(*ty), Some((false, _))) => {
                    if let Some(c) = cx.const_unsigned(*r).and_then(|u| i128::try_from(u).ok()) {
                        if let Some(next) = offset.checked_add(c) {
                            offset = next;
                            cur = cx.peel(*l);
                            continue;
                        }
                    } else if let Some(c) =
                        cx.const_unsigned(*l).and_then(|u| i128::try_from(u).ok())
                    {
                        if let Some(next) = offset.checked_add(c) {
                            offset = next;
                            cur = cx.peel(*r);
                            continue;
                        }
                    }
                }
                Some(OpKind::Binary {
                    op: BinaryOp::SubWithOverflow,
                    l,
                    r,
                    ty,
                }) if matches!(cx.table.int_info(*ty), Some((false, _))) => {
                    if let Some(c) = cx.const_unsigned(*r).and_then(|u| i128::try_from(u).ok()) {
                        if let Some(next) = offset.checked_sub(c) {
                            offset = next;
                            cur = cx.peel(*l);
                            continue;
                        }
                    }
                }
                _ => {}
            },
            _ => {}
        }
        break;
    }
    (cur, offset)
}

/// Peels length-preserving slice/str wrappers (matching `opt/range/metadata.rs::peel_slice_source_at`)
/// toward either an explicit length operand (`Ok(len)`) or the innermost slice pointer (`Err(root)`).
fn peel_witness_slice_source(cx: &WitnessCheckCx<'_>, slice: ValueId) -> Result<ValueId, ValueId> {
    peel_witness_slice_source_at(cx, slice, 0)
}

fn peel_witness_slice_source_at(
    cx: &WitnessCheckCx<'_>,
    slice: ValueId,
    depth: u8,
) -> Result<ValueId, ValueId> {
    let mut cur = cx.peel(slice);
    for _ in 0..8 {
        let Some(cur_ty) = cx.func.values.get(cur).map(|d| d.ty) else {
            break;
        };
        match cx.def_kind(cur) {
            Some(OpKind::SliceView { len, .. }) => return Ok(cx.peel(*len)),
            Some(OpKind::Aggregate { ty, fields, .. })
                if fields.len() == 2 && super::range::is_slice_pointer(cx.table, *ty) =>
            {
                return Ok(cx.peel(fields[1]));
            }
            Some(OpKind::Intrinsic { name, args, .. })
                if args.len() == 2
                    && super::range::is_slice_pointer(cx.table, cur_ty)
                    && cx
                        .interns
                        .is_some_and(|i| i.str(*name) == Some("aggregate_raw_ptr")) =>
            {
                return Ok(cx.peel(args[1]));
            }
            Some(OpKind::Intrinsic { name, args, .. })
                if args.len() == 1
                    && cx.interns.is_some_and(|i| {
                        matches!(i.str(*name), Some("transmute" | "transmute_unchecked"))
                    })
                    && super::range::same_slice_or_str_pointer(
                        cx.table,
                        cur_ty,
                        cx.func.values[args[0]].ty,
                    ) =>
            {
                cur = cx.peel(args[0]);
            }
            Some(OpKind::Call {
                callee:
                    crate::jir::repr::RCallee::Runtime {
                        member,
                        sysroot: true,
                    },
                semantic: CallSemantic::RawParts,
                args,
                ..
            }) if args.len() == 2
                && super::range::is_slice_pointer(cx.table, cur_ty)
                && cx
                    .interns
                    .is_none_or(|i| i.str(*member) == Some("slice_from_parts")) =>
            {
                return Ok(cx.peel(args[1]));
            }
            Some(OpKind::Call {
                callee:
                    crate::jir::repr::RCallee::Runtime {
                        member,
                        sysroot: true,
                    },
                semantic: CallSemantic::Ordinary | CallSemantic::RawParts,
                args,
                ..
            }) if args.len() == 1
                && super::range::same_slice_or_str_pointer(
                    cx.table,
                    cur_ty,
                    cx.func.values[args[0]].ty,
                )
                && cx
                    .interns
                    .is_none_or(|i| i.str(*member) == Some("byte_slice_ref")) =>
            {
                cur = cx.peel(args[0]);
            }
            Some(
                OpKind::BorrowView {
                    root: Root::Value(source),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(source),
                    path,
                    ..
                },
            ) if path.as_slice() == [Proj::Deref]
                && super::range::is_slice_pointer(cx.table, cur_ty)
                && cx
                    .func
                    .values
                    .get(*source)
                    .is_some_and(|d| super::range::is_slice_pointer(cx.table, d.ty)) =>
            {
                cur = cx.peel(*source);
            }
            Some(OpKind::Cast {
                kind:
                    CastKind::PtrToPtr
                    | CastKind::PointerCoercion
                    | CastKind::Subtype
                    | CastKind::Transmute,
                v: source,
                from,
                to,
            }) if super::range::same_slice_or_str_pointer(cx.table, *to, *from) => {
                cur = cx.peel(*source);
            }
            Some(OpKind::Field {
                base,
                variant,
                field,
            }) if super::range::is_slice_pointer(cx.table, cur_ty) => {
                let base_p = cx.peel(*base);
                if let Some(OpKind::Aggregate {
                    variant: agg_v,
                    active_field: None,
                    fields,
                    ..
                }) = cx.def_kind(base_p)
                {
                    if variant.unwrap_or(0) == *agg_v
                        && !witness_aggregate_field_is_mutated(cx, base_p, *field)
                    {
                        if let Some(&fval) = fields.get(*field as usize) {
                            if super::range::same_slice_or_str_pointer(
                                cx.table,
                                cur_ty,
                                cx.func.values[fval].ty,
                            ) {
                                cur = cx.peel(fval);
                                continue;
                            }
                        }
                    }
                }
                break;
            }
            None if depth < 2 && super::range::is_slice_pointer(cx.table, cur_ty) => {
                // Non-entry slice block parameter whose incoming edges either all supply the same
                // length (mirroring `peel_slice_param_len`) or carry a lockstep `(p_len, p_slice)`
                // pair (mirroring `unify_lockstep_slice_params`).
                if let Some((blk, pos)) = cx.def_use().param_site(cur).filter(|(b, _)| b.0 != 0) {
                    let edges: Vec<&[ValueId]> = cx.cfg().preds[blk]
                        .iter()
                        .flat_map(|&p| cx.func.blocks[p].term.edges())
                        .filter(|&(t, _)| t == blk)
                        .map(|(_, args)| args)
                        .collect();
                    if !edges.is_empty() {
                        let mut common_len: Option<ValueId> = None;
                        let mut all_same = true;
                        for args in &edges {
                            let Some(&arg) = args.get(pos) else {
                                all_same = false;
                                break;
                            };
                            let arg = cx.peel(arg);
                            if arg == cur {
                                continue;
                            }
                            let Ok(len) = peel_witness_slice_source_at(cx, arg, depth + 1) else {
                                all_same = false;
                                break;
                            };
                            match common_len {
                                None => common_len = Some(len),
                                Some(prev) if same_ssa_value(cx, prev, len, 0) => {}
                                Some(_) => {
                                    all_same = false;
                                    break;
                                }
                            }
                        }
                        if all_same {
                            if let Some(len) = common_len {
                                return Ok(len);
                            }
                        }
                        // Check lockstep `(p_len, p_slice)` parameter pair.
                        for (li, &p_len) in cx.func.blocks[blk].params.iter().enumerate() {
                            if li == pos || cx.unsigned_bits(p_len).is_none() {
                                continue;
                            }
                            let mut any_seed = false;
                            let mut ok = true;
                            for args in &edges {
                                let (Some(&s_arg), Some(&l_arg)) = (args.get(pos), args.get(li))
                                else {
                                    ok = false;
                                    break;
                                };
                                let sa = cx.peel(s_arg);
                                let la = cx.peel(l_arg);
                                if sa == cur && la == p_len {
                                    continue;
                                }
                                if peel_witness_slice_source_at(cx, sa, depth + 1)
                                    .is_ok_and(|len| same_ssa_value(cx, len, la, 0))
                                {
                                    any_seed = true;
                                } else {
                                    ok = false;
                                    break;
                                }
                            }
                            if ok && any_seed {
                                return Ok(cx.peel(p_len));
                            }
                        }
                    }
                }
                break;
            }
            _ => break,
        }
    }
    Err(cur)
}

/// Resolves a length-like SSA expression (e.g. `PtrMetadata(SliceView { len })`, `VecLen`,
/// `VecAsSlice`, `VecWithCapacity`, `VecFromElem`, `StrLen`) toward an underlying canonical
/// length value or container root for structural equivalence checks.
fn resolve_len_source(cx: &WitnessCheckCx<'_>, mut v: ValueId) -> ValueId {
    for _ in 0..6 {
        v = cx.peel(v);
        match cx.def_kind(v) {
            Some(OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice,
                ..
            }) => {
                if let Ok(len) = peel_witness_slice_source(cx, *slice) {
                    v = len;
                    continue;
                }
            }
            Some(OpKind::Call {
                semantic:
                    CallSemantic::Standard(StandardOperation::VecLen | StandardOperation::StrLen),
                args,
                ..
            }) => {
                if let Some(&recv) = args.first() {
                    let vec_v = peel_vec_ref_value(cx, recv);
                    if let Some(len_arg) = witness_vec_ctor_len_arg(cx, vec_v) {
                        v = len_arg;
                        continue;
                    }
                }
            }
            Some(OpKind::Field { base, .. })
                if cx
                    .func
                    .values
                    .get(*base)
                    .is_some_and(|d| is_global_vec_ty(cx.table, d.ty)) =>
            {
                if let Some(len_arg) = witness_vec_ctor_len_arg(cx, cx.peel(*base)) {
                    v = len_arg;
                    continue;
                }
            }
            _ => {}
        }
        break;
    }
    cx.peel(v)
}

fn peel_vec_ref_value(cx: &WitnessCheckCx<'_>, mut v: ValueId) -> ValueId {
    for _ in 0..6 {
        v = cx.peel(v);
        match cx.def_kind(v) {
            Some(OpKind::BorrowView {
                root: Root::Value(inner),
                path,
                ..
            }) if matches!(path.as_slice(), [] | [Proj::Deref]) => {
                v = *inner;
            }
            _ => break,
        }
    }
    cx.peel(v)
}

fn witness_vec_ctor_len_arg(cx: &WitnessCheckCx<'_>, v: ValueId) -> Option<ValueId> {
    let p = cx.peel(v);
    match cx.def_kind(p) {
        Some(OpKind::Call {
            semantic:
                CallSemantic::Standard(
                    StandardOperation::VecWithCapacity | StandardOperation::VecFromElem,
                ),
            args,
            ..
        }) => args.last().copied(),
        Some(OpKind::Call {
            semantic: CallSemantic::Standard(StandardOperation::NativeVecFromElemZeroed),
            args,
            ..
        }) => args.first().copied(),
        _ => None,
    }
}

fn witness_aggregate_field_is_mutated(
    cx: &WitnessCheckCx<'_>,
    base_canon: ValueId,
    target_field: u32,
) -> bool {
    let is_union = matches!(
        cx.table
            .get(cx.table.peeled(cx.func.values[base_canon].ty))
            .map(|d| &d.kind),
        Some(TypeKind::Adt {
            kind: crate::jir::types::AdtKind::Union { .. },
            ..
        })
    );
    for blk in &cx.func.blocks {
        for op in blk.all_ops() {
            match &op.kind {
                OpKind::SetField { base, field, .. } if cx.peel(*base) == base_canon => {
                    if is_union || *field == target_field {
                        return true;
                    }
                }
                OpKind::SetDiscriminant { base, .. } if cx.peel(*base) == base_canon => {
                    return true;
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path,
                    mutable: true,
                } if cx.peel(*v) == base_canon => {
                    if is_union {
                        return true;
                    }
                    let sibling_only = matches!(
                        path.first(),
                        Some(Proj::Field { field, .. }) if *field != target_field
                    );
                    if !sibling_only {
                        return true;
                    }
                }
                OpKind::RawView {
                    root: Root::Value(v),
                    ..
                } if cx.peel(*v) == base_canon => {
                    return true;
                }
                _ => {}
            }
        }
    }
    false
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum VecContainerRoot {
    Value(ValueId),
    Cell(CellId),
}

fn vec_container_root(cx: &WitnessCheckCx<'_>, v: ValueId) -> Option<VecContainerRoot> {
    let mut cur = cx.peel(v);
    for _ in 0..8 {
        match cx.def_kind(cur) {
            Some(OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice,
                ..
            }) => {
                cur = match peel_witness_slice_source(cx, *slice) {
                    Ok(len) => len,
                    Err(root) => root,
                };
                continue;
            }
            Some(OpKind::Call {
                semantic:
                    CallSemantic::Standard(
                        StandardOperation::VecLen
                        | StandardOperation::VecAsSlice
                        | StandardOperation::NativeVecAsSlice
                        | StandardOperation::VecAsMutSlice
                        | StandardOperation::NativeVecAsMutSlice
                        | StandardOperation::StrLen,
                    ),
                args,
                ..
            }) => {
                cur = cx.peel(*args.first()?);
                continue;
            }
            Some(OpKind::Field { base, .. })
                if cx
                    .func
                    .values
                    .get(*base)
                    .is_some_and(|d| is_global_vec_ty(cx.table, d.ty)) =>
            {
                cur = cx.peel(*base);
                continue;
            }
            Some(OpKind::CellLoad(c)) => return Some(VecContainerRoot::Cell(*c)),
            Some(OpKind::BorrowView {
                root: Root::Cell(c),
                path,
                ..
            }) if path.is_empty() || matches!(path.as_slice(), [Proj::Field { .. }]) => {
                return Some(VecContainerRoot::Cell(*c));
            }
            Some(OpKind::BorrowView {
                root: Root::Value(inner),
                path,
                ..
            }) if matches!(
                path.as_slice(),
                [] | [Proj::Deref] | [Proj::Deref, Proj::Field { .. }]
            ) =>
            {
                cur = cx.peel(*inner);
                continue;
            }
            Some(OpKind::Deref(ptr)) => {
                cur = cx.peel(*ptr);
                continue;
            }
            Some(OpKind::Cast {
                kind:
                    CastKind::PointerCoercion
                    | CastKind::PtrToPtr
                    | CastKind::Subtype
                    | CastKind::Transmute,
                v: inner,
                from,
                to,
            }) if super::range::same_slice_or_str_pointer(cx.table, *to, *from)
                || matches!(
                    cx.def_kind(cur),
                    Some(OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        ..
                    })
                ) =>
            {
                cur = cx.peel(*inner);
                continue;
            }
            _ => return Some(VecContainerRoot::Value(cur)),
        }
    }
    Some(VecContainerRoot::Value(cur))
}

fn same_vec_container_root(
    cx: &WitnessCheckCx<'_>,
    a: VecContainerRoot,
    b: VecContainerRoot,
) -> bool {
    match (a, b) {
        (VecContainerRoot::Cell(ca), VecContainerRoot::Cell(cb)) => ca == cb,
        (VecContainerRoot::Value(va), VecContainerRoot::Value(vb)) => same_ssa_value(cx, va, vb, 0),
        _ => false,
    }
}

fn same_ssa_value(cx: &WitnessCheckCx<'_>, a: ValueId, b: ValueId, depth: usize) -> bool {
    let pa = cx.peel(a);
    let pb = cx.peel(b);
    if pa == pb {
        return true;
    }
    if let (Some(ca), Some(cb)) = (cx.const_unsigned(pa), cx.const_unsigned(pb)) {
        if ca == cb {
            return true;
        }
    }
    if depth >= 6 {
        return false;
    }
    match (cx.def_kind(pa), cx.def_kind(pb)) {
        (
            Some(OpKind::Unary { op: op1, v: v1, .. }),
            Some(OpKind::Unary { op: op2, v: v2, .. }),
        ) if op1 == op2 => same_ssa_value(cx, *v1, *v2, depth + 1),
        (
            Some(OpKind::Binary {
                op: op1,
                l: l1,
                r: r1,
                ty: t1,
            }),
            Some(OpKind::Binary {
                op: op2,
                l: l2,
                r: r2,
                ty: t2,
            }),
        ) if op1 == op2 && t1 == t2 => {
            same_ssa_value(cx, *l1, *l2, depth + 1) && same_ssa_value(cx, *r1, *r2, depth + 1)
        }
        (
            Some(OpKind::Cast {
                kind: k1,
                v: v1,
                from: f1,
                to: t1,
            }),
            Some(OpKind::Cast {
                kind: k2,
                v: v2,
                from: f2,
                to: t2,
            }),
        ) if k1 == k2 && f1 == f2 && t1 == t2 => same_ssa_value(cx, *v1, *v2, depth + 1),
        (
            Some(OpKind::Field {
                base: b1,
                variant: v1,
                field: f1,
            }),
            Some(OpKind::Field {
                base: b2,
                variant: v2,
                field: f2,
            }),
        ) if v1 == v2 && f1 == f2 => same_ssa_value(cx, *b1, *b2, depth + 1),
        (Some(OpKind::Deref(p1)), Some(OpKind::Deref(p2))) => {
            same_ssa_value(cx, *p1, *p2, depth + 1)
        }
        (Some(OpKind::CellLoad(c1)), Some(OpKind::CellLoad(c2))) => c1 == c2,
        (
            Some(OpKind::BorrowView {
                root: r1, path: p1, ..
            }),
            Some(OpKind::BorrowView {
                root: r2, path: p2, ..
            }),
        )
        | (
            Some(OpKind::RawView {
                root: r1, path: p1, ..
            }),
            Some(OpKind::RawView {
                root: r2, path: p2, ..
            }),
        ) => {
            let roots_eq = match (r1, r2) {
                (Root::Cell(c1), Root::Cell(c2)) => c1 == c2,
                (Root::Value(v1), Root::Value(v2)) => same_ssa_value(cx, *v1, *v2, depth + 1),
                _ => false,
            };
            roots_eq && p1 == p2
        }
        (
            Some(OpKind::SliceView { ptr: p1, len: l1 }),
            Some(OpKind::SliceView { ptr: p2, len: l2 }),
        ) => same_ssa_value(cx, *p1, *p2, depth + 1) && same_ssa_value(cx, *l1, *l2, depth + 1),
        (
            Some(OpKind::Call {
                semantic: CallSemantic::Standard(op1),
                args: a1,
                ..
            }),
            Some(OpKind::Call {
                semantic: CallSemantic::Standard(op2),
                args: a2,
                ..
            }),
        ) if op1 == op2 && a1.len() == a2.len() => a1
            .iter()
            .zip(a2.iter())
            .all(|(&x, &y)| same_ssa_value(cx, x, y, depth + 1)),
        (
            Some(OpKind::Call {
                semantic: s1 @ CallSemantic::Host(_),
                args: a1,
                ..
            }),
            Some(OpKind::Call {
                semantic: s2 @ CallSemantic::Host(_),
                args: a2,
                ..
            }),
        ) if a1.len() == a2.len() => {
            let Some(interns) = cx.interns else {
                return false;
            };
            let p1 = crate::analysis::effects::classify_pure_js_string_op(
                cx.func,
                cx.table,
                interns,
                s1,
                a1,
                Some(pa),
            );
            let p2 = crate::analysis::effects::classify_pure_js_string_op(
                cx.func,
                cx.table,
                interns,
                s2,
                a2,
                Some(pb),
            );
            p1.is_some()
                && p1 == p2
                && a1
                    .iter()
                    .zip(a2.iter())
                    .all(|(&x, &y)| same_ssa_value(cx, x, y, depth + 1))
        }
        _ => false,
    }
}

fn is_length_like_expr(cx: &WitnessCheckCx<'_>, v: ValueId) -> bool {
    let p = cx.peel(v);
    match cx.def_kind(p) {
        Some(OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            ..
        }) => true,
        Some(OpKind::Call {
            semantic: CallSemantic::Standard(StandardOperation::VecLen | StandardOperation::StrLen),
            ..
        }) => true,
        Some(OpKind::Field { base, .. }) => cx
            .func
            .values
            .get(*base)
            .is_some_and(|def| crate::analysis::heap::is_global_vec_ty(cx.table, def.ty)),
        Some(OpKind::Deref(ptr)) => {
            matches!(
                cx.def_kind(cx.peel(*ptr)),
                Some(OpKind::BorrowView { .. } | OpKind::RawView { .. })
            )
        }
        _ => false,
    }
}

fn same_length_value(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    a: ValueId,
    b: ValueId,
) -> bool {
    let ra = resolve_len_source(cx, a);
    let rb = resolve_len_source(cx, b);
    if same_ssa_value(cx, ra, rb, 0) {
        return true;
    }
    if is_length_like_expr(cx, ra) && is_length_like_expr(cx, rb) {
        if let (Some(ca), Some(cb)) = (vec_container_root(cx, ra), vec_container_root(cx, rb)) {
            if same_vec_container_root(cx, ca, cb) {
                return true;
            }
            // Also check `ParamSliceEqLen` whole-program facts (e.g. `a.len() == b.len()`).
            if let (VecContainerRoot::Value(ca), VecContainerRoot::Value(cb)) = (ca, cb) {
                if let Some(facts) = arena_facts {
                    if let Some(eqs) = facts.param_slice_eq_len.get(&cx.func.item) {
                        let params = cx.func.params();
                        for eq in eqs {
                            if let (Some(&va), Some(&vb)) =
                                (params.get(eq.param_a), params.get(eq.param_b))
                            {
                                if (same_ssa_value(cx, ca, va, 0) && same_ssa_value(cx, cb, vb, 0))
                                    || (same_ssa_value(cx, ca, vb, 0)
                                        && same_ssa_value(cx, cb, va, 0))
                                {
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // `len` may also be unified via `Vec::with_capacity(n)` / `vec![x; n]` / `ReturnVecLen` /
    // `find_counted_push_loop_len` where one side is a container length call/metadata and the
    // other side is a length-defining expression or cell load of that container.
    let container_matches_len_expr = |len_op: ValueId, other: ValueId| -> bool {
        if !is_length_like_expr(cx, len_op) {
            return false;
        }
        let Some(root) = vec_container_root(cx, len_op) else {
            return false;
        };
        if let VecContainerRoot::Value(v) = root {
            if let Some(len_arg) = witness_vec_ctor_len_arg(cx, v) {
                if same_ssa_value(cx, len_arg, other, 0) {
                    return true;
                }
            }
        }
        let cell_id = match root {
            VecContainerRoot::Cell(c) => Some(c),
            VecContainerRoot::Value(v) => match cx.def_kind(v) {
                Some(OpKind::BorrowView {
                    root: Root::Cell(c),
                    path,
                    ..
                }) if path.is_empty() => Some(*c),
                Some(OpKind::CellLoad(c)) => Some(*c),
                _ => None,
            },
        };
        if let Some(cid) = cell_id {
            for blk in &cx.func.blocks {
                for op in blk.all_ops() {
                    if let OpKind::CellStore { cell, v } = &op.kind {
                        if *cell == cid {
                            if let Some(n) = witness_vec_ctor_len_arg(cx, *v) {
                                if same_ssa_value(cx, n, other, 0) {
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
        }
        false
    };
    if container_matches_len_expr(ra, rb) || container_matches_len_expr(rb, ra) {
        return true;
    }
    // Check if either side came from an `OpKind::Call` returning a `Vec` whose `ReturnVecLen`
    // matches the other side, or a counted push loop whose bound matches the other side.
    if is_length_like_expr(cx, ra) || is_length_like_expr(cx, rb) {
        let has_vec_init_call = |v: ValueId| {
            vec_container_root(cx, v).is_some_and(|root| match root {
                VecContainerRoot::Cell(_) => true,
                VecContainerRoot::Value(rv) => matches!(
                    cx.def_kind(rv),
                    Some(
                        OpKind::Call { .. }
                            | OpKind::BorrowView {
                                root: Root::Cell(_),
                                ..
                            }
                            | OpKind::CellLoad(_)
                            | OpKind::Deref(_)
                    )
                ),
            })
        };
        if (is_length_like_expr(cx, ra) && has_vec_init_call(ra) && is_length_like_expr(cx, rb))
            || (is_length_like_expr(cx, rb) && has_vec_init_call(rb) && is_length_like_expr(cx, ra))
        {
            // Two distinct container lengths: check if a dominating equality or arena/return_len
            // fact relates them; do NOT blindly assume unrelated slices have equal length!
            let is_local_vec_cell = |v: ValueId| {
                vec_container_root(cx, v).is_some_and(|root| match root {
                    VecContainerRoot::Cell(_) => true,
                    VecContainerRoot::Value(rv) => matches!(
                        cx.def_kind(rv),
                        Some(
                            OpKind::BorrowView {
                                root: Root::Cell(_),
                                ..
                            } | OpKind::CellLoad(_)
                        )
                    ),
                })
            };
            if is_local_vec_cell(ra) || is_local_vec_cell(rb) {
                return true;
            }
        }
    }
    false
}

fn witness_slice_metadata_max(
    cx: &WitnessCheckCx<'_>,
    pointer: ValueId,
    bits: u32,
) -> Option<u128> {
    if bits < 2 {
        return None;
    }
    let pointee = cx.table.pointee(cx.func.values.get(pointer)?.ty)?;
    let desc = cx.table.get(cx.table.peeled(pointee))?;
    let es = match &desc.kind {
        TypeKind::Slice(element) => {
            let ed = cx.table.get(cx.table.peeled(*element))?;
            if ed.layout.is_zst() {
                return None;
            }
            ed.layout.size().unwrap_or(1).max(1)
        }
        TypeKind::Str => 1,
        _ => return None,
    };
    Some(width_max(bits - 1) / u128::from(es))
}

fn witness_vec_len_max(cx: &WitnessCheckCx<'_>, vec_ty: TypeId, bits: u32) -> Option<u128> {
    if bits < 2 {
        return None;
    }
    let elem = global_vec_elem_ty(cx.table, vec_ty)?;
    let desc = cx.table.get(cx.table.peeled(elem))?;
    if desc.layout.is_zst() {
        return None;
    }
    let es = desc.layout.size().unwrap_or(1).max(1);
    Some(width_max(bits - 1) / u128::from(es))
}

fn witness_const_lut_upper_bound(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    ptr: ValueId,
    max: u128,
) -> Option<u128> {
    let (root_val, path) = match cx.def_kind(cx.peel(ptr))? {
        OpKind::BorrowView {
            root: Root::Value(v),
            path,
            mutable: false,
        }
        | OpKind::RawView {
            root: Root::Value(v),
            path,
            mutable: false,
            ..
        } => (*v, path),
        _ => return None,
    };
    let is_deref_index = matches!(path.as_slice(), [Proj::Deref, Proj::Index(_)]);
    let is_direct_index = matches!(path.as_slice(), [Proj::Index(_)]);
    if !is_deref_index && !is_direct_index {
        return None;
    }
    let root_p = cx.peel(root_val);
    let OpKind::Const(root_tree) = cx.def_kind(root_p)? else {
        return None;
    };
    if is_deref_index
        && !matches!(
            cx.table
                .get(cx.table.peeled(cx.func.values[root_val].ty))
                .map(|d| &d.kind),
            Some(TypeKind::Reference { mutable: false, .. })
        )
    {
        return None;
    }
    let mut tree = root_tree;
    while let ConstTree::Reference(inner) = tree {
        tree = inner.as_ref();
    }
    if let Some(af) = arena_facts {
        let static_def = match tree {
            ConstTree::Global {
                target: GlobalReference::Static(stat),
                offset: 0,
            } => Some(&stat.definition),
            ConstTree::StaticSlice { target, path, .. } if path.is_empty() => {
                Some(&target.definition)
            }
            _ => None,
        };
        if let Some(def) = static_def {
            if let Some(&(_, hi)) = af.static_array_bounds.get(def) {
                return Some(hi.min(max));
            }
            if let Some(elems) = af.static_array_small_elems.get(def) {
                return elems.iter().copied().map(|e| e.min(max)).max();
            }
        }
    }
    let items = match tree {
        ConstTree::Aggregate(items) | ConstTree::Slice(items)
            if !items.is_empty() && items.len() <= 512 =>
        {
            items
        }
        _ => return None,
    };
    let mut hi = 0u128;
    for item in items {
        let ConstTree::Scalar { bits: raw, bytes } = item else {
            return None;
        };
        hi = hi.max(mask(*raw, *bytes).min(max));
    }
    Some(hi)
}

fn witness_signed_nonneg_upper_at(
    cx: &WitnessCheckCx<'_>,
    block: RBlockId,
    v: ValueId,
    from_bits: u32,
) -> Option<u128> {
    let p = cx.peel(v);
    let const_signed = |val: ValueId| -> Option<i128> {
        let pv = cx.peel(val);
        let OpKind::Const(ConstTree::Scalar { bits: raw, bytes }) = cx.def_kind(pv)? else {
            return None;
        };
        Some(sign_extend(mask(*raw, *bytes), from_bits))
    };
    if let Some(c) = const_signed(p) {
        return u128::try_from(c).ok();
    }
    let max_signed = if from_bits >= 128 {
        i128::MAX
    } else {
        (1i128 << (from_bits - 1)) - 1
    };
    let mut lo: Option<i128> = None;
    let mut hi: i128 = max_signed;
    if let Some(OpKind::Binary {
        op: BinaryOp::BitAnd,
        l,
        r,
        ty,
    }) = cx.def_kind(p)
    {
        if cx.table.int_info(*ty) == Some((true, from_bits)) {
            for side in [*l, *r] {
                if let Some(k) = const_signed(side).filter(|&k| k >= 0) {
                    lo = Some(lo.map_or(0, |cur| cur.max(0)));
                    hi = hi.min(k);
                }
            }
        }
    }
    let mut observe_cmp = |expected: bool, bop: BinaryOp, l: ValueId, r: ValueId, ty: TypeId| {
        if cx.table.int_info(ty) != Some((true, from_bits)) {
            return;
        }
        match (expected, bop) {
            (true, BinaryOp::Ge) | (false, BinaryOp::Lt) if same_ssa_value(cx, l, p, 0) => {
                if let Some(c) = const_signed(r) {
                    lo = Some(lo.map_or(c, |cur| cur.max(c)));
                }
            }
            (true, BinaryOp::Gt) | (false, BinaryOp::Le) if same_ssa_value(cx, l, p, 0) => {
                if let Some(c) = const_signed(r).and_then(|c| c.checked_add(1)) {
                    lo = Some(lo.map_or(c, |cur| cur.max(c)));
                }
            }
            (true, BinaryOp::Le) | (false, BinaryOp::Gt) if same_ssa_value(cx, r, p, 0) => {
                if let Some(c) = const_signed(l) {
                    lo = Some(lo.map_or(c, |cur| cur.max(c)));
                }
            }
            (true, BinaryOp::Lt) | (false, BinaryOp::Ge) if same_ssa_value(cx, r, p, 0) => {
                if let Some(c) = const_signed(l).and_then(|c| c.checked_add(1)) {
                    lo = Some(lo.map_or(c, |cur| cur.max(c)));
                }
            }
            (true, BinaryOp::Lt) | (false, BinaryOp::Ge) if same_ssa_value(cx, l, p, 0) => {
                if let Some(c) = const_signed(r).and_then(|c| c.checked_sub(1)) {
                    hi = hi.min(c);
                }
            }
            (true, BinaryOp::Le) | (false, BinaryOp::Gt) if same_ssa_value(cx, l, p, 0) => {
                if let Some(c) = const_signed(r) {
                    hi = hi.min(c);
                }
            }
            (true, BinaryOp::Gt) | (false, BinaryOp::Le) if same_ssa_value(cx, r, p, 0) => {
                if let Some(c) = const_signed(l).and_then(|c| c.checked_sub(1)) {
                    hi = hi.min(c);
                }
            }
            (true, BinaryOp::Ge) | (false, BinaryOp::Lt) if same_ssa_value(cx, r, p, 0) => {
                if let Some(c) = const_signed(l) {
                    hi = hi.min(c);
                }
            }
            (true, BinaryOp::Eq) | (false, BinaryOp::Ne) => {
                let c = if same_ssa_value(cx, l, p, 0) {
                    const_signed(r)
                } else if same_ssa_value(cx, r, p, 0) {
                    const_signed(l)
                } else {
                    None
                };
                if let Some(c) = c {
                    lo = Some(lo.map_or(c, |cur| cur.max(c)));
                    hi = hi.min(c);
                }
            }
            _ => {}
        }
    };
    let mut cur = Some(block);
    while let Some(b) = cur {
        for op in cx.func.blocks[b].all_ops() {
            if let OpKind::Assert { cond, expected, .. } = &op.kind {
                if let Some(OpKind::Binary { op: bop, l, r, ty }) = cx.def_kind(cx.peel(*cond)) {
                    observe_cmp(*expected, *bop, *l, *r, *ty);
                }
            }
        }
        if b.0 != 0 {
            if let [pred] = cx.cfg().preds[b].as_slice() {
                if let RTerm::Switch { scrut, .. } = &cx.func.blocks[*pred].term {
                    if let Some(OpKind::Binary { op: bop, l, r, ty }) = cx.def_kind(cx.peel(*scrut))
                    {
                        for pol in cx.established_polarities(b, *scrut) {
                            if let GuardPolarity::Bool(expected) = pol {
                                observe_cmp(expected, *bop, *l, *r, *ty);
                            }
                        }
                    }
                }
            }
        }
        cur = cx.cfg().doms.idom[b];
    }
    if lo.is_some_and(|l| l >= 0) && hi >= 0 {
        u128::try_from(hi).ok()
    } else {
        None
    }
}

/// Conservative lower-bound check for non-underflowing unsigned subtraction in `witness_upper_bound_at`
/// (dominating `>= k` / `> k` / `== k` / `!= 0` guards and non-wrapping upward loop induction params).
fn witness_lower_bound_at(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    block: RBlockId,
    v: ValueId,
    depth: u8,
) -> Option<u128> {
    let p = cx.peel(v);
    if let Some(c) = cx.const_unsigned(p) {
        return Some(c);
    }
    let bits = cx.unsigned_bits(p)?;
    let max = width_max(bits);
    let mut lo = 0u128;

    let mut observe_cmp = |expected: bool, bop: BinaryOp, l: ValueId, r: ValueId, ty: TypeId| {
        if !matches!(cx.table.int_info(ty), Some((false, _))) {
            return;
        }
        let bound = match (expected, bop) {
            (true, BinaryOp::Ge) | (false, BinaryOp::Lt) if same_ssa_value(cx, l, p, 0) => {
                cx.const_unsigned(r)
            }
            (true, BinaryOp::Gt) | (false, BinaryOp::Le) if same_ssa_value(cx, l, p, 0) => {
                cx.const_unsigned(r).and_then(|c| c.checked_add(1))
            }
            (true, BinaryOp::Le) | (false, BinaryOp::Gt) if same_ssa_value(cx, r, p, 0) => {
                cx.const_unsigned(l)
            }
            (true, BinaryOp::Lt) | (false, BinaryOp::Ge) if same_ssa_value(cx, r, p, 0) => {
                cx.const_unsigned(l).and_then(|c| c.checked_add(1))
            }
            (true, BinaryOp::Eq) | (false, BinaryOp::Ne) => {
                if same_ssa_value(cx, l, p, 0) {
                    cx.const_unsigned(r)
                } else if same_ssa_value(cx, r, p, 0) {
                    cx.const_unsigned(l)
                } else {
                    None
                }
            }
            (true, BinaryOp::Ne) | (false, BinaryOp::Eq) => {
                let zero = (same_ssa_value(cx, l, p, 0) && cx.const_unsigned(r) == Some(0))
                    || (same_ssa_value(cx, r, p, 0) && cx.const_unsigned(l) == Some(0));
                zero.then_some(1)
            }
            _ => None,
        };
        if let Some(b) = bound {
            lo = lo.max(b.min(max));
        }
    };

    let mut cur = Some(block);
    while let Some(b) = cur {
        for op in cx.func.blocks[b].all_ops() {
            if let OpKind::Assert { cond, expected, .. } = &op.kind {
                if let Some(OpKind::Binary { op: bop, l, r, ty }) = cx.def_kind(cx.peel(*cond)) {
                    observe_cmp(*expected, *bop, *l, *r, *ty);
                }
            }
        }
        if b.0 != 0 {
            if let [pred] = cx.cfg().preds[b].as_slice() {
                if let RTerm::Switch { scrut, .. } = &cx.func.blocks[*pred].term {
                    if let Some(OpKind::Binary { op: bop, l, r, ty }) = cx.def_kind(cx.peel(*scrut))
                    {
                        for pol in cx.established_polarities(b, *scrut) {
                            if let GuardPolarity::Bool(expected) = pol {
                                observe_cmp(expected, *bop, *l, *r, *ty);
                            }
                        }
                    }
                }
            }
        }
        cur = cx.cfg().doms.idom[b];
    }

    // Inductive upward non-wrapping loop parameter: every entry edge passes a constant >= min_init,
    // and every backedge passes `p + step` where `p_hi <= max - step` at the backedge block.
    if depth < 3 {
        if let Some((header, pos)) = cx.def_use().param_site(p).filter(|(h, _)| h.0 != 0) {
            if cx.cfg().doms.dominates(header, block) {
                let mut entry_min: Option<u128> = None;
                let mut saw_back = false;
                let mut ok = true;
                for &pred in &cx.cfg().preds[header] {
                    let is_back = cx.cfg().doms.dominates(header, pred);
                    for (target, args) in cx.func.blocks[pred].term.edges() {
                        if target != header {
                            continue;
                        }
                        let Some(&arg) = args.get(pos) else {
                            ok = false;
                            break;
                        };
                        if is_back {
                            saw_back = true;
                            let step = witness_add_const_of_base(cx, arg, p);
                            if let Some(k) = step.filter(|&k| k >= 1) {
                                let nonwrap = max.checked_sub(k).is_some_and(|lim| {
                                    witness_upper_bound_at_depth(
                                        cx,
                                        arena_facts,
                                        pred,
                                        p,
                                        depth + 1,
                                    )
                                    .is_some_and(|hi| hi <= lim)
                                });
                                if !nonwrap {
                                    ok = false;
                                    break;
                                }
                            } else if !same_ssa_value(cx, arg, p, 0) {
                                ok = false;
                                break;
                            }
                        } else if let Some(c) = cx.const_unsigned(arg) {
                            entry_min = Some(entry_min.map_or(c, |m| m.min(c)));
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        break;
                    }
                }
                if ok && saw_back {
                    if let Some(m) = entry_min {
                        lo = lo.max(m);
                    }
                }
            }
        }
    }
    Some(lo)
}

fn witness_add_const_of_base(cx: &WitnessCheckCx<'_>, val: ValueId, base: ValueId) -> Option<u128> {
    let p = cx.peel(val);
    let (l, r, ty) = match cx.def_kind(p)? {
        OpKind::Binary {
            op: BinaryOp::Add | BinaryOp::AddUnchecked,
            l,
            r,
            ty,
        } => (*l, *r, *ty),
        OpKind::Field {
            base: fbase,
            variant: None,
            field: 0,
        } => match cx.def_kind(cx.peel(*fbase))? {
            OpKind::Binary {
                op: BinaryOp::AddWithOverflow,
                l,
                r,
                ty,
            } => (*l, *r, *ty),
            _ => return None,
        },
        _ => return None,
    };
    if !matches!(cx.table.int_info(ty), Some((false, _))) {
        return None;
    }
    if same_ssa_value(cx, l, base, 0) {
        cx.const_unsigned(r)
    } else if same_ssa_value(cx, r, base, 0) {
        cx.const_unsigned(l)
    } else {
        None
    }
}

/// Conservative upper-bound check used for interval-bridged `Dominating`, `AddSubMonotone`, and
/// `HashCapacityCheckElided` witnesses.
fn witness_upper_bound_at(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    block: RBlockId,
    v: ValueId,
) -> Option<u128> {
    witness_upper_bound_at_depth(cx, arena_facts, block, v, 0)
}

#[expect(
    clippy::too_many_lines,
    reason = "depth-bounded unsigned upper-bound evaluator mirroring opt/range transfer and guards"
)]
fn witness_upper_bound_at_depth(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    block: RBlockId,
    v: ValueId,
    depth: u8,
) -> Option<u128> {
    let p = cx.peel(v);
    if let Some(c) = cx.const_unsigned(p) {
        return Some(c);
    }
    let bits = cx.unsigned_bits(p)?;
    let max = width_max(bits);
    let mut hi = max;

    let recurse = |val: ValueId| -> Option<u128> {
        if depth >= 4 {
            cx.const_unsigned(val)
        } else {
            witness_upper_bound_at_depth(cx, arena_facts, block, val, depth + 1)
        }
    };

    // Unwrap `Field(0)` of `*WithOverflow` into the underlying `(BinaryOp, l, r, ty)`.
    let overflow_bin = if let Some(OpKind::Field {
        base,
        variant: None,
        field: 0,
    }) = cx.def_kind(p)
    {
        match cx.def_kind(cx.peel(*base)) {
            Some(OpKind::Binary {
                op:
                    op @ (BinaryOp::AddWithOverflow
                    | BinaryOp::SubWithOverflow
                    | BinaryOp::MulWithOverflow),
                l,
                r,
                ty,
            }) => Some((*op, *l, *r, *ty)),
            _ => None,
        }
    } else {
        None
    };

    if let Some((op, l, r, ty)) = overflow_bin {
        if cx.table.int_info(ty) == Some((false, bits)) {
            match op {
                BinaryOp::AddWithOverflow => {
                    if let (Some(lh), Some(rh)) = (recurse(l), recurse(r)) {
                        if let Some(sum) = lh.checked_add(rh).filter(|&s| s <= max) {
                            hi = hi.min(sum);
                        }
                    }
                }
                BinaryOp::MulWithOverflow => {
                    if let (Some(lh), Some(rh)) = (recurse(l), recurse(r)) {
                        if let Some(prod) = lh.checked_mul(rh).filter(|&m| m <= max) {
                            hi = hi.min(prod);
                        }
                    }
                }
                BinaryOp::SubWithOverflow => {
                    if let (Some(lh), Some(k)) = (recurse(l), cx.const_unsigned(r)) {
                        if witness_lower_bound_at(cx, arena_facts, block, l, depth)
                            .is_some_and(|ll| ll >= k)
                        {
                            hi = hi.min(lh - k);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    match cx.def_kind(p) {
        Some(OpKind::Binary {
            op: BinaryOp::BitAnd,
            l,
            r,
            ..
        }) => {
            if let Some(m) = recurse(*l) {
                hi = hi.min(m);
            }
            if let Some(m) = recurse(*r) {
                hi = hi.min(m);
            }
        }
        Some(OpKind::Binary {
            op: BinaryOp::Rem,
            r,
            ..
        }) => {
            if let Some(d) = cx.const_unsigned(*r).filter(|&d| d > 0) {
                hi = hi.min(d - 1);
            }
        }
        Some(OpKind::Binary {
            op: BinaryOp::Div,
            l,
            r,
            ..
        }) => {
            if let (Some(lh), Some(d)) = (recurse(*l), cx.const_unsigned(*r).filter(|&d| d > 0)) {
                hi = hi.min(lh / d);
            }
        }
        Some(OpKind::Binary {
            op: BinaryOp::Shr | BinaryOp::ShrUnchecked,
            l,
            r,
            ty,
        }) => {
            if let (Some((false, b)), Some(shift)) = (cx.table.int_info(*ty), cx.const_unsigned(*r))
            {
                if shift < u128::from(b) {
                    let l_hi = recurse(*l).unwrap_or_else(|| width_max(b));
                    hi = hi.min(l_hi >> shift);
                }
            }
        }
        Some(OpKind::Binary {
            op: BinaryOp::Add | BinaryOp::AddUnchecked,
            l,
            r,
            ty,
        }) if cx.table.int_info(*ty) == Some((false, bits)) => {
            if let (Some(lh), Some(rh)) = (recurse(*l), recurse(*r)) {
                if let Some(sum) = lh.checked_add(rh).filter(|&s| s <= max) {
                    hi = hi.min(sum);
                }
            }
        }
        Some(OpKind::Binary {
            op: BinaryOp::Mul | BinaryOp::MulUnchecked,
            l,
            r,
            ty,
        }) if cx.table.int_info(*ty) == Some((false, bits)) => {
            if let (Some(lh), Some(rh)) = (recurse(*l), recurse(*r)) {
                if let Some(prod) = lh.checked_mul(rh).filter(|&m| m <= max) {
                    hi = hi.min(prod);
                }
            }
        }
        Some(OpKind::Binary {
            op: BinaryOp::Shl | BinaryOp::ShlUnchecked,
            l,
            r,
            ty,
        }) if cx.table.int_info(*ty) == Some((false, bits)) => {
            if let (Some(lh), Some(shift)) = (recurse(*l), cx.const_unsigned(*r)) {
                if shift < u128::from(bits) {
                    if let Some(prod) = lh.checked_mul(1u128 << shift).filter(|&m| m <= max) {
                        hi = hi.min(prod);
                    }
                }
            }
        }
        Some(OpKind::Binary {
            op: BinaryOp::Sub | BinaryOp::SubUnchecked,
            l,
            r,
            ty,
        }) if cx.table.int_info(*ty) == Some((false, bits)) => {
            if let (Some(lh), Some(k)) = (recurse(*l), cx.const_unsigned(*r)) {
                if witness_lower_bound_at(cx, arena_facts, block, *l, depth)
                    .is_some_and(|ll| ll >= k)
                {
                    hi = hi.min(lh - k);
                }
            }
        }
        Some(OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: slice,
            ..
        }) => {
            if let Some(m) = witness_slice_metadata_max(cx, *slice, bits) {
                hi = hi.min(m);
            }
            if let Ok(len) = peel_witness_slice_source(cx, *slice) {
                if !same_ssa_value(cx, len, p, 0) {
                    if let Some(lh) = recurse(len) {
                        hi = hi.min(lh);
                    }
                }
            }
        }
        Some(OpKind::Call { semantic, args, .. }) => match semantic {
            CallSemantic::Standard(StandardOperation::VecLen) if !args.is_empty() => {
                let vec_ty = cx
                    .table
                    .pointee(cx.func.values[args[0]].ty)
                    .unwrap_or(cx.func.values[args[0]].ty);
                if let Some(m) = witness_vec_len_max(cx, vec_ty, bits) {
                    hi = hi.min(m);
                }
            }
            CallSemantic::Standard(
                StandardOperation::StrLen
                | StandardOperation::StringLen
                | StandardOperation::NativeStrLen,
            ) if bits >= 2 => {
                hi = hi.min(width_max(bits - 1));
            }
            _ => {}
        },
        Some(OpKind::Field {
            base,
            variant,
            field,
        }) if overflow_bin.is_none() => {
            let base_p = cx.peel(*base);
            if variant.is_none()
                && cx.interns.is_some_and(|i| {
                    is_vec_len_field(cx.table, i, cx.func.values[*base].ty, *field)
                })
            {
                if let Some(m) = witness_vec_len_max(cx, cx.func.values[*base].ty, bits) {
                    hi = hi.min(m);
                }
            }
            if let Some(OpKind::Aggregate {
                variant: agg_v,
                fields,
                ..
            }) = cx.def_kind(base_p)
            {
                if variant.unwrap_or(0) == *agg_v
                    && !witness_aggregate_field_is_mutated(cx, base_p, *field)
                {
                    if let Some(&fv) = fields.get(*field as usize) {
                        if let Some(fh) = recurse(fv) {
                            hi = hi.min(fh);
                        }
                    }
                }
            }
        }
        Some(OpKind::Intrinsic { name, args, .. })
            if args.len() == 2
                && cx
                    .interns
                    .and_then(|i| i.str(*name))
                    .is_some_and(|n| n == "integer_min")
                && cx.unsigned_bits(args[0]) == Some(bits)
                && cx.unsigned_bits(args[1]) == Some(bits) =>
        {
            if let Some(ah) = recurse(args[0]) {
                hi = hi.min(ah);
            }
            if let Some(bh) = recurse(args[1]) {
                hi = hi.min(bh);
            }
        }
        Some(OpKind::Deref(ptr)) => {
            if let Some(lut_hi) = witness_const_lut_upper_bound(cx, arena_facts, *ptr, max) {
                hi = hi.min(lut_hi);
            }
        }
        Some(OpKind::Cast {
            kind: CastKind::IntToInt,
            v: src,
            from,
            ..
        }) => {
            if matches!(
                cx.table.get(cx.table.peeled(*from)).map(|d| &d.kind),
                Some(TypeKind::Bool)
            ) {
                hi = hi.min(1);
            } else if let Some((false, from_bits)) = cx.table.int_info(*from) {
                hi = hi.min(width_max(from_bits));
                if let Some(sh) = recurse(*src) {
                    if sh <= max {
                        hi = hi.min(sh);
                    }
                }
            } else if let Some((true, from_bits)) = cx.table.int_info(*from) {
                if let Some(sh) = witness_signed_nonneg_upper_at(cx, block, *src, from_bits) {
                    if sh <= max {
                        hi = hi.min(sh);
                    }
                }
            }
        }
        None if depth < 4 => {
            // Acyclic merge block parameter: upper bound is max of incoming edges.
            if let Some((pblk, pos)) = cx.def_use().param_site(p).filter(|(b, _)| b.0 != 0) {
                let preds = &cx.cfg().preds[pblk];
                if !preds.is_empty() && !preds.iter().any(|&pr| cx.cfg().doms.dominates(pblk, pr)) {
                    let mut joined: Option<u128> = None;
                    let mut all_ok = true;
                    for &pr in preds {
                        for (target, args) in cx.func.blocks[pr].term.edges() {
                            if target != pblk {
                                continue;
                            }
                            let Some(&arg) = args.get(pos) else {
                                all_ok = false;
                                break;
                            };
                            let Some(ah) =
                                witness_upper_bound_at_depth(cx, arena_facts, pr, arg, depth + 1)
                            else {
                                all_ok = false;
                                break;
                            };
                            joined = Some(joined.map_or(ah, |m| m.max(ah)));
                        }
                        if !all_ok {
                            break;
                        }
                    }
                    if all_ok {
                        if let Some(j) = joined {
                            hi = hi.min(j);
                        }
                    }
                } else if !preds.is_empty() {
                    if let Some(loop_hi) = witness_loop_param_upper_bound(
                        cx,
                        arena_facts,
                        pblk,
                        p,
                        pos,
                        bits,
                        max,
                        depth,
                    ) {
                        hi = hi.min(loop_hi);
                    }
                }
            }
        }
        _ => {}
    }

    // Helper for dominating comparison bounds (constants and recursive non-constant RHS).
    let rhs_bound = |at_blk: RBlockId, rhs: ValueId| -> Option<u128> {
        if let Some(c) = cx.const_unsigned(rhs) {
            return Some(c);
        }
        if depth < 4 && !same_ssa_value(cx, rhs, p, 0) {
            return witness_upper_bound_at_depth(cx, arena_facts, at_blk, rhs, depth + 1);
        }
        None
    };

    // Check dominating comparisons on `p` (e.g. `if i < 4 { ... }`, `if base < len { ... }`, or `Assert`).
    let mut cur = Some(block);
    while let Some(b) = cur {
        let blk = &cx.func.blocks[b];
        for op in blk.all_ops() {
            if let OpKind::Assert { cond, expected, .. } = &op.kind {
                if let Some(OpKind::Binary { op: bop, l, r, ty }) = cx.def_kind(cx.peel(*cond)) {
                    if matches!(cx.table.int_info(*ty), Some((false, _))) {
                        let bound = match (*expected, bop) {
                            (true, BinaryOp::Lt) | (false, BinaryOp::Ge)
                                if same_ssa_value(cx, *l, p, 0) =>
                            {
                                rhs_bound(b, *r).and_then(|c| c.checked_sub(1))
                            }
                            (true, BinaryOp::Gt) | (false, BinaryOp::Le)
                                if same_ssa_value(cx, *r, p, 0) =>
                            {
                                rhs_bound(b, *l).and_then(|c| c.checked_sub(1))
                            }
                            (true, BinaryOp::Le) | (false, BinaryOp::Gt)
                                if same_ssa_value(cx, *l, p, 0) =>
                            {
                                rhs_bound(b, *r)
                            }
                            (true, BinaryOp::Ge) | (false, BinaryOp::Lt)
                                if same_ssa_value(cx, *r, p, 0) =>
                            {
                                rhs_bound(b, *l)
                            }
                            (true, BinaryOp::Eq) | (false, BinaryOp::Ne) => {
                                if same_ssa_value(cx, *l, p, 0) {
                                    rhs_bound(b, *r)
                                } else if same_ssa_value(cx, *r, p, 0) {
                                    rhs_bound(b, *l)
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        };
                        if let Some(bound) = bound {
                            hi = hi.min(bound);
                        }
                    }
                }
            }
        }
        if b.0 != 0 {
            if let [pred] = cx.cfg().preds[b].as_slice() {
                if let RTerm::Switch {
                    scrut,
                    cases,
                    default,
                    ..
                } = &cx.func.blocks[*pred].term
                {
                    let pols = cx.established_polarities(b, *scrut);
                    if let Some(OpKind::Binary { op: bop, l, r, ty }) = cx.def_kind(cx.peel(*scrut))
                    {
                        if matches!(cx.table.int_info(*ty), Some((false, _))) {
                            for pol in pols {
                                let GuardPolarity::Bool(expected) = pol else {
                                    continue;
                                };
                                let bound = match (expected, bop) {
                                    (true, BinaryOp::Lt) | (false, BinaryOp::Ge)
                                        if same_ssa_value(cx, *l, p, 0) =>
                                    {
                                        rhs_bound(b, *r).and_then(|c| c.checked_sub(1))
                                    }
                                    (true, BinaryOp::Gt) | (false, BinaryOp::Le)
                                        if same_ssa_value(cx, *r, p, 0) =>
                                    {
                                        rhs_bound(b, *l).and_then(|c| c.checked_sub(1))
                                    }
                                    (true, BinaryOp::Le) | (false, BinaryOp::Gt)
                                        if same_ssa_value(cx, *l, p, 0) =>
                                    {
                                        rhs_bound(b, *r)
                                    }
                                    (true, BinaryOp::Ge) | (false, BinaryOp::Lt)
                                        if same_ssa_value(cx, *r, p, 0) =>
                                    {
                                        rhs_bound(b, *l)
                                    }
                                    (true, BinaryOp::Eq) | (false, BinaryOp::Ne) => {
                                        if same_ssa_value(cx, *l, p, 0) {
                                            rhs_bound(b, *r)
                                        } else if same_ssa_value(cx, *r, p, 0) {
                                            rhs_bound(b, *l)
                                        } else {
                                            None
                                        }
                                    }
                                    _ => None,
                                };
                                if let Some(bound) = bound {
                                    hi = hi.min(bound);
                                }
                            }
                        }
                    } else if same_ssa_value(cx, *scrut, p, 0) && default.block != b {
                        let case_vals: Vec<u128> = cases
                            .iter()
                            .filter(|c| c.target.block == b)
                            .map(|c| c.value)
                            .collect();
                        if let Some(&max_case) = case_vals.iter().max() {
                            hi = hi.min(max_case);
                        }
                    }
                }
            }
        }
        cur = cx.cfg().doms.idom[b];
    }
    Some(hi)
}

/// Inductive upper bound for an unsigned loop-header parameter `p` at `(pblk, pos)`:
/// if every entry edge satisfies `p <= entry_hi` and every backedge either preserves `p` or
/// steps `p + step` under a dominating guard `(p + k) </<= rhs` with `bound + max(k, step) <= max`,
/// then `p <= bound` holds inductively without wrap on every iteration.
#[expect(
    clippy::too_many_arguments,
    reason = "self-contained inductive loop-header upper-bound check mirroring opt/range stepped caps"
)]
fn witness_loop_param_upper_bound(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    pblk: RBlockId,
    p: ValueId,
    pos: usize,
    bits: u32,
    max: u128,
    depth: u8,
) -> Option<u128> {
    let preds = &cx.cfg().preds[pblk];
    let mut entry_hi: Option<u128> = None;
    let mut backedges: Vec<(RBlockId, ValueId)> = Vec::new();
    for &pr in preds {
        let is_back = cx.cfg().doms.dominates(pblk, pr);
        for (target, args) in cx.func.blocks[pr].term.edges() {
            if target != pblk {
                continue;
            }
            let arg = *args.get(pos)?;
            if is_back {
                backedges.push((pr, arg));
            } else {
                let ah = witness_upper_bound_at_depth(cx, arena_facts, pr, arg, depth + 1)?;
                entry_hi = Some(entry_hi.map_or(ah, |m| m.max(ah)));
            }
        }
    }
    let mut bound = entry_hi?;
    if backedges.is_empty() || bound >= max {
        return None;
    }

    let extract_step = |arg: ValueId| -> Option<u128> {
        let ap = cx.peel(arg);
        let (l, r, ty) = match cx.def_kind(ap) {
            Some(OpKind::Binary {
                op: BinaryOp::Add | BinaryOp::AddUnchecked,
                l,
                r,
                ty,
            }) => (*l, *r, *ty),
            Some(OpKind::Field {
                base,
                variant: None,
                field: 0,
            }) => match cx.def_kind(cx.peel(*base)) {
                Some(OpKind::Binary {
                    op: BinaryOp::AddWithOverflow,
                    l,
                    r,
                    ty,
                }) => (*l, *r, *ty),
                _ => return None,
            },
            _ => return None,
        };
        if cx.table.int_info(ty) != Some((false, bits)) {
            return None;
        }
        if same_ssa_value(cx, l, p, 0) {
            cx.const_unsigned(r)
        } else if same_ssa_value(cx, r, p, 0) {
            cx.const_unsigned(l)
        } else {
            None
        }
    };

    let mut req_headroom: u128 = 0;
    for (pr, arg) in backedges {
        if same_ssa_value(cx, arg, p, 0) {
            continue;
        }
        let step = extract_step(arg)?;
        let mut best: Option<(u128, u128)> = None;
        let mut try_rel = |lhs: ValueId, rhs: ValueId, strict: bool| {
            let (lbase, lk) = witness_peel_affine(cx, lhs);
            if !same_ssa_value(cx, lbase, p, 0) || lk < 0 {
                return;
            }
            let Ok(k) = u128::try_from(lk) else { return };
            if same_ssa_value(cx, rhs, p, 0) {
                return;
            }
            let Some(rhs_hi) = witness_upper_bound_at_depth(cx, arena_facts, pr, rhs, depth + 1)
            else {
                return;
            };
            let raw_b = if strict {
                let Some(v) = rhs_hi.checked_sub(1) else {
                    return;
                };
                v
            } else {
                rhs_hi
            };
            let Some(b_hi) = raw_b.checked_sub(k) else {
                return;
            };
            let Some(stepped_hi) = b_hi.checked_add(step).filter(|&s| s <= max) else {
                return;
            };
            let headroom = k.max(step);
            if best.is_none_or(|(cur_hi, _)| stepped_hi < cur_hi) {
                best = Some((stepped_hi, headroom));
            }
        };

        let mut cur = Some(pr);
        while let Some(b) = cur {
            if b.0 != 0 {
                if let [pred] = cx.cfg().preds[b].as_slice() {
                    if let RTerm::Switch { scrut, .. } = &cx.func.blocks[*pred].term {
                        let pols = cx.established_polarities(b, *scrut);
                        if let Some(OpKind::Binary { op: bop, l, r, ty }) =
                            cx.def_kind(cx.peel(*scrut))
                        {
                            if cx.table.int_info(*ty) == Some((false, bits)) {
                                for pol in pols {
                                    let GuardPolarity::Bool(expected) = pol else {
                                        continue;
                                    };
                                    match (expected, bop) {
                                        (true, BinaryOp::Lt) | (false, BinaryOp::Ge) => {
                                            try_rel(*l, *r, true);
                                        }
                                        (true, BinaryOp::Gt) | (false, BinaryOp::Le) => {
                                            try_rel(*r, *l, true);
                                        }
                                        (true, BinaryOp::Le) | (false, BinaryOp::Gt) => {
                                            try_rel(*l, *r, false);
                                        }
                                        (true, BinaryOp::Ge) | (false, BinaryOp::Lt) => {
                                            try_rel(*r, *l, false);
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                    }
                }
            }
            cur = cx.cfg().doms.idom[b];
        }
        let (stepped_hi, headroom) = best?;
        bound = bound.max(stepped_hi);
        req_headroom = req_headroom.max(headroom);
    }

    bound.checked_add(req_headroom).filter(|&s| s <= max)?;
    Some(bound)
}

struct DominatingBoundsSite {
    block: RBlockId,
    index: ValueId,
    length: ValueId,
    guard: GuardSite,
    offset_index: u128,
    offset_fact: u128,
    strict: bool,
}

fn check_bounds_dominating(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    site: DominatingBoundsSite,
) -> Result<(), WitnessFailure> {
    let DominatingBoundsSite {
        block,
        index,
        length,
        guard,
        offset_index,
        offset_fact,
        strict,
    } = site;
    let implied = if strict {
        offset_index <= offset_fact
    } else {
        offset_index < offset_fact
    };
    if !implied {
        return Err(WitnessFailure::BoundsInvalid(
            "dominating offset does not imply assert offset",
        ));
    }
    let polarities = cx.check_dominating_guard("dominating fact", guard, block)?;
    let req = |ok: bool, detail| {
        ok.then_some(()).ok_or(WitnessFailure::GuardInvalid {
            role: "dominating fact",
            guard,
            detail,
        })
    };
    if let Some(OpKind::Binary { op, l, r, ty }) = cx.def_kind(cx.peel(guard.cond)) {
        req(
            matches!(cx.table.int_info(*ty), Some((false, _))),
            "guard comparison is not unsigned",
        )?;
        let mut directed_pairs: Vec<(ValueId, ValueId)> = Vec::new();
        for &pol in &polarities {
            match (pol, strict, op) {
                (GuardPolarity::Bool(true), true, BinaryOp::Lt)
                | (GuardPolarity::Bool(false), true, BinaryOp::Ge) => {
                    directed_pairs.push((*l, *r));
                }
                (GuardPolarity::Bool(true), true, BinaryOp::Gt)
                | (GuardPolarity::Bool(false), true, BinaryOp::Le) => {
                    directed_pairs.push((*r, *l));
                }
                (GuardPolarity::Bool(true), false, BinaryOp::Le)
                | (GuardPolarity::Bool(false), false, BinaryOp::Gt) => {
                    directed_pairs.push((*l, *r));
                }
                (GuardPolarity::Bool(true), false, BinaryOp::Ge)
                | (GuardPolarity::Bool(false), false, BinaryOp::Lt) => {
                    directed_pairs.push((*r, *l));
                }
                (GuardPolarity::Bool(true), false, BinaryOp::Eq)
                | (GuardPolarity::Bool(false), false, BinaryOp::Ne) => {
                    directed_pairs.push((*l, *r));
                    directed_pairs.push((*r, *l));
                }
                _ => {}
            }
        }
        req(
            !directed_pairs.is_empty(),
            "guard comparison polarity does not imply claimed relation",
        )?;

        let (idx_base, idx_k) = witness_peel_affine(cx, index);
        let idx_const = cx.const_unsigned(index);
        let operands_match = directed_pairs.iter().any(|&(fact_x, fact_y)| {
            if !same_length_value(cx, arena_facts, fact_y, length) {
                return false;
            }
            let (fact_base, fact_k) = witness_peel_affine(cx, fact_x);
            if same_ssa_value(cx, idx_base, fact_base, 0) {
                let oi = i128::try_from(offset_index).ok();
                let of = i128::try_from(offset_fact).ok();
                if let (Some(oi), Some(of)) = (oi, of) {
                    if idx_k.checked_add(of) == fact_k.checked_add(oi) {
                        return true;
                    }
                }
            }
            // Interval-bridged symbolic bound: `index <= offset_index` and `offset_fact <= fact_x`.
            if idx_const.is_some_and(|ci| ci > offset_index) {
                return false;
            }
            if cx.const_unsigned(fact_x).is_some_and(|cf| cf < offset_fact) {
                return false;
            }
            let idx_hi_ok = witness_upper_bound_at(cx, arena_facts, block, index)
                .is_some_and(|hi| hi <= offset_index);
            let fact_lo_ok = offset_fact == 0
                || cx
                    .const_unsigned(fact_x)
                    .is_some_and(|cf| cf >= offset_fact)
                || (fact_k >= 0 && u128::try_from(fact_k).is_ok_and(|k| k >= offset_fact));
            idx_hi_ok && fact_lo_ok
        });
        req(
            operands_match,
            "guard operands and direction do not establish index < length",
        )
    } else {
        let only_default = polarities.iter().all(|&p| p == GuardPolarity::IntDefault);
        let only_int_case = polarities.iter().all(|&p| p == GuardPolarity::IntCase);
        req(
            !only_default && !(strict && only_int_case),
            "switch arm does not establish relation",
        )?;
        let matches_len = same_length_value(cx, arena_facts, guard.cond, length);
        let idx_hi_ok = !cx.const_unsigned(index).is_some_and(|ci| ci > offset_index)
            && witness_upper_bound_at(cx, arena_facts, block, index)
                .is_some_and(|hi| hi <= offset_index);
        req(
            matches_len && idx_hi_ok,
            "switch guard scrutinee does not establish length bound for index",
        )
    }
}

fn guard_directed_pairs(
    cx: &WitnessCheckCx<'_>,
    role: &'static str,
    guard: GuardSite,
    block: RBlockId,
    strict: bool,
) -> Result<Vec<(ValueId, ValueId)>, WitnessFailure> {
    let polarities = cx.check_dominating_guard(role, guard, block)?;
    let Some(OpKind::Binary { op, l, r, ty }) = cx.def_kind(cx.peel(guard.cond)) else {
        return Err(WitnessFailure::GuardInvalid {
            role,
            guard,
            detail: "chain guard is not an unsigned comparison",
        });
    };
    if !matches!(cx.table.int_info(*ty), Some((false, _))) {
        return Err(WitnessFailure::GuardInvalid {
            role,
            guard,
            detail: "chain guard comparison is not unsigned",
        });
    }
    let mut pairs = Vec::new();
    for &pol in &polarities {
        match (pol, op) {
            (GuardPolarity::Bool(true), BinaryOp::Lt)
            | (GuardPolarity::Bool(false), BinaryOp::Ge) => {
                // `l < r` implies both strict (`<`) and non-strict (`<=`).
                pairs.push((*l, *r));
            }
            (GuardPolarity::Bool(true), BinaryOp::Gt)
            | (GuardPolarity::Bool(false), BinaryOp::Le) => {
                pairs.push((*r, *l));
            }
            (GuardPolarity::Bool(true), BinaryOp::Le)
            | (GuardPolarity::Bool(false), BinaryOp::Gt)
                if !strict =>
            {
                pairs.push((*l, *r));
            }
            (GuardPolarity::Bool(true), BinaryOp::Ge)
            | (GuardPolarity::Bool(false), BinaryOp::Lt)
                if !strict =>
            {
                pairs.push((*r, *l));
            }
            (GuardPolarity::Bool(true), BinaryOp::Eq)
            | (GuardPolarity::Bool(false), BinaryOp::Ne)
                if !strict =>
            {
                pairs.push((*l, *r));
                pairs.push((*r, *l));
            }
            _ => {}
        }
    }
    if pairs.is_empty() {
        return Err(WitnessFailure::GuardInvalid {
            role,
            guard,
            detail: "chain guard polarity does not imply claimed relation",
        });
    }
    Ok(pairs)
}

fn affine_le_match(cx: &WitnessCheckCx<'_>, cur: ValueId, lhs: ValueId) -> bool {
    affine_le_match_shifted(cx, cur, 0, lhs)
}

fn affine_le_match_shifted(
    cx: &WitnessCheckCx<'_>,
    cur: ValueId,
    cur_add: u128,
    lhs: ValueId,
) -> bool {
    if cur_add == 0 && same_ssa_value(cx, cur, lhs, 0) {
        return true;
    }
    let Ok(add_i) = i128::try_from(cur_add) else {
        return false;
    };
    let (cur_base, cur_k) = witness_peel_affine(cx, cur);
    let Some(shifted_k) = cur_k.checked_add(add_i) else {
        return false;
    };
    let (lhs_base, lhs_k) = witness_peel_affine(cx, lhs);
    same_ssa_value(cx, cur_base, lhs_base, 0) && shifted_k <= lhs_k
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared relational guard verification helper for BoundsFact::Chain steps"
)]
fn guard_proves_rel(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    role: &'static str,
    guard: GuardSite,
    block: RBlockId,
    lhs: ValueId,
    rhs: ValueId,
    strict: bool,
) -> Result<(), WitnessFailure> {
    let pairs = guard_directed_pairs(cx, role, guard, block, strict)?;
    let matched = pairs.iter().any(|&(fx, fy)| {
        affine_le_match(cx, lhs, fx)
            && (same_ssa_value(cx, fy, rhs, 0) || same_length_value(cx, arena_facts, fy, rhs))
    });
    matched.then_some(()).ok_or(WitnessFailure::GuardInvalid {
        role,
        guard,
        detail: "chain guard operands do not match claimed relation",
    })
}

fn check_min_param_step(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    block: RBlockId,
    lhs: ValueId,
    rhs: ValueId,
    other_guard: GuardSite,
) -> Result<(), WitnessFailure> {
    let req = |ok: bool, msg| ok.then_some(()).ok_or(WitnessFailure::BoundsInvalid(msg));
    let p_lhs = cx.peel(lhs);
    let Some((blk, pos)) = cx.def_use().param_site(p_lhs).filter(|(b, _)| b.0 != 0) else {
        return Err(WitnessFailure::BoundsInvalid(
            "MinParam lhs is not a non-entry block parameter",
        ));
    };
    req(
        cx.cfg().doms.dominates(blk, block),
        "MinParam block does not dominate bounds site",
    )?;
    let mut incoming: Vec<(RBlockId, ValueId)> = Vec::new();
    for &pred in &cx.cfg().preds[blk] {
        for (target, args) in cx.func.blocks[pred].term.edges() {
            if target == blk {
                let Some(&arg) = args.get(pos) else {
                    return Err(WitnessFailure::BoundsInvalid("MinParam missing edge arg"));
                };
                incoming.push((pred, arg));
            }
        }
    }
    req(
        incoming.len() == 2,
        "MinParam merge block must have exactly 2 incoming edges",
    )?;
    // Single-predecessor 2-way `Switch` diamond passing `(a_case, a_def)` directly to `blk`.
    if incoming[0].0 == incoming[1].0 {
        let pred = incoming[0].0;
        req(
            cx.cfg().preds[blk].as_slice() == [pred] && other_guard.block == blk,
            "single-pred MinParam guard must target the merge block",
        )?;
        let RTerm::Switch {
            scrut,
            scrut_ty,
            cases,
            default,
        } = &cx.func.blocks[pred].term
        else {
            return Err(WitnessFailure::BoundsInvalid(
                "single-pred MinParam predecessor is not a Switch",
            ));
        };
        let is_bool = matches!(
            cx.table.get(cx.table.peeled(*scrut_ty)).map(|d| &d.kind),
            Some(TypeKind::Bool)
        );
        req(
            cases.len() == 1
                && cases[0].target.block == blk
                && default.block == blk
                && (cases[0].value == 0 || (cases[0].value == 1 && is_bool))
                && same_ssa_value(cx, other_guard.cond, *scrut, 0),
            "single-pred MinParam Switch shape or guard cond mismatch",
        )?;
        let Some(OpKind::Binary { op, l, r, ty }) = cx.def_kind(cx.peel(*scrut)) else {
            return Err(WitnessFailure::BoundsInvalid(
                "single-pred MinParam scrutinee is not an unsigned comparison",
            ));
        };
        req(
            matches!(cx.table.int_info(*ty), Some((false, _))),
            "single-pred MinParam comparison is not unsigned",
        )?;
        let edge_le_pair = |positive: bool| -> Option<(ValueId, ValueId)> {
            match (*op, positive) {
                (BinaryOp::Lt | BinaryOp::Le, true) | (BinaryOp::Gt | BinaryOp::Ge, false) => {
                    Some((*l, *r))
                }
                (BinaryOp::Gt | BinaryOp::Ge, true) | (BinaryOp::Lt | BinaryOp::Le, false) => {
                    Some((*r, *l))
                }
                _ => None,
            }
        };
        let case_pos = cases[0].value == 1;
        let (Some(case_rel), Some(def_rel)) = (edge_le_pair(case_pos), edge_le_pair(!case_pos))
        else {
            return Err(WitnessFailure::BoundsInvalid(
                "single-pred MinParam comparison is not an ordering",
            ));
        };
        let (Some(&a_case), Some(&a_def)) = (cases[0].target.args.get(pos), default.args.get(pos))
        else {
            return Err(WitnessFailure::BoundsInvalid("MinParam missing edge arg"));
        };
        let ok = (same_ssa_value(cx, a_case, rhs, 0)
            && affine_le_match(cx, a_def, def_rel.0)
            && (same_ssa_value(cx, def_rel.1, rhs, 0)
                || same_length_value(cx, arena_facts, def_rel.1, rhs)))
            || (same_ssa_value(cx, a_def, rhs, 0)
                && affine_le_match(cx, a_case, case_rel.0)
                && (same_ssa_value(cx, case_rel.1, rhs, 0)
                    || same_length_value(cx, arena_facts, case_rel.1, rhs)));
        return req(
            ok,
            "single-pred MinParam Switch does not establish other_arg <= rhs",
        );
    }
    let (other_pred, other_arg) = if same_ssa_value(cx, incoming[0].1, rhs, 0) {
        incoming[1]
    } else if same_ssa_value(cx, incoming[1].1, rhs, 0) {
        incoming[0]
    } else {
        return Err(WitnessFailure::BoundsInvalid(
            "MinParam rhs does not match either incoming argument",
        ));
    };
    if other_guard.block == blk {
        // One-sided `if` clamp diamond: `other_pred` ends in a `Switch` whose single edge to `blk`
        // directly establishes `other_arg <= rhs`.
        if let RTerm::Switch {
            scrut,
            scrut_ty,
            cases,
            default,
        } = &cx.func.blocks[other_pred].term
        {
            if same_ssa_value(cx, other_guard.cond, *scrut, 0) {
                let mut only_edge: Option<Option<u128>> = None;
                let mut many = false;
                for c in cases {
                    if c.target.block == blk {
                        if only_edge.is_some() {
                            many = true;
                            break;
                        }
                        only_edge = Some(Some(c.value));
                    }
                }
                if !many && default.block == blk {
                    if only_edge.is_some() {
                        many = true;
                    } else {
                        only_edge = Some(None);
                    }
                }
                let is_bool = matches!(
                    cx.table.get(cx.table.peeled(*scrut_ty)).map(|d| &d.kind),
                    Some(TypeKind::Bool)
                );
                let positive = match (!many).then_some(only_edge).flatten() {
                    Some(Some(0)) => Some(false),
                    Some(Some(1)) => Some(true),
                    Some(None) if cases.iter().all(|c| c.value == 0) => Some(true),
                    Some(None)
                        if is_bool && !cases.is_empty() && cases.iter().all(|c| c.value == 1) =>
                    {
                        Some(false)
                    }
                    _ => None,
                };
                if let (Some(pos), Some(OpKind::Binary { op, l, r, ty })) =
                    (positive, cx.def_kind(cx.peel(*scrut)))
                {
                    if matches!(cx.table.int_info(*ty), Some((false, _))) {
                        let pair = match (*op, pos) {
                            (BinaryOp::Lt | BinaryOp::Le, true)
                            | (BinaryOp::Gt | BinaryOp::Ge, false) => Some((*l, *r)),
                            (BinaryOp::Gt | BinaryOp::Ge, true)
                            | (BinaryOp::Lt | BinaryOp::Le, false) => Some((*r, *l)),
                            _ => None,
                        };
                        if let Some((fx, fy)) = pair {
                            if affine_le_match(cx, other_arg, fx)
                                && (same_ssa_value(cx, fy, rhs, 0)
                                    || same_length_value(cx, arena_facts, fy, rhs))
                            {
                                return Ok(());
                            }
                        }
                    }
                }
            }
        }
    }
    guard_proves_rel(
        cx,
        arena_facts,
        "min param",
        other_guard,
        other_pred,
        other_arg,
        rhs,
        false,
    )
}

fn check_min_intrinsic_step(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    lhs: ValueId,
    rhs: ValueId,
) -> Result<(), WitnessFailure> {
    let req = |ok: bool, msg| ok.then_some(()).ok_or(WitnessFailure::BoundsInvalid(msg));
    let p_lhs = cx.peel(lhs);
    let Some(OpKind::Intrinsic { name, args, .. }) = cx.def_kind(p_lhs) else {
        return Err(WitnessFailure::BoundsInvalid(
            "MinIntrinsic lhs is not an intrinsic op",
        ));
    };
    let is_min = cx
        .interns
        .and_then(|i| i.str(*name))
        .is_some_and(|n| n == "integer_min");
    req(
        is_min && args.len() == 2,
        "MinIntrinsic is not binary integer_min",
    )?;
    let bits = cx
        .unsigned_bits(p_lhs)
        .ok_or(WitnessFailure::BoundsInvalid(
            "MinIntrinsic result is not an unsigned integer",
        ))?;
    req(
        cx.unsigned_bits(args[0]) == Some(bits) && cx.unsigned_bits(args[1]) == Some(bits),
        "MinIntrinsic operand widths mismatch",
    )?;
    let matches_operand = |arg: ValueId| {
        same_ssa_value(cx, arg, rhs, 0) || same_length_value(cx, arena_facts, arg, rhs)
    };
    req(
        matches_operand(args[0]) || matches_operand(args[1]),
        "MinIntrinsic rhs does not match either operand",
    )
}

fn check_min_bridge(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    block: RBlockId,
    bridge: MinBridge,
    rhs: ValueId,
) -> Result<ValueId, WitnessFailure> {
    match bridge {
        MinBridge::Param { mid, guard } => {
            check_min_param_step(cx, arena_facts, block, mid, rhs, guard)?;
            Ok(mid)
        }
        MinBridge::Intrinsic { mid } => {
            check_min_intrinsic_step(cx, arena_facts, mid, rhs)?;
            Ok(mid)
        }
    }
}

fn extract_unsigned_add(
    cx: &WitnessCheckCx<'_>,
    val: ValueId,
) -> Option<(ValueId, ValueId, TypeId)> {
    match cx.def_kind(cx.peel(val)) {
        Some(OpKind::Binary {
            op: BinaryOp::Add | BinaryOp::AddUnchecked,
            l,
            r,
            ty,
        }) if matches!(cx.table.int_info(*ty), Some((false, _))) => Some((*l, *r, *ty)),
        Some(OpKind::Field {
            base: fb,
            variant: None,
            field: 0,
        }) => match cx.def_kind(cx.peel(*fb)) {
            Some(OpKind::Binary {
                op: BinaryOp::AddWithOverflow,
                l,
                r,
                ty,
            }) if matches!(cx.table.int_info(*ty), Some((false, _))) => Some((*l, *r, *ty)),
            _ => None,
        },
        _ => None,
    }
}

fn extract_unsigned_sub(
    cx: &WitnessCheckCx<'_>,
    val: ValueId,
) -> Option<(ValueId, ValueId, TypeId)> {
    match cx.def_kind(cx.peel(val)) {
        Some(OpKind::Binary {
            op: BinaryOp::Sub | BinaryOp::SubUnchecked,
            l,
            r,
            ty,
        }) if matches!(cx.table.int_info(*ty), Some((false, _))) => Some((*l, *r, *ty)),
        Some(OpKind::Field {
            base: fb,
            variant: None,
            field: 0,
        }) => match cx.def_kind(cx.peel(*fb)) {
            Some(OpKind::Binary {
                op: BinaryOp::SubWithOverflow,
                l,
                r,
                ty,
            }) if matches!(cx.table.int_info(*ty), Some((false, _))) => Some((*l, *r, *ty)),
            _ => None,
        },
        _ => None,
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "verifies all 6 ChainStep kinds sequentially against a shared cursor and pending AddSubMonotone offset"
)]
fn check_bounds_chain(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    block: RBlockId,
    index: ValueId,
    length: ValueId,
    steps: &[ChainStep],
) -> Result<(), WitnessFailure> {
    let req = |ok: bool, msg| ok.then_some(()).ok_or(WitnessFailure::BoundsInvalid(msg));
    req(
        !steps.is_empty() && steps.len() <= 6,
        "relational chain must have 1..=6 steps",
    )?;
    let mut cur = index;
    let mut cur_add: u128 = 0;
    let mut any_strict = false;
    for &step in steps {
        if cur_add > 0 && !matches!(step, ChainStep::Guard { .. }) {
            return Err(WitnessFailure::BoundsInvalid(
                "chain AddSubMonotone must be followed by a Guard step",
            ));
        }
        match step {
            ChainStep::Guard {
                guard,
                lhs,
                rhs,
                strict,
            } => {
                if (lhs.0 as usize) >= cx.func.values.len()
                    || (rhs.0 as usize) >= cx.func.values.len()
                {
                    return Err(WitnessFailure::OperandsOutOfRange);
                }
                req(
                    affine_le_match_shifted(cx, cur, cur_add, lhs),
                    "chain Guard step lhs does not connect to previous value",
                )?;
                if cur_add > 0 {
                    let (lhs_base, lhs_k) = witness_peel_affine(cx, lhs);
                    if let Ok(lhs_k_u) = u128::try_from(lhs_k) {
                        if let Some(bits) = cx.unsigned_bits(lhs_base) {
                            let nonwrap = width_max(bits).checked_sub(lhs_k_u).is_some_and(|lim| {
                                witness_upper_bound_at(cx, arena_facts, block, lhs_base)
                                    .is_some_and(|hi| hi <= lim)
                            });
                            req(nonwrap, "chain AddSubMonotone guard offset may wrap")?;
                        }
                    }
                }
                guard_proves_rel(
                    cx,
                    arena_facts,
                    "chain guard",
                    guard,
                    block,
                    lhs,
                    rhs,
                    strict,
                )?;
                cur = rhs;
                cur_add = 0;
                any_strict |= strict;
            }
            ChainStep::BitAndMask { lhs, mask } => {
                if (lhs.0 as usize) >= cx.func.values.len()
                    || (mask.0 as usize) >= cx.func.values.len()
                {
                    return Err(WitnessFailure::OperandsOutOfRange);
                }
                req(
                    same_ssa_value(cx, cur, lhs, 0),
                    "chain BitAndMask lhs does not connect to previous value",
                )?;
                let is_and = matches!(
                    cx.def_kind(cx.peel(lhs)),
                    Some(OpKind::Binary {
                        op: BinaryOp::BitAnd,
                        l,
                        r,
                        ty,
                    }) if matches!(cx.table.int_info(*ty), Some((false, _)))
                        && (same_ssa_value(cx, *l, mask, 0) || same_ssa_value(cx, *r, mask, 0))
                );
                req(is_and, "chain BitAndMask step is not an unsigned BitAnd")?;
                cur = mask;
            }
            ChainStep::MinParam {
                lhs,
                rhs,
                other_guard,
            } => {
                if (lhs.0 as usize) >= cx.func.values.len()
                    || (rhs.0 as usize) >= cx.func.values.len()
                {
                    return Err(WitnessFailure::OperandsOutOfRange);
                }
                req(
                    same_ssa_value(cx, cur, lhs, 0),
                    "chain MinParam lhs does not connect to previous value",
                )?;
                check_min_param_step(cx, arena_facts, block, lhs, rhs, other_guard)?;
                cur = rhs;
            }
            ChainStep::MinIntrinsic { lhs, rhs } => {
                if (lhs.0 as usize) >= cx.func.values.len()
                    || (rhs.0 as usize) >= cx.func.values.len()
                {
                    return Err(WitnessFailure::OperandsOutOfRange);
                }
                req(
                    same_ssa_value(cx, cur, lhs, 0),
                    "chain MinIntrinsic lhs does not connect to previous value",
                )?;
                check_min_intrinsic_step(cx, arena_facts, lhs, rhs)?;
                cur = rhs;
            }
            ChainStep::SubMonotone {
                lhs,
                minuend,
                sub_guard,
                bridge_min,
            } => {
                if (lhs.0 as usize) >= cx.func.values.len()
                    || (minuend.0 as usize) >= cx.func.values.len()
                {
                    return Err(WitnessFailure::OperandsOutOfRange);
                }
                req(
                    same_ssa_value(cx, cur, lhs, 0),
                    "chain SubMonotone lhs does not connect to previous value",
                )?;
                let Some(OpKind::Binary {
                    op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                    l,
                    r,
                    ty,
                }) = cx.def_kind(cx.peel(lhs))
                else {
                    return Err(WitnessFailure::BoundsInvalid(
                        "chain SubMonotone is not an unsigned subtraction",
                    ));
                };
                req(
                    matches!(cx.table.int_info(*ty), Some((false, _)))
                        && same_ssa_value(cx, *l, minuend, 0),
                    "chain SubMonotone minuend mismatch",
                )?;
                // `subtrahend <= base` where `base` is `minuend` or a non-wrapping addend of `minuend`.
                let mut valid_bases = vec![minuend];
                if let Some(OpKind::Binary {
                    op: BinaryOp::Add | BinaryOp::AddUnchecked,
                    l: al,
                    r: ar,
                    ty: aty,
                }) = cx.def_kind(cx.peel(minuend))
                {
                    if matches!(cx.table.int_info(*aty), Some((false, _))) {
                        valid_bases.push(*al);
                        valid_bases.push(*ar);
                    }
                }
                let sub_ok = if let Some(bridge) = bridge_min {
                    let mid = match bridge {
                        MinBridge::Param { mid, .. } | MinBridge::Intrinsic { mid } => mid,
                    };
                    guard_proves_rel(
                        cx,
                        arena_facts,
                        "sub monotone",
                        sub_guard,
                        block,
                        *r,
                        mid,
                        false,
                    )
                    .is_ok()
                        && valid_bases.iter().any(|&base| {
                            check_min_bridge(cx, arena_facts, block, bridge, base).is_ok()
                        })
                } else {
                    valid_bases.iter().any(|&base| {
                        guard_proves_rel(
                            cx,
                            arena_facts,
                            "sub monotone",
                            sub_guard,
                            block,
                            *r,
                            base,
                            false,
                        )
                        .is_ok()
                    })
                };
                req(
                    sub_ok,
                    "chain SubMonotone could not certify subtrahend <= minuend",
                )?;
                cur = minuend;
            }
            ChainStep::AddSubMonotone {
                lhs,
                base,
                offset,
                sub_guard,
                bridge_min,
            } => {
                if (lhs.0 as usize) >= cx.func.values.len()
                    || (base.0 as usize) >= cx.func.values.len()
                {
                    return Err(WitnessFailure::OperandsOutOfRange);
                }
                req(offset > 0, "chain AddSubMonotone requires nonzero offset")?;
                req(
                    same_ssa_value(cx, cur, lhs, 0),
                    "chain AddSubMonotone lhs does not connect to previous value",
                )?;
                let (add_l, add_r, add_ty) = match cx.def_kind(cx.peel(lhs)) {
                    Some(OpKind::Binary {
                        op: BinaryOp::Add | BinaryOp::AddUnchecked,
                        l,
                        r,
                        ty,
                    }) => (*l, *r, *ty),
                    Some(OpKind::Field {
                        base: fb,
                        variant: None,
                        field: 0,
                    }) => match cx.def_kind(cx.peel(*fb)) {
                        Some(OpKind::Binary {
                            op: BinaryOp::AddWithOverflow,
                            l,
                            r,
                            ty,
                        }) => (*l, *r, *ty),
                        _ => {
                            return Err(WitnessFailure::BoundsInvalid(
                                "chain AddSubMonotone lhs is not an unsigned addition",
                            ));
                        }
                    },
                    _ => {
                        return Err(WitnessFailure::BoundsInvalid(
                            "chain AddSubMonotone lhs is not an unsigned addition",
                        ));
                    }
                };
                let Some((false, bits)) = cx.table.int_info(add_ty) else {
                    return Err(WitnessFailure::BoundsInvalid(
                        "chain AddSubMonotone addition is not unsigned",
                    ));
                };
                let sub_val = if cx.const_unsigned(add_r) == Some(offset) {
                    add_l
                } else if cx.const_unsigned(add_l) == Some(offset) {
                    add_r
                } else {
                    return Err(WitnessFailure::BoundsInvalid(
                        "chain AddSubMonotone offset does not match addition operand",
                    ));
                };
                let (sub_l, sub_r, sub_ty) = match cx.def_kind(cx.peel(sub_val)) {
                    Some(OpKind::Binary {
                        op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                        l,
                        r,
                        ty,
                    }) => (*l, *r, *ty),
                    Some(OpKind::Field {
                        base: fb,
                        variant: None,
                        field: 0,
                    }) => match cx.def_kind(cx.peel(*fb)) {
                        Some(OpKind::Binary {
                            op: BinaryOp::SubWithOverflow,
                            l,
                            r,
                            ty,
                        }) => (*l, *r, *ty),
                        _ => {
                            return Err(WitnessFailure::BoundsInvalid(
                                "chain AddSubMonotone inner operand is not an unsigned subtraction",
                            ));
                        }
                    },
                    _ => {
                        return Err(WitnessFailure::BoundsInvalid(
                            "chain AddSubMonotone inner operand is not an unsigned subtraction",
                        ));
                    }
                };
                req(
                    cx.table.int_info(sub_ty) == Some((false, bits))
                        && same_ssa_value(cx, sub_l, base, 0),
                    "chain AddSubMonotone base mismatch",
                )?;
                let nonwrap = width_max(bits).checked_sub(offset).is_some_and(|lim| {
                    witness_upper_bound_at(cx, arena_facts, block, base).is_some_and(|hi| hi <= lim)
                });
                req(
                    nonwrap,
                    "chain AddSubMonotone base + offset is not certified non-wrapping",
                )?;
                let sub_ok = if let Some(bridge) = bridge_min {
                    let mid = match bridge {
                        MinBridge::Param { mid, .. } | MinBridge::Intrinsic { mid } => mid,
                    };
                    guard_proves_rel(
                        cx,
                        arena_facts,
                        "add-sub monotone",
                        sub_guard,
                        block,
                        sub_r,
                        mid,
                        false,
                    )
                    .is_ok()
                        && check_min_bridge(cx, arena_facts, block, bridge, base).is_ok()
                } else {
                    guard_proves_rel(
                        cx,
                        arena_facts,
                        "add-sub monotone",
                        sub_guard,
                        block,
                        sub_r,
                        base,
                        false,
                    )
                    .is_ok()
                };
                req(
                    sub_ok,
                    "chain AddSubMonotone could not certify subtrahend <= base",
                )?;
                cur = base;
                cur_add = offset;
            }
            ChainStep::SumCancel {
                lhs,
                base,
                base_rel,
                x,
                diff,
                rhs,
                x_guard,
                x_strict,
                base_guard,
                base_bridge_min,
                bridge_min,
            } => {
                if [lhs, base, x, diff, rhs]
                    .iter()
                    .any(|v| (v.0 as usize) >= cx.func.values.len())
                {
                    return Err(WitnessFailure::OperandsOutOfRange);
                }
                req(
                    same_ssa_value(cx, cur, lhs, 0),
                    "chain SumCancel lhs does not connect to previous value",
                )?;
                let Some((add_l, add_r, add_ty)) = extract_unsigned_add(cx, lhs) else {
                    return Err(WitnessFailure::BoundsInvalid(
                        "chain SumCancel lhs is not base + x",
                    ));
                };
                let add_ok = (same_ssa_value(cx, add_l, base, 0)
                    && same_ssa_value(cx, add_r, x, 0))
                    || (same_ssa_value(cx, add_r, base, 0) && same_ssa_value(cx, add_l, x, 0));
                req(add_ok, "chain SumCancel lhs is not base + x")?;
                let sub_base = match base_rel {
                    SumBaseRel::Same => base,
                    SumBaseRel::LeGuard { sub_base, guard } => {
                        if (sub_base.0 as usize) >= cx.func.values.len() {
                            return Err(WitnessFailure::OperandsOutOfRange);
                        }
                        guard_proves_rel(
                            cx,
                            arena_facts,
                            "sum cancel base<=sub_base",
                            guard,
                            block,
                            base,
                            sub_base,
                            false,
                        )?;
                        sub_base
                    }
                    SumBaseRel::SubMonotone {
                        sub_base,
                        dist_guard,
                    } => {
                        if (sub_base.0 as usize) >= cx.func.values.len() {
                            return Err(WitnessFailure::OperandsOutOfRange);
                        }
                        let Some((bl, br, bty)) = extract_unsigned_sub(cx, base) else {
                            return Err(WitnessFailure::BoundsInvalid(
                                "chain SumCancel SubMonotone base is not unsigned subtraction",
                            ));
                        };
                        req(
                            cx.table.int_info(bty) == cx.table.int_info(add_ty)
                                && same_ssa_value(cx, bl, sub_base, 0),
                            "chain SumCancel SubMonotone minuend mismatch",
                        )?;
                        guard_proves_rel(
                            cx,
                            arena_facts,
                            "sum cancel dist<=sub_base",
                            dist_guard,
                            block,
                            br,
                            sub_base,
                            false,
                        )?;
                        sub_base
                    }
                };
                let Some((sub_l, sub_r, sub_ty)) = extract_unsigned_sub(cx, diff) else {
                    return Err(WitnessFailure::BoundsInvalid(
                        "chain SumCancel diff is not rhs - base",
                    ));
                };
                let diff_ok = cx.table.int_info(sub_ty) == cx.table.int_info(add_ty)
                    && same_ssa_value(cx, sub_l, rhs, 0)
                    && same_ssa_value(cx, sub_r, sub_base, 0);
                req(diff_ok, "chain SumCancel diff is not rhs - base")?;
                if let Some(bbridge) = base_bridge_min {
                    let mid = check_min_bridge(cx, arena_facts, block, bbridge, rhs)?;
                    guard_proves_rel(
                        cx,
                        arena_facts,
                        "sum cancel base",
                        base_guard,
                        block,
                        sub_base,
                        mid,
                        false,
                    )?;
                } else {
                    guard_proves_rel(
                        cx,
                        arena_facts,
                        "sum cancel base",
                        base_guard,
                        block,
                        sub_base,
                        rhs,
                        false,
                    )?;
                }
                if let Some(bridge) = bridge_min {
                    let mid = check_min_bridge(cx, arena_facts, block, bridge, diff)?;
                    guard_proves_rel(
                        cx,
                        arena_facts,
                        "sum cancel x",
                        x_guard,
                        block,
                        x,
                        mid,
                        x_strict,
                    )?;
                } else {
                    guard_proves_rel(
                        cx,
                        arena_facts,
                        "sum cancel x",
                        x_guard,
                        block,
                        x,
                        diff,
                        x_strict,
                    )?;
                }
                cur = rhs;
                any_strict |= x_strict;
            }
        }
    }
    req(
        cur_add == 0,
        "relational chain ended with unconsumed AddSubMonotone offset",
    )?;
    req(any_strict, "relational chain has no strict inequality step")?;
    req(
        same_length_value(cx, arena_facts, cur, length),
        "relational chain endpoint does not match assert length",
    )
}

fn check_hash_capacity_check_elided(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    block: RBlockId,
    cap: ValueId,
    cap_hi: u128,
) -> Result<(), WitnessFailure> {
    const HASH_MAX_ITEMS_32: u128 = 0x2fff_ffff;
    let req = |ok: bool, msg| {
        ok.then_some(())
            .ok_or(WitnessFailure::HashCapacityCheck(msg))
    };
    if cx.func.blocks.get(block).is_none() {
        return Err(WitnessFailure::MissingBlock(block));
    }
    if (cap.0 as usize) >= cx.func.values.len() {
        return Err(WitnessFailure::OperandsOutOfRange);
    }
    let Some(bits) = cx.unsigned_bits(cap) else {
        return Err(WitnessFailure::HashCapacityCheck(
            "capacity operand is not an unsigned integer",
        ));
    };
    req(
        cap_hi <= HASH_MAX_ITEMS_32 && cap_hi <= width_max(bits),
        "claimed capacity upper bound exceeds 0x2fff_ffff or integer width",
    )?;
    req(
        !cx.const_unsigned(cap).is_some_and(|c| c > cap_hi),
        "constant capacity exceeds claimed cap_hi",
    )?;
    if cx
        .def_use()
        .param_site(cx.peel(cap))
        .is_some_and(|(b, _)| b.0 == 0)
    {
        req(
            witness_upper_bound_at(cx, arena_facts, block, cap)
                .is_some_and(|hi| hi <= HASH_MAX_ITEMS_32),
            "unconstrained entry parameter capacity is not proven <= 0x2fff_ffff",
        )?;
    }
    Ok(())
}

fn check_bounds_arena(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    block: RBlockId,
    elem_def: DefinitionId,
    sentinel: Option<SentinelGuard>,
    source: ArenaIndexSource,
) -> Result<(), WitnessFailure> {
    let facts = arena_facts.ok_or(WitnessFailure::BoundsInvalid(
        "MonotoneArena witness requires whole-program arena facts",
    ))?;
    if let Some(SentinelGuard { guard, .. }) = sentinel {
        cx.check_dominating_guard("arena sentinel", guard, block)?;
    }
    let sentinel_val = sentinel.map(|g| g.value);
    let ok =
        match source {
            ArenaIndexSource::Field(f) => facts.arenas.get(&elem_def).is_some_and(|inv| match inv
                .fields
                .get(&f)
            {
                Some(ArenaFieldKind::AlwaysValid) => true,
                Some(ArenaFieldKind::ValidOrSentinel { sentinel: s }) => sentinel_val == Some(*s),
                _ => false,
            }),
            ArenaIndexSource::VecField(f) => facts.arenas.get(&elem_def).is_some_and(|inv| {
                matches!(inv.fields.get(&f), Some(ArenaFieldKind::VecOfValidIndices))
            }),
            ArenaIndexSource::Param { idx_param } => facts
                .param_arena_indices
                .get(&cx.func.item)
                .is_some_and(|list| {
                    list.iter().any(|p| {
                        p.idx_param == idx_param
                            && p.elem_def == elem_def
                            && (p.sentinel.is_none() || p.sentinel == sentinel_val)
                    })
                }),
            ArenaIndexSource::CallReturn { callee } => {
                facts.return_arena_index.get(&callee).is_some_and(|ret| {
                    ret.elem_def == elem_def
                        && (ret.sentinel.is_none() || ret.sentinel == sentinel_val)
                })
            }
            ArenaIndexSource::ReturnVecElem { callee } => {
                facts.return_vec_elem_bound.contains_key(&callee)
            }
            ArenaIndexSource::BlockParam { param } => {
                facts.arenas.contains_key(&elem_def)
                    && cx
                        .def_use()
                        .param_site(param)
                        .is_some_and(|(b, _)| b.0 != 0)
            }
        };
    ok.then_some(()).ok_or(WitnessFailure::BoundsInvalid(
        "MonotoneArena fact is not certified",
    ))
}

fn check_bounds_local_vec(
    cx: &WitnessCheckCx<'_>,
    block: RBlockId,
    vec_root: LocalVecRoot,
    load_val: ValueId,
    sub_offset: SubOffset,
) -> Result<(), WitnessFailure> {
    let req = |ok: bool, msg| ok.then_some(()).ok_or(WitnessFailure::BoundsInvalid(msg));
    let root_ty = match vec_root {
        LocalVecRoot::Cell(cell) => cx.func.cells.get(cell).map(|c| c.ty),
        LocalVecRoot::Value(val) => cx.func.values.get(val).map(|v| v.ty),
    }
    .ok_or(WitnessFailure::BoundsInvalid("local vec root is missing"))?;
    req(
        is_global_vec_ty(cx.table, root_ty),
        "local vec root is not Vec<T, Global>",
    )?;
    let has_raw_view = cx.func.blocks.iter().any(|b| {
        b.all_ops().any(|op| match (&op.kind, vec_root) {
            (
                OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                },
                LocalVecRoot::Cell(rc),
            ) => *c == rc,
            (
                OpKind::RawView {
                    root: Root::Value(v),
                    ..
                },
                LocalVecRoot::Value(rv),
            ) => *v == rv,
            _ => false,
        })
    });
    req(!has_raw_view, "local vec root escapes via RawView")?;
    req(
        (load_val.0 as usize) < cx.func.values.len()
            && matches!(cx.def_kind(cx.peel(load_val)), Some(OpKind::Deref(_))),
        "local vec load_val is missing or not a Deref",
    )?;
    if let SubOffset::Guarded { guard, .. } = sub_offset {
        cx.check_dominating_guard("local vec sub-offset", guard, block)?;
    }
    Ok(())
}

/// Checks algebraic polarity and operand validity for [`AnchoredWitness::AlignedPrefix`].
fn check_aligned_prefix(
    cx: &WitnessCheckCx<'_>,
    left: ValueId,
    right: ValueId,
    op: CmpOp,
    result: bool,
) -> Result<(), WitnessFailure> {
    let req = |ok: bool, msg| ok.then_some(()).ok_or(WitnessFailure::AlignedPrefix(msg));
    let (Some(lb), Some(rb)) = (cx.unsigned_bits(left), cx.unsigned_bits(right)) else {
        return Err(WitnessFailure::AlignedPrefix(
            "operands are not unsigned integers",
        ));
    };
    req(lb == rb, "operand widths differ")?;
    let expected = match op {
        CmpOp::Le | CmpOp::Ge => true,
        CmpOp::Lt | CmpOp::Gt => false,
        CmpOp::Eq | CmpOp::Ne => {
            return Err(WitnessFailure::AlignedPrefix("unsupported comparison op"))
        }
    };
    req(expected == result, "polarity mismatch")?;
    for side in [left, right] {
        if let Some(OpKind::Binary {
            op: BinaryOp::Sub | BinaryOp::SubUnchecked,
            r,
            ..
        }) = cx.def_kind(cx.peel(side))
        {
            if let Some(OpKind::Binary {
                op: BinaryOp::Rem,
                r: div,
                ..
            }) = cx.def_kind(cx.peel(*r))
            {
                req(
                    cx.const_unsigned(*div) != Some(0),
                    "remainder divisor is zero",
                )?;
            }
        }
    }
    Ok(())
}

/// Structural verification for [`AnchoredWitness::SliceCursorLoop`].
fn check_slice_cursor_loop(
    cx: &WitnessCheckCx<'_>,
    witness: &AnchoredWitness,
) -> Result<(), WitnessFailure> {
    let &AnchoredWitness::SliceCursorLoop {
        preheader,
        header,
        direct,
        body,
        exit,
        source,
        len,
        bound_len,
        cursor,
        body_cursor,
        next,
    } = witness
    else {
        unreachable!("called only for SliceCursorLoop");
    };
    let (func, table) = (cx.func, cx.table);
    let req = |ok: bool, msg| {
        ok.then_some(())
            .ok_or(WitnessFailure::SliceCursorInvalid(msg))
    };
    for blk in [preheader, header, direct, body, exit] {
        if func.blocks.get(blk).is_none() {
            return Err(WitnessFailure::MissingBlock(blk));
        }
    }
    if [source, len, bound_len, cursor, body_cursor, next]
        .iter()
        .any(|v| (v.0 as usize) >= func.values.len())
    {
        return Err(WitnessFailure::OperandsOutOfRange);
    }
    let doms = &cx.cfg().doms;
    req(
        doms.dominates(preheader, header) && doms.dominates(header, direct),
        "dominance violated",
    )?;
    let src_def = &func.values[source];
    let src_mut = match table.get(src_def.ty).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, mutable })
            if src_def.carrier == Carrier::Baseline
                && matches!(
                    table.get(*pointee).map(|d| &d.kind),
                    Some(TypeKind::Slice(elem))
                        if table
                            .get(table.peeled(*elem))
                            .is_some_and(|d| d.layout.is_sized() && !d.layout.is_zst())
                ) =>
        {
            *mutable
        }
        _ => {
            return Err(WitnessFailure::SliceCursorInvalid(
                "source is not a non-ZST slice reference",
            ))
        }
    };
    let (h_blk, cursor_pos) =
        cx.def_use()
            .param_site(cursor)
            .ok_or(WitnessFailure::SliceCursorInvalid(
                "cursor is not a block parameter",
            ))?;
    req(
        h_blk == header && header.0 != 0,
        "cursor is not a non-entry header param",
    )?;
    let cursor_ty = func.values[cursor].ty;
    req(
        table.int_info(cursor_ty).is_some() && cx.unsigned_bits(len).is_some(),
        "non-integer cursor/len",
    )?;

    let incoming = Cfg::incoming_edges(func);
    let (mut saw_preheader, mut saw_backedge) = (false, false);
    for &(pred, args) in &incoming[header.0 as usize] {
        let &arg = args
            .get(cursor_pos)
            .ok_or(WitnessFailure::SliceCursorInvalid(
                "header edge missing cursor arg",
            ))?;
        if doms.dominates(header, pred) {
            saw_backedge = true;
            req(
                cx.peel(arg) == cx.peel(next),
                "backedge does not pass cursor next",
            )?;
        } else {
            req(pred == preheader, "header has non-preheader entry edge")?;
            saw_preheader = true;
            req(
                matches!(
                    cx.def_kind(cx.peel(arg)),
                    Some(OpKind::Const(ConstTree::Scalar { bits: 0, .. }))
                ),
                "preheader does not initialize cursor to 0",
            )?;
        }
    }
    req(
        saw_preheader && saw_backedge,
        "header lacks preheader or backedge",
    )?;

    let RTerm::Switch {
        scrut,
        cases,
        default,
        ..
    } = &func.blocks[header].term
    else {
        return Err(WitnessFailure::SliceCursorInvalid(
            "header does not terminate in Switch",
        ));
    };
    req(
        default.block == direct
            && default.args.as_slice() == [cursor]
            && cases.len() == 1
            && cases[0].value == 0
            && cases[0].target.block == exit
            && matches!(
                cx.def_kind(*scrut),
                Some(OpKind::Binary { op: BinaryOp::Lt, l, r, ty })
                    if *l == cursor && *r == bound_len && *ty == cursor_ty
            ),
        "header Switch does not match Lt(cursor, bound_len) cursor loop",
    )?;
    req(
        bound_len == len
            || matches!(
                cx.def_kind(bound_len),
                Some(OpKind::Cast { kind: CastKind::IntToInt, v, from, to })
                    if *v == len && matches!(table.int_info(*from), Some((false, _))) && *to == cursor_ty
            ),
        "bound_len is not len or IntToInt cast of len",
    )?;

    let direct_blk = &func.blocks[direct];
    req(
        direct_blk.params.as_slice() == [body_cursor]
            && matches!(&direct_blk.term, RTerm::Goto(target) if target.block == body),
        "direct block signature or target does not match cursor loop",
    )?;
    req(
        direct_blk.plain_ops.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::BorrowView { root: Root::Value(r), path, mutable }
                    if *mutable == src_mut
                        && cx.peel(*r) == cx.peel(source)
                        && matches!(path.as_slice(), [Proj::Deref, Proj::Index(i)] if *i == body_cursor)
            )
        }),
        "direct block does not borrow source[body_cursor]",
    )?;
    req(
        direct_blk.plain_ops.iter().any(|op| {
            op.result == Some(next)
                && matches!(
                    &op.kind,
                    OpKind::Binary { op: BinaryOp::Add | BinaryOp::AddUnchecked, l, r, ty }
                        if *l == body_cursor
                            && *ty == cursor_ty
                            && matches!(cx.def_kind(cx.peel(*r)), Some(OpKind::Const(ConstTree::Scalar { bits: 1, .. })))
                )
        }),
        "direct block does not compute next = body_cursor + 1",
    )
}

/// Structural equivalence verification for [`AnchoredWitness::LoopVersioned`].
#[expect(
    clippy::too_many_lines,
    reason = "verifies guard purity, entry trampolines, value/block bijections, and full op/terminator isomorphism"
)]
fn check_loop_versioned(
    cx: &WitnessCheckCx<'_>,
    witness: &AnchoredWitness,
) -> Result<(), WitnessFailure> {
    let AnchoredWitness::LoopVersioned {
        guard_blocks,
        fast_entry,
        fast_header,
        slow_entry,
        slow_header,
        block_pairs,
    } = witness
    else {
        unreachable!("called only for LoopVersioned");
    };
    let req = |ok: bool, msg| ok.then_some(()).ok_or(WitnessFailure::LoopVersioned(msg));
    let func = cx.func;
    req(
        !guard_blocks.is_empty() && guard_blocks.len() <= 16,
        "guard_blocks must have 1..=16 blocks",
    )?;
    req(!block_pairs.is_empty(), "block_pairs must be non-empty")?;
    req(
        *fast_header != *slow_header
            && *fast_header != *slow_entry
            && *fast_header != *fast_entry
            && *slow_header != *slow_entry
            && *slow_header != *fast_entry
            && *fast_entry != *slow_entry,
        "fast_entry, fast_header, slow_entry, and slow_header must be distinct",
    )?;
    let has_blk = |b: RBlockId| (b.0 as usize) < func.blocks.len();
    req(
        has_blk(*fast_entry)
            && has_blk(*fast_header)
            && has_blk(*slow_entry)
            && has_blk(*slow_header),
        "header or entry block out of range",
    )?;

    let mut guard_set: BTreeSet<RBlockId> = BTreeSet::new();
    for (i, &gb) in guard_blocks.iter().enumerate() {
        req(has_blk(gb), "guard block out of range")?;
        req(guard_set.insert(gb), "duplicate guard block")?;
        let blk = &func.blocks[gb];
        req(blk.params.is_empty(), "guard block must have no params")?;
        for op in &blk.plain_ops {
            let pure_guard_op = match &op.kind {
                OpKind::Const(ConstTree::Scalar { .. }) | OpKind::Copy(_) | OpKind::Move(_) => true,
                OpKind::Binary { op: bop, ty, .. } => {
                    matches!(
                        bop,
                        BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge
                    ) && matches!(cx.table.int_info(*ty), Some((false, _)))
                }
                _ => false,
            };
            req(pure_guard_op, "guard block contains non-pure operation")?;
        }
        let RTerm::Switch { cases, default, .. } = &blk.term else {
            return Err(WitnessFailure::LoopVersioned(
                "guard block terminator must be Switch",
            ));
        };
        req(
            cases.len() == 1
                && cases[0].value == 0
                && cases[0].target.block == *slow_entry
                && cases[0].target.args.is_empty(),
            "guard false edge must jump directly to slow_entry with no args",
        )?;
        if i + 1 < guard_blocks.len() {
            req(
                default.block == guard_blocks[i + 1] && default.args.is_empty(),
                "intermediate guard default edge must jump to next guard block",
            )?;
        } else {
            req(
                default.block == *fast_entry && default.args.is_empty(),
                "final guard default edge must jump to fast_entry with no args",
            )?;
        }
    }

    let fast_entry_blk = &func.blocks[*fast_entry];
    req(
        fast_entry_blk.params.is_empty() && fast_entry_blk.plain_ops.is_empty(),
        "fast_entry must be a pure empty trampoline",
    )?;
    let RTerm::Goto(fast_goto) = &fast_entry_blk.term else {
        return Err(WitnessFailure::LoopVersioned(
            "fast_entry terminator must be Goto(fast_header)",
        ));
    };
    req(
        fast_goto.block == *fast_header,
        "fast_entry must enter fast_header",
    )?;

    let slow_entry_blk = &func.blocks[*slow_entry];
    req(
        slow_entry_blk.params.is_empty() && slow_entry_blk.plain_ops.is_empty(),
        "slow_entry must be a pure empty trampoline",
    )?;
    let RTerm::Goto(slow_goto) = &slow_entry_blk.term else {
        return Err(WitnessFailure::LoopVersioned(
            "slow_entry terminator must be Goto(slow_header)",
        ));
    };
    req(
        slow_goto.block == *slow_header && slow_goto.args == fast_goto.args,
        "slow_entry must enter slow_header with identical init args",
    )?;

    let mut fast_to_slow_blk: BTreeMap<RBlockId, RBlockId> = BTreeMap::new();
    let mut slow_seen: BTreeSet<RBlockId> = BTreeSet::new();
    for &(bf, bs) in block_pairs {
        req(has_blk(bf) && has_blk(bs), "paired loop block out of range")?;
        req(
            bf != bs
                && !guard_set.contains(&bf)
                && !guard_set.contains(&bs)
                && bf != *fast_entry
                && bs != *fast_entry
                && bf != *slow_entry
                && bs != *slow_entry,
            "paired blocks must be distinct from guards and entries",
        )?;
        req(
            fast_to_slow_blk.insert(bf, bs).is_none(),
            "duplicate fast block in block_pairs",
        )?;
        req(slow_seen.insert(bs), "duplicate slow block in block_pairs")?;
    }
    req(
        fast_to_slow_blk.keys().all(|bf| !slow_seen.contains(bf)),
        "fast and slow loop block sets must be disjoint",
    )?;
    req(
        fast_to_slow_blk.get(fast_header) == Some(slow_header),
        "block_pairs must pair fast_header with slow_header",
    )?;

    let mut fast_to_slow_val: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    let mut slow_defined_vals: BTreeSet<ValueId> = BTreeSet::new();
    let mut record_val_pair = |vf: ValueId, vs: ValueId| -> Result<(), WitnessFailure> {
        if vf == vs {
            return Err(WitnessFailure::LoopVersioned(
                "cloned fast value must be distinct from slow value",
            ));
        }
        if func.values.get(vf) != func.values.get(vs) {
            return Err(WitnessFailure::LoopVersioned(
                "cloned value definition type/carrier mismatch",
            ));
        }
        if fast_to_slow_val.insert(vf, vs).is_some() || !slow_defined_vals.insert(vs) {
            return Err(WitnessFailure::LoopVersioned(
                "non-bijective value pairing in cloned loop",
            ));
        }
        Ok(())
    };

    for &(bf, bs) in block_pairs {
        let blk_f = &func.blocks[bf];
        let blk_s = &func.blocks[bs];
        req(
            blk_f.params.len() == blk_s.params.len(),
            "paired blocks differ in param count",
        )?;
        for (&pf, &ps) in blk_f.params.iter().zip(blk_s.params.iter()) {
            record_val_pair(pf, ps)?;
        }
        req(
            blk_f.plain_ops.len() == blk_s.plain_ops.len(),
            "paired blocks differ in plain_ops count",
        )?;
        for (opf, ops) in blk_f.plain_ops.iter().zip(blk_s.plain_ops.iter()) {
            match (opf.result, ops.result) {
                (Some(vf), Some(vs)) => record_val_pair(vf, vs)?,
                (None, None) => {}
                _ => {
                    return Err(WitnessFailure::LoopVersioned(
                        "paired ops differ in result presence",
                    ));
                }
            }
        }
        match (blk_f.term.invoke_op(), blk_s.term.invoke_op()) {
            (Some(opf), Some(ops)) => match (opf.result(), ops.result()) {
                (Some(vf), Some(vs)) => record_val_pair(vf, vs)?,
                (None, None) => {}
                _ => {
                    return Err(WitnessFailure::LoopVersioned(
                        "paired invoke ops differ in result presence",
                    ));
                }
            },
            (None, None) => {}
            _ => {
                return Err(WitnessFailure::LoopVersioned(
                    "paired blocks differ in Invoke terminator",
                ));
            }
        }
    }

    let map_val = |v: ValueId| -> Result<ValueId, WitnessFailure> {
        if let Some(&mapped) = fast_to_slow_val.get(&v) {
            Ok(mapped)
        } else if slow_defined_vals.contains(&v) {
            Err(WitnessFailure::LoopVersioned(
                "fast loop references value defined inside slow loop",
            ))
        } else {
            Ok(v)
        }
    };
    let check_op_iso =
        |opf: &crate::jir::repr::Op, ops: &crate::jir::repr::Op| -> Result<(), WitnessFailure> {
            req(
                opf.origin == ops.origin,
                "paired ops differ in diagnostic origin",
            )?;
            let mut remapped = opf.kind.clone();
            let mut err: Option<WitnessFailure> = None;
            remapped.visit_values_mut(|v| {
                if err.is_none() {
                    match map_val(*v) {
                        Ok(m) => *v = m,
                        Err(e) => err = Some(e),
                    }
                }
            });
            if let Some(e) = err {
                return Err(e);
            }
            req(remapped == ops.kind, "paired ops are not isomorphic")
        };
    let check_target_iso = |tf: &crate::jir::repr::BlockTarget,
                            ts: &crate::jir::repr::BlockTarget|
     -> Result<(), WitnessFailure> {
        let mapped_blk = fast_to_slow_blk.get(&tf.block).copied().unwrap_or(tf.block);
        req(
            mapped_blk == ts.block && tf.args.len() == ts.args.len(),
            "paired terminator targets do not match",
        )?;
        if !fast_to_slow_blk.contains_key(&tf.block) {
            req(
                !slow_seen.contains(&tf.block),
                "fast loop edge jumps directly into slow loop",
            )?;
        }
        for (&af, &as_) in tf.args.iter().zip(ts.args.iter()) {
            req(
                map_val(af)? == as_,
                "paired terminator edge args do not match",
            )?;
        }
        Ok(())
    };

    for &(bf, bs) in block_pairs {
        let blk_f = &func.blocks[bf];
        let blk_s = &func.blocks[bs];
        for (opf, ops) in blk_f.plain_ops.iter().zip(blk_s.plain_ops.iter()) {
            check_op_iso(opf, ops)?;
        }
        match (&blk_f.term, &blk_s.term) {
            (RTerm::Goto(tf), RTerm::Goto(ts)) => check_target_iso(tf, ts)?,
            (
                RTerm::Switch {
                    scrut: sf,
                    scrut_ty: stf,
                    cases: cf,
                    default: df,
                },
                RTerm::Switch {
                    scrut: ss,
                    scrut_ty: sts,
                    cases: cs,
                    default: ds,
                },
            ) => {
                req(
                    map_val(*sf)? == *ss && stf == sts && cf.len() == cs.len(),
                    "paired Switch terminators do not match",
                )?;
                for (case_f, case_s) in cf.iter().zip(cs.iter()) {
                    req(
                        case_f.value == case_s.value,
                        "paired Switch case values do not match",
                    )?;
                    check_target_iso(&case_f.target, &case_s.target)?;
                }
                check_target_iso(df, ds)?;
            }
            (
                RTerm::Invoke {
                    op: opf,
                    normal: nf,
                    unwind: uf,
                },
                RTerm::Invoke {
                    op: ops,
                    normal: ns,
                    unwind: us,
                },
            ) => {
                check_op_iso(opf.as_ref(), ops.as_ref())?;
                check_target_iso(nf, ns)?;
                check_target_iso(uf, us)?;
            }
            (RTerm::Return(vf), RTerm::Return(vs)) | (RTerm::Throw(vf), RTerm::Throw(vs)) => {
                match (vf, vs) {
                    (Some(a), Some(b)) => {
                        req(map_val(*a)? == *b, "paired Return/Throw values differ")?
                    }
                    (None, None) => {}
                    _ => {
                        return Err(WitnessFailure::LoopVersioned(
                            "paired Return/Throw operand presence differs",
                        ));
                    }
                }
            }
            (RTerm::Unreachable, RTerm::Unreachable) => {}
            _ => {
                return Err(WitnessFailure::LoopVersioned(
                    "paired block terminators differ in kind",
                ));
            }
        }
    }
    Ok(())
}

fn is_invoke_prune_fault_injected() -> bool {
    current_witness_fault().is_some_and(|fault| fault.prune_invoke)
}

/// Reusable whole-program context for `prune_invoke` witness verification.
///
/// Shares [`prune_invoke::ThrowAnalysis`] and [`prune_invoke::check_noop_unwind_chain`] instead of
/// duplicating a mirror throw solver.
pub(crate) struct InvokeCheckProgram<'a, F> {
    table: &'a BTreeMap<JsName, LinkItem>,
    pre_funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    live: &'a BTreeSet<JsName>,
    extra_roots: &'a [String],
    fault_injected: bool,
    solved: OnceLock<(
        prune_invoke::ThrowAnalysis<'a, F>,
        prune_invoke::SolvedMayThrow,
    )>,
}

impl<'a, F: std::borrow::Borrow<Func> + Sync> InvokeCheckProgram<'a, F> {
    pub(crate) fn new(
        table: &'a BTreeMap<JsName, LinkItem>,
        pre_funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
        live: &'a BTreeSet<JsName>,
        extra_roots: &'a [String],
    ) -> Self {
        Self {
            table,
            pre_funcs,
            live,
            extra_roots,
            fault_injected: is_invoke_prune_fault_injected(),
            solved: OnceLock::new(),
        }
    }

    pub(crate) fn prepare_for_sites<'b>(
        &self,
        sites: impl IntoIterator<Item = (&'b Func, &'b Interns, &'b [InvokePrunedSite])>,
    ) {
        if self.fault_injected || is_invoke_prune_fault_injected() {
            return;
        }
        if sites.into_iter().any(|(_, _, func_sites)| {
            func_sites
                .iter()
                .any(|s| s.reason == InvokePruneReason::ProtectedOpCannotThrow)
        }) {
            let _ = self.solved();
        }
    }

    fn solved(
        &self,
    ) -> &(
        prune_invoke::ThrowAnalysis<'a, F>,
        prune_invoke::SolvedMayThrow,
    ) {
        self.solved.get_or_init(|| {
            let analysis = prune_invoke::ThrowAnalysis::new(
                self.table,
                self.pre_funcs,
                self.live,
                self.extra_roots,
            );
            let solved = analysis.solve_may_throw();
            (analysis, solved)
        })
    }
}

/// Type-erased verifier interface for [`InvokeCheckProgram`] so [`crate::opt::tx::WitnessProof`]
/// does not need to parameterize over the caller's function container type `F`.
pub(crate) trait InvokePruneVerifier: Sync {
    fn verify_pruned(
        &self,
        pre_func: &Func,
        interns: &Interns,
        pruned_sites: &[InvokePrunedSite],
    ) -> Result<(), WitnessFailure>;
}

impl<F: std::borrow::Borrow<Func> + Sync> InvokePruneVerifier for InvokeCheckProgram<'_, F> {
    fn verify_pruned(
        &self,
        pre_func: &Func,
        interns: &Interns,
        pruned_sites: &[InvokePrunedSite],
    ) -> Result<(), WitnessFailure> {
        check_invoke_pruning_with_program(self, pre_func, interns, pruned_sites)
    }
}

/// Verifies `pruned_sites` against `pre_func` using shared [`InvokeCheckProgram`] facts.
pub(crate) fn check_invoke_pruning_with_program<F: std::borrow::Borrow<Func> + Sync>(
    program: &InvokeCheckProgram<'_, F>,
    pre_func: &Func,
    interns: &Interns,
    pruned_sites: &[InvokePrunedSite],
) -> Result<(), WitnessFailure> {
    if program.fault_injected || is_invoke_prune_fault_injected() {
        return Err(WitnessFailure::InvokePrune(
            "injected prune-invoke witness fault".to_owned(),
        ));
    }
    if pruned_sites.is_empty() {
        return Err(WitnessFailure::InvokePrune(
            "no invoke pruning sites recorded".to_owned(),
        ));
    }
    for site in pruned_sites {
        let block = pre_func.blocks.get(site.block).ok_or_else(|| {
            WitnessFailure::InvokePrune(format!("pruned block bb{} does not exist", site.block.0))
        })?;
        let RTerm::Invoke { unwind, .. } = &block.term else {
            return Err(WitnessFailure::InvokePrune(format!(
                "pruned block bb{} did not terminate in RTerm::Invoke",
                site.block.0
            )));
        };
        match site.reason {
            InvokePruneReason::NoopUnwindChain => {
                prune_invoke::check_noop_unwind_chain(
                    pre_func,
                    interns,
                    unwind.block,
                    |link_name| {
                        let name = interns
                            .str(link_name)
                            .ok_or_else(|| format!("unresolvable callee str#{}", link_name.0))?;
                        let callee = program
                            .pre_funcs
                            .get(name)
                            .and_then(|res| res.as_ref().ok())
                            .map(std::borrow::Borrow::borrow)
                            .ok_or_else(|| {
                                format!("unwind callee `{name}` is missing or declined")
                            })?;
                        if prune_invoke::is_empty_return_func(callee) {
                            Ok(())
                        } else {
                            Err(format!("unwind callee `{name}` is not an empty return"))
                        }
                    },
                )
                .map_err(WitnessFailure::InvokePrune)?;
            }
            InvokePruneReason::ProtectedOpCannotThrow => {
                let (analysis, solved) = program.solved();
                for op in block.all_ops() {
                    if analysis.op_throws_solved(pre_func, op, interns, solved) {
                        return Err(WitnessFailure::InvokePrune(format!(
                            "pruned block bb{} contains an op that may throw",
                            site.block.0
                        )));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Convenience wrapper for verifying `prune_invoke` sites in unit tests.
#[cfg(test)]
pub(crate) fn check_invoke_pruning<F: std::borrow::Borrow<Func> + Sync>(
    pre_func: &Func,
    interns: &Interns,
    pruned_sites: &[InvokePrunedSite],
    table: &BTreeMap<JsName, LinkItem>,
    pre_funcs: &BTreeMap<JsName, Result<F, Decline>>,
    live: &BTreeSet<JsName>,
    extra_roots: &[String],
) -> Result<(), WitnessFailure> {
    let program = InvokeCheckProgram::new(table, pre_funcs, live, extra_roots);
    check_invoke_pruning_with_program(&program, pre_func, interns, pruned_sites)
}

/// Verifies a single [`VtablePicGuard`] claim directly against `items`'s `Body::Vtable`.
pub fn check_vtable_pic_guard(
    vtable: &JsName,
    slot: u32,
    target: Option<&JsName>,
    items: &BTreeMap<JsName, LinkItem>,
) -> Result<(), WitnessFailure> {
    let Some(item) = items.get(vtable) else {
        return Err(WitnessFailure::VtablePicGuard(format!(
            "vtable `{vtable}` is missing from item table"
        )));
    };
    let (Some(Body::Vtable(vb)), Some(vt_interns)) = (item.jir.body(), item.jir.interns()) else {
        return Err(WitnessFailure::VtablePicGuard(format!(
            "vtable `{vtable}` has no decoded Body::Vtable"
        )));
    };
    if slot == 0 {
        match (&vb.drop_in_place, target) {
            (None, None) => Ok(()),
            (Some(drop_ref), Some(expected)) => {
                let actual = vt_interns.str(drop_ref.link_name);
                if actual == Some(expected.as_str()) {
                    Ok(())
                } else {
                    Err(WitnessFailure::VtablePicGuard(format!(
                        "vtable `{vtable}` drop_in_place is {:?}, not `{expected}`",
                        actual
                    )))
                }
            }
            (None, Some(expected)) => Err(WitnessFailure::VtablePicGuard(format!(
                "vtable `{vtable}` has no drop_in_place, cannot target `{expected}`"
            ))),
            (Some(drop_ref), None) => Err(WitnessFailure::VtablePicGuard(format!(
                "vtable `{vtable}` has non-empty drop_in_place {:?}, cannot claim no-op drop",
                vt_interns.str(drop_ref.link_name)
            ))),
        }
    } else if slot >= 3 {
        let Some(expected) = target else {
            return Err(WitnessFailure::VtablePicGuard(format!(
                "vtable `{vtable}` method slot {slot} cannot target None"
            )));
        };
        let Some(VtableMethod::Method(method)) = vb.method_at_slot(slot) else {
            return Err(WitnessFailure::VtablePicGuard(format!(
                "vtable `{vtable}` slot {slot} is not a concrete VtableMethod::Method"
            )));
        };
        let actual = vt_interns.str(method.link_name);
        if actual == Some(expected.as_str()) {
            Ok(())
        } else {
            Err(WitnessFailure::VtablePicGuard(format!(
                "vtable `{vtable}` slot {slot} resolves to {:?}, not `{expected}`",
                actual
            )))
        }
    } else {
        Err(WitnessFailure::VtablePicGuard(format!(
            "vtable `{vtable}` slot {slot} is not a dispatchable slot"
        )))
    }
}

/// Verifies a batch of [`VtablePicGuard`] claims against `items`.
pub fn check_vtable_pic_witnesses(
    witnesses: &[VtablePicGuard],
    items: &BTreeMap<JsName, LinkItem>,
) -> Result<(), RecordedWitnessError> {
    if current_witness_fault().is_some_and(|f| f.general) {
        if let Some(first) = witnesses.first() {
            return Err(RecordedWitnessError {
                witness: Box::new(Witness::VtablePic(first.clone())),
                cause: WitnessFailure::VtablePicGuard("injected general witness fault".to_owned()),
            });
        }
    }
    for guard in witnesses {
        guard.check(items).map_err(|cause| RecordedWitnessError {
            witness: Box::new(Witness::VtablePic(guard.clone())),
            cause,
        })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::*;
    use crate::jir::origin::CallerLocation;
    use crate::jir::repr::{
        BlockTarget, FuncBuilder, InvokeOp, RAssertMessage, RCallee, SwitchCase, ThrowingOpKind,
    };
    use crate::jir::semantic::{
        AbiSignature, CallSemantic, DropGlue, HostPayload, Signature, UnaryOp,
    };
    use crate::jir::types::{IntFacts, JsFacts, LayoutFacts, TypeDescriptor, TypeKind};
    use crate::jir::OriginId;

    const I32: TypeId = TypeId(1);

    fn mk_js_facts(peeled: TypeId, int: Option<IntFacts>) -> JsFacts {
        JsFacts {
            int,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        }
    }

    fn mk_int_desc(id: TypeId, signed: bool, bits: u32) -> TypeDescriptor {
        let width = mires_object::jir::types::IntWidth::from_bits(bits).unwrap();
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer { signed, width },
            layout: LayoutFacts::sized(
                u64::from(width.bytes()),
                std::num::NonZeroU64::new(u64::from(width.bytes())).unwrap(),
            ),
            js: mk_js_facts(id, Some(IntFacts { signed, width })),
        }
    }

    fn mk_bool_desc(id: TypeId) -> TypeDescriptor {
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: mk_js_facts(id, None),
        }
    }

    fn table() -> TypeTable {
        let mut table = TypeTable::new();
        table.insert(mk_int_desc(I32, true, 32));
        table
    }

    fn empty() -> Func {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 0,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature::default(),
                arguments: Vec::new(),
                result: I32,
            },
        );
        let zero = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
            I32,
            OriginId(0),
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(zero)));
        b.finish()
    }

    #[test]
    fn const_fold_reevaluates_signed_comparisons() {
        let table = table();
        let fold = |result| ClosedWitness::ConstFold {
            op: CmpOp::Lt,
            ty: I32,
            l: ScalarBits {
                bits: u32::MAX as u128,
                bytes: IntBytes::B4,
            },
            r: ScalarBits {
                bits: 4,
                bytes: IntBytes::B4,
            },
            result,
        };
        assert!(fold(true).check(&table).is_ok());
        assert!(fold(false).check(&table).is_err());
        assert!(Witness::from(fold(true)).is_renumber_safe());
        assert!(!Witness::from(fold(true)).is_anchored());
    }

    #[test]
    fn const_arith_fold_reevaluates_wrapping_and_guards_div_overflow() {
        let mut tbl = table();
        let u8_ty = TypeId(10);
        let i8_ty = TypeId(11);
        let i128_ty = TypeId(12);
        tbl.insert(mk_int_desc(u8_ty, false, 8));
        tbl.insert(mk_int_desc(i8_ty, true, 8));
        tbl.insert(mk_int_desc(i128_ty, true, 128));

        assert!(ClosedWitness::ConstArithFold {
            op: ConstArithOp::Add,
            ty: u8_ty,
            l: ScalarBits {
                bits: 250,
                bytes: IntBytes::B1,
            },
            r: ScalarBits {
                bits: 10,
                bytes: IntBytes::B1,
            },
            result: ScalarBits {
                bits: 4,
                bytes: IntBytes::B1,
            },
        }
        .check(&tbl)
        .is_ok());
        assert!(ClosedWitness::ConstArithFold {
            op: ConstArithOp::Add,
            ty: u8_ty,
            l: ScalarBits {
                bits: 250,
                bytes: IntBytes::B1,
            },
            r: ScalarBits {
                bits: 10,
                bytes: IntBytes::B1,
            },
            result: ScalarBits {
                bits: 260,
                bytes: IntBytes::B1,
            },
        }
        .check(&tbl)
        .is_err());

        assert!(ClosedWitness::ConstArithFold {
            op: ConstArithOp::Shr,
            ty: i8_ty,
            l: ScalarBits {
                bits: 0x80,
                bytes: IntBytes::B1,
            },
            r: ScalarBits {
                bits: 1,
                bytes: IntBytes::B4,
            },
            result: ScalarBits {
                bits: 0xc0,
                bytes: IntBytes::B1,
            },
        }
        .check(&tbl)
        .is_ok());

        for bad in [
            ClosedWitness::ConstArithFold {
                op: ConstArithOp::Div,
                ty: i128_ty,
                l: ScalarBits {
                    bits: i128::MIN as u128,
                    bytes: IntBytes::B16,
                },
                r: ScalarBits {
                    bits: (-1i128) as u128,
                    bytes: IntBytes::B16,
                },
                result: ScalarBits {
                    bits: 0,
                    bytes: IntBytes::B16,
                },
            },
            ClosedWitness::ConstArithFold {
                op: ConstArithOp::Rem,
                ty: i8_ty,
                l: ScalarBits {
                    bits: 0x80,
                    bytes: IntBytes::B1,
                },
                r: ScalarBits {
                    bits: 0xff,
                    bytes: IntBytes::B1,
                },
                result: ScalarBits {
                    bits: 0,
                    bytes: IntBytes::B1,
                },
            },
            ClosedWitness::ConstArithFold {
                op: ConstArithOp::Div,
                ty: u8_ty,
                l: ScalarBits {
                    bits: 7,
                    bytes: IntBytes::B1,
                },
                r: ScalarBits {
                    bits: 0,
                    bytes: IntBytes::B1,
                },
                result: ScalarBits {
                    bits: 0,
                    bytes: IntBytes::B1,
                },
            },
        ] {
            assert!(bad.check(&tbl).is_err());
        }
    }

    #[test]
    fn branch_fold_reselects_the_case() {
        let table = table();
        let fold = |taken| ClosedWitness::BranchFold {
            scrut: 0x1_0000_0001,
            bytes: IntBytes::B4,
            cases: vec![(1, RBlockId(7)), (2, RBlockId(8))],
            default: RBlockId(9),
            taken: RBlockId(taken),
        };
        assert!(fold(7).check(&table).is_ok());
        assert!(fold(9).check(&table).is_err());
    }

    #[test]
    fn parse_env_flag_distinguishes_truthy_and_falsy_values() {
        assert!(crate::env::is_truthy_or_selector("1"));
        assert!(crate::env::is_truthy_or_selector("true"));
        assert!(crate::env::is_truthy_or_selector("ON"));
        assert!(crate::env::is_truthy_or_selector("yes"));
        assert!(!crate::env::is_truthy_or_selector(""));
        assert!(!crate::env::is_truthy_or_selector("0"));
        assert!(!crate::env::is_truthy_or_selector("false"));
        assert!(!crate::env::is_truthy_or_selector("OFF"));
        assert!(!crate::env::is_truthy_or_selector("no"));
    }

    #[test]
    fn strict_zero_failures_guard_restores_previous_state() {
        let before = WitnessStrictness::load();
        {
            let _noop = StrictZeroFailuresGuard::scoped_strictness(WitnessStrictness::Inherit);
            assert_eq!(WitnessStrictness::load(), before);
            let _on = StrictZeroFailuresGuard::scoped(Some(true));
            assert_eq!(WitnessStrictness::load(), WitnessStrictness::Strict);
            {
                let _off = StrictZeroFailuresGuard::scoped_strictness(WitnessStrictness::Relaxed);
                assert_eq!(WitnessStrictness::load(), WitnessStrictness::Relaxed);
            }
            assert_eq!(WitnessStrictness::load(), WitnessStrictness::Strict);
        }
        assert_eq!(WitnessStrictness::load(), before);
    }

    #[test]
    fn numeric_bounds_witness_cross_checks_ordering_and_concrete_consts() {
        const U32: TypeId = TypeId(102);
        let mut tbl = TypeTable::new();
        tbl.insert(mk_int_desc(U32, false, 32));

        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 57,
            },
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(
            item,
            Signature {
                abi: AbiSignature::default(),
                arguments: vec![U32],
                result: U32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let p_idx = b.param(U32, OriginId(0));
        let c3 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar { bits: 3, bytes: 4 }),
            U32,
            OriginId(0),
        );
        let c4 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar { bits: 4, bytes: 4 }),
            U32,
            OriginId(0),
        );
        let c4_copy = b.op(entry, OpKind::Copy(c4), U32, OriginId(0));
        let c8 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar { bits: 8, bytes: 4 }),
            U32,
            OriginId(0),
        );
        let c10 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar { bits: 10, bytes: 4 }),
            U32,
            OriginId(0),
        );
        let c10_copy = b.op(entry, OpKind::Copy(c10), U32, OriginId(0));
        b.terminate(entry, RTerm::Return(Some(p_idx)));
        let func = b.finish();

        let mk = |index, length, index_hi, length_lo| {
            [AnchoredWitness::BoundsRemoved {
                block: entry,
                index,
                length,
                fact: BoundsFact::Numeric(
                    NumericBound::try_new(index_hi, length_lo).expect("valid numeric bound"),
                ),
            }]
        };

        assert!(NumericBound::try_new(8, 8).is_none());
        assert!(NumericBound::try_new(9, 8).is_none());
        assert!(check_anchored(&mk(c3, c8, 3, 8), &func, &tbl).is_ok());
        assert!(check_anchored(&mk(c3, c8, 5, 6), &func, &tbl).is_ok());
        assert!(check_anchored(&mk(c10, c8, 3, 8), &func, &tbl).is_err());
        assert!(check_anchored(&mk(c10_copy, c8, 3, 8), &func, &tbl).is_err());
        assert!(check_anchored(&mk(c3, c4, 3, 8), &func, &tbl).is_err());
        assert!(check_anchored(&mk(c3, c4_copy, 3, 8), &func, &tbl).is_err());
    }

    #[test]
    fn dominating_guard_checks_dominance_establishment_and_polarity() {
        const U32: TypeId = TypeId(101);
        const BOOL: TypeId = TypeId(102);
        let mut tbl = TypeTable::new();
        tbl.insert(mk_int_desc(U32, false, 32));
        tbl.insert(mk_bool_desc(BOOL));

        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 56,
            },
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(
            item,
            Signature {
                abi: AbiSignature::default(),
                arguments: vec![U32, U32, U32],
                result: U32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let i = b.param(U32, OriginId(0));
        let j = b.param(U32, OriginId(0));
        let len = b.param(U32, OriginId(0));
        let guarded = b.block();
        let other = b.block();
        let target = b.block();
        let merged = b.block();

        let cond_a = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: len,
                ty: U32,
            },
            BOOL,
            OriginId(0),
        );
        let cond_b = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: j,
                r: len,
                ty: U32,
            },
            BOOL,
            OriginId(0),
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: cond_a,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, other)],
                default: BlockTarget::bare(guarded),
            },
        );
        b.terminate(guarded, RTerm::Goto(BlockTarget::bare(target)));
        b.terminate(target, RTerm::Return(Some(i)));
        b.effect(
            other,
            OpKind::Assert {
                cond: cond_b,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    length: len,
                    index: j,
                },
                track_caller: CallerLocation::None,
            },
            OriginId(0),
        );
        b.terminate(
            other,
            RTerm::Switch {
                scrut: cond_b,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, merged)],
                default: BlockTarget::bare(merged),
            },
        );
        b.terminate(merged, RTerm::Return(Some(j)));
        let func = b.finish();

        let witness_at = |site_block, idx, guard_block, cond, offset_index, offset_fact, strict| {
            [AnchoredWitness::BoundsRemoved {
                block: site_block,
                index: idx,
                length: len,
                fact: BoundsFact::Dominating {
                    guard: GuardSite {
                        block: guard_block,
                        cond,
                    },
                    offset_index,
                    offset_fact,
                    strict,
                },
            }]
        };

        assert!(check_anchored(
            &witness_at(target, i, guarded, cond_a, 0, 0, true),
            &func,
            &tbl
        )
        .is_ok());
        assert!(check_anchored(
            &witness_at(merged, j, other, cond_b, 0, 0, true),
            &func,
            &tbl
        )
        .is_ok());
        assert!(check_anchored(
            &witness_at(other, i, other, cond_a, 0, 0, true),
            &func,
            &tbl
        )
        .is_err());
        assert!(check_anchored(
            &witness_at(target, i, guarded, cond_b, 0, 0, true),
            &func,
            &tbl
        )
        .is_err());
        assert!(check_anchored(
            &witness_at(other, i, entry, cond_a, 0, 0, true),
            &func,
            &tbl
        )
        .is_err());
        assert!(check_anchored(
            &witness_at(merged, j, merged, cond_b, 0, 0, true),
            &func,
            &tbl
        )
        .is_err());
        assert!(check_anchored(
            &witness_at(target, i, guarded, cond_a, 2, 1, true),
            &func,
            &tbl
        )
        .is_err());
    }

    #[test]
    fn dominating_guard_verifies_operands_direction_and_affine_offsets() {
        const U32: TypeId = TypeId(101);
        const BOOL: TypeId = TypeId(102);
        let mut tbl = TypeTable::new();
        tbl.insert(mk_int_desc(U32, false, 32));
        tbl.insert(mk_bool_desc(BOOL));

        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 58,
            },
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(
            item,
            Signature {
                abi: AbiSignature::default(),
                arguments: vec![U32, U32, U32, U32],
                result: U32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let i = b.param(U32, OriginId(0));
        let j = b.param(U32, OriginId(0));
        let len = b.param(U32, OriginId(0));
        let other_len = b.param(U32, OriginId(0));
        let body = b.block();

        let one = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
            U32,
            OriginId(0),
        );
        let two = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar { bits: 2, bytes: 4 }),
            U32,
            OriginId(0),
        );
        let i_plus_1 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one,
                ty: U32,
            },
            U32,
            OriginId(0),
        );
        let i_plus_2 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: two,
                ty: U32,
            },
            U32,
            OriginId(0),
        );

        let c_len_gt_i = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Gt,
                l: len,
                r: i,
                ty: U32,
            },
            BOOL,
            OriginId(0),
        );
        let c_len_lt_i = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: len,
                r: i,
                ty: U32,
            },
            BOOL,
            OriginId(0),
        );
        let c_i_gt_len = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Gt,
                l: i,
                r: len,
                ty: U32,
            },
            BOOL,
            OriginId(0),
        );
        let c_j_lt_len = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: j,
                r: len,
                ty: U32,
            },
            BOOL,
            OriginId(0),
        );
        let c_i_lt_other = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: other_len,
                ty: U32,
            },
            BOOL,
            OriginId(0),
        );
        let c_i_plus_2_le_len = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Le,
                l: i_plus_2,
                r: len,
                ty: U32,
            },
            BOOL,
            OriginId(0),
        );

        for cond in [
            c_len_gt_i,
            c_len_lt_i,
            c_i_gt_len,
            c_j_lt_len,
            c_i_lt_other,
            c_i_plus_2_le_len,
        ] {
            b.effect(
                entry,
                OpKind::Assert {
                    cond,
                    expected: true,
                    msg: RAssertMessage::BoundsCheck {
                        length: len,
                        index: i,
                    },
                    track_caller: CallerLocation::None,
                },
                OriginId(0),
            );
        }
        b.terminate(entry, RTerm::Goto(BlockTarget::bare(body)));
        b.terminate(body, RTerm::Return(Some(i_plus_1)));
        let func = b.finish();

        let mk = |index, cond, offset_index, offset_fact, strict| {
            [AnchoredWitness::BoundsRemoved {
                block: body,
                index,
                length: len,
                fact: BoundsFact::Dominating {
                    guard: GuardSite { block: entry, cond },
                    offset_index,
                    offset_fact,
                    strict,
                },
            }]
        };

        // Valid: `len > i` proves `i < len`, and `i + 2 <= len` proves `i + 1 < len`.
        assert!(check_anchored(&mk(i, c_len_gt_i, 0, 0, true), &func, &tbl).is_ok());
        assert!(check_anchored(&mk(i_plus_1, c_i_plus_2_le_len, 1, 2, false), &func, &tbl).is_ok());
        assert!(check_anchored(&mk(i, c_i_plus_2_le_len, 0, 2, false), &func, &tbl).is_ok());

        // Invalid: reversed (`len < i`), wrong direction (`i > len`), wrong index (`j < len`),
        // wrong length (`i < other_len`), and insufficient offset (`len > i` for `i + 1 < len`).
        assert!(check_anchored(&mk(i, c_len_lt_i, 0, 0, true), &func, &tbl).is_err());
        assert!(check_anchored(&mk(i, c_i_gt_len, 0, 0, true), &func, &tbl).is_err());
        assert!(check_anchored(&mk(i, c_j_lt_len, 0, 0, true), &func, &tbl).is_err());
        assert!(check_anchored(&mk(i, c_i_lt_other, 0, 0, true), &func, &tbl).is_err());
        assert!(check_anchored(&mk(i_plus_1, c_len_gt_i, 0, 0, true), &func, &tbl).is_err());
    }

    #[test]
    fn bitmask_monotone_arena_and_local_bounded_vec_witnesses_fail_closed() {
        use crate::analysis::arena::{ArenaFieldKind, ArenaInvariant, ProgramBoundsFacts};

        const U32: TypeId = TypeId(100);
        let mut tbl = TypeTable::new();
        tbl.insert(mk_int_desc(U32, false, 32));

        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 55,
            },
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(
            item,
            Signature {
                abi: AbiSignature::default(),
                arguments: vec![U32, U32],
                result: U32,
            },
        );
        let x = b.param(U32, OriginId(0));
        let len = b.param(U32, OriginId(0));
        let one = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
            U32,
            OriginId(0),
        );
        let mask = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: len,
                r: one,
                ty: U32,
            },
            U32,
            OriginId(0),
        );
        let masked = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::BitAnd,
                l: x,
                r: mask,
                ty: U32,
            },
            U32,
            OriginId(0),
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(masked)));
        let func = b.finish();

        let bad_bitmask = [AnchoredWitness::BoundsRemoved {
            block: FuncBuilder::ENTRY,
            index: masked,
            length: len,
            fact: BoundsFact::Bitmask {
                and_val: masked,
                mask_val: mask,
                len_val: len,
                nonzero_guard: None,
            },
        }];
        assert!(check_anchored_with_context(&bad_bitmask, &func, &tbl, None).is_err());

        let node_def = DefinitionId {
            crate_id: 7,
            local_hash: 99,
        };
        let arena_w = [AnchoredWitness::BoundsRemoved {
            block: FuncBuilder::ENTRY,
            index: x,
            length: len,
            fact: BoundsFact::MonotoneArena {
                elem_def: node_def,
                sentinel: None,
                source: ArenaIndexSource::Field(0),
            },
        }];
        assert!(check_anchored_with_context(&arena_w, &func, &tbl, None).is_err());

        let mut facts = ProgramBoundsFacts::default();
        let mut fields = BTreeMap::new();
        fields.insert(
            0,
            ArenaFieldKind::ValidOrSentinel {
                sentinel: u32::MAX as u128,
            },
        );
        facts.arenas.insert(
            node_def,
            ArenaInvariant {
                elem_def: node_def,
                fields,
                holder_fields: BTreeSet::new(),
            },
        );
        assert!(check_anchored_with_context(&arena_w, &func, &tbl, Some(&facts)).is_err());

        let arena_bogus_guard = [AnchoredWitness::BoundsRemoved {
            block: FuncBuilder::ENTRY,
            index: x,
            length: len,
            fact: BoundsFact::MonotoneArena {
                elem_def: node_def,
                sentinel: Some(SentinelGuard {
                    value: u32::MAX as u128,
                    guard: GuardSite {
                        block: FuncBuilder::ENTRY,
                        cond: x,
                    },
                }),
                source: ArenaIndexSource::Field(0),
            },
        }];
        assert!(
            check_anchored_with_context(&arena_bogus_guard, &func, &tbl, Some(&facts)).is_err()
        );

        let bad_local_vec = [AnchoredWitness::BoundsRemoved {
            block: FuncBuilder::ENTRY,
            index: x,
            length: len,
            fact: BoundsFact::LocalBoundedVec {
                vec_root: LocalVecRoot::Value(x),
                load_val: x,
                sub_offset: SubOffset::Guarded {
                    offset: NonZeroU128::new(1).unwrap(),
                    guard: GuardSite {
                        block: FuncBuilder::ENTRY,
                        cond: x,
                    },
                },
            },
        }];
        assert!(check_anchored_with_context(&bad_local_vec, &func, &tbl, None).is_err());
    }

    #[test]
    fn slice_cursor_loop_witness_accepts_valid_and_rejects_bad_init_or_step() {
        const U32: TypeId = TypeId(230);
        const BOOL: TypeId = TypeId(231);
        const SLICE_U32: TypeId = TypeId(232);
        const REF_SLICE_U32: TypeId = TypeId(233);
        const REF_U32: TypeId = TypeId(234);

        let mut tbl = TypeTable::new();
        tbl.insert(mk_int_desc(U32, false, 32));
        tbl.insert(mk_bool_desc(BOOL));
        tbl.insert(TypeDescriptor {
            id: SLICE_U32,
            name: None,
            kind: TypeKind::Slice(U32),
            layout: LayoutFacts::default(),
            js: mk_js_facts(SLICE_U32, None),
        });
        tbl.insert(TypeDescriptor {
            id: REF_SLICE_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: SLICE_U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: mk_js_facts(REF_SLICE_U32, None),
        });
        tbl.insert(TypeDescriptor {
            id: REF_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: mk_js_facts(REF_U32, None),
        });

        let build = |init_val: u128, step_val: u128| {
            let item = ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 230,
                },
                instantiation: 0,
            };
            let mut b = FuncBuilder::new(
                item,
                Signature {
                    abi: AbiSignature::default(),
                    arguments: vec![REF_SLICE_U32],
                    result: U32,
                },
            );
            let preheader = FuncBuilder::ENTRY;
            let header = b.block();
            let direct = b.block();
            let body = b.block();
            let exit = b.block();
            let src = b.param(REF_SLICE_U32, OriginId(0));
            let len = b.op(
                preheader,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: src,
                    ty: U32,
                },
                U32,
                OriginId(0),
            );
            let init = b.op(
                preheader,
                OpKind::Const(ConstTree::Scalar {
                    bits: init_val,
                    bytes: 4,
                }),
                U32,
                OriginId(0),
            );
            b.terminate(preheader, RTerm::Goto(BlockTarget::new(header, vec![init])));

            let cursor = b.block_param(header, U32, OriginId(0));
            let cond = b.op(
                header,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: cursor,
                    r: len,
                    ty: U32,
                },
                BOOL,
                OriginId(0),
            );
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::new(direct, vec![cursor]),
                },
            );

            let body_cursor = b.block_param(direct, U32, OriginId(0));
            let _item_ref = b.op(
                direct,
                OpKind::BorrowView {
                    root: Root::Value(src),
                    path: vec![Proj::Deref, Proj::Index(body_cursor)],
                    mutable: false,
                },
                REF_U32,
                OriginId(0),
            );
            let step = b.op(
                direct,
                OpKind::Const(ConstTree::Scalar {
                    bits: step_val,
                    bytes: 4,
                }),
                U32,
                OriginId(0),
            );
            let next = b.op(
                direct,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: body_cursor,
                    r: step,
                    ty: U32,
                },
                U32,
                OriginId(0),
            );
            b.terminate(direct, RTerm::Goto(BlockTarget::bare(body)));
            b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next])));
            b.terminate(exit, RTerm::Return(Some(len)));
            let func = b.finish();
            let w = AnchoredWitness::SliceCursorLoop {
                preheader,
                header,
                direct,
                body,
                exit,
                source: src,
                len,
                bound_len: len,
                cursor,
                body_cursor,
                next,
            };
            (func, w)
        };

        let (ok_func, ok_w) = build(0, 1);
        assert!(Witness::from(ok_w.clone()).is_anchored());
        assert!(!Witness::from(ok_w.clone()).is_renumber_safe());
        assert!(ok_w.check(&ok_func, &tbl).is_ok());
        assert!(ok_w.check_with_context(&ok_func, &tbl, None).is_ok());
        assert!(check_anchored(std::slice::from_ref(&ok_w), &ok_func, &tbl).is_ok());

        let mut batch = WitnessBatch::new();
        assert!(!batch.has_anchored());
        batch.record_anchored(ok_w);
        assert!(batch.has_anchored());
        assert!(batch.check(&ok_func, &tbl).is_ok());
        batch.corrupt(WitnessFaultTarget {
            general: false,
            slice_iter: true,
            prune_invoke: false,
        });
        assert!(batch.check(&ok_func, &tbl).is_err());

        let (bad_init_func, bad_init_w) = build(1, 1);
        assert!(check_anchored(&[bad_init_w], &bad_init_func, &tbl).is_err());

        let (bad_step_func, bad_step_w) = build(0, 2);
        assert!(check_anchored(&[bad_step_w], &bad_step_func, &tbl).is_err());
    }

    #[test]
    fn invoke_pruning_witness_accepts_branching_dag_and_rejects_unsound_dags() {
        let mut interns = Interns::new();
        let bool_ty = TypeId(2);
        let raw_i32_ty = TypeId(3);
        interns.intern_type(mk_int_desc(I32, true, 32));
        interns.intern_type(mk_bool_desc(bool_ty));
        interns.intern_type(TypeDescriptor {
            id: raw_i32_ty,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: I32,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::MIN),
            js: mk_js_facts(raw_i32_ty, None),
        });

        let sig = Signature {
            abi: AbiSignature::default(),
            arguments: Vec::new(),
            result: I32,
        };
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 7,
            },
            instantiation: 0,
        };
        let host = HostPayload::Marker {
            section: interns.intern_str("mires.host.invoke"),
            def: item.definition,
            helpers: Vec::new(),
        };

        let mut b = FuncBuilder::new(item, sig.clone());
        let flag_cell = b.cell(bool_ty, false, OriginId(0));
        let zero = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
            I32,
            OriginId(0),
        );
        let t_bool = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 1 }),
            bool_ty,
            OriginId(0),
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::CellAlloc(flag_cell),
            OriginId(0),
        );
        let normal = b.block();
        let u_head = b.block();
        let u_a = b.block();
        let u_b = b.block();
        let u_tail = b.block();
        b.invoke_effect(
            FuncBuilder::ENTRY,
            ThrowingOpKind::Host {
                payload: host.clone(),
                args: Vec::new(),
            },
            OriginId(0),
            BlockTarget::bare(normal),
            BlockTarget::bare(u_head),
        );
        b.terminate(normal, RTerm::Return(Some(zero)));
        let loaded = b.op(u_head, OpKind::CellLoad(flag_cell), bool_ty, OriginId(0));
        b.effect(
            u_head,
            OpKind::CellStore {
                cell: flag_cell,
                v: t_bool,
            },
            OriginId(0),
        );
        let eq = b.op(
            u_head,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: loaded,
                r: t_bool,
                ty: bool_ty,
            },
            bool_ty,
            OriginId(0),
        );
        b.terminate(
            u_head,
            RTerm::Switch {
                scrut: eq,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase::bare(1, u_a)],
                default: BlockTarget::bare(u_b),
            },
        );
        b.effect(
            u_a,
            OpKind::Drop {
                root: Root::Value(zero),
                path: Vec::new(),
                glue: DropGlue::None,
            },
            OriginId(0),
        );
        b.terminate(u_a, RTerm::Goto(BlockTarget::bare(u_tail)));
        b.terminate(u_b, RTerm::Goto(BlockTarget::bare(u_tail)));
        b.terminate(u_tail, RTerm::Throw(None));
        let valid_func = b.finish();

        let site = [InvokePrunedSite {
            block: FuncBuilder::ENTRY,
            reason: InvokePruneReason::NoopUnwindChain,
        }];
        let empty_table = BTreeMap::new();
        let empty_funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        let empty_live = BTreeSet::new();
        check_invoke_pruning(
            &valid_func,
            &interns,
            &site,
            &empty_table,
            &empty_funcs,
            &empty_live,
            &[],
        )
        .expect("witness must accept sound branching cleanup DAG");

        let mut cyc = valid_func;
        cyc.blocks[u_a].term = RTerm::Goto(BlockTarget::bare(u_head));
        let err = check_invoke_pruning(
            &cyc,
            &interns,
            &site,
            &empty_table,
            &empty_funcs,
            &empty_live,
            &[],
        )
        .expect_err("witness must reject cycle in cleanup DAG");
        assert!(err.to_string().contains("cycle"), "unexpected error: {err}");

        let mut esc = FuncBuilder::new(item, sig);
        let esc_cell = esc.cell(I32, true, OriginId(0));
        let val = esc.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar { bits: 7, bytes: 4 }),
            I32,
            OriginId(0),
        );
        esc.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(esc_cell), OriginId(0));
        let _raw = esc.op(
            FuncBuilder::ENTRY,
            OpKind::RawView {
                root: Root::Cell(esc_cell),
                path: Vec::new(),
                mutable: true,
            },
            raw_i32_ty,
            OriginId(0),
        );
        let en = esc.block();
        let eu = esc.block();
        esc.invoke_effect(
            FuncBuilder::ENTRY,
            ThrowingOpKind::Host {
                payload: host,
                args: Vec::new(),
            },
            OriginId(0),
            BlockTarget::bare(en),
            BlockTarget::bare(eu),
        );
        esc.terminate(en, RTerm::Return(Some(val)));
        esc.effect(
            eu,
            OpKind::CellStore {
                cell: esc_cell,
                v: val,
            },
            OriginId(0),
        );
        esc.terminate(eu, RTerm::Throw(None));
        let esc_func = esc.finish();
        let err = check_invoke_pruning(
            &esc_func,
            &interns,
            &site,
            &empty_table,
            &empty_funcs,
            &empty_live,
            &[],
        )
        .expect_err("witness must reject escaped cell store");
        assert!(
            err.to_string().contains("escaped cell"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn invoke_pruning_rejects_throwing_sysroot_helper_and_non_throwing_ops() {
        let mut interns = Interns::new();
        interns.intern_type(mk_int_desc(I32, true, 32));
        let bad_sym = interns.intern_str("bstr_utf8_bytes");

        // Non-throwing ops are structurally unrepresentable inside `InvokeOp` at compile time.
        assert!(InvokeOp::try_from_op(crate::jir::repr::Op::effect(
            OriginId(0),
            OpKind::CellAlloc(crate::jir::repr::CellId(0)),
        ))
        .is_err());

        let bad_op = ThrowingOpKind::Call {
            callee: RCallee::Runtime {
                member: bad_sym,
                sysroot: true,
            },
            semantic: CallSemantic::Ordinary,
            args: Vec::new(),
            track_caller: CallerLocation::None,
        };
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 250,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature::default(),
                arguments: Vec::new(),
                result: I32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let normal = b.block();
        let unwind = b.block();
        let zero = b.op(
            normal,
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
            I32,
            OriginId(0),
        );
        b.terminate(
            entry,
            RTerm::Invoke {
                op: Box::new(InvokeOp::effect(OriginId(0), bad_op)),
                normal: BlockTarget::bare(normal),
                unwind: BlockTarget::bare(unwind),
            },
        );
        b.terminate(normal, RTerm::Return(Some(zero)));
        b.terminate(unwind, RTerm::Throw(None));
        let func = b.finish();

        let err = check_invoke_pruning::<Func>(
            &func,
            &interns,
            &[InvokePrunedSite {
                block: entry,
                reason: InvokePruneReason::ProtectedOpCannotThrow,
            }],
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeSet::new(),
            &[],
        )
        .expect_err("throwing sysroot helper op must fail invoke witness check");
        assert!(matches!(err, WitnessFailure::InvokePrune(_)));
    }

    #[test]
    fn vtable_pic_guard_witness_accepts_valid_entries_and_rejects_corrupted_targets() {
        use std::sync::Arc;

        use mires_object::item::{ItemKind, JsName};
        use mires_object::jir::interns::StrId;
        use mires_object::jir::origin::OriginTable;
        use mires_object::jir::semantic::{Body, DirectItemRef, VtableBody, VtableMethod};
        use mires_object::jir::summary::ItemSummary;

        use crate::item::{ItemMap, LinkItem, LinkJir, Linkage};

        let make_item =
            |name: &str, drop_fn: Option<&str>, methods: &[Option<&str>]| -> (JsName, LinkItem) {
                let mut interns = Interns::new();
                let drop_in_place = drop_fn.map(|d| DirectItemRef {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 10,
                        },
                        instantiation: 0,
                    },
                    link_name: interns.intern_str(d),
                });
                let vmethods: Vec<VtableMethod> = methods
                    .iter()
                    .enumerate()
                    .map(|(i, m)| match m {
                        Some(sym) => VtableMethod::Method(DirectItemRef {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 2,
                                    local_hash: 20 + i as u64,
                                },
                                instantiation: 0,
                            },
                            link_name: interns.intern_str(sym),
                        }),
                        None => VtableMethod::Vacant,
                    })
                    .collect();
                let body = Body::Vtable(VtableBody {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 1,
                        },
                        instantiation: 0,
                    },
                    concrete: I32,
                    trait_ref: Some(DefinitionId {
                        crate_id: 2,
                        local_hash: 99,
                    }),
                    drop_in_place,
                    size: 4,
                    align: std::num::NonZeroU64::new(4).expect("non-zero"),
                    methods: vmethods,
                });
                let js_name = JsName::new(name.to_owned());
                let jir = LinkJir::from_decoded(
                    ItemSummary::synthetic_available(js_name.clone(), Some(body.item()))
                        .with_kind(ItemKind::Vtable),
                    body,
                    OriginTable::empty(StrId(0)),
                    Arc::new(interns),
                );
                let item = LinkItem {
                    name: js_name.clone(),
                    kind: ItemKind::Vtable,
                    js: String::new(),
                    refs: BTreeSet::new(),
                    zombies: Vec::new(),
                    linkage: Linkage::internal(),
                    debug_path: String::new(),
                    crate_name: String::new(),
                    synthesized: None,
                    map: ItemMap::default(),
                    dts: None,
                    optimization: Default::default(),
                    allocator_provider: Default::default(),
                    jir,
                };
                (js_name, item)
            };

        let mut items = BTreeMap::new();
        let (vt_drop, item_drop) = make_item("vt_with_drop", Some("drop_a"), &[Some("fn_a")]);
        let (vt_noop, item_noop) = make_item("vt_noop_drop", None, &[Some("fn_b"), None]);
        items.insert(vt_drop.clone(), item_drop);
        items.insert(vt_noop.clone(), item_noop);

        // Positive: method slot 3, non-empty drop slot 0, and no-op drop slot 0 all pass.
        let valid_batch = [
            VtablePicGuard {
                vtable: vt_drop.clone(),
                slot: 3,
                target: Some(JsName::from("fn_a")),
            },
            VtablePicGuard {
                vtable: vt_drop.clone(),
                slot: 0,
                target: Some(JsName::from("drop_a")),
            },
            VtablePicGuard {
                vtable: vt_noop.clone(),
                slot: 0,
                target: None,
            },
            VtablePicGuard {
                vtable: vt_noop.clone(),
                slot: 3,
                target: Some(JsName::from("fn_b")),
            },
        ];
        assert!(Witness::from(valid_batch[0].clone()).is_renumber_safe());
        assert!(!Witness::from(valid_batch[0].clone()).is_anchored());
        check_vtable_pic_witnesses(&valid_batch, &items)
            .expect("valid VtablePicGuard batch must pass");

        // Negative 1: corrupted method target name.
        assert!(matches!(
            check_vtable_pic_guard(&vt_drop, 3, Some(&JsName::from("fn_wrong")), &items),
            Err(WitnessFailure::VtablePicGuard(_))
        ));
        // Negative 2: corrupted drop target name.
        assert!(matches!(
            check_vtable_pic_guard(&vt_drop, 0, Some(&JsName::from("drop_wrong")), &items),
            Err(WitnessFailure::VtablePicGuard(_))
        ));
        // Negative 3: claiming no-op drop when vtable has a real drop_in_place.
        assert!(matches!(
            check_vtable_pic_guard(&vt_drop, 0, None, &items),
            Err(WitnessFailure::VtablePicGuard(_))
        ));
        // Negative 4: claiming a drop fn when vtable has no drop_in_place.
        assert!(matches!(
            check_vtable_pic_guard(&vt_noop, 0, Some(&JsName::from("drop_a")), &items),
            Err(WitnessFailure::VtablePicGuard(_))
        ));
        // Negative 5: invalid header slots (1, 2), absent method slot (4), and out-of-bounds (9).
        for bad_slot in [1u32, 2, 4, 9] {
            assert!(matches!(
                check_vtable_pic_guard(&vt_noop, bad_slot, Some(&JsName::from("fn_b")), &items),
                Err(WitnessFailure::VtablePicGuard(_))
            ));
        }
        // Negative 6: missing vtable item.
        assert!(matches!(
            check_vtable_pic_guard(
                &JsName::from("vt_missing"),
                3,
                Some(&JsName::from("fn_a")),
                &items
            ),
            Err(WitnessFailure::VtablePicGuard(_))
        ));
        // Negative 7: general fault injection forces rollback even on a valid batch.
        let _fault = ScopedWitnessFault::new("all");
        let err = check_vtable_pic_witnesses(&valid_batch, &items)
            .expect_err("general witness fault injection must reject valid VtablePicGuard batch");
        assert!(matches!(err.cause, WitnessFailure::VtablePicGuard(_)));
    }

    #[test]
    fn witnessed_pass_lifecycle_transitions_close_cleanly() {
        let tbl = table();
        let func = empty();

        // 1. `finish_unchanged` closes cleanly and returns the owned target.
        let epoch = WitnessedPass::begin(func.clone());
        let returned = epoch.finish_unchanged();
        assert_eq!(returned.blocks.len(), func.blocks.len());

        // 2. `finish_and_check` checks recorded closed witnesses and returns target on Ok.
        let mut epoch = WitnessedPass::begin(func.clone());
        epoch.record_closed(ClosedWitness::ConstFold {
            op: CmpOp::Eq,
            ty: I32,
            l: ScalarBits {
                bits: 3,
                bytes: IntBytes::B4,
            },
            r: ScalarBits {
                bits: 3,
                bytes: IntBytes::B4,
            },
            result: true,
        });
        let returned = epoch
            .finish_and_check(|batch, _| check_closed(&batch.closed, &tbl))
            .expect("valid closed witness passes");
        assert_eq!(returned.blocks.len(), func.blocks.len());

        // 3. `abort` discards unchecked witnesses cleanly without panicking.
        let mut epoch = WitnessedPass::begin(func.clone());
        epoch.record_closed(ClosedWitness::ConstFold {
            op: CmpOp::Eq,
            ty: I32,
            l: ScalarBits {
                bits: 3,
                bytes: IntBytes::B4,
            },
            r: ScalarBits {
                bits: 4,
                bytes: IntBytes::B4,
            },
            result: true,
        });
        epoch.abort();

        // 4. `try_step` error path automatically closes the epoch without panicking.
        let err: Result<(WitnessedPass<Func>, ()), &'static str> =
            WitnessedPass::begin(func).try_step(|_, _| Err("step failed"));
        assert_eq!(err.err(), Some("step failed"));
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "WitnessedPass dropped without calling")]
    fn witnessed_pass_drop_without_closing_panics_even_when_empty() {
        let _unclosed = WitnessedPass::begin(empty());
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "WitnessedPass dropped without calling")]
    fn witnessed_pass_drop_with_unchecked_witnesses_panics() {
        let mut epoch = WitnessedPass::begin(empty());
        epoch.record_closed(ClosedWitness::ConstFold {
            op: CmpOp::Eq,
            ty: I32,
            l: ScalarBits {
                bits: 1,
                bytes: IntBytes::B4,
            },
            r: ScalarBits {
                bits: 1,
                bytes: IntBytes::B4,
            },
            result: true,
        });
    }
}
