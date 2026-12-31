//! Independent checks for optimizer claims. Replay rejects an invalid candidate even when
//! the driver can recover the original function. [`strict_zero_failures`] also makes a
//! nonzero failure count a link error.

mod anchored;
mod bounds_check;
mod bounds_eval;
mod closed;
mod epoch;
mod invoke_prune;
mod loop_check;
#[cfg(test)]
mod tests;
mod value_equiv;
mod vtable_pic;

use std::fmt;
use std::num::NonZeroU128;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::OnceLock;

use crate::analysis::arena::ProgramBoundsFacts;
use crate::analysis::effects::Summaries as EffectsSummaries;
use crate::analysis::field_effects::FieldEffects;
use crate::jir::interns::Interns;
use crate::jir::repr::{CellId, Func, RBlockId, ValueId};
use crate::jir::semantic::{BinaryOp, DefinitionId, ItemId};
use crate::jir::TypeTable;

pub(crate) use anchored::corrupt_anchored;
pub use anchored::{check_anchored, check_anchored_with_all_facts, AnchoredWitness};
#[cfg(test)]
pub use anchored::{check_anchored_with_context, check_anchored_with_effects};
pub(crate) use closed::corrupt_closed;
pub use closed::{check_closed, ClosedWitness};
pub(crate) use epoch::WitnessedPass;
#[cfg(test)]
pub(crate) use invoke_prune::check_invoke_pruning;
#[expect(
    unused_imports,
    reason = "preserves opt::witness pub(crate) export surface"
)]
pub(crate) use invoke_prune::check_invoke_pruning_with_program;
pub(crate) use invoke_prune::{
    InvokeCheckProgram, InvokePruneReason, InvokePruneVerifier, InvokePrunedSite,
};
#[cfg_attr(
    not(test),
    expect(
        unused_imports,
        reason = "preserves opt::witness public export surface; exercised by witness unit tests"
    )
)]
pub use vtable_pic::check_vtable_pic_guard;
pub use vtable_pic::{check_vtable_pic_witnesses, VtablePicGuard};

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
        self.check_with_all_facts(func, table, interns, arena_facts, effects, None)
    }

    /// Verifies every witness in this batch with optional [`Interns`], [`ProgramBoundsFacts`],
    /// interprocedural [`EffectsSummaries`], and whole-program [`FieldEffects`].
    pub fn check_with_all_facts(
        &self,
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
        arena_facts: Option<&ProgramBoundsFacts>,
        effects: Option<&EffectsSummaries>,
        field_effects: Option<&FieldEffects>,
    ) -> Result<(), RecordedWitnessError> {
        check_closed(&self.closed, table)?;
        check_anchored_with_all_facts(
            &self.anchored,
            func,
            table,
            interns,
            arena_facts,
            effects,
            field_effects,
        )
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
    /// independently checked by `witness::bounds_check::check_bounds_chain`.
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
    Param {
        idx_param: usize,
    },
    CallReturn {
        callee: ItemId,
    },
    ReturnVecElem {
        callee: ItemId,
    },
    BlockParam {
        param: ValueId,
    },
    /// Whole-program closed-world non-empty slice / `Box<[T]>` / `Rc<[T]>` / `Vec<T>` ADT field
    /// `(elem_def, variant, field)` proving `index == 0 < field.len()`.
    NonEmptySliceField {
        variant: u32,
        field: u32,
    },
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

pub(super) fn current_witness_fault() -> Option<WitnessFaultTarget> {
    #[cfg(test)]
    if let Some(val) = TEST_WITNESS_FAULT.with(|cell| *cell.borrow()) {
        return Some(val);
    }
    env_witness_fault()
}
