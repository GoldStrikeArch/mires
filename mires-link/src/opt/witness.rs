//! Small-TCB optimizer witness verification.
//!
//! Semantic rewrites record a [`Witness`] (and whole-program `prune_invoke` records
//! [`InvokePrunedSite`]s). When [`enabled`] is true, [`check_all_with_effects`] and
//! [`check_invoke_pruning_with_program`] validate those claims; any failure declines the rewrite
//! with `proof.witness` so the function rolls back cleanly.

use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::num::NonZeroU128;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::OnceLock;

use crate::analysis::arena::{ArenaFieldKind, ProgramBoundsFacts};
use crate::analysis::effects::Summaries as EffectsSummaries;
use crate::analysis::heap::is_global_vec_ty;
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::repr::{Carrier, CellId, Func, OpKind, Proj, RBlockId, RTerm, Root, ValueId};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, DefinitionId, ItemId, StandardOperation, TypeId,
    UnaryOp,
};
use crate::jir::types::TypeKind;
use crate::jir::TypeTable;

use super::cfg::{mask, mask_bits, sign_extend, Cfg, DefUse};
use super::prune_invoke;

/// Comparison operator carried by [`Witness::ConstFold`] and [`Witness::AlignedPrefix`].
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

/// Pure wrapping integer arithmetic operator carried by [`Witness::ConstArithFold`].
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

/// Raw scalar constant bits paired with their byte width for [`Witness::ConstFold`] and
/// [`Witness::ConstArithFold`].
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
    InvokePrune(String),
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
            Self::InvokePrune(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for WitnessFailure {}

/// One recorded semantic rewrite whose claim can be checked before committing the pass.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Witness {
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
}

/// The evidence a [`Witness::BoundsRemoved`] carries.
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

/// Epoch-bound witness batch borrowing a [`Func`] exclusively until [`Self::finish_and_check`]
/// consumes it by move.
///
/// While a `WitnessedPass<'f>` is alive, the function cannot be passed to any renumbering pass
/// (such as `dce`) because `&'f mut Func` is exclusively held inside the batch. Calling
/// [`Self::finish_and_check`] verifies all accumulated witnesses against the function's current
/// block and value IDs before releasing the borrow.
#[must_use = "witnesses must be verified via finish_and_check before any renumbering pass"]
pub(crate) struct WitnessedPass<'f> {
    func: &'f mut Func,
    witnesses: Vec<Witness>,
    checked: bool,
}

impl<'f> WitnessedPass<'f> {
    /// Opens a witness-recording epoch over `func`.
    pub(crate) fn new(func: &'f mut Func) -> Self {
        Self {
            func,
            witnesses: Vec::new(),
            checked: false,
        }
    }

    /// Exclusively borrows the function inside this epoch.
    pub(crate) fn func_mut(&mut self) -> &mut Func {
        self.func
    }

    /// Records a witness produced against the current function epoch.
    pub(crate) fn record(&mut self, witness: Witness) {
        self.witnesses.push(witness);
    }

    /// Splits the function and witness accumulator borrows for passes taking `(&mut Func, &mut Vec<Witness>)`.
    pub(crate) fn split_mut(&mut self) -> (&mut Func, &mut Vec<Witness>) {
        (self.func, &mut self.witnesses)
    }

    /// Consumes this epoch by move, verifying all recorded witnesses against the function before
    /// releasing `&'f mut Func` back to the caller.
    pub(crate) fn finish_and_check<E>(
        mut self,
        check: impl FnOnce(&mut [Witness], &Func) -> Result<(), E>,
    ) -> Result<(), E> {
        self.checked = true;
        check(&mut self.witnesses, self.func)
    }
}

impl Drop for WitnessedPass<'_> {
    fn drop(&mut self) {
        debug_assert!(
            self.checked || self.witnesses.is_empty() || std::thread::panicking(),
            "WitnessedPass dropped with {} unchecked witnesses",
            self.witnesses.len()
        );
    }
}

impl Witness {
    /// Checks this witness's claim against `func`.
    #[cfg(test)]
    pub fn check(&self, func: &Func, table: &TypeTable) -> Result<(), WitnessFailure> {
        self.check_with_context(func, table, None)
    }

    /// Checks this witness's claim with optional whole-program [`ProgramBoundsFacts`].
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
            Self::ConstFold {
                op,
                ty,
                l,
                r,
                result,
            } => check_const_fold(*op, *ty, *l, *r, *result, cx.table),
            Self::ConstArithFold {
                op,
                ty,
                l,
                r,
                result,
            } => check_const_arith_fold(*op, *ty, *l, *r, *result, cx.table),
            Self::BranchFold {
                scrut,
                bytes,
                cases,
                default,
                taken,
            } => check_branch_fold(*scrut, *bytes, cases, *default, *taken),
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
        }
    }
}

/// Checks every witness; the first failure names the witness and the reason.
pub fn check_all(
    witnesses: &[Witness],
    func: &Func,
    table: &TypeTable,
) -> Result<(), RecordedWitnessError> {
    check_all_with_effects(witnesses, func, table, None, None, None)
}

/// Checks every witness with optional whole-program [`ProgramBoundsFacts`].
#[cfg(test)]
pub fn check_all_with_context(
    witnesses: &[Witness],
    func: &Func,
    table: &TypeTable,
    arena_facts: Option<&ProgramBoundsFacts>,
) -> Result<(), RecordedWitnessError> {
    check_all_with_effects(witnesses, func, table, None, arena_facts, None)
}

/// Checks every witness with optional `Interns` and whole-program [`ProgramBoundsFacts`].
pub fn check_all_with_interns(
    witnesses: &[Witness],
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    arena_facts: Option<&ProgramBoundsFacts>,
) -> Result<(), RecordedWitnessError> {
    check_all_with_effects(witnesses, func, table, interns, arena_facts, None)
}

/// Checks every witness with optional `Interns`, whole-program [`ProgramBoundsFacts`], and
/// interprocedural [`EffectsSummaries`].
pub fn check_all_with_effects(
    witnesses: &[Witness],
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    arena_facts: Option<&ProgramBoundsFacts>,
    _effects: Option<&EffectsSummaries>,
) -> Result<(), RecordedWitnessError> {
    let cx = WitnessCheckCx::new(func, table, interns);
    for witness in witnesses {
        witness
            .check_with_cx(&cx, arena_facts)
            .map_err(|cause| RecordedWitnessError {
                witness: Box::new(witness.clone()),
                cause,
            })?;
    }
    Ok(())
}

/// Typed encoding of the process-wide strict-zero-witness-failure CLI override.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum StrictOverride {
    Defer = 0,
    ForceOff = 1,
    ForceOn = 2,
}

impl StrictOverride {
    const fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::ForceOff,
            2 => Self::ForceOn,
            _ => Self::Defer,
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
/// `--no-assert-zero-witness-failures`, encoded as [`StrictOverride`].
static STRICT_CLI_OVERRIDE: AtomicU8 = AtomicU8::new(StrictOverride::Defer as u8);

fn parse_env_flag(value: &std::ffi::OsStr) -> bool {
    let s = value.to_string_lossy();
    let trimmed = s.trim();
    !(trimmed.is_empty()
        || trimmed == "0"
        || trimmed.eq_ignore_ascii_case("false")
        || trimmed.eq_ignore_ascii_case("off")
        || trimmed.eq_ignore_ascii_case("no"))
}

/// RAII guard that temporarily overrides strict zero-witness-failure mode for the duration of a
/// link call and restores the prior override on drop.
pub struct StrictZeroFailuresGuard {
    previous: Option<StrictOverride>,
}

impl StrictZeroFailuresGuard {
    /// Installs `override_strict` when `Some`, or returns a no-op guard when `None`.
    pub fn scoped(override_strict: Option<bool>) -> Self {
        let Some(strict) = override_strict else {
            return Self { previous: None };
        };
        let next = if strict {
            StrictOverride::ForceOn
        } else {
            StrictOverride::ForceOff
        };
        Self {
            previous: Some(next.swap()),
        }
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
    match StrictOverride::load() {
        StrictOverride::ForceOff => return false,
        StrictOverride::ForceOn => return true,
        StrictOverride::Defer => {}
    }
    static STRICT_ENV: OnceLock<bool> = OnceLock::new();
    *STRICT_ENV.get_or_init(|| {
        std::env::var_os("MIRES_WITNESS_STRICT")
            .or_else(|| std::env::var_os("MIRES_ASSERT_ZERO_WITNESS_FAILURES"))
            .is_some_and(|v| parse_env_flag(&v))
    })
}

/// Whether witness verification runs: always in debug builds, whenever strict zero-witness
/// enforcement is active, and wherever `MIRES_WITNESS_CHECK` is truthy.
pub fn enabled() -> bool {
    if cfg!(debug_assertions) || strict_zero_failures() {
        return true;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED
        .get_or_init(|| std::env::var_os("MIRES_WITNESS_CHECK").is_some_and(|v| parse_env_flag(&v)))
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
        std::env::var_os("MIRES_WITNESS_FAULT")
            .and_then(|v| WitnessFaultTarget::parse(&v.to_string_lossy()))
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

/// Lightweight structural and guard verification for [`Witness::BoundsRemoved`].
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
                    if let Some(OpKind::Call {
                        semantic:
                            CallSemantic::Standard(
                                StandardOperation::VecWithCapacity | StandardOperation::VecFromElem,
                            ),
                        args: cargs,
                        ..
                    }) = cx.def_kind(cx.peel(recv))
                    {
                        if let Some(&n) = cargs.last() {
                            v = n;
                            continue;
                        }
                    }
                }
            }
            _ => {}
        }
        break;
    }
    cx.peel(v)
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
                            if let Some(OpKind::Call {
                                semantic:
                                    CallSemantic::Standard(
                                        StandardOperation::VecFromElem
                                        | StandardOperation::VecWithCapacity,
                                    ),
                                args,
                                ..
                            }) = cx.def_kind(cx.peel(*v))
                            {
                                if args
                                    .last()
                                    .is_some_and(|&n| same_ssa_value(cx, n, other, 0))
                                {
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

/// Conservative upper-bound check used for interval-bridged `Dominating` witnesses (`index <= bound`
/// where `index` and `fact_x` have different affine bases, e.g. `index = 3`, `fact_x = 4 <= len`).
fn witness_upper_bound_at(cx: &WitnessCheckCx<'_>, block: RBlockId, v: ValueId) -> Option<u128> {
    let p = cx.peel(v);
    if let Some(c) = cx.const_unsigned(p) {
        return Some(c);
    }
    let mut hi = cx.unsigned_bits(p).map(width_max)?;
    match cx.def_kind(p) {
        Some(OpKind::Binary {
            op: BinaryOp::BitAnd,
            l,
            r,
            ..
        }) => {
            if let Some(m) = cx.const_unsigned(*l) {
                hi = hi.min(m);
            }
            if let Some(m) = cx.const_unsigned(*r) {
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
            op: BinaryOp::Shr | BinaryOp::ShrUnchecked,
            l,
            r,
            ty,
        }) => {
            if let (Some((false, bits)), Some(shift)) =
                (cx.table.int_info(*ty), cx.const_unsigned(*r))
            {
                if shift < u128::from(bits) {
                    let l_hi = cx.const_unsigned(*l).unwrap_or_else(|| width_max(bits));
                    hi = hi.min(l_hi >> shift);
                }
            }
        }
        Some(OpKind::Cast {
            kind: CastKind::IntToInt,
            v: src,
            from,
            ..
        }) => {
            if let Some((false, from_bits)) = cx.table.int_info(*from) {
                hi = hi.min(width_max(from_bits));
            }
            if let Some(c) = cx.const_unsigned(*src) {
                hi = hi.min(c);
            }
        }
        _ => {}
    }
    // Check dominating constant comparisons on `p` (e.g. `if i < 4 { ... }` or `Assert(i < 4)`).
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
                                cx.const_unsigned(*r).and_then(|c| c.checked_sub(1))
                            }
                            (true, BinaryOp::Gt) | (false, BinaryOp::Le)
                                if same_ssa_value(cx, *r, p, 0) =>
                            {
                                cx.const_unsigned(*l).and_then(|c| c.checked_sub(1))
                            }
                            (true, BinaryOp::Le) | (false, BinaryOp::Gt)
                                if same_ssa_value(cx, *l, p, 0) =>
                            {
                                cx.const_unsigned(*r)
                            }
                            (true, BinaryOp::Ge) | (false, BinaryOp::Lt)
                                if same_ssa_value(cx, *r, p, 0) =>
                            {
                                cx.const_unsigned(*l)
                            }
                            (true, BinaryOp::Eq) | (false, BinaryOp::Ne) => {
                                if same_ssa_value(cx, *l, p, 0) {
                                    cx.const_unsigned(*r)
                                } else if same_ssa_value(cx, *r, p, 0) {
                                    cx.const_unsigned(*l)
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
                                        cx.const_unsigned(*r).and_then(|c| c.checked_sub(1))
                                    }
                                    (true, BinaryOp::Gt) | (false, BinaryOp::Le)
                                        if same_ssa_value(cx, *r, p, 0) =>
                                    {
                                        cx.const_unsigned(*l).and_then(|c| c.checked_sub(1))
                                    }
                                    (true, BinaryOp::Le) | (false, BinaryOp::Gt)
                                        if same_ssa_value(cx, *l, p, 0) =>
                                    {
                                        cx.const_unsigned(*r)
                                    }
                                    (true, BinaryOp::Ge) | (false, BinaryOp::Lt)
                                        if same_ssa_value(cx, *r, p, 0) =>
                                    {
                                        cx.const_unsigned(*l)
                                    }
                                    (true, BinaryOp::Eq) | (false, BinaryOp::Ne) => {
                                        if same_ssa_value(cx, *l, p, 0) {
                                            cx.const_unsigned(*r)
                                        } else if same_ssa_value(cx, *r, p, 0) {
                                            cx.const_unsigned(*l)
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
            let idx_hi_ok =
                witness_upper_bound_at(cx, block, index).is_some_and(|hi| hi <= offset_index);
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
            && witness_upper_bound_at(cx, block, index).is_some_and(|hi| hi <= offset_index);
        req(
            matches_len && idx_hi_ok,
            "switch guard scrutinee does not establish length bound for index",
        )
    }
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

/// Checks algebraic polarity and operand validity for [`Witness::AlignedPrefix`].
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

/// Structural verification for [`Witness::SliceCursorLoop`].
fn check_slice_cursor_loop(
    cx: &WitnessCheckCx<'_>,
    witness: &Witness,
) -> Result<(), WitnessFailure> {
    let &Witness::SliceCursorLoop {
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
        let (func, table) = (empty(), table());
        let fold = |result| Witness::ConstFold {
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
        assert!(fold(true).check(&func, &table).is_ok());
        assert!(fold(false).check(&func, &table).is_err());
    }

    #[test]
    fn const_arith_fold_reevaluates_wrapping_and_guards_div_overflow() {
        let func = empty();
        let mut tbl = table();
        let u8_ty = TypeId(10);
        let i8_ty = TypeId(11);
        let i128_ty = TypeId(12);
        tbl.insert(mk_int_desc(u8_ty, false, 8));
        tbl.insert(mk_int_desc(i8_ty, true, 8));
        tbl.insert(mk_int_desc(i128_ty, true, 128));

        assert!(Witness::ConstArithFold {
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
        .check(&func, &tbl)
        .is_ok());
        assert!(Witness::ConstArithFold {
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
        .check(&func, &tbl)
        .is_err());

        assert!(Witness::ConstArithFold {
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
        .check(&func, &tbl)
        .is_ok());

        for bad in [
            Witness::ConstArithFold {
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
            Witness::ConstArithFold {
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
            Witness::ConstArithFold {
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
            assert!(bad.check(&func, &tbl).is_err());
        }
    }

    #[test]
    fn branch_fold_reselects_the_case() {
        let (func, table) = (empty(), table());
        let fold = |taken| Witness::BranchFold {
            scrut: 0x1_0000_0001,
            bytes: IntBytes::B4,
            cases: vec![(1, RBlockId(7)), (2, RBlockId(8))],
            default: RBlockId(9),
            taken: RBlockId(taken),
        };
        assert!(fold(7).check(&func, &table).is_ok());
        assert!(fold(9).check(&func, &table).is_err());
    }

    #[test]
    fn parse_env_flag_distinguishes_truthy_and_falsy_values() {
        use std::ffi::OsStr;
        assert!(parse_env_flag(OsStr::new("1")));
        assert!(parse_env_flag(OsStr::new("true")));
        assert!(parse_env_flag(OsStr::new("ON")));
        assert!(parse_env_flag(OsStr::new("yes")));
        assert!(!parse_env_flag(OsStr::new("")));
        assert!(!parse_env_flag(OsStr::new("0")));
        assert!(!parse_env_flag(OsStr::new("false")));
        assert!(!parse_env_flag(OsStr::new("OFF")));
        assert!(!parse_env_flag(OsStr::new("no")));
    }

    #[test]
    fn strict_zero_failures_guard_restores_previous_state() {
        let before = StrictOverride::load();
        {
            let _noop = StrictZeroFailuresGuard::scoped(None);
            assert_eq!(StrictOverride::load(), before);
            let _on = StrictZeroFailuresGuard::scoped(Some(true));
            assert_eq!(StrictOverride::load(), StrictOverride::ForceOn);
            {
                let _off = StrictZeroFailuresGuard::scoped(Some(false));
                assert_eq!(StrictOverride::load(), StrictOverride::ForceOff);
            }
            assert_eq!(StrictOverride::load(), StrictOverride::ForceOn);
        }
        assert_eq!(StrictOverride::load(), before);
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
            [Witness::BoundsRemoved {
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
        assert!(check_all(&mk(c3, c8, 3, 8), &func, &tbl).is_ok());
        assert!(check_all(&mk(c3, c8, 5, 6), &func, &tbl).is_ok());
        assert!(check_all(&mk(c10, c8, 3, 8), &func, &tbl).is_err());
        assert!(check_all(&mk(c10_copy, c8, 3, 8), &func, &tbl).is_err());
        assert!(check_all(&mk(c3, c4, 3, 8), &func, &tbl).is_err());
        assert!(check_all(&mk(c3, c4_copy, 3, 8), &func, &tbl).is_err());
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
            [Witness::BoundsRemoved {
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

        assert!(check_all(
            &witness_at(target, i, guarded, cond_a, 0, 0, true),
            &func,
            &tbl
        )
        .is_ok());
        assert!(check_all(
            &witness_at(merged, j, other, cond_b, 0, 0, true),
            &func,
            &tbl
        )
        .is_ok());
        assert!(check_all(
            &witness_at(other, i, other, cond_a, 0, 0, true),
            &func,
            &tbl
        )
        .is_err());
        assert!(check_all(
            &witness_at(target, i, guarded, cond_b, 0, 0, true),
            &func,
            &tbl
        )
        .is_err());
        assert!(check_all(
            &witness_at(other, i, entry, cond_a, 0, 0, true),
            &func,
            &tbl
        )
        .is_err());
        assert!(check_all(
            &witness_at(merged, j, merged, cond_b, 0, 0, true),
            &func,
            &tbl
        )
        .is_err());
        assert!(check_all(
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
            [Witness::BoundsRemoved {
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
        assert!(check_all(&mk(i, c_len_gt_i, 0, 0, true), &func, &tbl).is_ok());
        assert!(check_all(&mk(i_plus_1, c_i_plus_2_le_len, 1, 2, false), &func, &tbl).is_ok());
        assert!(check_all(&mk(i, c_i_plus_2_le_len, 0, 2, false), &func, &tbl).is_ok());

        // Invalid: reversed (`len < i`), wrong direction (`i > len`), wrong index (`j < len`),
        // wrong length (`i < other_len`), and insufficient offset (`len > i` for `i + 1 < len`).
        assert!(check_all(&mk(i, c_len_lt_i, 0, 0, true), &func, &tbl).is_err());
        assert!(check_all(&mk(i, c_i_gt_len, 0, 0, true), &func, &tbl).is_err());
        assert!(check_all(&mk(i, c_j_lt_len, 0, 0, true), &func, &tbl).is_err());
        assert!(check_all(&mk(i, c_i_lt_other, 0, 0, true), &func, &tbl).is_err());
        assert!(check_all(&mk(i_plus_1, c_len_gt_i, 0, 0, true), &func, &tbl).is_err());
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

        let bad_bitmask = [Witness::BoundsRemoved {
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
        assert!(check_all_with_context(&bad_bitmask, &func, &tbl, None).is_err());

        let node_def = DefinitionId {
            crate_id: 7,
            local_hash: 99,
        };
        let arena_w = [Witness::BoundsRemoved {
            block: FuncBuilder::ENTRY,
            index: x,
            length: len,
            fact: BoundsFact::MonotoneArena {
                elem_def: node_def,
                sentinel: None,
                source: ArenaIndexSource::Field(0),
            },
        }];
        assert!(check_all_with_context(&arena_w, &func, &tbl, None).is_err());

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
        assert!(check_all_with_context(&arena_w, &func, &tbl, Some(&facts)).is_err());

        let arena_bogus_guard = [Witness::BoundsRemoved {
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
        assert!(check_all_with_context(&arena_bogus_guard, &func, &tbl, Some(&facts)).is_err());

        let bad_local_vec = [Witness::BoundsRemoved {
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
        assert!(check_all_with_context(&bad_local_vec, &func, &tbl, None).is_err());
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
            let w = Witness::SliceCursorLoop {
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
        assert!(check_all(&[ok_w], &ok_func, &tbl).is_ok());

        let (bad_init_func, bad_init_w) = build(1, 1);
        assert!(check_all(&[bad_init_w], &bad_init_func, &tbl).is_err());

        let (bad_step_func, bad_step_w) = build(0, 2);
        assert!(check_all(&[bad_step_w], &bad_step_func, &tbl).is_err());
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
}
