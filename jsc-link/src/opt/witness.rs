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
use crate::jir::semantic::{BinaryOp, CastKind, ConstTree, DefinitionId, ItemId, TypeId};
use crate::jir::types::TypeKind;
use crate::jir::TypeTable;

use super::cfg::{mask, mask_bits, sign_extend, Cfg, DefUse};
use super::prune_invoke;

/// Raw scalar constant bits paired with their byte width for [`Witness::ConstFold`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScalarBits {
    pub bits: u128,
    pub bytes: u8,
}

/// Sentinel value paired with the dominating guard that ruled it out.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SentinelGuard {
    pub value: u128,
    pub block: RBlockId,
    pub cond: ValueId,
}

/// Constant subtraction offset on a [`BoundsFact::LocalBoundedVec`] index.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SubOffset {
    Zero,
    Guarded {
        offset: NonZeroU128,
        block: RBlockId,
        cond: ValueId,
    },
}

/// Failure returned by witness verification.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum WitnessError {
    /// Top-level witness check failure naming the failing witness and its cause.
    Witness {
        witness: Box<Witness>,
        cause: Box<WitnessError>,
    },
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
        block: RBlockId,
        cond: ValueId,
        detail: &'static str,
    },
    BoundsInvalid(&'static str),
    AlignedPrefix(&'static str),
    SliceCursorInvalid(&'static str),
    InvokePrune(String),
}

impl fmt::Display for WitnessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Witness { witness, cause } => write!(f, "{witness:?}: {cause}"),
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
                block,
                cond,
                detail,
            } => write!(f, "{role} guard bb{} v{}: {detail}", block.0, cond.0),
            Self::BoundsInvalid(msg) => write!(f, "BoundsRemoved: {msg}"),
            Self::AlignedPrefix(msg) => write!(f, "AlignedPrefix: {msg}"),
            Self::SliceCursorInvalid(msg) => write!(f, "SliceCursorLoop: {msg}"),
            Self::InvokePrune(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for WitnessError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Witness { cause, .. } => Some(cause.as_ref()),
            _ => None,
        }
    }
}

/// One recorded semantic rewrite whose claim can be checked before committing the pass.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Witness {
    /// A comparison of two integer/bool constants was folded to a boolean constant.
    ConstFold {
        op: BinaryOp,
        ty: TypeId,
        l: ScalarBits,
        r: ScalarBits,
        result: bool,
    },
    /// A pure wrapping integer binary arithmetic op of two constants was folded to a scalar
    /// constant.
    ConstArithFold {
        op: BinaryOp,
        ty: TypeId,
        l: ScalarBits,
        r: ScalarBits,
        result: ScalarBits,
    },
    /// A `Switch` on a known scrutinee took one edge.
    BranchFold {
        scrut: u128,
        bytes: u8,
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
        op: BinaryOp,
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
    /// Intervals prove `index <= index_hi < length_lo <= length`.
    Numeric { index_hi: u128, length_lo: u128 },
    /// A dominating comparison proves `base + offset_index < length` from `base + offset_fact`.
    Dominating {
        block: RBlockId,
        cond: ValueId,
        offset_index: u128,
        offset_fact: u128,
        strict: bool,
    },
    /// A downward-monotone loop induction parameter proves `param - sub_offset < length`.
    DownwardLoop {
        header: RBlockId,
        param: ValueId,
        guard_block: RBlockId,
        guard_cond: ValueId,
        sub_offset: u128,
        strict: bool,
    },
    /// Symbolic bitmask bound: `index` is `x & mask`, where `mask == len - 1` (`len >= 1`).
    Bitmask {
        and_val: ValueId,
        mask_val: ValueId,
        len_val: ValueId,
        nonzero_site: Option<(RBlockId, ValueId)>,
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

impl Witness {
    /// Checks this witness's claim against `func`.
    #[cfg(test)]
    pub fn check(&self, func: &Func, table: &TypeTable) -> Result<(), WitnessError> {
        self.check_with_context(func, table, None)
    }

    /// Checks this witness's claim with optional whole-program [`ProgramBoundsFacts`].
    #[cfg(test)]
    pub fn check_with_context(
        &self,
        func: &Func,
        table: &TypeTable,
        arena_facts: Option<&ProgramBoundsFacts>,
    ) -> Result<(), WitnessError> {
        self.check_with_cx(&WitnessCheckCx::new(func, table), arena_facts)
    }

    fn check_with_cx(
        &self,
        cx: &WitnessCheckCx<'_>,
        arena_facts: Option<&ProgramBoundsFacts>,
    ) -> Result<(), WitnessError> {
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
) -> Result<(), WitnessError> {
    check_all_with_effects(witnesses, func, table, None, None, None)
}

/// Checks every witness with optional whole-program [`ProgramBoundsFacts`].
#[cfg(test)]
pub fn check_all_with_context(
    witnesses: &[Witness],
    func: &Func,
    table: &TypeTable,
    arena_facts: Option<&ProgramBoundsFacts>,
) -> Result<(), WitnessError> {
    check_all_with_effects(witnesses, func, table, None, arena_facts, None)
}

/// Checks every witness with optional `Interns` and whole-program [`ProgramBoundsFacts`].
pub fn check_all_with_interns(
    witnesses: &[Witness],
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    arena_facts: Option<&ProgramBoundsFacts>,
) -> Result<(), WitnessError> {
    check_all_with_effects(witnesses, func, table, interns, arena_facts, None)
}

/// Checks every witness with optional `Interns`, whole-program [`ProgramBoundsFacts`], and
/// interprocedural [`EffectsSummaries`].
pub fn check_all_with_effects(
    witnesses: &[Witness],
    func: &Func,
    table: &TypeTable,
    _interns: Option<&Interns>,
    arena_facts: Option<&ProgramBoundsFacts>,
    _effects: Option<&EffectsSummaries>,
) -> Result<(), WitnessError> {
    let cx = WitnessCheckCx::new(func, table);
    for witness in witnesses {
        witness
            .check_with_cx(&cx, arena_facts)
            .map_err(|cause| WitnessError::Witness {
                witness: Box::new(witness.clone()),
                cause: Box::new(cause),
            })?;
    }
    Ok(())
}

/// Process-wide override set by `--assert-zero-witness-failures` /
/// `--no-assert-zero-witness-failures`: `0` = defer to env, `1` = force false, `2` = force true.
static STRICT_CLI_OVERRIDE: AtomicU8 = AtomicU8::new(0);

const STRICT_FORCE_OFF: u8 = 1;
const STRICT_FORCE_ON: u8 = 2;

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
    previous: Option<u8>,
}

impl StrictZeroFailuresGuard {
    /// Installs `override_strict` when `Some`, or returns a no-op guard when `None`.
    pub fn scoped(override_strict: Option<bool>) -> Self {
        let Some(strict) = override_strict else {
            return Self { previous: None };
        };
        let encoded = if strict {
            STRICT_FORCE_ON
        } else {
            STRICT_FORCE_OFF
        };
        Self {
            previous: Some(STRICT_CLI_OVERRIDE.swap(encoded, Ordering::Relaxed)),
        }
    }
}

impl Drop for StrictZeroFailuresGuard {
    fn drop(&mut self) {
        if let Some(prev) = self.previous {
            STRICT_CLI_OVERRIDE.store(prev, Ordering::Relaxed);
        }
    }
}

/// Whether a non-zero `witnesses.failed` count must fail the link with a diagnostic error.
pub fn strict_zero_failures() -> bool {
    if env_witness_fault().is_some() {
        return false;
    }
    match STRICT_CLI_OVERRIDE.load(Ordering::Relaxed) {
        STRICT_FORCE_OFF => return false,
        STRICT_FORCE_ON => return true,
        _ => {}
    }
    static STRICT_ENV: OnceLock<bool> = OnceLock::new();
    *STRICT_ENV.get_or_init(|| {
        std::env::var_os("RCGJS_WITNESS_STRICT")
            .or_else(|| std::env::var_os("RCGJS_ASSERT_ZERO_WITNESS_FAILURES"))
            .is_some_and(|v| parse_env_flag(&v))
    })
}

/// Whether witness verification runs: always in debug builds, whenever strict zero-witness
/// enforcement is active, and wherever `RCGJS_WITNESS_CHECK` is truthy.
pub fn enabled() -> bool {
    if cfg!(debug_assertions) || strict_zero_failures() {
        return true;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED
        .get_or_init(|| std::env::var_os("RCGJS_WITNESS_CHECK").is_some_and(|v| parse_env_flag(&v)))
}

/// Cached process-wide `RCGJS_WITNESS_FAULT` value, if set.
pub(crate) fn env_witness_fault() -> Option<&'static str> {
    static FAULT: OnceLock<Option<String>> = OnceLock::new();
    FAULT
        .get_or_init(|| {
            std::env::var_os("RCGJS_WITNESS_FAULT").map(|v| v.to_string_lossy().into_owned())
        })
        .as_deref()
}

#[cfg(test)]
std::thread_local! {
    static TEST_WITNESS_FAULT: std::cell::RefCell<Option<String>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(crate) struct ScopedWitnessFault {
    prev: Option<String>,
}

#[cfg(test)]
impl ScopedWitnessFault {
    pub(crate) fn new(val: &str) -> Self {
        let prev = TEST_WITNESS_FAULT.with(|cell| cell.borrow_mut().replace(val.to_owned()));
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

fn current_witness_fault() -> Option<String> {
    #[cfg(test)]
    if let Some(val) = TEST_WITNESS_FAULT.with(|cell| cell.borrow().clone()) {
        return Some(val);
    }
    env_witness_fault().map(str::to_owned)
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
    cfg: OnceCell<Cfg>,
    def_use: OnceCell<DefUse>,
}

impl<'a> WitnessCheckCx<'a> {
    fn new(func: &'a Func, table: &'a TypeTable) -> Self {
        Self {
            func,
            table,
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
            .filter(|(_, target, _)| *target == guard_block)
            .map(|(v, _, _)| Some(*v))
            .collect();
        if default.0 == guard_block {
            entering.push(None);
        }
        match entering.as_slice() {
            [Some(0)] => out.push(GuardPolarity::Bool(false)),
            [Some(1)] => out.push(GuardPolarity::Bool(true)),
            [None] if cases.iter().all(|(v, _, _)| *v == 0) => out.push(GuardPolarity::Bool(true)),
            [Some(_)] => out.push(GuardPolarity::IntCase),
            [None] => out.push(GuardPolarity::IntDefault),
            _ => {}
        }
        out
    }

    fn check_dominating_guard(
        &self,
        role: &'static str,
        guard_block: RBlockId,
        guard_cond: ValueId,
        target_block: RBlockId,
    ) -> Result<Vec<GuardPolarity>, WitnessError> {
        if self.func.blocks.get(guard_block).is_none() {
            return Err(WitnessError::MissingBlock(guard_block));
        }
        let invalid = |detail| WitnessError::GuardInvalid {
            role,
            block: guard_block,
            cond: guard_cond,
            detail,
        };
        if !self.cfg().doms.dominates(guard_block, target_block) {
            return Err(invalid("guard block does not dominate target block"));
        }
        let polarities = self.established_polarities(guard_block, guard_cond);
        if polarities.is_empty() {
            return Err(invalid("condition is not established at guard block"));
        }
        Ok(polarities)
    }
}

/// `ConstFold`: directly evaluates the folded integer/bool comparison.
fn check_const_fold(
    op: BinaryOp,
    ty: TypeId,
    l: ScalarBits,
    r: ScalarBits,
    result: bool,
    table: &TypeTable,
) -> Result<(), WitnessError> {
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
        (mask(l.bits, l.bytes) != 0).cmp(&(mask(r.bits, r.bytes) != 0))
    } else {
        return Err(WitnessError::ConstFold("unsupported operand type"));
    };
    let computed = match op {
        BinaryOp::Eq => ordering.is_eq(),
        BinaryOp::Ne => ordering.is_ne(),
        BinaryOp::Lt => ordering.is_lt(),
        BinaryOp::Le => ordering.is_le(),
        BinaryOp::Gt => ordering.is_gt(),
        BinaryOp::Ge => ordering.is_ge(),
        _ => return Err(WitnessError::ConstFold("unsupported comparison op")),
    };
    (computed == result)
        .then_some(())
        .ok_or(WitnessError::ConstFold("comparison result mismatch"))
}

/// `ConstArithFold`: directly evaluates a folded pure wrapping integer binary op.
fn check_const_arith_fold(
    op: BinaryOp,
    ty: TypeId,
    l: ScalarBits,
    r: ScalarBits,
    result: ScalarBits,
    table: &TypeTable,
) -> Result<(), WitnessError> {
    let req = |ok: bool, msg| ok.then_some(()).ok_or(WitnessError::ConstArithFold(msg));
    let (signed, bits) = table
        .int_info(ty)
        .ok_or(WitnessError::ConstArithFold("unsupported operand type"))?;
    req(
        matches!(bits, 8 | 16 | 32 | 64 | 128),
        "unsupported integer width",
    )?;
    let (ml, mr) = (mask_bits(l.bits, bits), mask_bits(r.bits, bits));
    let out_bits = match op {
        BinaryOp::Add | BinaryOp::AddUnchecked => mask_bits(ml.wrapping_add(mr), bits),
        BinaryOp::Sub | BinaryOp::SubUnchecked => mask_bits(ml.wrapping_sub(mr), bits),
        BinaryOp::Mul | BinaryOp::MulUnchecked => mask_bits(ml.wrapping_mul(mr), bits),
        BinaryOp::BitAnd => mask_bits(ml & mr, bits),
        BinaryOp::BitOr => mask_bits(ml | mr, bits),
        BinaryOp::BitXor => mask_bits(ml ^ mr, bits),
        BinaryOp::Shl | BinaryOp::ShlUnchecked | BinaryOp::Shr | BinaryOp::ShrUnchecked => {
            req(r.bytes != 0, "zero-width shift rhs")?;
            let shift = (mask(r.bits, r.bytes) as u32) & (bits - 1);
            match op {
                BinaryOp::Shl | BinaryOp::ShlUnchecked => mask_bits(ml.wrapping_shl(shift), bits),
                _ if signed => mask_bits((sign_extend(ml, bits) >> shift) as u128, bits),
                _ => mask_bits(ml >> shift, bits),
            }
        }
        BinaryOp::Div | BinaryOp::Rem => {
            let is_div = matches!(op, BinaryOp::Div);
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
        _ => return Err(WitnessError::ConstArithFold("unsupported binary op")),
    };
    let computed = ScalarBits {
        bits: out_bits,
        bytes: (bits / 8) as u8,
    };
    req(computed == result, "arithmetic result mismatch")
}

/// `BranchFold`: re-runs case selection over the recorded scrutinee and case table.
fn check_branch_fold(
    scrut: u128,
    bytes: u8,
    cases: &[(u128, RBlockId)],
    default: RBlockId,
    taken: RBlockId,
) -> Result<(), WitnessError> {
    let value = mask(scrut, bytes);
    let selected = cases
        .iter()
        .find(|(case, _)| mask(*case, bytes) == value)
        .map_or(default, |(_, target)| *target);
    (selected == taken)
        .then_some(())
        .ok_or(WitnessError::BranchFoldMismatch {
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
) -> Result<(), WitnessError> {
    let func = cx.func;
    let req = |ok: bool, msg| ok.then_some(()).ok_or(WitnessError::BoundsInvalid(msg));
    if func.blocks.get(block).is_none() {
        return Err(WitnessError::MissingBlock(block));
    }
    if (index.0 as usize) >= func.values.len() || (length.0 as usize) >= func.values.len() {
        return Err(WitnessError::OperandsOutOfRange);
    }
    let (Some(idx_bits), Some(len_bits)) = (cx.unsigned_bits(index), cx.unsigned_bits(length))
    else {
        return Err(WitnessError::BoundsInvalid(
            "operands are not unsigned integers",
        ));
    };

    match *fact {
        BoundsFact::Numeric {
            index_hi,
            length_lo,
        } => {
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
            block: fb,
            cond,
            offset_index,
            offset_fact,
            strict,
        } => check_bounds_dominating(cx, block, fb, cond, offset_index, offset_fact, strict),
        BoundsFact::DownwardLoop {
            header,
            param,
            guard_block,
            guard_cond,
            sub_offset,
            strict,
        } => {
            req(
                strict || sub_offset > 0,
                "non-strict downward loop requires sub_offset >= 1",
            )?;
            if func.blocks.get(header).is_none() {
                return Err(WitnessError::MissingBlock(header));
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
            cx.check_dominating_guard("downward loop", guard_block, guard_cond, block)?;
            Ok(())
        }
        BoundsFact::Bitmask {
            and_val,
            mask_val,
            len_val,
            nonzero_site,
        } => {
            if [and_val, mask_val, len_val]
                .iter()
                .any(|v| (v.0 as usize) >= func.values.len())
            {
                return Err(WitnessError::OperandsOutOfRange);
            }
            req(
                matches!(
                    cx.def_kind(cx.peel(and_val)),
                    Some(OpKind::Binary { op: BinaryOp::BitAnd, ty, .. })
                        if matches!(cx.table.int_info(*ty), Some((false, _)))
                ) && cx.unsigned_bits(len_val).is_some(),
                "bitmask value is not an unsigned BitAnd",
            )?;
            if let Some((nz_blk, nz_cond)) = nonzero_site {
                cx.check_dominating_guard("bitmask nonzero", nz_blk, nz_cond, block)?;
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

fn check_bounds_dominating(
    cx: &WitnessCheckCx<'_>,
    block: RBlockId,
    fact_block: RBlockId,
    cond: ValueId,
    offset_index: u128,
    offset_fact: u128,
    strict: bool,
) -> Result<(), WitnessError> {
    let implied = if strict {
        offset_index <= offset_fact
    } else {
        offset_index < offset_fact
    };
    if !implied {
        return Err(WitnessError::BoundsInvalid(
            "dominating offset does not imply assert offset",
        ));
    }
    let polarities = cx.check_dominating_guard("dominating fact", fact_block, cond, block)?;
    let req = |ok: bool, detail| {
        ok.then_some(()).ok_or(WitnessError::GuardInvalid {
            role: "dominating fact",
            block: fact_block,
            cond,
            detail,
        })
    };
    if let Some(OpKind::Binary { op, ty, .. }) = cx.def_kind(cx.peel(cond)) {
        req(
            matches!(cx.table.int_info(*ty), Some((false, _))),
            "guard comparison is not unsigned",
        )?;
        let ok = polarities.iter().any(|&pol| {
            matches!(
                (pol, strict, op),
                (GuardPolarity::Bool(true), true, BinaryOp::Lt | BinaryOp::Gt)
                    | (
                        GuardPolarity::Bool(false),
                        true,
                        BinaryOp::Ge | BinaryOp::Le
                    )
                    | (
                        GuardPolarity::Bool(true),
                        false,
                        BinaryOp::Le | BinaryOp::Ge | BinaryOp::Eq
                    )
                    | (
                        GuardPolarity::Bool(false),
                        false,
                        BinaryOp::Gt | BinaryOp::Lt | BinaryOp::Ne
                    )
            )
        });
        req(
            ok,
            "guard comparison polarity does not imply claimed relation",
        )
    } else {
        let only_default = polarities.iter().all(|&p| p == GuardPolarity::IntDefault);
        let only_int_case = polarities.iter().all(|&p| p == GuardPolarity::IntCase);
        req(
            !only_default && !(strict && only_int_case),
            "switch arm does not establish relation",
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
) -> Result<(), WitnessError> {
    let facts = arena_facts.ok_or(WitnessError::BoundsInvalid(
        "MonotoneArena witness requires whole-program arena facts",
    ))?;
    if let Some(SentinelGuard {
        block: s_blk,
        cond: s_cond,
        ..
    }) = sentinel
    {
        cx.check_dominating_guard("arena sentinel", s_blk, s_cond, block)?;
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
    ok.then_some(()).ok_or(WitnessError::BoundsInvalid(
        "MonotoneArena fact is not certified",
    ))
}

fn check_bounds_local_vec(
    cx: &WitnessCheckCx<'_>,
    block: RBlockId,
    vec_root: LocalVecRoot,
    load_val: ValueId,
    sub_offset: SubOffset,
) -> Result<(), WitnessError> {
    let req = |ok: bool, msg| ok.then_some(()).ok_or(WitnessError::BoundsInvalid(msg));
    let root_ty = match vec_root {
        LocalVecRoot::Cell(cell) => cx.func.cells.get(cell).map(|c| c.ty),
        LocalVecRoot::Value(val) => cx.func.values.get(val).map(|v| v.ty),
    }
    .ok_or(WitnessError::BoundsInvalid("local vec root is missing"))?;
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
    if let SubOffset::Guarded {
        block: g_blk,
        cond: g_cond,
        ..
    } = sub_offset
    {
        cx.check_dominating_guard("local vec sub-offset", g_blk, g_cond, block)?;
    }
    Ok(())
}

/// Checks algebraic polarity and operand validity for [`Witness::AlignedPrefix`].
fn check_aligned_prefix(
    cx: &WitnessCheckCx<'_>,
    left: ValueId,
    right: ValueId,
    op: BinaryOp,
    result: bool,
) -> Result<(), WitnessError> {
    let req = |ok: bool, msg| ok.then_some(()).ok_or(WitnessError::AlignedPrefix(msg));
    let (Some(lb), Some(rb)) = (cx.unsigned_bits(left), cx.unsigned_bits(right)) else {
        return Err(WitnessError::AlignedPrefix(
            "operands are not unsigned integers",
        ));
    };
    req(lb == rb, "operand widths differ")?;
    let expected = match op {
        BinaryOp::Le | BinaryOp::Ge => true,
        BinaryOp::Lt | BinaryOp::Gt => false,
        _ => return Err(WitnessError::AlignedPrefix("unsupported comparison op")),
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
fn check_slice_cursor_loop(cx: &WitnessCheckCx<'_>, witness: &Witness) -> Result<(), WitnessError> {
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
            .ok_or(WitnessError::SliceCursorInvalid(msg))
    };
    for blk in [preheader, header, direct, body, exit] {
        if func.blocks.get(blk).is_none() {
            return Err(WitnessError::MissingBlock(blk));
        }
    }
    if [source, len, bound_len, cursor, body_cursor, next]
        .iter()
        .any(|v| (v.0 as usize) >= func.values.len())
    {
        return Err(WitnessError::OperandsOutOfRange);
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
                            .is_some_and(|d| d.layout.sized && !d.layout.zst)
                ) =>
        {
            *mutable
        }
        _ => {
            return Err(WitnessError::SliceCursorInvalid(
                "source is not a non-ZST slice reference",
            ))
        }
    };
    let (h_blk, cursor_pos) =
        cx.def_use()
            .param_site(cursor)
            .ok_or(WitnessError::SliceCursorInvalid(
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
            .ok_or(WitnessError::SliceCursorInvalid(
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
        default: (def_target, def_args),
        ..
    } = &func.blocks[header].term
    else {
        return Err(WitnessError::SliceCursorInvalid(
            "header does not terminate in Switch",
        ));
    };
    req(
        *def_target == direct
            && def_args.as_slice() == [cursor]
            && cases.len() == 1
            && cases[0].0 == 0
            && cases[0].1 == exit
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
            && matches!(&direct_blk.term, RTerm::Goto(target, _) if *target == body),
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
    current_witness_fault().is_some_and(|fault| {
        fault
            .split(|c: char| c == ',' || c.is_whitespace())
            .any(|tok| matches!(tok, "prune-invoke" | "all" | "1"))
    })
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
) -> Result<(), WitnessError> {
    if program.fault_injected || is_invoke_prune_fault_injected() {
        return Err(WitnessError::InvokePrune(
            "injected prune-invoke witness fault".to_owned(),
        ));
    }
    if pruned_sites.is_empty() {
        return Err(WitnessError::InvokePrune(
            "no invoke pruning sites recorded".to_owned(),
        ));
    }
    for site in pruned_sites {
        let block = pre_func.blocks.get(site.block).ok_or_else(|| {
            WitnessError::InvokePrune(format!("pruned block bb{} does not exist", site.block.0))
        })?;
        let RTerm::Invoke { unwind, .. } = &block.term else {
            return Err(WitnessError::InvokePrune(format!(
                "pruned block bb{} did not terminate in RTerm::Invoke",
                site.block.0
            )));
        };
        match site.reason {
            InvokePruneReason::NoopUnwindChain => {
                prune_invoke::check_noop_unwind_chain(pre_func, interns, unwind.0, |link_name| {
                    let name = interns
                        .str(link_name)
                        .ok_or_else(|| format!("unresolvable callee str#{}", link_name.0))?;
                    let callee = program
                        .pre_funcs
                        .get(name)
                        .and_then(|res| res.as_ref().ok())
                        .map(std::borrow::Borrow::borrow)
                        .ok_or_else(|| format!("unwind callee `{name}` is missing or declined"))?;
                    if prune_invoke::is_empty_return_func(callee) {
                        Ok(())
                    } else {
                        Err(format!("unwind callee `{name}` is not an empty return"))
                    }
                })
                .map_err(WitnessError::InvokePrune)?;
            }
            InvokePruneReason::ProtectedOpCannotThrow => {
                let (analysis, solved) = program.solved();
                for op in block.all_ops() {
                    if matches!(op.kind, OpKind::Zombie(_)) {
                        return Err(WitnessError::InvokePrune(format!(
                            "pruned block bb{} contains zombie op which may trap or throw",
                            site.block.0
                        )));
                    }
                    if analysis.op_throws_solved(pre_func, op, interns, solved) {
                        return Err(WitnessError::InvokePrune(format!(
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
) -> Result<(), WitnessError> {
    let program = InvokeCheckProgram::new(table, pre_funcs, live, extra_roots);
    check_invoke_pruning_with_program(&program, pre_func, interns, pruned_sites)
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::*;
    use crate::jir::origin::CallerLocation;
    use crate::jir::repr::{FuncBuilder, RAssertMessage};
    use crate::jir::semantic::{
        AbiSignature, CallSemantic, Callee, DropGlue, HostPayload, Signature, UnaryOp,
    };
    use crate::jir::types::{
        IntFacts, IntRepr, JsFacts, LayoutFacts, TypeDescriptor, TypeKind, TypeMeta,
    };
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
            is_primitive_enum: false,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        }
    }

    fn mk_int_desc(id: TypeId, signed: bool, bits: u32) -> TypeDescriptor {
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer { signed, bits },
            layout: LayoutFacts {
                size: Some(u64::from(bits / 8)),
                align: Some(u64::from(bits / 8)),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: mk_js_facts(
                id,
                Some(IntFacts {
                    signed,
                    bits,
                    repr: if bits <= 32 {
                        IntRepr::Number
                    } else {
                        IntRepr::BigInt
                    },
                }),
            ),
        }
    }

    fn mk_bool_desc(id: TypeId) -> TypeDescriptor {
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts {
                size: Some(1),
                align: Some(1),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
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
            op: BinaryOp::Lt,
            ty: I32,
            l: ScalarBits {
                bits: u32::MAX as u128,
                bytes: 4,
            },
            r: ScalarBits { bits: 4, bytes: 4 },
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
            op: BinaryOp::Add,
            ty: u8_ty,
            l: ScalarBits {
                bits: 250,
                bytes: 1
            },
            r: ScalarBits { bits: 10, bytes: 1 },
            result: ScalarBits { bits: 4, bytes: 1 },
        }
        .check(&func, &tbl)
        .is_ok());
        assert!(Witness::ConstArithFold {
            op: BinaryOp::Add,
            ty: u8_ty,
            l: ScalarBits {
                bits: 250,
                bytes: 1
            },
            r: ScalarBits { bits: 10, bytes: 1 },
            result: ScalarBits {
                bits: 260,
                bytes: 1
            },
        }
        .check(&func, &tbl)
        .is_err());

        assert!(Witness::ConstArithFold {
            op: BinaryOp::Shr,
            ty: i8_ty,
            l: ScalarBits {
                bits: 0x80,
                bytes: 1
            },
            r: ScalarBits { bits: 1, bytes: 4 },
            result: ScalarBits {
                bits: 0xc0,
                bytes: 1
            },
        }
        .check(&func, &tbl)
        .is_ok());

        for bad in [
            Witness::ConstArithFold {
                op: BinaryOp::Div,
                ty: i128_ty,
                l: ScalarBits {
                    bits: i128::MIN as u128,
                    bytes: 16,
                },
                r: ScalarBits {
                    bits: (-1i128) as u128,
                    bytes: 16,
                },
                result: ScalarBits { bits: 0, bytes: 16 },
            },
            Witness::ConstArithFold {
                op: BinaryOp::Rem,
                ty: i8_ty,
                l: ScalarBits {
                    bits: 0x80,
                    bytes: 1,
                },
                r: ScalarBits {
                    bits: 0xff,
                    bytes: 1,
                },
                result: ScalarBits { bits: 0, bytes: 1 },
            },
            Witness::ConstArithFold {
                op: BinaryOp::Div,
                ty: u8_ty,
                l: ScalarBits { bits: 7, bytes: 1 },
                r: ScalarBits { bits: 0, bytes: 1 },
                result: ScalarBits { bits: 0, bytes: 1 },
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
            bytes: 4,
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
        let before = STRICT_CLI_OVERRIDE.load(Ordering::Relaxed);
        {
            let _noop = StrictZeroFailuresGuard::scoped(None);
            assert_eq!(STRICT_CLI_OVERRIDE.load(Ordering::Relaxed), before);
            let _on = StrictZeroFailuresGuard::scoped(Some(true));
            assert_eq!(STRICT_CLI_OVERRIDE.load(Ordering::Relaxed), STRICT_FORCE_ON);
            {
                let _off = StrictZeroFailuresGuard::scoped(Some(false));
                assert_eq!(
                    STRICT_CLI_OVERRIDE.load(Ordering::Relaxed),
                    STRICT_FORCE_OFF
                );
            }
            assert_eq!(STRICT_CLI_OVERRIDE.load(Ordering::Relaxed), STRICT_FORCE_ON);
        }
        assert_eq!(STRICT_CLI_OVERRIDE.load(Ordering::Relaxed), before);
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
                fact: BoundsFact::Numeric {
                    index_hi,
                    length_lo,
                },
            }]
        };

        assert!(check_all(&mk(c3, c8, 3, 8), &func, &tbl).is_ok());
        assert!(check_all(&mk(c3, c8, 5, 6), &func, &tbl).is_ok());
        assert!(check_all(&mk(c3, c8, 8, 8), &func, &tbl).is_err());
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
                cases: vec![(0, other, Vec::new())],
                default: (guarded, Vec::new()),
            },
        );
        b.terminate(guarded, RTerm::Goto(target, Vec::new()));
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
                cases: vec![(0, merged, Vec::new())],
                default: (merged, Vec::new()),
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
                    block: guard_block,
                    cond,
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
                nonzero_site: None,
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
                    block: FuncBuilder::ENTRY,
                    cond: x,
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
                    block: FuncBuilder::ENTRY,
                    cond: x,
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
            meta: TypeMeta::default(),
            js: mk_js_facts(SLICE_U32, None),
        });
        tbl.insert(TypeDescriptor {
            id: REF_SLICE_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: SLICE_U32,
                mutable: false,
            },
            layout: LayoutFacts {
                size: Some(8),
                align: Some(4),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: mk_js_facts(REF_SLICE_U32, None),
        });
        tbl.insert(TypeDescriptor {
            id: REF_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: U32,
                mutable: false,
            },
            layout: LayoutFacts {
                size: Some(4),
                align: Some(4),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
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
            b.terminate(preheader, RTerm::Goto(header, vec![init]));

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
                    cases: vec![(0, exit, Vec::new())],
                    default: (direct, vec![cursor]),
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
            b.terminate(direct, RTerm::Goto(body, Vec::new()));
            b.terminate(body, RTerm::Goto(header, vec![next]));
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
            layout: LayoutFacts {
                size: Some(4),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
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
            section: interns.intern_str("rcgjs.host.invoke"),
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
            OpKind::Host {
                payload: host.clone(),
                args: Vec::new(),
            },
            OriginId(0),
            (normal, Vec::new()),
            (u_head, Vec::new()),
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
                cases: vec![(1, u_a, Vec::new())],
                default: (u_b, Vec::new()),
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
        b.terminate(u_a, RTerm::Goto(u_tail, Vec::new()));
        b.terminate(u_b, RTerm::Goto(u_tail, Vec::new()));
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
        cyc.blocks[u_a].term = RTerm::Goto(u_head, Vec::new());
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
            OpKind::Host {
                payload: host,
                args: Vec::new(),
            },
            OriginId(0),
            (en, Vec::new()),
            (eu, Vec::new()),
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
    fn invoke_pruning_rejects_throwing_sysroot_helper_and_zombie() {
        let mut interns = Interns::new();
        interns.intern_type(mk_int_desc(I32, true, 32));
        let bad_sym = interns.intern_str("bstr_utf8_bytes");
        let zombie_msg = interns.intern_str("unsupported");

        for bad_op in [
            OpKind::Call {
                callee: Callee::Runtime {
                    member: bad_sym,
                    sysroot: true,
                },
                semantic: CallSemantic::Ordinary,
                host: None,
                function: None,
                args: Vec::new(),
                track_caller: CallerLocation::None,
            },
            OpKind::Zombie(zombie_msg),
        ] {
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
                    op: Box::new(crate::jir::repr::Op {
                        result: None,
                        kind: bad_op,
                        origin: OriginId(0),
                    }),
                    normal: (normal, Vec::new()),
                    unwind: (unwind, Vec::new()),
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
            .expect_err("throwing sysroot helper / zombie op must fail invoke witness check");
            assert!(matches!(err, WitnessError::InvokePrune(_)));
        }
    }
}
