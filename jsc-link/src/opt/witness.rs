//! Optimization witnesses: genuine semantic rewrites record a [`Witness`], and
//! [`Witness::check_with_context`] re-derives the claim independently of the pass that made it.
//!
//! A failed check declines the item's rewrite with `proof.witness` — the item falls back to its
//! baseline text and the link goes on. Whole-program `prune_invoke` rewrites are additionally
//! validated by [`check_invoke_pruning`].

mod bounds_check;
mod intervals;
mod invoke_check;

use std::cell::OnceCell;
use std::fmt;
use std::num::NonZeroU128;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::OnceLock;

use crate::analysis::arena::ProgramBoundsFacts;
use crate::analysis::effects::Summaries as EffectsSummaries;
use crate::jir::interns::Interns;
use crate::jir::repr::{CellId, Func, OpKind, RBlockId, RTerm, Root, ValueId};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, Callee, CastKind, ConstTree, DefinitionId, ItemId, TypeId, UnaryOp,
};
use crate::jir::types::TypeKind;
use crate::jir::TypeTable;

use super::cfg::{mask, mask_bits, sign_extend, Cfg, DefUse};
use intervals::WitnessIntervals;

#[cfg(test)]
pub(crate) use invoke_check::check_invoke_pruning;
pub(crate) use invoke_check::{check_invoke_pruning_with_program, InvokeCheckProgram};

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
///
/// Any non-zero offset structurally requires its dominating guard block and condition.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SubOffset {
    Zero,
    Guarded {
        offset: NonZeroU128,
        block: RBlockId,
        cond: ValueId,
    },
}

/// Failure returned by independent witness verification.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum WitnessError {
    /// Top-level witness check failure naming the failing witness and its cause.
    Witness {
        witness: Box<Witness>,
        cause: Box<WitnessError>,
    },
    UnsupportedConstFoldType(TypeId),
    UnsupportedConstFoldOp(BinaryOp),
    ConstFoldMismatch {
        computed: bool,
        claimed: bool,
    },
    UnsupportedConstArithFoldType(TypeId),
    UnsupportedConstArithFoldOp(BinaryOp),
    InvalidConstArithFold(BinaryOp),
    ConstArithFoldMismatch {
        computed: ScalarBits,
        claimed: ScalarBits,
    },
    BranchFoldMismatch {
        selected: RBlockId,
        claimed: RBlockId,
    },
    MissingBlock(RBlockId),
    OperandsOutOfRange,
    NumericBoundInvalid {
        index_hi: u128,
        length_lo: u128,
    },
    NumericIndexConstExceedsBound {
        actual: u128,
        index_hi: u128,
    },
    NumericLengthConstBelowBound {
        actual: u128,
        length_lo: u128,
    },
    NumericBoundUnproven {
        claimed_index_hi: u128,
        claimed_length_lo: u128,
        derived_index_hi: Option<u128>,
        derived_length_lo: Option<u128>,
    },
    DominatingOffsetNotImplied {
        offset_index: u128,
        offset_fact: u128,
    },
    DominatingGuardMismatch {
        fact_block: RBlockId,
        cond: ValueId,
        detail: &'static str,
    },
    DownwardLoopUnproven {
        header: RBlockId,
        param: ValueId,
        detail: &'static str,
    },
    BlockDoesNotDominate {
        role: &'static str,
        dominator: RBlockId,
        target: RBlockId,
    },
    GuardConditionMissing {
        role: &'static str,
        cond: ValueId,
    },
    BitmaskOperandOutOfRange,
    BitmaskIndexMismatch {
        index: ValueId,
        and_val: ValueId,
    },
    NotBitAnd(ValueId),
    BitmaskNotUnsigned,
    BitmaskMaskNotOperand {
        mask: ValueId,
        and_val: ValueId,
    },
    BitmaskLengthMismatch {
        len_val: ValueId,
        assert_len: ValueId,
    },
    BitmaskNotProvenBelow {
        mask_val: ValueId,
        len_val: ValueId,
    },
    ArenaFactsMissing,
    ArenaIndexNotUnsigned,
    ArenaNotProven(DefinitionId),
    ArenaSentinelMismatch {
        field: u32,
        expected: u128,
        actual: Option<u128>,
    },
    ArenaFieldNotProven {
        field: u32,
        kind: &'static str,
    },
    ArenaParamNotCertified {
        idx_param: Option<usize>,
        elem_def: DefinitionId,
    },
    ArenaCalleeMismatch {
        callee: ItemId,
        detail: &'static str,
    },
    ArenaProvenanceMismatch {
        detail: &'static str,
    },
    NotBlockParam(ValueId),
    LocalVecRootInvalid {
        root: LocalVecRoot,
        detail: &'static str,
    },
    LoadValOutOfRange(ValueId),
    LoadValNotDeref(ValueId),
    LocalVecIndexMismatch {
        index: ValueId,
        load_val: ValueId,
        sub_offset: Option<NonZeroU128>,
    },
    LocalVecWriteUnproven {
        root: LocalVecRoot,
        detail: &'static str,
    },
    SliceCursorInvalid(&'static str),
    AlignedPrefixMismatch {
        expected: Option<bool>,
    },
    InvokePruneFaultInjected,
    InvokePruneNoSites,
    InvokePruneMissingBlock(RBlockId),
    InvokePruneNotInvoke(RBlockId),
    InvokePruneNoopChain(String),
    InvokePruneMayThrow(String),
}

impl fmt::Display for WitnessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Witness { witness, cause } => write!(f, "{witness:?}: {cause}"),
            Self::UnsupportedConstFoldType(ty) => {
                write!(f, "unsupported ConstFold operand type t{}", ty.0)
            }
            Self::UnsupportedConstFoldOp(op) => {
                write!(f, "unsupported ConstFold comparison {op:?}")
            }
            Self::ConstFoldMismatch { computed, claimed } => {
                write!(f, "the evaluator computed {computed}, not {claimed}")
            }
            Self::UnsupportedConstArithFoldType(ty) => {
                write!(f, "unsupported ConstArithFold operand type t{}", ty.0)
            }
            Self::UnsupportedConstArithFoldOp(op) => {
                write!(f, "unsupported ConstArithFold op {op:?}")
            }
            Self::InvalidConstArithFold(op) => {
                write!(f, "invalid or trapping ConstArithFold op {op:?}")
            }
            Self::ConstArithFoldMismatch { computed, claimed } => {
                write!(
                    f,
                    "the arithmetic evaluator computed {computed:?}, not {claimed:?}"
                )
            }
            Self::BranchFoldMismatch { selected, claimed } => {
                write!(
                    f,
                    "case selection lands on {}, not {}",
                    selected.0, claimed.0
                )
            }
            Self::MissingBlock(block) => write!(f, "block {} is gone", block.0),
            Self::OperandsOutOfRange => f.write_str("the assert's operands are gone"),
            Self::NumericBoundInvalid {
                index_hi,
                length_lo,
            } => write!(f, "{index_hi} is not below {length_lo}"),
            Self::NumericIndexConstExceedsBound { actual, index_hi } => write!(
                f,
                "constant index {actual} exceeds claimed upper bound {index_hi}"
            ),
            Self::NumericLengthConstBelowBound { actual, length_lo } => write!(
                f,
                "constant length {actual} is below claimed lower bound {length_lo}"
            ),
            Self::NumericBoundUnproven {
                claimed_index_hi,
                claimed_length_lo,
                derived_index_hi,
                derived_length_lo,
            } => write!(
                f,
                "independent interval analysis could not prove index <= {claimed_index_hi} < {claimed_length_lo} <= length (derived index_hi={derived_index_hi:?}, length_lo={derived_length_lo:?})"
            ),
            Self::DominatingOffsetNotImplied {
                offset_index,
                offset_fact,
            } => write!(
                f,
                "offset {offset_index} is not inside the fact's {offset_fact}"
            ),
            Self::DominatingGuardMismatch {
                fact_block,
                cond,
                detail,
            } => write!(
                f,
                "dominating guard bb{} v{}: {detail}",
                fact_block.0, cond.0
            ),
            Self::DownwardLoopUnproven {
                header,
                param,
                detail,
            } => write!(
                f,
                "downward loop header bb{} param v{}: {detail}",
                header.0, param.0
            ),
            Self::BlockDoesNotDominate {
                role,
                dominator,
                target,
            } => write!(
                f,
                "{role} block {} does not dominate block {}",
                dominator.0, target.0
            ),
            Self::GuardConditionMissing { role, cond } => {
                write!(f, "{role} v{} is no longer present", cond.0)
            }
            Self::BitmaskOperandOutOfRange => {
                f.write_str("bitmask witness operand is out of range")
            }
            Self::BitmaskIndexMismatch { index, and_val } => {
                write!(
                    f,
                    "index v{} does not peel to BitAnd v{}",
                    index.0, and_val.0
                )
            }
            Self::NotBitAnd(v) => write!(f, "v{} is not a BinaryOp::BitAnd", v.0),
            Self::BitmaskNotUnsigned => f.write_str("bitmask BitAnd operand type is not unsigned"),
            Self::BitmaskMaskNotOperand { mask, and_val } => {
                write!(
                    f,
                    "mask v{} is not an operand of BitAnd v{}",
                    mask.0, and_val.0
                )
            }
            Self::BitmaskLengthMismatch {
                len_val,
                assert_len,
            } => write!(
                f,
                "bitmask len_val v{} does not match assert length v{}",
                len_val.0, assert_len.0
            ),
            Self::BitmaskNotProvenBelow { mask_val, len_val } => write!(
                f,
                "mask v{} is not structurally proven below nonzero length v{}",
                mask_val.0, len_val.0
            ),
            Self::ArenaFactsMissing => {
                f.write_str("MonotoneArena witness requires whole-program arena facts")
            }
            Self::ArenaIndexNotUnsigned => {
                f.write_str("MonotoneArena index is not an unsigned integer")
            }
            Self::ArenaNotProven(elem_def) => write!(f, "arena {elem_def:?} is not proven"),
            Self::ArenaSentinelMismatch {
                field,
                expected,
                actual,
            } => write!(
                f,
                "field {field} requires sentinel {expected} guard, got {actual:?}"
            ),
            Self::ArenaFieldNotProven { field, kind } => {
                write!(f, "field {field} is not a proven {kind} field")
            }
            Self::ArenaParamNotCertified {
                idx_param: None, ..
            } => f.write_str("function has no certified ParamArenaIndex facts"),
            Self::ArenaParamNotCertified {
                idx_param: Some(idx_param),
                elem_def,
            } => write!(
                f,
                "param {idx_param} is not certified for arena {elem_def:?}"
            ),
            Self::ArenaCalleeMismatch { callee, detail } => {
                write!(f, "callee {callee:?} {detail}")
            }
            Self::ArenaProvenanceMismatch { detail } => {
                write!(f, "MonotoneArena provenance failed: {detail}")
            }
            Self::NotBlockParam(param) => write!(f, "v{} is not a block parameter", param.0),
            Self::LocalVecRootInvalid { root, detail } => match root {
                LocalVecRoot::Cell(cell) => write!(f, "local vec cell {} {detail}", cell.0),
                LocalVecRoot::Value(val) => write!(f, "local vec value v{} {detail}", val.0),
            },
            Self::LoadValOutOfRange(v) => write!(f, "load_val v{} is out of range", v.0),
            Self::LoadValNotDeref(v) => write!(f, "load_val v{} is not a Deref load", v.0),
            Self::LocalVecIndexMismatch {
                index,
                load_val,
                sub_offset: None,
            } => write!(
                f,
                "index v{} does not match load_val v{}",
                index.0, load_val.0
            ),
            Self::LocalVecIndexMismatch {
                index,
                load_val,
                sub_offset: Some(offset),
            } => write!(
                f,
                "index v{} is not load_val v{} - {offset}",
                index.0, load_val.0
            ),
            Self::LocalVecWriteUnproven { root, detail } => match root {
                LocalVecRoot::Cell(cell) => write!(f, "local vec cell {} {detail}", cell.0),
                LocalVecRoot::Value(val) => write!(f, "local vec value v{} {detail}", val.0),
            },
            Self::SliceCursorInvalid(detail) => {
                write!(f, "SliceCursorLoop witness failed: {detail}")
            }
            Self::AlignedPrefixMismatch {
                expected: Some(expected),
            } => write!(f, "the aligned-prefix relation evaluates to {expected}"),
            Self::AlignedPrefixMismatch { expected: None } => {
                f.write_str("the operands are not a proven aligned-prefix relation")
            }
            Self::InvokePruneFaultInjected => f.write_str("injected prune-invoke witness fault"),
            Self::InvokePruneNoSites => f.write_str("no invoke pruning sites recorded"),
            Self::InvokePruneMissingBlock(block) => {
                write!(f, "pruned block bb{} does not exist", block.0)
            }
            Self::InvokePruneNotInvoke(block) => {
                write!(
                    f,
                    "pruned block bb{} did not terminate in RTerm::Invoke",
                    block.0
                )
            }
            Self::InvokePruneNoopChain(msg) | Self::InvokePruneMayThrow(msg) => f.write_str(msg),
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

/// One recorded semantic rewrite whose claim can be re-derived independently.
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
    /// A `Switch` on a known scrutinee took one edge: a constant fold, a statically fixed
    /// discriminant, or one threaded edge of a variant-per-path merge.
    BranchFold {
        scrut: u128,
        bytes: u8,
        cases: Vec<(u128, RBlockId)>,
        default: RBlockId,
        taken: RBlockId,
    },
    /// A bounds-check `Assert` was deleted because a dominating fact implies its condition.
    BoundsRemoved {
        block: RBlockId,
        index: ValueId,
        length: ValueId,
        fact: BoundsFact,
    },
    /// An unsigned aligned-prefix comparison was folded from
    /// `prefix = length - (length % nonzero)` and `0 <= prefix <= length`.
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
    /// Intervals alone prove it: the index's upper bound is below the length's lower bound.
    Numeric { index_hi: u128, length_lo: u128 },
    /// A dominating comparison proves it: `base + offset_fact` relates to the same length the
    /// assert checks against, and the assert's `base + offset_index` sits inside it.
    Dominating {
        block: RBlockId,
        cond: ValueId,
        offset_index: u128,
        offset_fact: u128,
        strict: bool,
    },
    /// A downward-monotone loop induction parameter proves `param - sub_offset < length`:
    /// every backedge decrements `param` without underflow, and either a pre-loop guard proves
    /// the entry value `<`/`<=` `length` or every entry passes `length` and a guard proves
    /// `param >= sub_offset` (`sub_offset >= 1`).
    DownwardLoop {
        header: RBlockId,
        param: ValueId,
        guard_block: RBlockId,
        guard_cond: ValueId,
        sub_offset: u128,
        strict: bool,
    },
    /// Symbolic bitmask bound: `index` is `x & mask`, where `mask == len - 1` (with `len >= 1`)
    /// or `mask` is a constant strictly below `len`.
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
    /// Local non-escaping bounded-element `Vec` invariant: `index` is `load_val - sub_offset`
    /// where every element stored into `vec_root` is bounded by `length + sub_offset - 1`.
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

impl Witness {
    /// Re-derives this witness's claim against `func`, independently of the pass that made it.
    #[cfg(test)]
    pub fn check(&self, func: &Func, table: &TypeTable) -> Result<(), WitnessError> {
        self.check_with_context(func, table, None)
    }

    /// Re-derives this witness's claim with optional whole-program [`ProgramBoundsFacts`].
    #[cfg(test)]
    pub fn check_with_context(
        &self,
        func: &Func,
        table: &TypeTable,
        arena_facts: Option<&ProgramBoundsFacts>,
    ) -> Result<(), WitnessError> {
        let cx = WitnessCheckCx::new(func, table, None, arena_facts, None);
        self.check_with_cx(&cx, table, arena_facts)
    }

    fn check_with_cx(
        &self,
        cx: &WitnessCheckCx<'_>,
        table: &TypeTable,
        arena_facts: Option<&ProgramBoundsFacts>,
    ) -> Result<(), WitnessError> {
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
            Self::BoundsRemoved {
                block,
                index,
                length,
                fact,
            } => bounds_check::check_bounds(
                cx,
                table,
                arena_facts,
                BoundsSite {
                    block: *block,
                    index: *index,
                    length: *length,
                },
                fact,
            ),
            Self::AlignedPrefix {
                left,
                right,
                op,
                result,
            } => check_aligned_prefix(cx, table, *left, *right, *op, *result),
            Self::SliceCursorLoop {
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
            } => bounds_check::check_slice_cursor_loop(
                cx,
                table,
                bounds_check::SliceCursorClaim {
                    preheader: *preheader,
                    header: *header,
                    direct: *direct,
                    body: *body,
                    exit: *exit,
                    source: *source,
                    len: *len,
                    bound_len: *bound_len,
                    cursor: *cursor,
                    body_cursor: *body_cursor,
                    next: *next,
                },
            ),
        }
    }
}

/// Checks every witness; the first failure names the witness and the reason.
pub fn check_all(
    witnesses: &[Witness],
    func: &Func,
    table: &TypeTable,
) -> Result<(), WitnessError> {
    check_all_with_interns(witnesses, func, table, None, None)
}

/// Checks every witness with optional whole-program [`ProgramBoundsFacts`].
#[cfg(test)]
pub fn check_all_with_context(
    witnesses: &[Witness],
    func: &Func,
    table: &TypeTable,
    arena_facts: Option<&ProgramBoundsFacts>,
) -> Result<(), WitnessError> {
    check_all_with_interns(witnesses, func, table, None, arena_facts)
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
    interns: Option<&Interns>,
    arena_facts: Option<&ProgramBoundsFacts>,
    effects: Option<&EffectsSummaries>,
) -> Result<(), WitnessError> {
    let cx = WitnessCheckCx::new(func, table, interns, arena_facts, effects);
    for witness in witnesses {
        witness
            .check_with_cx(&cx, table, arena_facts)
            .map_err(|cause| WitnessError::Witness {
                witness: Box::new(witness.clone()),
                cause: Box::new(cause),
            })?;
    }
    Ok(())
}

/// Lazily computed per-function indices shared across a batch of witness checks.
struct WitnessCheckCx<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    interns: Option<&'a Interns>,
    arena_facts: Option<&'a ProgramBoundsFacts>,
    effects: Option<&'a EffectsSummaries>,
    cfg: OnceCell<Cfg>,
    def_use: OnceCell<DefUse>,
    intervals: OnceCell<WitnessIntervals>,
}

impl<'a> WitnessCheckCx<'a> {
    fn new(
        func: &'a Func,
        table: &'a TypeTable,
        interns: Option<&'a Interns>,
        arena_facts: Option<&'a ProgramBoundsFacts>,
        effects: Option<&'a EffectsSummaries>,
    ) -> Self {
        Self {
            func,
            table,
            interns,
            arena_facts,
            effects,
            cfg: OnceCell::new(),
            def_use: OnceCell::new(),
            intervals: OnceCell::new(),
        }
    }

    fn cfg(&self) -> &Cfg {
        self.cfg.get_or_init(|| Cfg::of(self.func))
    }

    fn def_use(&self) -> &DefUse {
        self.def_use.get_or_init(|| DefUse::of(self.func))
    }

    fn intervals(&self) -> &WitnessIntervals {
        self.intervals.get_or_init(|| {
            WitnessIntervals::build(
                self.func,
                self.table,
                self.interns,
                self.arena_facts,
                self.cfg(),
                self.def_use(),
            )
        })
    }

    fn def_kind(&self, v: ValueId) -> Option<&'a OpKind> {
        self.def_use().def_kind(self.func, v)
    }

    /// Verifies that `guard_block` itself establishes `cond`: either via an `Assert` op inside
    /// `guard_block` (including an `Invoke`-protected trailing assert) or as the single-predecessor
    /// target entered along exactly one arm of its predecessor's `Switch` on `cond` (`Site::Edge`).
    fn cond_established_at(&self, guard_block: RBlockId, cond: ValueId) -> bool {
        let Some(block) = self.func.blocks.get(guard_block) else {
            return false;
        };
        if block
            .all_ops()
            .any(|op| matches!(&op.kind, OpKind::Assert { cond: c, .. } if *c == cond))
        {
            return true;
        }
        if guard_block.0 == 0 {
            return false;
        }
        let [pred] = self.cfg().preds[guard_block.0 as usize].as_slice() else {
            return false;
        };
        let RTerm::Switch {
            scrut,
            cases,
            default,
            ..
        } = &self.func.blocks[*pred].term
        else {
            return false;
        };
        if *scrut != cond {
            return false;
        }
        let entering = cases
            .iter()
            .filter(|(_, target, _)| *target == guard_block)
            .count()
            + usize::from(default.0 == guard_block);
        entering == 1
    }

    fn check_dominating_guard(
        &self,
        role: &'static str,
        guard_block: RBlockId,
        guard_cond: ValueId,
        target_block: RBlockId,
    ) -> Result<(), WitnessError> {
        if !self.cfg().doms.dominates(guard_block, target_block) {
            return Err(WitnessError::BlockDoesNotDominate {
                role,
                dominator: guard_block,
                target: target_block,
            });
        }
        if !self.cond_established_at(guard_block, guard_cond) {
            return Err(WitnessError::GuardConditionMissing {
                role,
                cond: guard_cond,
            });
        }
        Ok(())
    }
}

/// The bounds-check assert location and operands verified by [`check_bounds_removed`].
#[derive(Clone, Copy)]
struct BoundsSite {
    block: RBlockId,
    index: ValueId,
    length: ValueId,
}

/// Process-wide override set by `jsc-link --assert-zero-witness-failures` /
/// `--no-assert-zero-witness-failures`: `0` = defer to env, `1` = force false, `2` = force true.
static STRICT_CLI_OVERRIDE: AtomicU8 = AtomicU8::new(0);

const STRICT_FORCE_OFF: u8 = 1;
const STRICT_FORCE_ON: u8 = 2;

/// Parses a boolean environment flag (`0`, `false`, `off`, `no`, or empty => `false`).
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
        let previous = STRICT_CLI_OVERRIDE.swap(encoded, Ordering::Relaxed);
        Self {
            previous: Some(previous),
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
///
/// Activated by `--assert-zero-witness-failures`, `RCGJS_WITNESS_STRICT=1`, or
/// `RCGJS_ASSERT_ZERO_WITNESS_FAILURES=1`, unless fault injection (`RCGJS_WITNESS_FAULT`) is
/// intentionally active or `--no-assert-zero-witness-failures` explicitly disabled it.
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

/// Whether the independent checks run: always in debug builds, whenever strict zero-witness
/// enforcement is active, and wherever `RCGJS_WITNESS_CHECK` is truthy (CI on release artifacts).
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

/// `ConstFold`: directly evaluates the folded integer/bool comparison independently of the pass.
fn check_const_fold(
    op: BinaryOp,
    ty: TypeId,
    l: ScalarBits,
    r: ScalarBits,
    result: bool,
    table: &TypeTable,
) -> Result<(), WitnessError> {
    let ordering = if let Some((signed, bits)) = table.int_info(ty) {
        let ml = mask_bits(l.bits, bits);
        let mr = mask_bits(r.bits, bits);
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
        return Err(WitnessError::UnsupportedConstFoldType(ty));
    };
    let computed = match op {
        BinaryOp::Eq => ordering.is_eq(),
        BinaryOp::Ne => ordering.is_ne(),
        BinaryOp::Lt => ordering.is_lt(),
        BinaryOp::Le => ordering.is_le(),
        BinaryOp::Gt => ordering.is_gt(),
        BinaryOp::Ge => ordering.is_ge(),
        other => return Err(WitnessError::UnsupportedConstFoldOp(other)),
    };
    if computed == result {
        Ok(())
    } else {
        Err(WitnessError::ConstFoldMismatch {
            computed,
            claimed: result,
        })
    }
}

/// `ConstArithFold`: independently evaluates a folded pure wrapping integer binary op.
fn check_const_arith_fold(
    op: BinaryOp,
    ty: TypeId,
    l: ScalarBits,
    r: ScalarBits,
    result: ScalarBits,
    table: &TypeTable,
) -> Result<(), WitnessError> {
    let Some((signed, bits)) = table.int_info(ty) else {
        return Err(WitnessError::UnsupportedConstArithFoldType(ty));
    };
    if !matches!(bits, 8 | 16 | 32 | 64 | 128) {
        return Err(WitnessError::UnsupportedConstArithFoldType(ty));
    }
    let bytes = (bits / 8) as u8;
    let ml = mask_bits(l.bits, bits);
    let mr = mask_bits(r.bits, bits);
    let out_bits = match op {
        BinaryOp::Add | BinaryOp::AddUnchecked => mask_bits(ml.wrapping_add(mr), bits),
        BinaryOp::Sub | BinaryOp::SubUnchecked => mask_bits(ml.wrapping_sub(mr), bits),
        BinaryOp::Mul | BinaryOp::MulUnchecked => mask_bits(ml.wrapping_mul(mr), bits),
        BinaryOp::BitAnd => mask_bits(ml & mr, bits),
        BinaryOp::BitOr => mask_bits(ml | mr, bits),
        BinaryOp::BitXor => mask_bits(ml ^ mr, bits),
        BinaryOp::Shl | BinaryOp::ShlUnchecked => {
            if r.bytes == 0 {
                return Err(WitnessError::InvalidConstArithFold(op));
            }
            let shift = (mask(r.bits, r.bytes) as u32) & (bits - 1);
            mask_bits(ml.wrapping_shl(shift), bits)
        }
        BinaryOp::Shr | BinaryOp::ShrUnchecked => {
            if r.bytes == 0 {
                return Err(WitnessError::InvalidConstArithFold(op));
            }
            let shift = (mask(r.bits, r.bytes) as u32) & (bits - 1);
            if signed {
                mask_bits((sign_extend(ml, bits) >> shift) as u128, bits)
            } else {
                mask_bits(ml >> shift, bits)
            }
        }
        BinaryOp::Div => {
            if signed {
                let sl = sign_extend(ml, bits);
                let sr = sign_extend(mr, bits);
                let min = if bits == 128 {
                    i128::MIN
                } else {
                    -(1i128 << (bits - 1))
                };
                if sr == 0 || (sl == min && sr == -1) {
                    return Err(WitnessError::InvalidConstArithFold(op));
                }
                mask_bits((sl / sr) as u128, bits)
            } else {
                if mr == 0 {
                    return Err(WitnessError::InvalidConstArithFold(op));
                }
                mask_bits(ml / mr, bits)
            }
        }
        BinaryOp::Rem => {
            if signed {
                let sl = sign_extend(ml, bits);
                let sr = sign_extend(mr, bits);
                let min = if bits == 128 {
                    i128::MIN
                } else {
                    -(1i128 << (bits - 1))
                };
                if sr == 0 || (sl == min && sr == -1) {
                    return Err(WitnessError::InvalidConstArithFold(op));
                }
                mask_bits((sl % sr) as u128, bits)
            } else {
                if mr == 0 {
                    return Err(WitnessError::InvalidConstArithFold(op));
                }
                mask_bits(ml % mr, bits)
            }
        }
        other => return Err(WitnessError::UnsupportedConstArithFoldOp(other)),
    };
    let computed = ScalarBits {
        bits: out_bits,
        bytes,
    };
    if computed == result {
        Ok(())
    } else {
        Err(WitnessError::ConstArithFoldMismatch {
            computed,
            claimed: result,
        })
    }
}

/// `BranchFold`: re-runs the case selection over the recorded scrutinee and case table.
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
        .map(|(_, target)| *target)
        .unwrap_or(default);
    if selected == taken {
        Ok(())
    } else {
        Err(WitnessError::BranchFoldMismatch {
            selected,
            claimed: taken,
        })
    }
}

fn peel_transparent(cx: &WitnessCheckCx<'_>, table: &TypeTable, mut v: ValueId) -> ValueId {
    for _ in 0..8 {
        match cx.def_kind(v) {
            Some(OpKind::Copy(src) | OpKind::Move(src)) => v = *src,
            Some(OpKind::Cast {
                kind: CastKind::IntToInt,
                v: src,
                from,
                to,
            }) if matches!(
                (table.int_info(*from), table.int_info(*to)),
                (Some((false, a)), Some((false, b))) if a == b
            ) =>
            {
                v = *src;
            }
            None => {
                let mut rep: Option<ValueId> = None;
                let mut same = true;
                if let Some((blk_id, pos)) = cx.def_use().param_site(v).filter(|(b, _)| b.0 != 0) {
                    for &pred_id in &cx.cfg().preds[blk_id.0 as usize] {
                        let pred = &cx.func.blocks[pred_id];
                        for (target, args) in pred.term.edges() {
                            if target != blk_id {
                                continue;
                            }
                            let Some(&arg) = args.get(pos) else {
                                same = false;
                                break;
                            };
                            if arg == v {
                                continue;
                            }
                            match rep {
                                None => rep = Some(arg),
                                Some(prev) if prev == arg => {}
                                Some(_) => {
                                    same = false;
                                    break;
                                }
                            }
                        }
                    }
                }
                if same {
                    if let Some(r) = rep {
                        v = r;
                        continue;
                    }
                }
                break;
            }
            _ => break,
        }
    }
    v
}

fn assert_len_matches_target(
    cx: &WitnessCheckCx<'_>,
    table: &TypeTable,
    arena_facts: Option<&ProgramBoundsFacts>,
    assert_len: ValueId,
    target_len: ValueId,
) -> bool {
    use crate::analysis::arena::ReturnVecLen;
    use crate::jir::semantic::StandardOperation;

    let func = cx.func;
    let same_val = |a: ValueId, b: ValueId| -> bool {
        let pa = peel_transparent(cx, table, a);
        let pb = peel_transparent(cx, table, b);
        if pa == pb {
            return true;
        }
        match (cx.def_kind(pa), cx.def_kind(pb)) {
            (
                Some(OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v: va,
                    from: fa,
                    to: ta,
                }),
                Some(OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v: vb,
                    from: fb,
                    to: tb,
                }),
            ) => {
                peel_transparent(cx, table, *va) == peel_transparent(cx, table, *vb)
                    && table.int_info(*fa) == table.int_info(*fb)
                    && table.int_info(*ta) == table.int_info(*tb)
            }
            _ => false,
        }
    };
    let unique_cell_store = |c: CellId| -> Option<ValueId> {
        let mut stores = func
            .blocks
            .iter()
            .flat_map(|b| b.all_ops())
            .filter_map(|op| {
                if let OpKind::CellStore { cell, v } = op.kind {
                    (cell == c).then_some(v)
                } else {
                    None
                }
            });
        let init_v = stores.next()?;
        stores.next().is_none().then_some(init_v)
    };

    let mut cur = peel_transparent(cx, table, assert_len);
    for _ in 0..8 {
        if cur == target_len || same_one_shl_term(cx, table, cur, target_len) {
            return true;
        }
        match cx.def_kind(cur) {
            Some(OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v,
                ..
            }) => cur = peel_transparent(cx, table, *v),
            Some(OpKind::SliceView { len, .. }) => cur = peel_transparent(cx, table, *len),
            Some(OpKind::BorrowView {
                root: Root::Value(v),
                ..
            }) => cur = peel_transparent(cx, table, *v),
            Some(OpKind::BorrowView {
                root: Root::Cell(c),
                path,
                ..
            }) if path.is_empty() => {
                let Some(init_v) = unique_cell_store(*c) else {
                    return false;
                };
                cur = peel_transparent(cx, table, init_v);
            }
            Some(OpKind::CellLoad(c)) => {
                let Some(init_v) = unique_cell_store(*c) else {
                    return false;
                };
                cur = peel_transparent(cx, table, init_v);
            }
            Some(OpKind::Field { base, .. }) => cur = peel_transparent(cx, table, *base),
            Some(OpKind::Call {
                callee,
                semantic,
                args,
                ..
            }) => match semantic {
                CallSemantic::Standard(
                    StandardOperation::VecAsSlice
                    | StandardOperation::NativeVecAsSlice
                    | StandardOperation::VecAsMutSlice
                    | StandardOperation::NativeVecAsMutSlice
                    | StandardOperation::VecLen
                    | StandardOperation::VecClone
                    | StandardOperation::NativeVecFromElemZeroed,
                ) if !args.is_empty() => cur = peel_transparent(cx, table, args[0]),
                CallSemantic::Standard(StandardOperation::VecFromElem) if args.len() >= 2 => {
                    cur = peel_transparent(cx, table, args[1]);
                }
                CallSemantic::Ordinary => {
                    let Callee::Direct { item, .. } = callee else {
                        return false;
                    };
                    let Some(summary) = arena_facts.and_then(|f| f.return_vec_len.get(item)) else {
                        return false;
                    };
                    let resolved: &ReturnVecLen = match summary {
                        ReturnVecLen::CondBoolParam {
                            cond_param,
                            when_true,
                            when_false,
                        } => {
                            let Some(&av) = args.get(*cond_param) else {
                                return false;
                            };
                            match cx.def_kind(peel_transparent(cx, table, av)) {
                                Some(OpKind::Const(ConstTree::Scalar { bits: 1, .. })) => {
                                    when_true.as_ref()
                                }
                                Some(OpKind::Const(ConstTree::Scalar { bits: 0, .. })) => {
                                    when_false.as_ref()
                                }
                                _ => return false,
                            }
                        }
                        other => other,
                    };
                    match resolved {
                        ReturnVecLen::Param(k) | ReturnVecLen::ParamSliceLen(k) => {
                            let Some(&ak) = args.get(*k) else {
                                return false;
                            };
                            cur = peel_transparent(cx, table, ak);
                        }
                        ReturnVecLen::OneShlParam { shift_param, .. } => {
                            let Some(&ak) = args.get(*shift_param) else {
                                return false;
                            };
                            let shift_p = peel_transparent(cx, table, ak);
                            return match cx.def_kind(target_len) {
                                Some(OpKind::Binary {
                                    op: BinaryOp::Shl | BinaryOp::ShlUnchecked,
                                    l,
                                    r,
                                    ..
                                }) => {
                                    matches!(
                                        cx.def_kind(peel_transparent(cx, table, *l)),
                                        Some(OpKind::Const(ConstTree::Scalar { bits: 1, .. }))
                                    ) && same_val(*r, shift_p)
                                }
                                _ => false,
                            };
                        }
                        ReturnVecLen::Const(c) => {
                            return matches!(
                                cx.def_kind(target_len),
                                Some(OpKind::Const(ConstTree::Scalar { bits, bytes }))
                                    if mask(*bits, *bytes) == *c
                            );
                        }
                        ReturnVecLen::CondBoolParam { .. } => return false,
                    }
                }
                _ => return false,
            },
            _ => return false,
        }
    }
    cur == target_len || same_one_shl_term(cx, table, cur, target_len)
}

fn same_one_shl_term(cx: &WitnessCheckCx<'_>, table: &TypeTable, a: ValueId, b: ValueId) -> bool {
    let one_shl_arg = |v: ValueId| -> Option<ValueId> {
        let OpKind::Binary {
            op: BinaryOp::Shl | BinaryOp::ShlUnchecked,
            l,
            r,
            ..
        } = cx.def_kind(peel_transparent(cx, table, v))?
        else {
            return None;
        };
        matches!(
            cx.def_kind(peel_transparent(cx, table, *l)),
            Some(OpKind::Const(ConstTree::Scalar { bits: 1, .. }))
        )
        .then(|| peel_transparent(cx, table, *r))
    };
    matches!((one_shl_arg(a), one_shl_arg(b)), (Some(ka), Some(kb)) if ka == kb)
}

/// Independently checks the modular-arithmetic identity the range pass folds.
fn check_aligned_prefix(
    cx: &WitnessCheckCx<'_>,
    table: &TypeTable,
    left: ValueId,
    right: ValueId,
    op: BinaryOp,
    result: bool,
) -> Result<(), WitnessError> {
    fn copy_root(cx: &WitnessCheckCx<'_>, mut value: ValueId) -> ValueId {
        for _ in 0..8 {
            match cx.def_kind(value) {
                Some(OpKind::Copy(source) | OpKind::Move(source)) => value = *source,
                _ => break,
            }
        }
        value
    }
    fn same_term(cx: &WitnessCheckCx<'_>, left: ValueId, right: ValueId) -> bool {
        let (left, right) = (copy_root(cx, left), copy_root(cx, right));
        left == right
            || matches!(
                (cx.def_kind(left), cx.def_kind(right)),
                (
                    Some(OpKind::Unary {
                        op: UnaryOp::PtrMetadata,
                        v: left,
                        ..
                    }),
                    Some(OpKind::Unary {
                        op: UnaryOp::PtrMetadata,
                        v: right,
                        ..
                    })
                ) if copy_root(cx, *left) == copy_root(cx, *right)
            )
    }
    fn zero(cx: &WitnessCheckCx<'_>, value: ValueId) -> bool {
        matches!(
            cx.def_kind(copy_root(cx, value)),
            Some(OpKind::Const(ConstTree::Scalar { bits: 0, .. }))
        )
    }
    fn prefix_base(cx: &WitnessCheckCx<'_>, table: &TypeTable, value: ValueId) -> Option<ValueId> {
        let OpKind::Binary {
            op: BinaryOp::Sub | BinaryOp::SubUnchecked,
            l: base,
            r: remainder,
            ty,
        } = cx.def_kind(copy_root(cx, value))?
        else {
            return None;
        };
        if !matches!(table.int_info(*ty), Some((false, _))) {
            return None;
        }
        let OpKind::Binary {
            op: BinaryOp::Rem,
            l: dividend,
            r: divisor,
            ty: remainder_ty,
        } = cx.def_kind(copy_root(cx, *remainder))?
        else {
            return None;
        };
        if remainder_ty != ty || !same_term(cx, *base, *dividend) {
            return None;
        }
        match cx.def_kind(copy_root(cx, *divisor)) {
            Some(OpKind::Const(ConstTree::Scalar { bits, bytes })) if mask(*bits, *bytes) != 0 => {
                Some(*base)
            }
            _ => None,
        }
    }

    let expected = if let Some(base) = prefix_base(cx, table, left) {
        if same_term(cx, right, base) {
            match op {
                BinaryOp::Le => Some(true),
                BinaryOp::Gt => Some(false),
                _ => None,
            }
        } else if zero(cx, right) {
            match op {
                BinaryOp::Lt => Some(false),
                BinaryOp::Ge => Some(true),
                _ => None,
            }
        } else {
            None
        }
    } else if let Some(base) = prefix_base(cx, table, right) {
        if same_term(cx, left, base) {
            match op {
                BinaryOp::Ge => Some(true),
                BinaryOp::Lt => Some(false),
                _ => None,
            }
        } else if zero(cx, left) {
            match op {
                BinaryOp::Gt => Some(false),
                BinaryOp::Le => Some(true),
                _ => None,
            }
        } else {
            None
        }
    } else {
        None
    };
    match expected {
        Some(expected) if expected == result => Ok(()),
        other => Err(WitnessError::AlignedPrefixMismatch { expected: other }),
    }
}

/// Reason an `RTerm::Invoke` terminator was proven safe to lower to `RTerm::Goto`.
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

#[cfg(test)]
#[allow(
    clippy::too_many_lines,
    reason = "unit tests build multi-block witness fixtures inline"
)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::invoke_check::witness_is_non_throwing_sysroot_member;
    use super::*;
    use crate::jir::origin::CallerLocation;
    use crate::jir::repr::{FuncBuilder, RAssertMessage};
    use crate::jir::semantic::{AbiSignature, DropGlue, HostPayload, Signature};
    use crate::jir::types::{
        IntFacts, IntRepr, JsFacts, LayoutFacts, TypeDescriptor, TypeKind, TypeMeta,
    };
    use crate::jir::OriginId;

    const I32: TypeId = TypeId(1);

    fn table() -> TypeTable {
        let mut table = TypeTable::new();
        table.insert(TypeDescriptor {
            id: I32,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                bits: 32,
            },
            layout: LayoutFacts {
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: true,
                    bits: 32,
                    repr: IntRepr::Number,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: I32,
                unsized_tail: None,
                enum_repr: None,
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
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
    fn invoke_pruning_witness_accepts_branching_dag_and_rejects_unsound_dags() {
        let mut interns = Interns::new();
        let bool_ty = TypeId(2);
        let raw_i32_ty = TypeId(3);
        interns.intern_type(table().get(I32).unwrap().clone());
        interns.intern_type(TypeDescriptor {
            id: bool_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts {
                size: Some(1),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: bool_ty,
                unsized_tail: None,
                enum_repr: None,
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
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
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: raw_i32_ty,
                unsized_tail: None,
                enum_repr: None,
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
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

        // 1. Valid branching DAG with diamond merge -> Throw(None).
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
        let empty_funcs = BTreeMap::new();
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

        // 2. Cycle in cleanup DAG must be rejected.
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

        // 3. CellStore to an escaped cell (via RawView) must be rejected.
        let mut esc = FuncBuilder::new(item, sig.clone());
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
                payload: host.clone(),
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

        // 4. Exceeding 64-block bound (65 blocks) must be rejected.
        let mut big = FuncBuilder::new(item, sig);
        let z = big.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
            I32,
            OriginId(0),
        );
        let bn = big.block();
        let chain: Vec<RBlockId> = (0..65).map(|_| big.block()).collect();
        big.invoke_effect(
            FuncBuilder::ENTRY,
            OpKind::Host {
                payload: host,
                args: Vec::new(),
            },
            OriginId(0),
            (bn, Vec::new()),
            (chain[0], Vec::new()),
        );
        big.terminate(bn, RTerm::Return(Some(z)));
        for w in chain.windows(2) {
            big.terminate(w[0], RTerm::Goto(w[1], Vec::new()));
        }
        big.terminate(chain[64], RTerm::Throw(None));
        let big_func = big.finish();
        let err = check_invoke_pruning(
            &big_func,
            &interns,
            &site,
            &empty_table,
            &empty_funcs,
            &empty_live,
            &[],
        )
        .expect_err("witness must reject 65-block cleanup DAG");
        assert!(
            err.to_string().contains("64-block"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn witness_sysroot_allowlist_covers_monomorphic_nv_helpers() {
        for sym in [
            "nv_grow_u8",
            "nv_grow_i8",
            "nv_grow_u16",
            "nv_grow_i16",
            "nv_grow_u32",
            "nv_grow_i32",
            "nv_grow_f32",
            "nv_grow_f64",
            "nv_with_cap_u8",
            "nv_with_cap_i8",
            "nv_with_cap_u16",
            "nv_with_cap_i16",
            "nv_with_cap_u32",
            "nv_with_cap_i32",
            "nv_with_cap_f32",
            "nv_with_cap_f64",
            "nv_zeroed_u8",
            "nv_zeroed_i8",
            "nv_zeroed_u16",
            "nv_zeroed_i16",
            "nv_zeroed_u32",
            "nv_zeroed_i32",
            "nv_zeroed_f32",
            "nv_zeroed_f64",
            "nv_resize_zero_ta",
        ] {
            assert!(
                witness_is_non_throwing_sysroot_member(sym),
                "independent witness sysroot allowlist missing `{sym}`"
            );
        }
        for throwing in [
            "bstr_utf8_bytes",
            "bstr_str_in",
            "bstr_ref",
            "bstr_ref_in",
            "bstr_sub",
            "bstr_sub_from",
            "bstr_sub_to",
            "js_panic_error",
        ] {
            assert!(
                !witness_is_non_throwing_sysroot_member(throwing),
                "independent witness sysroot allowlist must reject throwing helper `{throwing}`"
            );
        }
    }

    #[test]
    fn bitmask_monotone_arena_and_local_bounded_vec_witnesses_fail_closed() {
        use crate::analysis::arena::{ArenaFieldKind, ArenaInvariant, ProgramBoundsFacts};

        let mut tbl = TypeTable::new();
        const U32: TypeId = TypeId(100);
        tbl.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            layout: LayoutFacts {
                size: Some(4),
                align: Some(4),
                sized: true,
                zst: false,
                needs_drop: false,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: false,
                    bits: 32,
                    repr: IntRepr::Number,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: U32,
                unsized_tail: None,
                enum_repr: None,
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });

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

        // 1. Bitmask with possibly-zero `len` and `nonzero_site: None` MUST fail closed.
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

        // 2. MonotoneArena without whole-program facts MUST fail closed.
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

        // 3. MonotoneArena ValidOrSentinel without sentinel/guard or with bogus guard MUST fail closed.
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

        // 4. LocalBoundedVec with non-Vec root / bogus guard MUST fail closed.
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
    fn dominating_guard_requires_cond_established_at_guard_block() {
        let mut tbl = TypeTable::new();
        const U32: TypeId = TypeId(101);
        tbl.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            layout: LayoutFacts {
                size: Some(4),
                align: Some(4),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: false,
                    bits: 32,
                    repr: IntRepr::Number,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: U32,
                unsized_tail: None,
                enum_repr: None,
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });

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
            U32,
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
            U32,
            OriginId(0),
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: cond_a,
                scrut_ty: U32,
                cases: vec![(0, other, Vec::new())],
                default: (guarded, Vec::new()),
            },
        );

        // `guarded` is entered via a single arm of `entry`'s switch on `cond_a` and dominates
        // `target`; it does NOT test `cond_b`.
        b.terminate(guarded, RTerm::Goto(target, Vec::new()));
        b.terminate(target, RTerm::Return(Some(i)));

        // `other` asserts `cond_b` and then switches on `cond_b` with BOTH arms targeting `merged`.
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
                scrut_ty: U32,
                cases: vec![(0, merged, Vec::new())],
                default: (merged, Vec::new()),
            },
        );
        b.terminate(merged, RTerm::Return(Some(j)));

        let func = b.finish();
        let witness_at = |site_block, idx, guard_block, cond| {
            [Witness::BoundsRemoved {
                block: site_block,
                index: idx,
                length: len,
                fact: BoundsFact::Dominating {
                    block: guard_block,
                    cond,
                    offset_index: 0,
                    offset_fact: 0,
                    strict: true,
                },
            }]
        };

        // Valid `Site::Edge`: `guarded` is entered by a single arm of `entry`'s switch on `cond_a` (`i < len`).
        assert!(check_all(&witness_at(target, i, guarded, cond_a), &func, &tbl).is_ok());

        // Valid `Site::Assert`: `other` contains an `Assert` on `cond_b` (`j < len`) and dominates `merged`.
        assert!(check_all(&witness_at(merged, j, other, cond_b), &func, &tbl).is_ok());

        // Rejected: `cond_b` proves `j < len`, NOT `i < len`!
        let err = check_all(&witness_at(merged, i, other, cond_b), &func, &tbl)
            .expect_err("dominating guard on j < len must not justify bounds check on i < len");
        assert!(matches!(
            err,
            WitnessError::Witness { cause, .. }
                if matches!(*cause, WitnessError::DominatingGuardMismatch { .. })
        ));

        // Rejected: `other` is the FALSE arm of `entry`'s switch on `cond_a` (`i < len` is FALSE there!).
        let err = check_all(&witness_at(other, i, other, cond_a), &func, &tbl)
            .expect_err("false arm of switch on i < len must be rejected");
        assert!(matches!(
            err,
            WitnessError::Witness { cause, .. }
                if matches!(*cause, WitnessError::DominatingGuardMismatch { .. })
        ));

        // Rejected: `cond_b` exists in `other`, NOT established at `guarded`.
        let err = check_all(&witness_at(target, i, guarded, cond_b), &func, &tbl)
            .expect_err("unrelated cond tested in another block must be rejected");
        assert!(matches!(
            err,
            WitnessError::Witness { cause, .. }
                if matches!(
                    *cause,
                    WitnessError::GuardConditionMissing {
                        role: "dominating fact",
                        cond,
                    } if cond == cond_b
                )
        ));

        // Rejected: `entry` terminates with a `Switch` on `cond_a`, but citing `entry` itself
        // dominates both branches (including the false branch `other`), so it must not pass.
        let err = check_all(&witness_at(other, i, entry, cond_a), &func, &tbl)
            .expect_err("switch block itself must not satisfy dominating guard check");
        assert!(matches!(
            err,
            WitnessError::Witness { cause, .. }
                if matches!(
                    *cause,
                    WitnessError::GuardConditionMissing {
                        role: "dominating fact",
                        cond,
                    } if cond == cond_a
                )
        ));

        // Rejected: `merged` is reached by BOTH arms of `other`'s switch on `cond_b`, so `cond_b`
        // is not decided on entry to `merged`.
        let err = check_all(&witness_at(merged, j, merged, cond_b), &func, &tbl)
            .expect_err("multi-arm switch target must be rejected as an edge guard");
        assert!(matches!(
            err,
            WitnessError::Witness { cause, .. }
                if matches!(
                    *cause,
                    WitnessError::GuardConditionMissing {
                        role: "dominating fact",
                        cond,
                    } if cond == cond_b
                )
        ));
    }

    #[test]
    fn numeric_bounds_witness_cross_checks_concrete_const_operands() {
        let mut tbl = TypeTable::new();
        const U32: TypeId = TypeId(102);
        tbl.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            layout: LayoutFacts {
                size: Some(4),
                align: Some(4),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: false,
                    bits: 32,
                    repr: IntRepr::Number,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: U32,
                unsized_tail: None,
                enum_repr: None,
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });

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
                arguments: vec![U32, U32],
                result: U32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let p_idx = b.param(U32, OriginId(0));
        let p_len = b.param(U32, OriginId(0));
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
        let masked_3 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::BitAnd,
                l: p_idx,
                r: c3,
                ty: U32,
            },
            U32,
            OriginId(0),
        );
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

        // Valid exact and conservative bounds against concrete Const operands.
        assert!(check_all(&mk(c3, c8, 3, 8), &func, &tbl).is_ok());
        assert!(check_all(&mk(c3, c8, 5, 6), &func, &tbl).is_ok());
        // Valid non-constant bitmask bound: `(p_idx & 3) <= 3 < 8`.
        assert!(check_all(&mk(masked_3, c8, 3, 8), &func, &tbl).is_ok());

        // Forged non-constant `Numeric` witnesses on unconstrained parameters MUST fail closed!
        for forged in [
            mk(p_idx, p_len, 3, 8),
            mk(c3, p_len, 3, 8),
            mk(p_idx, c8, 3, 8),
        ] {
            let err = check_all(&forged, &func, &tbl)
                .expect_err("forged numeric bound on unconstrained param must be rejected");
            assert!(matches!(
                err,
                WitnessError::Witness { cause, .. }
                    if matches!(*cause, WitnessError::NumericBoundUnproven { .. })
            ));
        }

        // Forged `Numeric` witness claiming `index_hi = 3` when concrete `index = 10` (direct + Copy).
        for idx in [c10, c10_copy] {
            let err = check_all(&mk(idx, c8, 3, 8), &func, &tbl)
                .expect_err("forged index_hi below concrete Const index must be rejected");
            assert!(matches!(
                err,
                WitnessError::Witness { cause, .. }
                    if matches!(
                        *cause,
                        WitnessError::NumericIndexConstExceedsBound {
                            actual: 10,
                            index_hi: 3,
                        }
                    )
            ));
        }

        // Forged `Numeric` witness claiming `length_lo = 8` when concrete `length = 4` (direct + Copy).
        for len in [c4, c4_copy] {
            let err = check_all(&mk(c3, len, 3, 8), &func, &tbl)
                .expect_err("forged length_lo above concrete Const length must be rejected");
            assert!(matches!(
                err,
                WitnessError::Witness { cause, .. }
                    if matches!(
                        *cause,
                        WitnessError::NumericLengthConstBelowBound {
                            actual: 4,
                            length_lo: 8,
                        }
                    )
            ));
        }

        // Invalid ordering (`index_hi >= length_lo`) remains rejected.
        let err = check_all(&mk(c3, c8, 8, 8), &func, &tbl)
            .expect_err("index_hi == length_lo must be rejected");
        assert!(matches!(
            err,
            WitnessError::Witness { cause, .. }
                if matches!(
                    *cause,
                    WitnessError::NumericBoundInvalid {
                        index_hi: 8,
                        length_lo: 8,
                    }
                )
        ));
    }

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

    fn mk_u32_desc(id: TypeId) -> TypeDescriptor {
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            layout: LayoutFacts {
                size: Some(4),
                align: Some(4),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: mk_js_facts(
                id,
                Some(IntFacts {
                    signed: false,
                    bits: 32,
                    repr: IntRepr::Number,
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

    #[test]
    fn dominating_witness_rejects_wrong_op_polarity_and_intervening_effect() {
        const U32: TypeId = TypeId(201);
        const BOOL: TypeId = TypeId(202);
        let mut tbl = TypeTable::new();
        tbl.insert(mk_u32_desc(U32));
        tbl.insert(mk_bool_desc(BOOL));

        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 201,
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
        let entry = FuncBuilder::ENTRY;
        let idx = b.param(U32, OriginId(0));
        let len = b.param(U32, OriginId(0));
        let ge_true = b.block();
        let lt_true = b.block();
        let after_effect = b.block();
        let exit = b.block();

        // Guard 1: `idx >= len` (wrong comparison op to justify `idx < len`!).
        let ge_cond = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Ge,
                l: idx,
                r: len,
                ty: U32,
            },
            BOOL,
            OriginId(0),
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: ge_cond,
                scrut_ty: BOOL,
                cases: vec![(0, lt_true, Vec::new())],
                default: (ge_true, Vec::new()),
            },
        );
        b.terminate(ge_true, RTerm::Return(Some(idx)));

        // `lt_true` is the `0` arm of `idx >= len` -> genuinely establishes `idx < len`!
        // Put an observable ordinary call in `lt_true` before jumping to `after_effect`.
        b.op(
            lt_true,
            OpKind::Call {
                callee: Callee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 9,
                            local_hash: 9,
                        },
                        instantiation: 0,
                    },
                    link_name: crate::jir::interns::StrId(0),
                },
                semantic: CallSemantic::Ordinary,
                host: None,
                function: None,
                args: Vec::new(),
                track_caller: CallerLocation::None,
            },
            U32,
            OriginId(0),
        );
        b.terminate(lt_true, RTerm::Goto(after_effect, Vec::new()));
        b.terminate(after_effect, RTerm::Goto(exit, Vec::new()));
        b.terminate(exit, RTerm::Return(Some(len)));
        let func = b.finish();

        // Wrong arm (`ge_true` has `idx >= len`, NOT `idx < len`) MUST be rejected.
        let wrong_op = [Witness::BoundsRemoved {
            block: ge_true,
            index: idx,
            length: len,
            fact: BoundsFact::Dominating {
                block: ge_true,
                cond: ge_cond,
                offset_index: 0,
                offset_fact: 0,
                strict: true,
            },
        }];
        assert!(matches!(
            check_all(&wrong_op, &func, &tbl).unwrap_err(),
            WitnessError::Witness { cause, .. }
                if matches!(*cause, WitnessError::DominatingGuardMismatch { .. })
        ));

        // Intervening ordinary call between `lt_true` and `after_effect` MUST be rejected.
        let effect_between = [Witness::BoundsRemoved {
            block: after_effect,
            index: idx,
            length: len,
            fact: BoundsFact::Dominating {
                block: lt_true,
                cond: ge_cond,
                offset_index: 0,
                offset_fact: 0,
                strict: true,
            },
        }];
        assert!(matches!(
            check_all(&effect_between, &func, &tbl).unwrap_err(),
            WitnessError::Witness { cause, .. }
                if matches!(*cause, WitnessError::DominatingGuardMismatch { .. })
        ));
    }

    #[test]
    fn monotone_arena_provenance_accepts_real_field_and_block_param_and_rejects_forged() {
        use crate::analysis::arena::{ArenaFieldKind, ArenaInvariant, ProgramBoundsFacts};
        use crate::jir::repr::Proj;
        use crate::jir::types::{FieldDescriptor, FieldKey, NominalForm, VariantDescriptor};

        const U32: TypeId = TypeId(210);
        const NODE: TypeId = TypeId(211);
        const SLICE_NODE: TypeId = TypeId(212);
        const REF_SLICE_NODE: TypeId = TypeId(213);
        const REF_U32: TypeId = TypeId(214);
        let node_def = DefinitionId {
            crate_id: 5,
            local_hash: 42,
        };
        let mut tbl = TypeTable::new();
        tbl.insert(mk_u32_desc(U32));
        tbl.insert(TypeDescriptor {
            id: NODE,
            name: None,
            kind: TypeKind::Adt {
                def: node_def,
                form: NominalForm::Struct,
                args: Vec::new(),
                variants: vec![VariantDescriptor {
                    name: crate::jir::interns::StrId(0),
                    logical_discr: 0,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: U32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Index(1),
                            ty: U32,
                            offset: 4,
                        },
                    ],
                }],
                niche: None,
            },
            layout: LayoutFacts {
                size: Some(8),
                align: Some(4),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: mk_js_facts(NODE, None),
        });
        tbl.insert(TypeDescriptor {
            id: SLICE_NODE,
            name: None,
            kind: TypeKind::Slice(NODE),
            layout: LayoutFacts::default(),
            meta: TypeMeta::default(),
            js: mk_js_facts(SLICE_NODE, None),
        });
        tbl.insert(TypeDescriptor {
            id: REF_SLICE_NODE,
            name: None,
            kind: TypeKind::Reference {
                pointee: SLICE_NODE,
                mutable: false,
            },
            layout: LayoutFacts {
                size: Some(8),
                align: Some(4),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: mk_js_facts(REF_SLICE_NODE, None),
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

        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 211,
            },
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(
            item,
            Signature {
                abi: AbiSignature::default(),
                arguments: vec![REF_SLICE_NODE, U32],
                result: U32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let nodes = b.param(REF_SLICE_NODE, OriginId(0));
        let bogus_idx = b.param(U32, OriginId(0));
        let hdr = b.block();
        let cur = b.block_param(hdr, U32, OriginId(0));
        let bogus_cur = b.block_param(hdr, U32, OriginId(0));

        let len = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: nodes,
                ty: U32,
            },
            U32,
            OriginId(0),
        );
        let c0 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
            U32,
            OriginId(0),
        );
        // Load field 0 from `nodes[0]` (proven AlwaysValid arena index!).
        let f0_ptr = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(nodes),
                path: vec![
                    Proj::Deref,
                    Proj::Index(c0),
                    Proj::Field { field: 0, ty: U32 },
                ],
                mutable: false,
            },
            REF_U32,
            OriginId(0),
        );
        let f0_val = b.op(entry, OpKind::Deref(f0_ptr), U32, OriginId(0));
        let exit = b.block();
        b.terminate(entry, RTerm::Goto(hdr, vec![f0_val, bogus_idx]));
        // Real 2-edge loop backedge: `next = nodes[cur].0`, passing `(next, bogus_idx)` back to `hdr`.
        let next_ptr = b.op(
            hdr,
            OpKind::BorrowView {
                root: Root::Value(nodes),
                path: vec![
                    Proj::Deref,
                    Proj::Index(cur),
                    Proj::Field { field: 0, ty: U32 },
                ],
                mutable: false,
            },
            REF_U32,
            OriginId(0),
        );
        let next_val = b.op(hdr, OpKind::Deref(next_ptr), U32, OriginId(0));
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: cur,
                scrut_ty: U32,
                cases: vec![(0, exit, Vec::new())],
                default: (hdr, vec![next_val, bogus_idx]),
            },
        );
        b.terminate(exit, RTerm::Return(Some(cur)));
        let func = b.finish();

        let mut facts = ProgramBoundsFacts::default();
        let mut fields = BTreeMap::new();
        fields.insert(0, ArenaFieldKind::AlwaysValid);
        facts.arenas.insert(
            node_def,
            ArenaInvariant {
                elem_def: node_def,
                fields,
                holder_fields: BTreeSet::new(),
            },
        );

        // 1. Valid `Field(0)` provenance succeeds!
        let ok_field = [Witness::BoundsRemoved {
            block: entry,
            index: f0_val,
            length: len,
            fact: BoundsFact::MonotoneArena {
                elem_def: node_def,
                sentinel: None,
                source: ArenaIndexSource::Field(0),
            },
        }];
        assert!(check_all_with_context(&ok_field, &func, &tbl, Some(&facts)).is_ok());

        // 2. Forged `Field(0)` where `site.index` is unconstrained `bogus_idx` MUST fail!
        let forged_field = [Witness::BoundsRemoved {
            block: entry,
            index: bogus_idx,
            length: len,
            fact: BoundsFact::MonotoneArena {
                elem_def: node_def,
                sentinel: None,
                source: ArenaIndexSource::Field(0),
            },
        }];
        assert!(matches!(
            check_all_with_context(&forged_field, &func, &tbl, Some(&facts)).unwrap_err(),
            WitnessError::Witness { cause, .. }
                if matches!(*cause, WitnessError::ArenaProvenanceMismatch { .. })
        ));

        // 3. Valid `BlockParam` grounded by `f0_val` succeeds!
        let ok_bp = [Witness::BoundsRemoved {
            block: hdr,
            index: cur,
            length: len,
            fact: BoundsFact::MonotoneArena {
                elem_def: node_def,
                sentinel: None,
                source: ArenaIndexSource::BlockParam { param: cur },
            },
        }];
        assert!(check_all_with_context(&ok_bp, &func, &tbl, Some(&facts)).is_ok());

        // 4. Forged `BlockParam`: `site.index = bogus_idx != cur` MUST fail!
        let forged_bp_mismatch = [Witness::BoundsRemoved {
            block: hdr,
            index: bogus_idx,
            length: len,
            fact: BoundsFact::MonotoneArena {
                elem_def: node_def,
                sentinel: None,
                source: ArenaIndexSource::BlockParam { param: cur },
            },
        }];
        assert!(matches!(
            check_all_with_context(&forged_bp_mismatch, &func, &tbl, Some(&facts)).unwrap_err(),
            WitnessError::Witness { cause, .. }
                if matches!(*cause, WitnessError::ArenaProvenanceMismatch { .. })
        ));

        // 5. Forged `BlockParam`: `bogus_cur` receives unconstrained `bogus_idx` MUST fail!
        let forged_bp_ungrounded = [Witness::BoundsRemoved {
            block: hdr,
            index: bogus_cur,
            length: len,
            fact: BoundsFact::MonotoneArena {
                elem_def: node_def,
                sentinel: None,
                source: ArenaIndexSource::BlockParam { param: bogus_cur },
            },
        }];
        assert!(matches!(
            check_all_with_context(&forged_bp_ungrounded, &func, &tbl, Some(&facts)).unwrap_err(),
            WitnessError::Witness { cause, .. }
                if matches!(*cause, WitnessError::ArenaProvenanceMismatch { .. })
        ));
    }

    #[test]
    fn local_bounded_vec_rejects_unbounded_write_and_wrong_load_source() {
        use crate::jir::repr::Proj;
        use crate::jir::semantic::StandardOperation;
        use crate::jir::types::{
            AllocatorIdentity, FieldDescriptor, FieldKey, NominalForm, RepresentationCandidate,
            VariantDescriptor,
        };

        const U32: TypeId = TypeId(220);
        const VEC_U32: TypeId = TypeId(221);
        const REF_MUT_VEC: TypeId = TypeId(222);
        const SLICE_U32: TypeId = TypeId(223);
        const REF_SLICE_U32: TypeId = TypeId(224);
        const REF_U32: TypeId = TypeId(225);
        const UNIT: TypeId = TypeId(226);

        let mut tbl = TypeTable::new();
        tbl.insert(mk_u32_desc(U32));
        tbl.insert(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts {
                size: Some(0),
                align: Some(1),
                zst: true,
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: mk_js_facts(UNIT, None),
        });
        tbl.insert(TypeDescriptor {
            id: VEC_U32,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 221,
                },
                form: NominalForm::Struct,
                args: vec![U32],
                variants: vec![VariantDescriptor {
                    name: crate::jir::interns::StrId(0),
                    logical_discr: 0,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    }],
                }],
                niche: None,
            },
            layout: LayoutFacts {
                size: Some(12),
                align: Some(4),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta {
                candidate: RepresentationCandidate::Vec,
                allocator: AllocatorIdentity::Global,
                ..TypeMeta::default()
            },
            js: mk_js_facts(VEC_U32, None),
        });
        tbl.insert(TypeDescriptor {
            id: REF_MUT_VEC,
            name: None,
            kind: TypeKind::Reference {
                pointee: VEC_U32,
                mutable: true,
            },
            layout: LayoutFacts {
                size: Some(4),
                align: Some(4),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: mk_js_facts(REF_MUT_VEC, None),
        });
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

        let build_case = |push_unbounded: bool| {
            let item = ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 220,
                },
                instantiation: 0,
            };
            let mut b = FuncBuilder::new(
                item,
                Signature {
                    abi: AbiSignature::default(),
                    arguments: vec![REF_SLICE_U32, U32],
                    result: U32,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let other_slice = b.param(REF_SLICE_U32, OriginId(0));
            let unconstrained = b.param(U32, OriginId(0));
            let c8 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar { bits: 8, bytes: 4 }),
                U32,
                OriginId(0),
            );
            let c3 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar { bits: 3, bytes: 4 }),
                U32,
                OriginId(0),
            );
            let c0 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
                U32,
                OriginId(0),
            );
            let vec_val = b.op(
                entry,
                OpKind::Call {
                    callee: Callee::Nop,
                    semantic: CallSemantic::Standard(StandardOperation::VecNew),
                    host: None,
                    function: None,
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                },
                VEC_U32,
                OriginId(0),
            );
            let vec_ref = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(vec_val),
                    path: Vec::new(),
                    mutable: true,
                },
                REF_MUT_VEC,
                OriginId(0),
            );
            // Push bounded `3 < 8`.
            b.op(
                entry,
                OpKind::Call {
                    callee: Callee::Nop,
                    semantic: CallSemantic::Standard(StandardOperation::VecPush),
                    host: None,
                    function: None,
                    args: vec![vec_ref, c3],
                    track_caller: CallerLocation::None,
                },
                UNIT,
                OriginId(0),
            );
            if push_unbounded {
                // Push unconstrained param (violates `< 8`!).
                b.op(
                    entry,
                    OpKind::Call {
                        callee: Callee::Nop,
                        semantic: CallSemantic::Standard(StandardOperation::VecPush),
                        host: None,
                        function: None,
                        args: vec![vec_ref, unconstrained],
                        track_caller: CallerLocation::None,
                    },
                    UNIT,
                    OriginId(0),
                );
            }
            let elem_ref = b.op(
                entry,
                OpKind::Call {
                    callee: Callee::Nop,
                    semantic: CallSemantic::Standard(StandardOperation::VecIndex),
                    host: None,
                    function: None,
                    args: vec![vec_ref, c0],
                    track_caller: CallerLocation::None,
                },
                REF_U32,
                OriginId(0),
            );
            let load_from_vec = b.op(entry, OpKind::Deref(elem_ref), U32, OriginId(0));
            let other_ref = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(other_slice),
                    path: vec![Proj::Deref, Proj::Index(c0)],
                    mutable: false,
                },
                REF_U32,
                OriginId(0),
            );
            let load_from_other = b.op(entry, OpKind::Deref(other_ref), U32, OriginId(0));
            b.terminate(entry, RTerm::Return(Some(load_from_vec)));
            (b.finish(), vec_val, load_from_vec, load_from_other, c8)
        };

        // 1. Valid local bounded vec (only bounded writes) passes!
        let (good_func, vec_val, load_from_vec, load_from_other, c8) = build_case(false);
        let ok_w = [Witness::BoundsRemoved {
            block: FuncBuilder::ENTRY,
            index: load_from_vec,
            length: c8,
            fact: BoundsFact::LocalBoundedVec {
                vec_root: LocalVecRoot::Value(vec_val),
                load_val: load_from_vec,
                sub_offset: SubOffset::Zero,
            },
        }];
        assert!(check_all(&ok_w, &good_func, &tbl).is_ok());

        // 2. Forged `load_val` reading from `other_slice` (NOT `vec_val`) MUST fail!
        let wrong_load = [Witness::BoundsRemoved {
            block: FuncBuilder::ENTRY,
            index: load_from_other,
            length: c8,
            fact: BoundsFact::LocalBoundedVec {
                vec_root: LocalVecRoot::Value(vec_val),
                load_val: load_from_other,
                sub_offset: SubOffset::Zero,
            },
        }];
        assert!(matches!(
            check_all(&wrong_load, &good_func, &tbl).unwrap_err(),
            WitnessError::Witness { cause, .. }
                if matches!(*cause, WitnessError::LocalVecWriteUnproven { .. })
        ));

        // 3. Unbounded write to `vec_val` MUST fail!
        let (bad_func, bad_vec, bad_load, _, bad_c8) = build_case(true);
        let unbounded_w = [Witness::BoundsRemoved {
            block: FuncBuilder::ENTRY,
            index: bad_load,
            length: bad_c8,
            fact: BoundsFact::LocalBoundedVec {
                vec_root: LocalVecRoot::Value(bad_vec),
                load_val: bad_load,
                sub_offset: SubOffset::Zero,
            },
        }];
        assert!(matches!(
            check_all(&unbounded_w, &bad_func, &tbl).unwrap_err(),
            WitnessError::Witness { cause, .. }
                if matches!(*cause, WitnessError::LocalVecWriteUnproven { .. })
        ));
    }

    #[test]
    fn slice_cursor_loop_witness_accepts_valid_and_rejects_bad_init_or_step() {
        use crate::jir::repr::Proj;

        const U32: TypeId = TypeId(230);
        const BOOL: TypeId = TypeId(231);
        const SLICE_U32: TypeId = TypeId(232);
        const REF_SLICE_U32: TypeId = TypeId(233);
        const REF_U32: TypeId = TypeId(234);

        let mut tbl = TypeTable::new();
        tbl.insert(mk_u32_desc(U32));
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
        assert!(matches!(
            check_all(&[bad_init_w], &bad_init_func, &tbl).unwrap_err(),
            WitnessError::Witness { cause, .. }
                if matches!(*cause, WitnessError::SliceCursorInvalid(_))
        ));

        let (bad_step_func, bad_step_w) = build(0, 2);
        assert!(matches!(
            check_all(&[bad_step_w], &bad_step_func, &tbl).unwrap_err(),
            WitnessError::Witness { cause, .. }
                if matches!(*cause, WitnessError::SliceCursorInvalid(_))
        ));
    }

    #[test]
    fn invoke_pruning_rejects_throwing_sysroot_helper_and_zombie() {
        let mut interns = Interns::new();
        interns.intern_type(table().get(I32).unwrap().clone());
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

            let err = check_invoke_pruning(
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
            assert!(matches!(err, WitnessError::InvokePruneMayThrow(_)));
        }
    }

    #[test]
    fn const_arith_fold_reevaluates_wrapping_and_guards_div_overflow() {
        let func = empty();
        let mut tbl = table();
        let mk_int = |id: u128, signed: bool, bits: u32| TypeDescriptor {
            id: TypeId(id),
            name: None,
            kind: TypeKind::Integer { signed, bits },
            layout: LayoutFacts {
                size: Some(u64::from(bits / 8)),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                int: Some(IntFacts {
                    signed,
                    bits,
                    repr: if bits <= 32 {
                        IntRepr::Number
                    } else {
                        IntRepr::BigInt
                    },
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: TypeId(id),
                unsized_tail: None,
                enum_repr: None,
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        };
        let u8_ty = TypeId(10);
        let i8_ty = TypeId(11);
        let i128_ty = TypeId(12);
        tbl.insert(mk_int(10, false, 8));
        tbl.insert(mk_int(11, true, 8));
        tbl.insert(mk_int(12, true, 128));

        // u8 wrapping add: 250 + 10 = 4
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

        // i8 arithmetic right shift: -128i8 (0x80) >> 1 = -64i8 (0xc0)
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

        // Signed MIN / -1 and / 0 must be rejected (even for i128::MIN).
        assert!(Witness::ConstArithFold {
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
        }
        .check(&func, &tbl)
        .is_err());
        assert!(Witness::ConstArithFold {
            op: BinaryOp::Rem,
            ty: i8_ty,
            l: ScalarBits {
                bits: 0x80,
                bytes: 1
            },
            r: ScalarBits {
                bits: 0xff,
                bytes: 1
            },
            result: ScalarBits { bits: 0, bytes: 1 },
        }
        .check(&func, &tbl)
        .is_err());
        assert!(Witness::ConstArithFold {
            op: BinaryOp::Div,
            ty: u8_ty,
            l: ScalarBits { bits: 7, bytes: 1 },
            r: ScalarBits { bits: 0, bytes: 1 },
            result: ScalarBits { bits: 0, bytes: 1 },
        }
        .check(&func, &tbl)
        .is_err());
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
    fn same_block_shared_cond_witness_accepts_post_guard_and_rejects_pre_guard_use() {
        use crate::jir::repr::Proj;

        const U32: TypeId = TypeId(261);
        const BOOL: TypeId = TypeId(262);
        const SLICE_U32: TypeId = TypeId(263);
        const REF_SLICE: TypeId = TypeId(264);
        const REF_U32: TypeId = TypeId(265);
        let mk_js = |id: TypeId, is_indirect: bool| JsFacts {
            int: None,
            is_indirect,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            unsized_tail: None,
            enum_repr: None,
            is_primitive_enum: false,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        };
        let mut tbl = TypeTable::new();
        tbl.insert(mk_u32_desc(U32));
        tbl.insert(mk_bool_desc(BOOL));
        tbl.insert(TypeDescriptor {
            id: SLICE_U32,
            name: None,
            kind: TypeKind::Slice(U32),
            layout: LayoutFacts {
                size: None,
                sized: false,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: mk_js(SLICE_U32, true),
        });
        tbl.insert(TypeDescriptor {
            id: REF_SLICE,
            name: None,
            kind: TypeKind::Reference {
                pointee: SLICE_U32,
                mutable: false,
            },
            layout: LayoutFacts {
                size: Some(8),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: mk_js(REF_SLICE, false),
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
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: mk_js(REF_U32, false),
        });

        let build = |use_between_lt_and_assert: bool, const_len: Option<u128>| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 261,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature::default(),
                    arguments: if const_len.is_some() {
                        vec![REF_SLICE, U32]
                    } else {
                        vec![REF_SLICE, U32, U32]
                    },
                    result: U32,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let slice = b.param(REF_SLICE, OriginId(0));
            let idx = b.param(U32, OriginId(0));
            let len = match const_len {
                Some(c) => b.op(
                    entry,
                    OpKind::Const(ConstTree::Scalar { bits: c, bytes: 4 }),
                    U32,
                    OriginId(0),
                ),
                None => b.param(U32, OriginId(0)),
            };
            let cond = b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: idx,
                    r: len,
                    ty: U32,
                },
                BOOL,
                OriginId(0),
            );
            if use_between_lt_and_assert {
                let _ = b.op(
                    entry,
                    OpKind::BorrowView {
                        root: Root::Value(slice),
                        path: vec![Proj::Deref, Proj::Index(idx)],
                        mutable: false,
                    },
                    REF_U32,
                    OriginId(0),
                );
            }
            b.effect(
                entry,
                OpKind::Assert {
                    cond,
                    expected: true,
                    msg: RAssertMessage::BoundsCheck {
                        index: idx,
                        length: len,
                    },
                    track_caller: CallerLocation::None,
                },
                OriginId(0),
            );
            let _ = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(slice),
                    path: vec![Proj::Deref, Proj::Index(idx)],
                    mutable: false,
                },
                REF_U32,
                OriginId(0),
            );
            let _ = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(slice),
                    path: vec![Proj::Deref, Proj::Index(idx)],
                    mutable: false,
                },
                REF_U32,
                OriginId(0),
            );
            b.terminate(entry, RTerm::Return(Some(idx)));
            (b.finish(), entry, idx, len, cond)
        };

        let (ok_func, entry, idx, len, cond) = build(false, None);
        let ok_w = [Witness::BoundsRemoved {
            block: entry,
            index: idx,
            length: len,
            fact: BoundsFact::Dominating {
                block: entry,
                cond,
                offset_index: 0,
                offset_fact: 0,
                strict: true,
            },
        }];
        let ok_res = check_all(&ok_w, &ok_func, &tbl);
        assert!(
            ok_res.is_ok(),
            "shared-cond same-block duplicate bounds check after Assert must verify: {ok_res:?}"
        );

        let (bad_func, entry_b, idx_b, len_b, cond_b) = build(true, None);
        let bad_w = [Witness::BoundsRemoved {
            block: entry_b,
            index: idx_b,
            length: len_b,
            fact: BoundsFact::Dominating {
                block: entry_b,
                cond: cond_b,
                offset_index: 0,
                offset_fact: 0,
                strict: true,
            },
        }];
        assert!(
            check_all(&bad_w, &bad_func, &tbl).is_err(),
            "indexing use between Lt and surviving Assert must fail closed"
        );

        // Constant length (`2`) produces `BoundsFact::Numeric` instead of `BoundsFact::Dominating`
        // (`lyon_tessellation` under `RCGJS_WITNESS_STRICT=1`).
        let (ok_num_func, entry_n, idx_n, len_n, _) = build(false, Some(2));
        let ok_num_w = [Witness::BoundsRemoved {
            block: entry_n,
            index: idx_n,
            length: len_n,
            fact: BoundsFact::Numeric {
                index_hi: 1,
                length_lo: 2,
            },
        }];
        let ok_num_res = check_all(&ok_num_w, &ok_num_func, &tbl);
        assert!(
            ok_num_res.is_ok(),
            "shared-cond same-block constant-length Numeric witness must verify: {ok_num_res:?}"
        );

        let (bad_num_func, entry_nb, idx_nb, len_nb, _) = build(true, Some(2));
        let bad_num_w = [Witness::BoundsRemoved {
            block: entry_nb,
            index: idx_nb,
            length: len_nb,
            fact: BoundsFact::Numeric {
                index_hi: 1,
                length_lo: 2,
            },
        }];
        assert!(
            check_all(&bad_num_w, &bad_num_func, &tbl).is_err(),
            "indexing use between Lt and surviving Assert must fail closed for Numeric witness too"
        );
    }
}
