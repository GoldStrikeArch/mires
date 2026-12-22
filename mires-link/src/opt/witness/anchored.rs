//! IR-anchored witness verification ([`AnchoredWitness`]), shared [`WitnessCheckCx`], and
//! lightweight structural checks for aligned-prefix and hash-capacity-check elisions.

use std::cell::OnceCell;

use crate::analysis::arena::ProgramBoundsFacts;
use crate::analysis::effects::Summaries as EffectsSummaries;
use crate::jir::interns::Interns;
use crate::jir::repr::{Func, OpKind, RBlockId, RTerm, ValueId};
use crate::jir::semantic::{BinaryOp, CastKind, ConstTree};
use crate::jir::TypeTable;

use super::super::cfg::{mask, mask_bits, Cfg, DefUse};
use super::bounds_check::check_bounds;
use super::bounds_eval::witness_upper_bound_at;
use super::loop_check::{check_loop_versioned, check_slice_cursor_loop};
use super::{
    BoundsFact, CmpOp, GuardSite, RecordedWitnessError, Witness, WitnessFailure, WitnessFaultTarget,
};

/// IR-anchored witness tied to specific surviving [`Func`] blocks, values, or CFG structure.
///
/// Must be verified inside a [`super::WitnessedPass`] epoch *before* any pass that can renumber
/// blocks or values (such as DCE cleanup or value compaction).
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

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum GuardPolarity {
    Bool(bool),
    IntCase,
    IntDefault,
}

pub(super) fn width_max(bits: u32) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

/// Lazily computed per-function indices shared across a batch of witness checks.
pub(super) struct WitnessCheckCx<'a> {
    pub(super) func: &'a Func,
    pub(super) table: &'a TypeTable,
    pub(super) interns: Option<&'a Interns>,
    cfg: OnceCell<Cfg>,
    def_use: OnceCell<DefUse>,
}

impl<'a> WitnessCheckCx<'a> {
    pub(super) fn new(func: &'a Func, table: &'a TypeTable, interns: Option<&'a Interns>) -> Self {
        Self {
            func,
            table,
            interns,
            cfg: OnceCell::new(),
            def_use: OnceCell::new(),
        }
    }

    pub(super) fn cfg(&self) -> &Cfg {
        self.cfg.get_or_init(|| Cfg::of(self.func))
    }

    pub(super) fn def_use(&self) -> &DefUse {
        self.def_use.get_or_init(|| DefUse::of(self.func))
    }

    pub(super) fn def_kind(&self, v: ValueId) -> Option<&'a OpKind> {
        self.def_use().def_kind(self.func, v)
    }

    pub(super) fn unsigned_bits(&self, v: ValueId) -> Option<u32> {
        match self
            .table
            .int_info(self.table.peeled(self.func.values.get(v)?.ty))
        {
            Some((false, bits)) => Some(bits),
            _ => None,
        }
    }

    pub(super) fn peel(&self, mut v: ValueId) -> ValueId {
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

    pub(super) fn const_unsigned(&self, v: ValueId) -> Option<u128> {
        let peeled = self.peel(v);
        let bits = self.unsigned_bits(peeled)?;
        let OpKind::Const(ConstTree::Scalar { bits: raw, width }) = self.def_kind(peeled)? else {
            return None;
        };
        Some(mask_bits(mask(*raw, width.bytes()), bits))
    }

    pub(super) fn established_polarities(
        &self,
        guard_block: RBlockId,
        cond: ValueId,
    ) -> Vec<GuardPolarity> {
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

    pub(super) fn check_dominating_guard(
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
