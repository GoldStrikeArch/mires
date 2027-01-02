//! Bounds-check elision: a forward interval analysis with symbolic length facts deletes an
//! `Assert` bounds check whose condition a dominating fact implies.
//!
//! Three ingredients, all per [`Func`]:
//!
//! * **Value numbering** over the pure ops (`Const` scalars, arithmetic, `PtrMetadata`, copies,
//!   whole-slice reborrows), so the length the guard compared against and the length the assert
//!   re-reads count as one term. The lens rules: `PtrMetadata` of a `SliceView` is that view's
//!   length operand, and a `BorrowView` reborrow of a whole slice is the slice itself.
//! * **Unsigned intervals** per value, to a fixpoint over the block parameters: constants are
//!   points, arithmetic transfers where it cannot wrap, and the metadata of a slice of non-ZST
//!   elements is bounded by `isize::MAX` — the certificate that lets an index's `+ k` peel without
//!   a wrap. Back-edge arguments are refined by the facts that hold at the edge, with a widening
//!   round so a counted loop converges.
//! * **Facts**: a `Switch` whose one edge into a block decides a comparison, and every earlier
//!   `Assert`, each normalized to `x < y` or `x <= y`.
//!
//! An assert `index < length` is deleted when either the intervals alone prove it, or a
//! dominating fact `base + k' </<= length` covers the assert's peeled `base + k` — provided no op
//! that may observe or write memory sits on any fact-free path between the fact and the assert
//! (`Purity::Effect`, asserts themselves excepted). The pass only removes
//! `Assert` ops: no value or block is ever renumbered, so the recorded
//! [`AnchoredWitness::BoundsRemoved`] evidence stays checkable against the final function.

mod arena_origins;
mod bounds;
mod domain;
mod facts;
mod gvn;
mod intervals;
mod iv;
mod local_vecs;
mod metadata;
mod signed;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};

use mires_object::index_vec::IndexVec;

use crate::analysis::arena::{ArenaHandle, ProgramBoundsFacts};
use crate::analysis::effects::Summaries as EffectsSummaries;
use crate::analysis::field_effects::FieldEffects;
use crate::jir::interns::Interns;
use crate::jir::repr::{
    BlockTarget, CellId, Dominators, Func, FuncMut, NativeMapAction, OpKind, RAssertMessage,
    RBlockId, RTerm, SwitchCase, ValueId,
};
use crate::jir::semantic::{BinaryOp, CastKind, ConstTree, DefinitionId, ItemId, TypeId, UnaryOp};
use crate::jir::types::{IntRepr, TypeDescriptor, TypeKind};
use crate::jir::TypeTable;

#[inline]
pub(super) fn peeled_desc(table: &TypeTable, ty: TypeId) -> Option<&TypeDescriptor> {
    let desc = table.get(ty)?;
    if desc.js.peeled == ty {
        Some(desc)
    } else {
        table.get(desc.js.peeled)
    }
}

use super::cfg::Cfg;
use super::dynamic_witness::{self, BceShadowSite};
use super::witness::{
    AnchoredWitness, ArenaIndexSource, BoundsFact, ChainStep, ClosedWitness, CmpOp, GuardSite,
    IntBytes, LocalVecRoot, MinBridge, SentinelGuard, SubOffset, SumBaseRel, WitnessBatch,
};
use domain::{HasSite, OrderFactView};
use gvn::LenOrigin;
use intervals::{Phase2Ctx, SwitchSpec};
use iv::{width_max, Iv};
pub(super) use metadata::{is_slice_pointer, same_slice_or_str_pointer};
use metadata::{
    is_vec_len_preserving_call, is_vec_len_preserving_native_vec, is_vec_len_preserving_soa_vec,
};
use signed::SignedAnalysis;

/// What the narrow range pass proved in one function.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RangeStats {
    /// Bounds-check asserts removed.
    pub asserts_removed: u32,
    /// Comparisons and switches folded from aligned-prefix and interval facts.
    pub comparisons_folded: u32,
}

impl RangeStats {
    /// Whether the pass changed the function.
    pub fn changed(self) -> bool {
        self.asserts_removed > 0 || self.comparisons_folded > 0
    }
}

/// Runs the pass over `func` in place, without interned names: every sysroot runtime shim with the
/// right shape is trusted. Production uses [`run_with_interns_facts_and_effects`]; this form
/// serves the unit and corpus tests, whose functions carry no intern table.
#[cfg(test)]
pub fn run(func: &mut Func, table: &TypeTable, witnesses: &mut WitnessBatch) -> RangeStats {
    let (stats, _) = FuncMut::track(func, |fm| {
        run_impl(fm, table, None, None, None, None, witnesses, None)
    });
    stats
}

/// Test helper running the pass with explicit [`ProgramBoundsFacts`].
#[cfg(test)]
pub fn run_with_facts(
    func: &mut Func,
    table: &TypeTable,
    arena_facts: &ProgramBoundsFacts,
    witnesses: &mut WitnessBatch,
) -> RangeStats {
    let (stats, _) = FuncMut::track(func, |fm| {
        run_impl(
            fm,
            table,
            None,
            Some(arena_facts),
            None,
            None,
            witnesses,
            None,
        )
    });
    stats
}

/// Test helper running the pass with `interns` and explicit [`FieldEffects`].
#[cfg(test)]
pub(crate) fn run_with_field_effects(
    func: &mut Func,
    table: &TypeTable,
    interns: &Interns,
    field_effects: &FieldEffects,
    witnesses: &mut WitnessBatch,
) -> RangeStats {
    let (stats, _) = FuncMut::track(func, |fm| {
        run_impl(
            fm,
            table,
            Some(interns),
            None,
            None,
            Some(field_effects),
            witnesses,
            None,
        )
    });
    stats
}

/// Runs the pass over `func` in place with `interns` and optional whole-program
/// [`ProgramBoundsFacts`], without interprocedural effects summaries.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "default-effects wrapper used by unit tests")
)]
pub fn run_with_interns_and_facts(
    func: &mut Func,
    table: &TypeTable,
    interns: &Interns,
    arena_facts: Option<&ProgramBoundsFacts>,
    witnesses: &mut WitnessBatch,
) -> RangeStats {
    let (stats, _) = FuncMut::track(func, |fm| {
        run_impl(
            fm,
            table,
            Some(interns),
            arena_facts,
            None,
            None,
            witnesses,
            None,
        )
    });
    stats
}

/// Runs the pass over `func` in place with `interns`, optional whole-program
/// [`ProgramBoundsFacts`], and optional interprocedural [`EffectsSummaries`].
#[cfg(test)]
pub fn run_with_interns_facts_and_effects(
    func: &mut Func,
    table: &TypeTable,
    interns: &Interns,
    arena_facts: Option<&ProgramBoundsFacts>,
    effects: Option<&EffectsSummaries>,
    witnesses: &mut WitnessBatch,
) -> RangeStats {
    let (stats, _) = FuncMut::track(func, |fm| {
        run_impl(
            fm,
            table,
            Some(interns),
            arena_facts,
            effects,
            None,
            witnesses,
            None,
        )
    });
    stats
}

/// Runs the range pass, optionally recording eliminated `BoundsCheck` sites for post-witness
/// dynamic shadow check materialization (`MIRES_DYNAMIC_WITNESS=1`).
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "raw &mut Func range wrapper used by unit tests and ssa_fuzz"
    )
)]
pub(crate) fn run_with_dynamic_witnesses(
    func: &mut Func,
    table: &TypeTable,
    interns: &Interns,
    arena_facts: Option<&ProgramBoundsFacts>,
    effects: Option<&EffectsSummaries>,
    witnesses: &mut WitnessBatch,
    bce_shadows: Option<&mut Vec<BceShadowSite>>,
) -> RangeStats {
    let (stats, _) = FuncMut::track(func, |fm| {
        run_impl(
            fm,
            table,
            Some(interns),
            arena_facts,
            effects,
            None,
            witnesses,
            bce_shadows,
        )
    });
    stats
}

/// Dirty-tracking [`FuncMut`] entry point for the range pass.
pub(crate) fn run_tracked_with_dynamic_witnesses(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    interns: &Interns,
    arena_facts: Option<&ProgramBoundsFacts>,
    effects: Option<&EffectsSummaries>,
    witnesses: &mut WitnessBatch,
    bce_shadows: Option<&mut Vec<BceShadowSite>>,
) -> RangeStats {
    run_impl(
        func,
        table,
        Some(interns),
        arena_facts,
        effects,
        None,
        witnesses,
        bce_shadows,
    )
}

/// Dirty-tracking [`FuncMut`] entry point for the range pass with optional whole-program
/// [`FieldEffects`].
#[expect(
    clippy::too_many_arguments,
    reason = "range pass entry point threading immutable program facts and witness sinks"
)]
pub(crate) fn run_tracked_with_all_facts(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    interns: &Interns,
    arena_facts: Option<&ProgramBoundsFacts>,
    effects: Option<&EffectsSummaries>,
    field_effects: Option<&FieldEffects>,
    witnesses: &mut WitnessBatch,
    bce_shadows: Option<&mut Vec<BceShadowSite>>,
) -> RangeStats {
    run_impl(
        func,
        table,
        Some(interns),
        arena_facts,
        effects,
        field_effects,
        witnesses,
        bce_shadows,
    )
}

/// Computes the set of unsigned 32-bit (`u32`/`usize`) SSA values in `func` whose mathematical
/// value is statically proven to lie in `[0, i32::MAX]` (`0..=0x7fff_ffff`).
///
/// Because every value in `[0, 2^31 - 1]` has an identical JavaScript `Number` under signed `| 0`
/// and unsigned `>>> 0`, JS lowering can demote unsigned 32-bit wrappers on these values from
/// `>>> 0` to `| 0` (keeping counted loop indices and bounded arithmetic in V8/JSC Smi registers).
pub fn nonneg_i31_u32_values(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    arena_facts: Option<&ProgramBoundsFacts>,
) -> BTreeSet<ValueId> {
    let is_u32_num = |ty: TypeId| {
        table
            .int_facts(ty)
            .is_some_and(|int| !int.signed && int.bits() == 32 && int.repr() == IntRepr::Number)
    };
    let has_candidate = func.blocks.iter().any(|block| {
        block.all_ops().any(|op| {
            let Some(res) = op.result else {
                return false;
            };
            if !is_u32_num(func.values[res].ty) {
                return false;
            }
            match &op.kind {
                OpKind::Binary { op: bin, .. } => matches!(
                    bin,
                    BinaryOp::Add
                        | BinaryOp::AddUnchecked
                        | BinaryOp::Sub
                        | BinaryOp::SubUnchecked
                        | BinaryOp::Mul
                        | BinaryOp::MulUnchecked
                        | BinaryOp::Div
                        | BinaryOp::Rem
                        | BinaryOp::BitAnd
                        | BinaryOp::BitOr
                        | BinaryOp::BitXor
                        | BinaryOp::Shl
                        | BinaryOp::ShlUnchecked
                        | BinaryOp::Shr
                        | BinaryOp::ShrUnchecked
                ),
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    ..
                } => true,
                OpKind::Intrinsic { name, .. } => interns.str(*name).is_some_and(|n| {
                    matches!(
                        n,
                        "wrapping_add"
                            | "unchecked_add"
                            | "wrapping_sub"
                            | "unchecked_sub"
                            | "wrapping_mul"
                            | "unchecked_mul"
                            | "unchecked_div"
                            | "exact_div"
                            | "unchecked_rem"
                            | "disjoint_bitor"
                            | "unchecked_shl"
                            | "unchecked_shr"
                    )
                }),
                _ => false,
            }
        })
    });
    if !has_candidate {
        return BTreeSet::new();
    }
    let analysis = Analysis::intervals_for_smi(func, table, interns, arena_facts);
    let i31_max = u128::from(i32::MAX as u32);
    let mut out = BTreeSet::new();
    for (v, def) in func.values.iter_enumerated() {
        if !is_u32_num(def.ty) {
            continue;
        }
        let Some(local_iv) = analysis.intervals[v] else {
            continue;
        };
        let hi = analysis
            .interval_at(v, analysis.def_blocks[v])
            .map_or(local_iv.hi(), |dom_iv| local_iv.hi().min(dom_iv.hi()));
        if hi <= i31_max {
            out.insert(v);
        }
    }
    out
}

/// Immutable inputs shared across range analysis and proof passes.
#[derive(Clone, Copy)]
struct RangeInputs<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    interns: Option<&'a Interns>,
    arena_facts: Option<&'a ProgramBoundsFacts>,
    effects: Option<&'a EffectsSummaries>,
    field_effects: Option<&'a FieldEffects>,
}

#[derive(Clone, Copy, Default)]
struct RangeCandidates(u8);

impl RangeCandidates {
    const BOUNDS_ASSERT: u8 = 1 << 0;
    const INT_CMP: u8 = 1 << 1;
    const INT_SWITCH: u8 = 1 << 2;
    const NATIVE_MAP_WITH_CAP: u8 = 1 << 3;
    const SIGNED_CMP_OR_SWITCH: u8 = 1 << 4;
    const OVERFLOW_FLAG: u8 = 1 << 5;
    const ANY_CANDIDATE: u8 = Self::BOUNDS_ASSERT
        | Self::INT_CMP
        | Self::INT_SWITCH
        | Self::NATIVE_MAP_WITH_CAP
        | Self::OVERFLOW_FLAG;

    #[inline]
    const fn has(self, flag: u8) -> bool {
        (self.0 & flag) != 0
    }

    #[inline]
    fn set(&mut self, flag: u8) {
        self.0 |= flag;
    }

    #[inline]
    const fn is_empty(self) -> bool {
        (self.0 & Self::ANY_CANDIDATE) == 0
    }
}

fn scan_range_candidates(func: &Func, table: &TypeTable) -> RangeCandidates {
    let mut c = RangeCandidates::default();
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Assert {
                    expected: true,
                    msg: RAssertMessage::BoundsCheck { .. },
                    ..
                } => c.set(RangeCandidates::BOUNDS_ASSERT),
                OpKind::NativeMap(m)
                    if m.meta.checks_hash_capacity
                        && matches!(m.action, NativeMapAction::WithCapacity { .. }) =>
                {
                    c.set(RangeCandidates::NATIVE_MAP_WITH_CAP);
                }
                OpKind::Binary { op, ty, .. }
                    if (!c.has(RangeCandidates::INT_CMP)
                        || !c.has(RangeCandidates::SIGNED_CMP_OR_SWITCH))
                        && CmpOp::from_binary(*op).is_some() =>
                {
                    if let Some((signed, _)) = table.int_info(*ty) {
                        c.set(RangeCandidates::INT_CMP);
                        if signed {
                            c.set(RangeCandidates::SIGNED_CMP_OR_SWITCH);
                        }
                    }
                }
                OpKind::Binary {
                    op:
                        BinaryOp::AddWithOverflow
                        | BinaryOp::SubWithOverflow
                        | BinaryOp::MulWithOverflow,
                    ty,
                    ..
                } if !c.has(RangeCandidates::OVERFLOW_FLAG)
                    || !c.has(RangeCandidates::SIGNED_CMP_OR_SWITCH) =>
                {
                    if let Some((signed, _)) = table.int_info(*ty) {
                        c.set(RangeCandidates::OVERFLOW_FLAG);
                        if signed {
                            c.set(RangeCandidates::SIGNED_CMP_OR_SWITCH);
                        }
                    }
                }
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    from,
                    to,
                    ..
                } if !c.has(RangeCandidates::SIGNED_CMP_OR_SWITCH)
                    && matches!(table.int_info(*from), Some((true, _)))
                    && matches!(table.int_info(*to), Some((false, _))) =>
                {
                    c.set(RangeCandidates::SIGNED_CMP_OR_SWITCH);
                }
                _ => {}
            }
        }
        if (!c.has(RangeCandidates::INT_SWITCH) || !c.has(RangeCandidates::SIGNED_CMP_OR_SWITCH))
            && matches!(block.term, RTerm::Switch { .. })
        {
            if let RTerm::Switch {
                scrut_ty, cases, ..
            } = &block.term
            {
                if !cases.is_empty() {
                    if let Some((signed, _)) = table.int_info(*scrut_ty) {
                        c.set(RangeCandidates::INT_SWITCH);
                        if signed {
                            c.set(RangeCandidates::SIGNED_CMP_OR_SWITCH);
                        }
                    }
                }
            }
        }
    }
    c
}

#[derive(Default)]
struct Phase2Plan {
    folded_ops: Vec<(RBlockId, usize, bool)>,
    op_closed_witnesses: Vec<ClosedWitness>,
    op_anchored_witnesses: Vec<AnchoredWitness>,
    folded_switches: Vec<(RBlockId, BlockTarget, ClosedWitness, bool)>,
    elided_hash_caps: Vec<(RBlockId, usize, ValueId, u128)>,
}

struct Phase2Guards<'a> {
    protected: &'a ProtectedBoundsInfo,
    deleted_only_assert_conds: &'a BTreeSet<ValueId>,
    shadow_protected: Option<&'a dynamic_witness::ShadowProtected>,
}

fn plan_phase2_rewrites(
    analysis: &Analysis,
    eval: Phase2Ctx<'_>,
    candidates: RangeCandidates,
    guards: &Phase2Guards<'_>,
) -> Phase2Plan {
    let mut plan = Phase2Plan::default();
    let mut folded_bools: BTreeMap<ValueId, bool> = BTreeMap::new();

    for &block_id in &analysis.doms.rpo {
        let block = &eval.func.blocks[block_id];
        if candidates.has(RangeCandidates::INT_CMP)
            || candidates.has(RangeCandidates::OVERFLOW_FLAG)
        {
            for (index, op) in block.plain_ops.iter().enumerate() {
                let Some(result) = op.result else {
                    continue;
                };
                let is_cmp = candidates.has(RangeCandidates::INT_CMP)
                    && matches!(&op.kind, OpKind::Binary { op, .. } if CmpOp::from_binary(*op).is_some());
                let is_overflow_flag = !is_cmp
                    && candidates.has(RangeCandidates::OVERFLOW_FLAG)
                    && matches!(
                        &op.kind,
                        OpKind::Field {
                            variant: None,
                            field: 1,
                            ..
                        }
                    );
                let is_not = !is_cmp
                    && !is_overflow_flag
                    && !folded_bools.is_empty()
                    && matches!(
                        &op.kind,
                        OpKind::Unary {
                            op: UnaryOp::Not,
                            ..
                        }
                    );
                if !is_cmp && !is_overflow_flag && !is_not {
                    continue;
                }
                if guards
                    .protected
                    .is_value_protected(result, analysis.canon(result))
                    || (!guards.deleted_only_assert_conds.is_empty()
                        && guards.deleted_only_assert_conds.contains(&result))
                    || guards
                        .shadow_protected
                        .is_some_and(|sp| sp.values.contains(&result))
                {
                    continue;
                }
                if is_cmp {
                    if let Some((left, right, cmp_op, value)) =
                        analysis.aligned_prefix_comparison(eval.func, eval.table, &op.kind)
                    {
                        plan.folded_ops.push((block_id, index, value));
                        folded_bools.insert(result, value);
                        plan.op_anchored_witnesses
                            .push(AnchoredWitness::AlignedPrefix {
                                left,
                                right,
                                op: cmp_op,
                                result: value,
                            });
                        continue;
                    }
                    if let Some((value, maybe_witness)) = analysis.interval_comparison(
                        eval,
                        OpSite {
                            block: block_id,
                            index,
                        },
                        &op.kind,
                    ) {
                        plan.folded_ops.push((block_id, index, value));
                        folded_bools.insert(result, value);
                        if let Some(w) = maybe_witness {
                            plan.op_closed_witnesses.push(w);
                        }
                    }
                } else if let OpKind::Field {
                    base,
                    variant: None,
                    field: 1,
                } = &op.kind
                {
                    if is_bool_ty(eval.table, eval.func.values[result].ty)
                        && analysis.overflow_flag_is_false(
                            eval,
                            OpSite {
                                block: block_id,
                                index,
                            },
                            *base,
                        )
                    {
                        plan.folded_ops.push((block_id, index, false));
                        folded_bools.insert(result, false);
                    }
                } else if let OpKind::Unary {
                    op: UnaryOp::Not,
                    v,
                    ty,
                } = &op.kind
                {
                    if is_bool_ty(eval.table, *ty) {
                        if let Some(inner) =
                            resolve_folded_bool(eval.func, analysis, &folded_bools, *v)
                        {
                            let value = !inner;
                            plan.folded_ops.push((block_id, index, value));
                            folded_bools.insert(result, value);
                        }
                    }
                }
            }
        }

        if candidates.has(RangeCandidates::NATIVE_MAP_WITH_CAP) {
            const HASH_MAX_ITEMS_32: u128 = 0x2fff_ffff;
            for (index, op) in block.plain_ops.iter().enumerate() {
                let OpKind::NativeMap(m) = &op.kind else {
                    continue;
                };
                if !m.meta.checks_hash_capacity {
                    continue;
                }
                let NativeMapAction::WithCapacity { cap } = m.action else {
                    continue;
                };
                let (active_facts, active_ne) =
                    analysis.active_facts_at(block_id, index, eval.deleted);
                let bound_hi = analysis
                    .interval_under_in(cap, block_id, &active_facts, &active_ne)
                    .map(Iv::hi)
                    .filter(|&hi| hi <= HASH_MAX_ITEMS_32)
                    .or_else(|| {
                        analysis
                            .container_len_upper_bound(eval.func, eval.table, eval.interns, cap)
                            .filter(|&hi| hi <= HASH_MAX_ITEMS_32)
                    });
                if let Some(cap_hi) = bound_hi {
                    plan.elided_hash_caps.push((block_id, index, cap, cap_hi));
                }
            }
        }

        if let RTerm::Switch {
            scrut,
            scrut_ty,
            cases,
            default,
        } = &block.term
        {
            if (candidates.has(RangeCandidates::INT_SWITCH)
                || !folded_bools.is_empty()
                || cases.is_empty())
                && !guards.protected.switch_touches_guard(cases, default)
                && !guards
                    .shadow_protected
                    .is_some_and(|sp| sp.blocks.contains(&block_id))
            {
                if let Some((taken, witness, from_folded_bool)) = analysis.try_fold_switch(
                    eval,
                    block_id,
                    &folded_bools,
                    SwitchSpec {
                        scrut: *scrut,
                        scrut_ty: *scrut_ty,
                        cases,
                        default,
                    },
                ) {
                    plan.folded_switches
                        .push((block_id, taken, witness, from_folded_bool));
                }
            }
        }
    }
    plan
}

fn apply_phase2_rewrites(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    plan: Phase2Plan,
    has_bounds_witnesses: bool,
    protected: &ProtectedBoundsInfo,
    witnesses: &mut WitnessBatch,
    stats: &mut RangeStats,
) {
    for &(block, index, value) in &plan.folded_ops {
        func.plain_ops_mut(block)[index].kind = OpKind::Const(ConstTree::Scalar {
            bits: u128::from(value),
            width: crate::jir::types::IntWidth::W8,
        });
        stats.comparisons_folded += 1;
    }
    witnesses.extend_closed(plan.op_closed_witnesses);
    witnesses.extend_anchored(plan.op_anchored_witnesses);

    if !plan.folded_switches.is_empty() {
        if !has_bounds_witnesses {
            for (block, taken, witness, from_folded_bool) in plan.folded_switches {
                *func.term_mut(block) = RTerm::Goto(taken);
                witnesses.record_closed(witness);
                if !from_folded_bool {
                    stats.comparisons_folded += 1;
                }
            }
        } else {
            let mut saved_terms: Vec<(RBlockId, RTerm)> =
                Vec::with_capacity(plan.folded_switches.len());
            for (block, taken, _, _) in &plan.folded_switches {
                let prev = std::mem::replace(func.term_mut(*block), RTerm::Goto(taken.clone()));
                saved_terms.push((*block, prev));
            }
            if protected.cfg_still_valid(func) {
                for (_, _, witness, from_folded_bool) in plan.folded_switches {
                    witnesses.record_closed(witness);
                    if !from_folded_bool {
                        stats.comparisons_folded += 1;
                    }
                }
            } else {
                for (block, prev) in saved_terms {
                    *func.term_mut(block) = prev;
                }
            }
        }
    }

    for &(block, index, cap, cap_hi) in &plan.elided_hash_caps {
        if matches!(
            func.blocks[block].plain_ops[index].kind,
            OpKind::NativeMap(_)
        ) {
            if let OpKind::NativeMap(m) = &mut func.plain_ops_mut(block)[index].kind {
                let preserve_adaptive_cap = cap_hi >= 64
                    && matches!(
                        crate::lower::semantic_ops::map::collection_kind_of(table, m.meta.map_ty),
                        Some((
                            crate::lower::semantic_ops::map::NativeCollectionKind::StdHashMap
                                | crate::lower::semantic_ops::map::NativeCollectionKind::StdHashSet,
                            _
                        ))
                    );
                m.meta.checks_hash_capacity = false;
                if !m.meta.kind().is_tier1() && !preserve_adaptive_cap {
                    m.action = NativeMapAction::New;
                }
                witnesses.record_anchored(AnchoredWitness::HashCapacityCheckElided {
                    block,
                    cap,
                    cap_hi,
                });
                stats.comparisons_folded += 1;
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal range pass orchestrator threading analysis inputs and witness sinks"
)]
fn run_impl(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    interns: Option<&Interns>,
    arena_facts: Option<&ProgramBoundsFacts>,
    effects: Option<&EffectsSummaries>,
    field_effects: Option<&FieldEffects>,
    witnesses: &mut WitnessBatch,
    bce_shadows: Option<&mut Vec<BceShadowSite>>,
) -> RangeStats {
    let candidates = scan_range_candidates(func, table);
    if candidates.is_empty() {
        return RangeStats::default();
    }
    let has_bounds_assert = candidates.has(RangeCandidates::BOUNDS_ASSERT);
    let mut analysis = Analysis::of_with_field_effects(
        func,
        table,
        interns,
        arena_facts,
        effects,
        field_effects,
        has_bounds_assert,
    );
    let mut stats = RangeStats::default();

    // Phase 1: Prove and schedule `BoundsCheck` assert deletions first, before folding comparisons
    // or switches, so bounds witnesses observe the exact pre-fold `Lt(idx, len)` assert conditions
    // and survive re-verification strictly from non-deleted asserts and branch edges.
    let (deleted, verified_witnesses) = if has_bounds_assert {
        let ctx = RangeInputs {
            func,
            table,
            interns,
            arena_facts,
            effects,
            field_effects,
        };
        prove_bounds_deletions(&mut analysis, ctx)
    } else {
        (BTreeSet::new(), Vec::new())
    };

    // Collect values and blocks referenced by `BoundsRemoved` witnesses so Phase 2 never rewrites
    // a guard op or disconnects a block needed by `witness::check_all`.
    let protected = ProtectedBoundsInfo::collect(&verified_witnesses, func, table, &analysis);
    let deleted_only_assert_conds = collect_deleted_only_assert_conds(func, &deleted);
    let shadow_protected = (bce_shadows.is_some() || dynamic_witness::enabled())
        .then(|| dynamic_witness::collect_shadow_protected(func, interns));

    // Phase 2: Fold aligned-prefix comparisons, interval/peel-decided integer comparisons,
    // boolean `Not` over folded comparisons, and statically-decided `RTerm::Switch` terminators
    // using facts strictly from surviving (non-deleted) asserts and branch edges.
    let signed = candidates
        .has(RangeCandidates::SIGNED_CMP_OR_SWITCH)
        .then(|| SignedAnalysis::of(func, table, &analysis, &deleted));
    let plan = plan_phase2_rewrites(
        &analysis,
        Phase2Ctx {
            func,
            table,
            interns,
            signed: signed.as_ref(),
            deleted: &deleted,
        },
        candidates,
        &Phase2Guards {
            protected: &protected,
            deleted_only_assert_conds: &deleted_only_assert_conds,
            shadow_protected: shadow_protected.as_ref(),
        },
    );
    apply_phase2_rewrites(
        func,
        table,
        plan,
        !verified_witnesses.is_empty(),
        &protected,
        witnesses,
        &mut stats,
    );

    if !deleted.is_empty() {
        witnesses.extend_anchored(verified_witnesses);
        apply_bounds_deletions(func.raw_mut(), &deleted, bce_shadows);
        stats.asserts_removed = deleted.len() as u32;
    }
    stats
}

/// Read-only dry-run of Phase 1 bounds-check proving (without mutating `func`).
///
/// Used by [`super::bce_hoist`] to verify that a candidate loop clone strictly increases the
/// number of bounds checks eliminated in the fast path compared to the slow path before
/// committing the clone.
pub(super) fn probe_eliminable_bounds_sites(
    func: &Func,
    table: &TypeTable,
) -> BTreeSet<(RBlockId, usize)> {
    let candidates = scan_range_candidates(func, table);
    if !candidates.has(RangeCandidates::BOUNDS_ASSERT) {
        return BTreeSet::new();
    }
    let mut analysis = Analysis::of(func, table, None, None, None, true);
    let ctx = RangeInputs {
        func,
        table,
        interns: None,
        arena_facts: None,
        effects: None,
        field_effects: None,
    };
    let (deleted, _) = prove_bounds_deletions(&mut analysis, ctx);
    deleted.into_iter().map(|s| (s.block, s.index)).collect()
}

fn prove_bounds_deletions(
    analysis: &mut Analysis,
    ctx: RangeInputs<'_>,
) -> (BTreeSet<OpSite>, Vec<AnchoredWitness>) {
    let mut deleted: BTreeSet<OpSite> = BTreeSet::new();
    let mut verified_witnesses: Vec<AnchoredWitness> = Vec::new();
    let mut candidates: Vec<(OpSite, ValueId)> = Vec::new();
    for &block in &analysis.doms.rpo {
        for (index, op) in ctx.func.blocks[block].all_ops().enumerate() {
            let OpKind::Assert {
                cond,
                expected: true,
                msg: RAssertMessage::BoundsCheck { .. },
                ..
            } = &op.kind
            else {
                continue;
            };
            let site = OpSite { block, index };
            if analysis.prove(ctx, *cond, site, &deleted).is_some() {
                deleted.insert(site);
                candidates.push((site, *cond));
            }
        }
    }
    if deleted.is_empty() {
        return (deleted, verified_witnesses);
    }
    // Re-verify every scheduled bounds-check deletion against facts and intervals derived
    // strictly from surviving (non-deleted) asserts and branch edges so a deleted
    // `BoundsCheck` assert can never circularly justify itself (or another deletion)
    // through loop-interval widening.
    loop {
        analysis.recompute_facts_without(ctx, &deleted);
        let mut kept: BTreeSet<OpSite> = BTreeSet::new();
        verified_witnesses.clear();
        for &(site, cond) in &candidates {
            if !deleted.contains(&site) {
                continue;
            }
            if let Some((cond_idx, cond_len, fact)) = analysis.prove(ctx, cond, site, &deleted) {
                kept.insert(site);
                verified_witnesses.push(AnchoredWitness::BoundsRemoved {
                    block: site.block,
                    index: cond_idx,
                    length: cond_len,
                    fact,
                });
            }
        }
        if kept.len() == deleted.len() {
            break;
        }
        deleted = kept;
        if deleted.is_empty() {
            analysis.recompute_facts_without(ctx, &deleted);
            break;
        }
    }
    (deleted, verified_witnesses)
}

fn apply_bounds_deletions(
    func: &mut Func,
    deleted: &BTreeSet<OpSite>,
    mut bce_shadows: Option<&mut Vec<BceShadowSite>>,
) {
    for (block_id, block) in func.blocks.iter_enumerated_mut() {
        let lo_site = OpSite {
            block: block_id,
            index: 0,
        };
        let hi_site = OpSite {
            block: block_id,
            index: usize::MAX,
        };
        if deleted.range(lo_site..=hi_site).next().is_none() {
            continue;
        }
        let invoke_idx = block.plain_ops.len();
        let invoke_removed = block.is_invoke_op(invoke_idx)
            && deleted.contains(&OpSite {
                block: block_id,
                index: invoke_idx,
            });
        let mut index = 0usize;
        let mut kept_so_far = 0usize;
        block.plain_ops.retain(|op| {
            let keep = !deleted.contains(&OpSite {
                block: block_id,
                index,
            });
            index += 1;
            if keep {
                kept_so_far += 1;
            } else if let Some(out) = bce_shadows.as_deref_mut() {
                if let OpKind::Assert {
                    cond,
                    expected: true,
                    msg:
                        RAssertMessage::BoundsCheck {
                            index: idx_val,
                            length: len_val,
                        },
                    ..
                } = &op.kind
                {
                    out.push(BceShadowSite {
                        block: block_id,
                        insert_at: kept_so_far,
                        cond: *cond,
                        index: *idx_val,
                        length: *len_val,
                        origin: op.origin,
                    });
                }
            }
            keep
        });
        if invoke_removed {
            if let RTerm::Invoke { op, normal, .. } =
                std::mem::replace(&mut block.term, RTerm::Unreachable)
            {
                if let Some(out) = bce_shadows.as_deref_mut() {
                    if let OpKind::Assert {
                        cond,
                        expected: true,
                        msg:
                            RAssertMessage::BoundsCheck {
                                index: idx_val,
                                length: len_val,
                            },
                        ..
                    } = &op.kind
                    {
                        out.push(BceShadowSite {
                            block: block_id,
                            insert_at: block.plain_ops.len(),
                            cond: *cond,
                            index: *idx_val,
                            length: *len_val,
                            origin: op.origin,
                        });
                    }
                }
                block.term = RTerm::Goto(normal);
            }
        }
    }
}

/// Values, blocks, and guard sites referenced by emitted `BoundsRemoved` witnesses that Phase 2
/// must keep intact so `witness::check_all` succeeds.
struct ProtectedBoundsInfo {
    values: BTreeSet<ValueId>,
    guard_blocks: BTreeSet<RBlockId>,
    blocks: BTreeSet<RBlockId>,
    downward_headers: BTreeSet<RBlockId>,
    dominance_pairs: Vec<(RBlockId, RBlockId)>,
}

impl ProtectedBoundsInfo {
    fn protect_val(&mut self, func: &Func, table: &TypeTable, analysis: &Analysis, mut v: ValueId) {
        for _ in 0..8 {
            self.values.insert(v);
            self.values.insert(analysis.canon(v));
            match analysis.def_kind(func, v) {
                Some(OpKind::Copy(src) | OpKind::Move(src)) => v = *src,
                Some(OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v: src,
                    from,
                    to,
                }) if matches!(
                    (table.int_info(*from), table.int_info(*to)),
                    (Some((sa, a)), Some((sb, b))) if sa == sb && a == b
                ) =>
                {
                    v = *src;
                }
                _ => break,
            }
        }
    }

    fn protect_guard(
        &mut self,
        func: &Func,
        table: &TypeTable,
        analysis: &Analysis,
        guard: GuardSite,
        site_block: RBlockId,
    ) {
        self.guard_blocks.insert(guard.block);
        self.blocks.insert(guard.block);
        self.dominance_pairs.push((guard.block, site_block));
        self.protect_val(func, table, analysis, guard.cond);
    }

    fn protect_min_bridge(
        &mut self,
        func: &Func,
        table: &TypeTable,
        analysis: &Analysis,
        bridge: MinBridge,
        site_block: RBlockId,
    ) {
        match bridge {
            MinBridge::Param { mid, guard } => {
                self.guard_blocks.insert(guard.block);
                self.blocks.insert(guard.block);
                let min_blk = analysis.def_blocks[mid];
                self.blocks.insert(min_blk);
                self.dominance_pairs.push((min_blk, site_block));
                self.protect_val(func, table, analysis, guard.cond);
                self.protect_val(func, table, analysis, mid);
            }
            MinBridge::Intrinsic { mid } => {
                self.protect_val(func, table, analysis, mid);
            }
        }
    }

    fn collect(
        witnesses: &[AnchoredWitness],
        func: &Func,
        table: &TypeTable,
        analysis: &Analysis,
    ) -> Self {
        let mut info = Self {
            values: BTreeSet::new(),
            guard_blocks: BTreeSet::new(),
            blocks: BTreeSet::new(),
            downward_headers: BTreeSet::new(),
            dominance_pairs: Vec::new(),
        };
        for w in witnesses {
            let AnchoredWitness::BoundsRemoved {
                block,
                index,
                length,
                fact,
            } = w
            else {
                continue;
            };
            info.blocks.insert(*block);
            info.protect_val(func, table, analysis, *index);
            info.protect_val(func, table, analysis, *length);
            match fact {
                BoundsFact::Numeric(_) => {}
                BoundsFact::Dominating { guard, .. } => {
                    info.protect_guard(func, table, analysis, *guard, *block);
                }
                BoundsFact::DownwardLoop {
                    header,
                    param,
                    guard,
                    ..
                } => {
                    info.downward_headers.insert(*header);
                    info.blocks.insert(*header);
                    info.dominance_pairs.push((*header, *block));
                    info.protect_val(func, table, analysis, *param);
                    info.protect_guard(func, table, analysis, *guard, *block);
                }
                BoundsFact::Bitmask {
                    and_val,
                    mask_val,
                    len_val,
                    nonzero_guard,
                } => {
                    info.protect_val(func, table, analysis, *and_val);
                    info.protect_val(func, table, analysis, *mask_val);
                    info.protect_val(func, table, analysis, *len_val);
                    if let Some(guard) = nonzero_guard {
                        info.protect_guard(func, table, analysis, *guard, *block);
                    }
                }
                BoundsFact::MonotoneArena { sentinel, .. } => {
                    if let Some(SentinelGuard { guard, .. }) = sentinel {
                        info.protect_guard(func, table, analysis, *guard, *block);
                    }
                }
                BoundsFact::LocalBoundedVec {
                    load_val,
                    sub_offset,
                    ..
                } => {
                    info.protect_val(func, table, analysis, *load_val);
                    if let SubOffset::Guarded { guard, .. } = sub_offset {
                        info.protect_guard(func, table, analysis, *guard, *block);
                    }
                }
                BoundsFact::Chain(steps) => {
                    for step in steps {
                        match *step {
                            ChainStep::Guard {
                                guard, lhs, rhs, ..
                            } => {
                                info.protect_guard(func, table, analysis, guard, *block);
                                info.protect_val(func, table, analysis, lhs);
                                info.protect_val(func, table, analysis, rhs);
                            }
                            ChainStep::BitAndMask { lhs, mask } => {
                                info.protect_val(func, table, analysis, lhs);
                                info.protect_val(func, table, analysis, mask);
                            }
                            ChainStep::MinParam {
                                lhs,
                                rhs,
                                other_guard,
                            } => {
                                info.protect_min_bridge(
                                    func,
                                    table,
                                    analysis,
                                    MinBridge::Param {
                                        mid: lhs,
                                        guard: other_guard,
                                    },
                                    *block,
                                );
                                info.protect_val(func, table, analysis, rhs);
                            }
                            ChainStep::MinIntrinsic { lhs, rhs } => {
                                info.protect_val(func, table, analysis, lhs);
                                info.protect_val(func, table, analysis, rhs);
                            }
                            ChainStep::SubMonotone {
                                lhs,
                                minuend,
                                sub_guard,
                                bridge_min,
                            } => {
                                info.protect_guard(func, table, analysis, sub_guard, *block);
                                info.protect_val(func, table, analysis, lhs);
                                info.protect_val(func, table, analysis, minuend);
                                if let Some(bridge) = bridge_min {
                                    info.protect_min_bridge(func, table, analysis, bridge, *block);
                                }
                            }
                            ChainStep::AddSubMonotone {
                                lhs,
                                base,
                                sub_guard,
                                bridge_min,
                                ..
                            } => {
                                info.protect_guard(func, table, analysis, sub_guard, *block);
                                info.protect_val(func, table, analysis, lhs);
                                info.protect_val(func, table, analysis, base);
                                if let Some(bridge) = bridge_min {
                                    info.protect_min_bridge(func, table, analysis, bridge, *block);
                                }
                            }
                            ChainStep::SumCancel {
                                lhs,
                                base,
                                base_rel,
                                x,
                                diff,
                                rhs,
                                x_guard,
                                base_guard,
                                base_bridge_min,
                                bridge_min,
                                ..
                            } => {
                                info.protect_guard(func, table, analysis, x_guard, *block);
                                info.protect_guard(func, table, analysis, base_guard, *block);
                                match base_rel {
                                    SumBaseRel::Same => {}
                                    SumBaseRel::LeGuard { sub_base, guard } => {
                                        info.protect_guard(func, table, analysis, guard, *block);
                                        info.protect_val(func, table, analysis, sub_base);
                                    }
                                    SumBaseRel::SubMonotone {
                                        sub_base,
                                        dist_guard,
                                    } => {
                                        info.protect_guard(
                                            func, table, analysis, dist_guard, *block,
                                        );
                                        info.protect_val(func, table, analysis, sub_base);
                                    }
                                }
                                info.protect_val(func, table, analysis, lhs);
                                info.protect_val(func, table, analysis, base);
                                info.protect_val(func, table, analysis, x);
                                info.protect_val(func, table, analysis, diff);
                                info.protect_val(func, table, analysis, rhs);
                                for bridge in [base_bridge_min, bridge_min].into_iter().flatten() {
                                    info.protect_min_bridge(func, table, analysis, bridge, *block);
                                }
                            }
                        }
                    }
                }
            }
        }
        info
    }

    fn is_value_protected(&self, v: ValueId, canon: ValueId) -> bool {
        !self.values.is_empty() && (self.values.contains(&v) || self.values.contains(&canon))
    }

    fn switch_touches_guard(&self, cases: &[SwitchCase], default: &BlockTarget) -> bool {
        if self.guard_blocks.is_empty() {
            return false;
        }
        self.guard_blocks.contains(&default.block)
            || cases
                .iter()
                .any(|case| self.guard_blocks.contains(&case.target.block))
    }

    fn cfg_still_valid(&self, func: &Func) -> bool {
        let cfg = Cfg::of(func);
        for &b in &self.blocks {
            if !cfg.doms.rpo.contains(&b) {
                return false;
            }
        }
        for &(dom, sub) in &self.dominance_pairs {
            if !cfg.doms.dominates(dom, sub) {
                return false;
            }
        }
        for &header in &self.downward_headers {
            let preds = &cfg.preds[header];
            let has_back = preds.iter().any(|&p| cfg.doms.dominates(header, p));
            let has_entry = preds.iter().any(|&p| !cfg.doms.dominates(header, p));
            if !has_back || !has_entry {
                return false;
            }
        }
        true
    }
}

/// Returns the set of comparison values whose ONLY uses in `func` were `BoundsCheck` asserts
/// scheduled in `deleted`.
fn collect_deleted_only_assert_conds(func: &Func, deleted: &BTreeSet<OpSite>) -> BTreeSet<ValueId> {
    if deleted.is_empty() {
        return BTreeSet::new();
    }
    let mut conds: BTreeSet<ValueId> = BTreeSet::new();
    for &site in deleted {
        if let Some(op) = func.blocks[site.block].op(site.index) {
            if let OpKind::Assert { cond, .. } = &op.kind {
                conds.insert(*cond);
            }
        }
    }
    if conds.is_empty() {
        return conds;
    }
    for (block_id, block) in func.blocks.iter_enumerated() {
        for (index, op) in block.all_ops().enumerate() {
            if deleted.contains(&OpSite {
                block: block_id,
                index,
            }) {
                continue;
            }
            op.kind.for_each_use(|v| {
                conds.remove(&v);
            });
        }
        block.term.for_each_use(|v| {
            conds.remove(&v);
        });
    }
    conds
}

fn is_bool_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        peeled_desc(table, ty).map(|d| &d.kind),
        Some(TypeKind::Bool)
    )
}

fn scrut_byte_width(table: &TypeTable, ty: TypeId) -> Option<IntBytes> {
    match peeled_desc(table, ty).map(|d| &d.kind)? {
        TypeKind::Bool => Some(IntBytes::B1),
        TypeKind::Char => Some(IntBytes::B4),
        TypeKind::Integer { width, .. } => IntBytes::from_bits(width.bits()),
        _ => None,
    }
}

fn resolve_folded_bool(
    func: &Func,
    analysis: &Analysis,
    folded_bools: &BTreeMap<ValueId, bool>,
    mut v: ValueId,
) -> Option<bool> {
    for _ in 0..8 {
        if let Some(&b) = folded_bools.get(&v) {
            return Some(b);
        }
        match analysis.def_kind(func, v) {
            Some(OpKind::Copy(src) | OpKind::Move(src)) => v = *src,
            _ => return None,
        }
    }
    folded_bools.get(&v).copied()
}

/// Location of one operation inside a [`Func`].
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct OpSite {
    block: RBlockId,
    index: usize,
}

/// Operating mode of [`Analysis`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RangeMode {
    /// Soundness-critical bounds-check proof and witness mode.
    BoundsProof,
    /// Read-only Smi interval estimate mode for `nonneg_i31_u32_values`.
    SmiEstimate,
}

impl RangeMode {
    const fn is_smi(self) -> bool {
        matches!(self, Self::SmiEstimate)
    }
}

/// A comparison relation a fact carries, always spelled `x rel y`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Rel {
    Lt,
    Le,
}

/// Where a fact is established.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Site {
    /// Taking the one edge into `target` decided the comparison `cond`.
    Edge { target: RBlockId, cond: ValueId },
    /// The assert at `block.op(index)` passed.
    Assert {
        block: RBlockId,
        index: usize,
        cond: ValueId,
    },
}

/// One side of a recorded fact: either a dynamic SSA value or a switch-matched integer constant.
type Bound = domain::Bound<u128>;

/// One known-true comparison: `x rel y`.
#[derive(Clone, Copy, Debug)]
struct Fact {
    x: Bound,
    rel: Rel,
    y: Bound,
    site: Site,
    /// True for derived interval/relational facts (reverse-subtraction `a - k < C` bounds and
    /// `min(a, b)` merge-param bounds) that refine intervals and chains but must not be emitted
    /// directly as single-guard `BoundsFact::Dominating` witnesses.
    synthetic_interval_only: bool,
}

impl HasSite for Fact {
    #[inline]
    fn site(&self) -> Site {
        self.site
    }
}

impl OrderFactView<u128> for Fact {
    #[inline]
    fn x(&self) -> domain::Bound<u128> {
        self.x
    }

    #[inline]
    fn rel(&self) -> Rel {
        self.rel
    }

    #[inline]
    fn y(&self) -> domain::Bound<u128> {
        self.y
    }
}

/// Certified `min(a, b)` merge block parameter fact `param <= rhs` backed by `other_guard`.
#[derive(Clone, Copy, Debug)]
struct MinParamFact {
    param: ValueId,
    block: RBlockId,
    rhs: ValueId,
    other_guard: Site,
}

/// Certified `integer_min(a, b)` intrinsic fact `res <= rhs` where `rhs` is `a` or `b`.
#[derive(Clone, Copy, Debug)]
struct MinIntrinsicFact {
    res: ValueId,
    block: RBlockId,
    rhs: ValueId,
}

/// The two flood-fill directions of [`Analysis::flood`].
#[derive(Clone, Copy)]
enum Direction {
    Forward(RBlockId),
    Backward(RBlockId),
}

/// One known-true disequality: `v != c`, established at `site`.
type NeFact = domain::NeFactEntry<u128>;

/// Evidence justifying a downward-monotone loop parameter bound.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DownwardOrigin {
    /// Entry argument satisfied a dominating comparison `entry_arg rel len_canon` at `site`.
    EntryFact { site: Site, rel: Rel },
    /// Every entry edge passed `len_canon` directly (`param <= len_canon`), so prove-time attaches
    /// a dominating `param >= 1` / `param != 0` guard when `k_index < 0`.
    EntryEqualsLen,
}

/// Downward-monotone or loop-invariant upper-bounded loop parameter `param` bounded by
/// `len_canon` (`len_val`) via [`DownwardOrigin`].
///
/// When `sub_k == 0`, the invariant is `param rel len_canon`.
/// When `sub_k >= 1`, the invariant is `(param.wrapping_sub(sub_k)) < len_canon` at unsigned width
/// `param_bits` (strict `<`), e.g. 1-based `NonZeroU32` / newtype arena indices `(id - 1) < len`.
#[derive(Clone, Copy, Debug)]
struct DownwardBound {
    /// Canonical peeled value matched against bounds-check indices.
    param: ValueId,
    /// Exact block parameter of `header` recorded in [`BoundsFact::DownwardLoop`].
    witness_param: ValueId,
    param_bits: u32,
    header: RBlockId,
    len_canon: ValueId,
    len_val: ValueId,
    sub_k: u128,
    origin: DownwardOrigin,
}

/// Element bound kind for a local non-escaping `Vec<u32|usize>` cell.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum LocalElemBound {
    /// Every element `x < len_canon`.
    Lt,
    /// Every element `x <= len_canon` (so when `x != 0`, `x - 1 < len_canon`).
    Le,
    /// Every element `x <= len_canon + 1` (so when `x >= 2`, `x - 2 < len_canon`).
    LePlusOne,
}

#[derive(Clone, Copy, Debug)]
struct LocalBoundedVecFact {
    vec_root: LocalVecRoot,
    len_canon: ValueId,
    bound: LocalElemBound,
}

/// Provenance of an arena index value inside the current function.
#[derive(Clone, Copy, Debug)]
struct ArenaValOrigin {
    elem_def: DefinitionId,
    handle: ArenaHandle,
    sentinel: Option<u128>,
    source: ArenaIndexSource,
}

pub(super) const MAX_VEC_FIELD_DEPTH: usize = 4;
pub(super) const MAX_PLACE_STEPS: usize = 6;

/// Base storage root of a tracked place or `Vec<T, Global>`.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum PlaceBase {
    Cell(CellId),
    Value(ValueId),
    Param(usize),
}

/// One safe non-union projection step along a tracked place path.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum PlaceStep {
    Field(u32),
    Deref,
}

/// Identifies the storage root of a `Vec<T, Global>` (or enclosing struct place) along up to
/// [`MAX_VEC_FIELD_DEPTH`] struct/tuple field projections (up to [`MAX_PLACE_STEPS`] total steps).
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct VecRootKey {
    pub(super) base: PlaceBase,
    steps: [PlaceStep; MAX_PLACE_STEPS],
    len: u8,
}

impl VecRootKey {
    #[inline]
    pub(super) const fn new(base: PlaceBase) -> Self {
        Self {
            base,
            steps: [PlaceStep::Deref; MAX_PLACE_STEPS],
            len: 0,
        }
    }

    #[inline]
    pub(super) const fn cell(c: CellId) -> Self {
        Self::new(PlaceBase::Cell(c))
    }

    #[inline]
    pub(super) const fn value(v: ValueId) -> Self {
        Self::new(PlaceBase::Value(v))
    }

    #[inline]
    pub(super) const fn param(p: usize) -> Self {
        Self::new(PlaceBase::Param(p))
    }

    #[inline]
    pub(super) const fn as_cell(&self) -> Option<CellId> {
        match self.base {
            PlaceBase::Cell(c) if self.len == 0 => Some(c),
            _ => None,
        }
    }

    #[inline]
    pub(super) fn steps(&self) -> &[PlaceStep] {
        &self.steps[..usize::from(self.len)]
    }

    #[inline]
    pub(super) fn field_count(&self) -> usize {
        self.steps()
            .iter()
            .filter(|s| matches!(s, PlaceStep::Field(_)))
            .count()
    }

    /// True if `self` dereferences a pointer stored inside a field/cell (beyond a leading
    /// parameter reference `Param(p)/[Deref, ...]`).
    #[inline]
    pub(super) fn has_inner_deref(&self) -> bool {
        let start = usize::from(matches!(
            (self.base, self.steps().first()),
            (PlaceBase::Param(_), Some(PlaceStep::Deref))
        ));
        self.steps()[start..]
            .iter()
            .any(|s| matches!(s, PlaceStep::Deref))
    }

    pub(super) fn push_step(mut self, step: PlaceStep) -> Option<Self> {
        let len = usize::from(self.len);
        if len >= MAX_PLACE_STEPS {
            return None;
        }
        if matches!(step, PlaceStep::Field(_)) && self.field_count() >= MAX_VEC_FIELD_DEPTH {
            return None;
        }
        self.steps[len] = step;
        self.len += 1;
        Some(self)
    }

    #[inline]
    pub(super) fn is_prefix_of(&self, other: &Self) -> bool {
        self.base == other.base
            && self.len <= other.len
            && self.steps() == &other.steps()[..usize::from(self.len)]
    }

    /// Soundly returns `true` ONLY when `self` and `other` are mathematically guaranteed to denote
    /// disjoint storage locations:
    /// - Two distinct local `Cell` roots with zero `Deref` steps in either path, OR
    /// - Identical `PlaceBase`, identical prefix `0..k`, distinct non-union `Field` steps at `k`,
    ///   and zero `Deref` steps in either remaining suffix `k + 1..`.
    pub(super) fn provably_disjoint(&self, other: &Self) -> bool {
        if self.base != other.base {
            return matches!(
                (self.base, other.base),
                (PlaceBase::Cell(_), PlaceBase::Cell(_))
            ) && !self.steps().contains(&PlaceStep::Deref)
                && !other.steps().contains(&PlaceStep::Deref);
        }
        let a = self.steps();
        let b = other.steps();
        let common = a.len().min(b.len());
        for k in 0..common {
            if a[k] == b[k] {
                continue;
            }
            return matches!((a[k], b[k]), (PlaceStep::Field(fa), PlaceStep::Field(fb)) if fa != fb)
                && !a[k + 1..].contains(&PlaceStep::Deref)
                && !b[k + 1..].contains(&PlaceStep::Deref);
        }
        false
    }

    #[inline]
    pub(super) fn could_overlap(&self, other: &Self) -> bool {
        !self.provably_disjoint(other)
    }
}

/// Abstract memory-place classification for an SSA value (reference or by-value aggregate).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum PlaceInfo {
    /// A direct non-indexed storage place (or reference to one when `by_ref == true`).
    Place { key: VecRootKey, by_ref: bool },
    /// A safe reference into an element (or element field) of a `Vec`/slice buffer with NO
    /// trailing `Deref` after the index step. Writing through this pointer cannot mutate the
    /// owning `Vec`'s length header.
    ElemPtr { vec_key: Option<VecRootKey> },
}

/// Affine unsigned arithmetic definition recorded per value so facts on `base` (e.g. `h < 16`
/// established by a branch or same-block assert after `off = 8 * h`) tighten `const * x`,
/// `x << const`, and `x + const` intervals whenever no unsigned overflow can occur.
#[derive(Clone, Copy, Debug)]
enum AffineDef {
    Scale {
        base: ValueId,
        scale: u128,
        bits: u32,
    },
    AddConst {
        base: ValueId,
        offset: u128,
        bits: u32,
    },
}

/// Everything the proofs read, computed once per function.
struct Analysis {
    doms: Dominators,
    /// The value-numbering class representative per value.
    canon: IndexVec<ValueId, ValueId>,
    /// The defining op per value.
    defs: IndexVec<ValueId, Option<OpSite>>,
    /// The defining block per value (`RBlockId(0)` for entry params).
    def_blocks: IndexVec<ValueId, RBlockId>,
    /// The interval per value; `None` for non-unsigned-integer values and unreachable code.
    intervals: IndexVec<ValueId, Option<Iv>>,
    /// The unsigned bit width per value.
    widths: IndexVec<ValueId, Option<u32>>,
    /// Affine unsigned `const * x` / `x + const` definitions for on-demand fact refinement.
    affine_defs: Option<IndexVec<ValueId, Option<AffineDef>>>,
    facts: Vec<Fact>,
    /// Fact indices valid on entry to each block (dominating edges and asserts).
    entry_facts: IndexVec<RBlockId, Vec<usize>>,
    /// Fact indices established by `Site::Assert` directly inside each block.
    block_assert_facts: IndexVec<RBlockId, Vec<usize>>,
    /// Known-true `v != c` disequality facts.
    ne_facts: Vec<NeFact>,
    /// `ne_facts` indices valid on entry to each block.
    entry_ne_facts: IndexVec<RBlockId, Vec<usize>>,
    /// `ne_facts` indices established by `Site::Assert` directly inside each block.
    block_assert_ne_facts: IndexVec<RBlockId, Vec<usize>>,
    /// Exact length facts (`Const` / `OneShl` / `Dynamic`) attached during value numbering.
    len_origins: Option<IndexVec<ValueId, Option<LenOrigin>>>,
    /// Downward-monotone loop parameters bounded against a canonical length.
    downward_bounds: Vec<DownwardBound>,
    /// Local non-escaping bounded-element `Vec` facts and `Deref` loads referencing them.
    local_bounded_vecs: Vec<LocalBoundedVecFact>,
    load_to_local_vec: BTreeMap<ValueId, usize>,
    /// Mapping from canonical length value -> `(elem_def, ArenaHandle)` for proven arenas.
    arena_len_handle: BTreeMap<ValueId, Vec<(DefinitionId, ArenaHandle)>>,
    /// Mapping from canonical value -> proven arena index provenance.
    arena_val_origin: BTreeMap<ValueId, ArenaValOrigin>,
    /// Elements loaded from a `ReturnVecElemBound`-certified `Vec`: `load_canon -> (len_canon, callee)`.
    ret_vec_elem_len: BTreeMap<ValueId, (ValueId, ItemId)>,
    /// Certified `min(a, b)` merge block parameter bounds (`param <= rhs`).
    min_param_facts: Vec<MinParamFact>,
    /// Certified `integer_min(a, b)` intrinsic bounds (`res <= a`, `res <= b`).
    min_intrinsic_facts: Vec<MinIntrinsicFact>,
    /// Length-read values proven `>= 1` by a dominating or same-block `Vec::push`.
    nonempty_vec_lens: BTreeSet<ValueId>,
    /// Maps each `Vec` length-read SSA value (`PtrMetadata(as_slice(v))`, `VecLen(v)`,
    /// `Field(v, len)`, `Deref(&v.len)`) to its canonical [`VecRootKey`] so dominating bounds checks
    /// match even across paths where `v` is mutated elsewhere in the function.
    vec_len_root: BTreeMap<ValueId, VecRootKey>,
    /// Maps each tracked [`VecRootKey`] to the element ADT's [`DefinitionId`] when the `Vec`'s
    /// element type is a concrete ADT (used to query [`ProgramBoundsFacts::monotone_len_vecs`]).
    vec_root_elem_def: BTreeMap<VecRootKey, DefinitionId>,
    /// Maps each tracked [`VecRootKey`] to its exact peeled `Vec<T, Global>` [`TypeId`] when
    /// unambiguous (used to query [`FieldEffects`] non-resizing callee summaries).
    vec_root_ty: BTreeMap<VecRootKey, TypeId>,
    /// Abstract place classification per tracked SSA pointer/aggregate for alias-sound
    /// element-write vs. length-mutation discrimination.
    val_place: BTreeMap<ValueId, PlaceInfo>,
    /// `VecRootKey`s whose internal fields were mutably borrowed or raw-viewed in `func` (so
    /// untracked scalar `StoreThrough` ops must conservatively invalidate them).
    vec_internal_mutated: BTreeSet<VecRootKey>,
    /// Per-cell flag: `true` iff `CellId` ever appears as `Root::Cell(c)` in any `BorrowView` or
    /// `RawView` in `func`. Any cell with `escaped_cells[c] == false` has zero pointers/references
    /// anywhere in the program and can only be mutated by `CellStore { cell: c }` or non-noop
    /// `Drop { root: Root::Cell(c) }`.
    escaped_cells: IndexVec<CellId, bool>,
    /// Selects between soundness-critical bounds proofs and read-only Smi interval estimates.
    mode: RangeMode,
}

impl Analysis {
    #[inline]
    pub(super) fn is_non_escaped_cell(&self, cell: CellId) -> bool {
        self.escaped_cells
            .get(cell)
            .is_some_and(|&escaped| !escaped)
    }
}

#[cfg(test)]
mod guard_tests {
    use super::*;
    use crate::jir::origin::{CallerLocation, OriginId};
    use crate::jir::repr::FuncBuilder;
    use crate::jir::semantic::{AbiSignature, InlineHint, Signature};
    use crate::jir::types::{IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, PointerForm};

    const O: OriginId = OriginId(0);
    const U32: TypeId = TypeId(1);
    const I32: TypeId = TypeId(2);
    const BOOL: TypeId = TypeId(3);
    const U8: TypeId = TypeId(4);
    const SLICE_U8: TypeId = TypeId(5);
    const REF_SLICE_U8: TypeId = TypeId(6);

    fn base_js(id: TypeId) -> JsFacts {
        JsFacts::plain(id)
    }

    fn make_table() -> TypeTable {
        let mut t = TypeTable::new();
        let sized = LayoutFacts::unknown(true);
        for (id, signed, width) in [
            (U32, false, IntWidth::W32),
            (I32, true, IntWidth::W32),
            (U8, false, IntWidth::W8),
        ] {
            let mut js = base_js(id);
            js.shape = JsShape::Int(IntFacts { signed, width });
            t.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Integer { signed, width },
                layout: sized,
                js,
            });
        }
        t.insert(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: sized,
            js: base_js(BOOL),
        });
        t.insert(TypeDescriptor {
            id: SLICE_U8,
            name: None,
            kind: TypeKind::Slice(U8),
            layout: LayoutFacts::default(),
            js: base_js(SLICE_U8),
        });
        let mut ref_js = base_js(REF_SLICE_U8);
        ref_js.shape = JsShape::Pointer(PointerForm::FatSlice);
        t.insert(TypeDescriptor {
            id: REF_SLICE_U8,
            name: None,
            kind: TypeKind::Reference {
                pointee: SLICE_U8,
                mutable: false,
            },
            layout: sized,
            js: ref_js,
        });
        t
    }

    fn make_builder(args: Vec<TypeId>, result: TypeId) -> FuncBuilder {
        FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 0,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: args.len() as u16,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: args,
                result,
            },
        )
    }

    #[test]
    fn nonneg_i31_u32_values_skips_when_only_non_u32_ops_exist() {
        let table = make_table();
        let interns = Interns::default();
        let mut b = make_builder(vec![I32, I32], U32);
        let entry = FuncBuilder::ENTRY;
        let a = b.param(I32, O);
        let c = b.param(I32, O);
        // Only signed i32 arithmetic + a plain u32 Const (no u32 Binary/Cast/Intrinsic).
        let _sum = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: a,
                r: c,
                ty: I32,
            },
            I32,
            O,
        );
        let five = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 5,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        b.terminate(entry, RTerm::Return(Some(five)));
        let func = b.finish();

        let smi = nonneg_i31_u32_values(&func, &table, &interns, None);
        assert!(
            smi.is_empty(),
            "has_candidate must ignore non-u32 ops and fast-return empty"
        );
    }

    #[test]
    fn downward_loop_switch_fold_rolls_back_when_backedge_would_vanish() {
        let table = make_table();
        let mut b = make_builder(vec![REF_SLICE_U8], U32);
        let entry = FuncBuilder::ENTRY;
        let slice = b.param(REF_SLICE_U8, O);
        let len = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice,
                ty: REF_SLICE_U8,
            },
            U32,
            O,
        );
        let header = b.block();
        let body = b.block();
        let exit = b.block();
        let i = b.block_param(header, U32, O);
        b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![len])));

        let zero = b.op(
            header,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let nz = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Ne,
                l: i,
                r: zero,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: nz,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );

        let one = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let i1 = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: i,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        let lt = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i1,
                r: len,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.effect(
            body,
            OpKind::Assert {
                cond: lt,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    index: i1,
                    length: len,
                },
                track_caller: CallerLocation::NotTracked,
            },
            O,
        );
        // A foldable switch on the backedge: folding it to `Goto(exit)` removes `header`'s
        // backedge, which would invalidate the `DownwardLoop` witness unless `cfg_still_valid`
        // rolls back the switch fold.
        let dead_cmp = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: zero,
                r: one,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            body,
            RTerm::Switch {
                scrut: dead_cmp,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::new(1, BlockTarget::new(header, vec![i1]))],
                default: BlockTarget::bare(exit),
            },
        );
        b.terminate(exit, RTerm::Return(Some(zero)));

        let mut func = b.finish();
        func.verify(&table).expect("pre-range verifies");

        let mut witnesses = WitnessBatch::new();
        let stats = run(&mut func, &table, &mut witnesses);
        assert_eq!(
            stats.asserts_removed, 1,
            "downward-loop bounds check must be proved and removed"
        );
        assert!(
            witnesses.anchored.iter().any(|w| matches!(
                w,
                AnchoredWitness::BoundsRemoved {
                    fact: BoundsFact::DownwardLoop { .. },
                    ..
                }
            )),
            "expected DownwardLoop witness, got {witnesses:?}"
        );
        assert!(
            matches!(func.blocks[body].term, RTerm::Switch { .. }),
            "backedge switch fold must be rolled back by ProtectedBoundsInfo::cfg_still_valid"
        );
        witnesses
            .check(&func, &table)
            .expect("all range witnesses must verify after rollback");
    }

    #[test]
    fn protected_bounds_info_cfg_still_valid_rejects_broken_downward_header() {
        let mut b = make_builder(vec![], U32);
        let entry = FuncBuilder::ENTRY;
        let middle = b.block();
        let exit = b.block();
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        b.terminate(entry, RTerm::Goto(BlockTarget::bare(middle)));
        b.terminate(middle, RTerm::Goto(BlockTarget::bare(exit)));
        b.terminate(exit, RTerm::Return(Some(zero)));
        let func = b.finish();

        // `middle` has an entry predecessor but no backedge (`!has_back`).
        let no_back = ProtectedBoundsInfo {
            values: BTreeSet::new(),
            guard_blocks: BTreeSet::new(),
            blocks: BTreeSet::from([middle]),
            downward_headers: BTreeSet::from([middle]),
            dominance_pairs: Vec::new(),
        };
        assert!(!no_back.cfg_still_valid(&func));

        // `entry` has neither backedge nor non-dominated entry predecessor (`!has_entry`).
        let no_entry = ProtectedBoundsInfo {
            values: BTreeSet::new(),
            guard_blocks: BTreeSet::new(),
            blocks: BTreeSet::from([entry]),
            downward_headers: BTreeSet::from([entry]),
            dominance_pairs: Vec::new(),
        };
        assert!(!no_entry.cfg_still_valid(&func));
    }
}
