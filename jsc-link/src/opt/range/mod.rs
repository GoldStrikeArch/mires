//! Bounds-check elision (D8): a forward interval analysis with symbolic length facts deletes an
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
//! dominating fact `base + k' </<= length` covers the assert's peeled `base + k` — and, per the
//! phase's ruling, no op that may observe or write memory sits on any fact-free path between the
//! fact and the assert (`Purity::Effect`, asserts themselves excepted). The pass only removes
//! `Assert` ops: no value or block is ever renumbered, so the recorded
//! [`Witness::BoundsRemoved`] evidence stays checkable against the final function.

mod arena_origins;
mod bounds;
mod gvn;
mod local_vecs;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet, HashMap};

use rcgjs_object::index_vec::IndexVec;

use crate::analysis::arena::{ArenaHandle, ProgramBoundsFacts};
use crate::analysis::effects::Summaries as EffectsSummaries;
use crate::analysis::heap::{global_vec_elem_ty, is_global_vec_ty, is_vec_len_field};
use crate::jir::interns::Interns;
use crate::jir::repr::{
    BlockTarget, CellId, Dominators, Func, OpKind, Proj, RAssertMessage, RBlockId, RCallee, RTerm,
    Root, SwitchCase, ValueId,
};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, DefinitionId, GlobalReference, ItemId,
    StandardOperation, TypeId, UnaryOp,
};
use crate::jir::types::{IntRepr, TypeKind};
use crate::jir::TypeTable;

use super::cfg::{mask, mask_bits, sign_extend, Cfg};
use super::witness::{
    ArenaIndexSource, BoundsFact, CmpOp, IntBytes, LocalVecRoot, ScalarBits, SentinelGuard,
    SubOffset, Witness,
};
use gvn::LenOrigin;
use iv::Iv;
use siv::SIv;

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
pub fn run(func: &mut Func, table: &TypeTable, witnesses: &mut Vec<Witness>) -> RangeStats {
    run_impl(func, table, None, None, None, witnesses)
}

/// Test helper running the pass with explicit [`ProgramBoundsFacts`].
#[cfg(test)]
pub fn run_with_facts(
    func: &mut Func,
    table: &TypeTable,
    arena_facts: &ProgramBoundsFacts,
    witnesses: &mut Vec<Witness>,
) -> RangeStats {
    run_impl(func, table, None, Some(arena_facts), None, witnesses)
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
    witnesses: &mut Vec<Witness>,
) -> RangeStats {
    run_impl(func, table, Some(interns), arena_facts, None, witnesses)
}

/// Runs the pass over `func` in place with `interns`, optional whole-program
/// [`ProgramBoundsFacts`], and optional interprocedural [`EffectsSummaries`].
pub fn run_with_interns_facts_and_effects(
    func: &mut Func,
    table: &TypeTable,
    interns: &Interns,
    arena_facts: Option<&ProgramBoundsFacts>,
    effects: Option<&EffectsSummaries>,
    witnesses: &mut Vec<Witness>,
) -> RangeStats {
    run_impl(func, table, Some(interns), arena_facts, effects, witnesses)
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
) -> BTreeSet<ValueId> {
    let is_u32_num = |ty: TypeId| {
        table.int_repr(ty) == IntRepr::Number && table.int_info(ty) == Some((false, 32))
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
    let analysis = Analysis::intervals_for_smi(func, table, interns);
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
            .interval(v)
            .map_or(local_iv.hi(), |canon_iv| local_iv.hi().min(canon_iv.hi()));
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
}

fn run_impl(
    func: &mut Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    arena_facts: Option<&ProgramBoundsFacts>,
    effects: Option<&EffectsSummaries>,
    witnesses: &mut Vec<Witness>,
) -> RangeStats {
    let mut any_bounds_assert = false;
    let mut any_int_cmp = false;
    let mut any_int_switch = false;
    let mut has_signed_cmp_or_switch = false;
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Assert {
                    expected: true,
                    msg: RAssertMessage::BoundsCheck { .. },
                    ..
                } => any_bounds_assert = true,
                OpKind::Binary { op, ty, .. } if CmpOp::from_binary(*op).is_some() => {
                    if let Some((signed, _)) = table.int_info(*ty) {
                        any_int_cmp = true;
                        has_signed_cmp_or_switch |= signed;
                    }
                }
                _ => {}
            }
        }
        if let RTerm::Switch {
            scrut_ty, cases, ..
        } = &block.term
        {
            if !cases.is_empty() {
                if let Some((signed, _)) = table.int_info(*scrut_ty) {
                    any_int_switch = true;
                    has_signed_cmp_or_switch |= signed;
                }
            }
        }
    }
    if !any_bounds_assert && !any_int_cmp && !any_int_switch {
        return RangeStats::default();
    }
    let mut analysis = Analysis::of(func, table, interns, arena_facts, effects);
    let mut stats = RangeStats::default();

    // Phase 1: Prove and schedule `BoundsCheck` assert deletions first, before folding comparisons
    // or switches, so bounds witnesses observe the exact pre-fold `Lt(idx, len)` assert conditions
    // and survive re-verification strictly from non-deleted asserts and branch edges.
    let (deleted, verified_witnesses) = if any_bounds_assert {
        let ctx = RangeInputs {
            func,
            table,
            interns,
            arena_facts,
            effects,
        };
        prove_bounds_deletions(&mut analysis, ctx)
    } else {
        (BTreeSet::new(), Vec::new())
    };

    // Collect values and blocks referenced by `BoundsRemoved` witnesses so Phase 2 never rewrites
    // a guard op or disconnects a block needed by `witness::check_all`.
    let protected = ProtectedBoundsInfo::collect(&verified_witnesses, func, table, &analysis);
    let deleted_only_assert_conds = collect_deleted_only_assert_conds(func, &deleted);

    // Phase 2: Fold aligned-prefix comparisons, interval/peel-decided integer comparisons,
    // boolean `Not` over folded comparisons, and statically-decided `RTerm::Switch` terminators
    // using facts strictly from surviving (non-deleted) asserts and branch edges.
    let signed =
        has_signed_cmp_or_switch.then(|| SignedAnalysis::of(func, table, &analysis, &deleted));
    let mut folded_ops: Vec<(RBlockId, usize, bool)> = Vec::new();
    let mut op_witnesses: Vec<Witness> = Vec::new();
    let mut folded_bools: BTreeMap<ValueId, bool> = BTreeMap::new();
    let mut folded_switches: Vec<(RBlockId, BlockTarget, Witness, bool)> = Vec::new();

    for &block_id in &analysis.doms.rpo {
        let block = &func.blocks[block_id];
        for (index, op) in block.plain_ops.iter().enumerate() {
            if deleted.contains(&OpSite {
                block: block_id,
                index,
            }) {
                continue;
            }
            let Some(result) = op.result else {
                continue;
            };
            if protected.is_value_protected(result, analysis.canon(result))
                || deleted_only_assert_conds.contains(&result)
            {
                continue;
            }
            if let Some((left, right, cmp_op, value)) =
                analysis.aligned_prefix_comparison(func, table, &op.kind)
            {
                folded_ops.push((block_id, index, value));
                folded_bools.insert(result, value);
                op_witnesses.push(Witness::AlignedPrefix {
                    left,
                    right,
                    op: cmp_op,
                    result: value,
                });
                continue;
            }
            if let Some((value, maybe_witness)) = analysis.interval_comparison(
                func,
                table,
                signed.as_ref(),
                block_id,
                index,
                &deleted,
                &op.kind,
            ) {
                folded_ops.push((block_id, index, value));
                folded_bools.insert(result, value);
                if let Some(w) = maybe_witness {
                    op_witnesses.push(w);
                }
                continue;
            }
            if let OpKind::Unary {
                op: UnaryOp::Not,
                v,
                ty,
            } = &op.kind
            {
                if is_bool_ty(table, *ty) {
                    if let Some(inner) = resolve_folded_bool(func, &analysis, &folded_bools, *v) {
                        let value = !inner;
                        folded_ops.push((block_id, index, value));
                        folded_bools.insert(result, value);
                    }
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
            if !protected.switch_touches_guard(cases, default) {
                if let Some((taken, witness, from_folded_bool)) = analysis.try_fold_switch(
                    func,
                    table,
                    signed.as_ref(),
                    block_id,
                    &deleted,
                    &folded_bools,
                    *scrut,
                    *scrut_ty,
                    cases,
                    default,
                ) {
                    folded_switches.push((block_id, taken, witness, from_folded_bool));
                }
            }
        }
    }

    for &(block, index, value) in &folded_ops {
        func.blocks[block].plain_ops[index].kind = OpKind::Const(ConstTree::Scalar {
            bits: u128::from(value),
            bytes: 1,
        });
        stats.comparisons_folded += 1;
    }
    witnesses.extend(op_witnesses);

    if !folded_switches.is_empty() {
        if verified_witnesses.is_empty() {
            for (block, taken, witness, from_folded_bool) in folded_switches {
                func.blocks[block].term = RTerm::Goto(taken);
                witnesses.push(witness);
                if !from_folded_bool {
                    stats.comparisons_folded += 1;
                }
            }
        } else {
            let mut saved_terms: Vec<(RBlockId, RTerm)> = Vec::with_capacity(folded_switches.len());
            for (block, taken, _, _) in &folded_switches {
                let prev =
                    std::mem::replace(&mut func.blocks[*block].term, RTerm::Goto(taken.clone()));
                saved_terms.push((*block, prev));
            }
            if protected.cfg_still_valid(func) {
                for (_, _, witness, from_folded_bool) in folded_switches {
                    witnesses.push(witness);
                    if !from_folded_bool {
                        stats.comparisons_folded += 1;
                    }
                }
            } else {
                for (block, prev) in saved_terms {
                    func.blocks[block].term = prev;
                }
            }
        }
    }

    if !deleted.is_empty() {
        witnesses.extend(verified_witnesses);
        apply_bounds_deletions(func, &deleted);
        stats.asserts_removed = deleted.len() as u32;
    }
    stats
}

fn prove_bounds_deletions(
    analysis: &mut Analysis,
    ctx: RangeInputs<'_>,
) -> (BTreeSet<OpSite>, Vec<Witness>) {
    let mut deleted: BTreeSet<OpSite> = BTreeSet::new();
    let mut verified_witnesses: Vec<Witness> = Vec::new();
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
                verified_witnesses.push(Witness::BoundsRemoved {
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

fn apply_bounds_deletions(func: &mut Func, deleted: &BTreeSet<OpSite>) {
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
        block.plain_ops.retain(|_| {
            let keep = !deleted.contains(&OpSite {
                block: block_id,
                index,
            });
            index += 1;
            keep
        });
        if invoke_removed {
            if let RTerm::Invoke { normal, .. } =
                std::mem::replace(&mut block.term, RTerm::Unreachable)
            {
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
    fn collect(witnesses: &[Witness], func: &Func, table: &TypeTable, analysis: &Analysis) -> Self {
        let mut info = Self {
            values: BTreeSet::new(),
            guard_blocks: BTreeSet::new(),
            blocks: BTreeSet::new(),
            downward_headers: BTreeSet::new(),
            dominance_pairs: Vec::new(),
        };
        let mut protect_val = |mut v: ValueId| {
            for _ in 0..8 {
                info.values.insert(v);
                info.values.insert(analysis.canon(v));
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
        };
        for w in witnesses {
            let Witness::BoundsRemoved {
                block,
                index,
                length,
                fact,
            } = w
            else {
                continue;
            };
            info.blocks.insert(*block);
            protect_val(*index);
            protect_val(*length);
            match fact {
                BoundsFact::Numeric(_) => {}
                BoundsFact::Dominating { guard, .. } => {
                    info.guard_blocks.insert(guard.block);
                    info.blocks.insert(guard.block);
                    info.dominance_pairs.push((guard.block, *block));
                    protect_val(guard.cond);
                }
                BoundsFact::DownwardLoop {
                    header,
                    param,
                    guard,
                    ..
                } => {
                    info.downward_headers.insert(*header);
                    info.blocks.insert(*header);
                    info.guard_blocks.insert(guard.block);
                    info.blocks.insert(guard.block);
                    info.dominance_pairs.push((*header, *block));
                    info.dominance_pairs.push((guard.block, *block));
                    protect_val(*param);
                    protect_val(guard.cond);
                }
                BoundsFact::Bitmask {
                    and_val,
                    mask_val,
                    len_val,
                    nonzero_guard,
                } => {
                    protect_val(*and_val);
                    protect_val(*mask_val);
                    protect_val(*len_val);
                    if let Some(guard) = nonzero_guard {
                        info.guard_blocks.insert(guard.block);
                        info.blocks.insert(guard.block);
                        info.dominance_pairs.push((guard.block, *block));
                        protect_val(guard.cond);
                    }
                }
                BoundsFact::MonotoneArena { sentinel, .. } => {
                    if let Some(SentinelGuard { guard, .. }) = sentinel {
                        info.guard_blocks.insert(guard.block);
                        info.blocks.insert(guard.block);
                        info.dominance_pairs.push((guard.block, *block));
                        protect_val(guard.cond);
                    }
                }
                BoundsFact::LocalBoundedVec {
                    load_val,
                    sub_offset,
                    ..
                } => {
                    protect_val(*load_val);
                    if let SubOffset::Guarded { guard, .. } = sub_offset {
                        info.guard_blocks.insert(guard.block);
                        info.blocks.insert(guard.block);
                        info.dominance_pairs.push((guard.block, *block));
                        protect_val(guard.cond);
                    }
                }
            }
        }
        info
    }

    fn is_value_protected(&self, v: ValueId, canon: ValueId) -> bool {
        self.values.contains(&v) || self.values.contains(&canon)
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
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Bool)
    )
}

fn scrut_byte_width(table: &TypeTable, ty: TypeId) -> Option<IntBytes> {
    match table.get(table.peeled(ty)).map(|d| &d.kind)? {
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

/// Private module enforcing the `lo <= hi` invariant on [`Iv`].
mod iv {
    /// An inclusive unsigned interval `[lo, hi]` with `lo <= hi` enforced by construction.
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub(super) struct Iv {
        lo: u128,
        hi: u128,
    }

    impl Iv {
        pub(super) const fn try_new(lo: u128, hi: u128) -> Option<Self> {
            if lo <= hi {
                Some(Self { lo, hi })
            } else {
                None
            }
        }

        pub(super) const fn point(value: u128) -> Self {
            Self {
                lo: value,
                hi: value,
            }
        }

        pub(super) const fn full(max: u128) -> Self {
            Self { lo: 0, hi: max }
        }

        pub(super) const fn lo(self) -> u128 {
            self.lo
        }

        pub(super) const fn hi(self) -> u128 {
            self.hi
        }

        pub(super) fn join(self, other: Self) -> Self {
            Self {
                lo: self.lo.min(other.lo),
                hi: self.hi.max(other.hi),
            }
        }

        pub(super) fn clamp_hi(self, cap: u128) -> Self {
            let hi = self.hi.min(cap);
            Self {
                lo: self.lo.min(hi),
                hi,
            }
        }

        pub(super) fn raise_lo(self, floor: u128) -> Self {
            if floor > self.lo && floor <= self.hi {
                Self {
                    lo: floor,
                    hi: self.hi,
                }
            } else {
                self
            }
        }

        pub(super) fn intersect_upper_with_floor(self, sum_lo: u128, sum_hi: u128) -> Self {
            let hi = self.hi.min(sum_hi);
            let lo = self.lo.max(sum_lo).min(hi);
            Self { lo, hi }
        }

        pub(super) fn widen_hi(self, new_hi: u128) -> Self {
            Self {
                lo: self.lo,
                hi: self.hi.max(new_hi),
            }
        }

        pub(super) const fn widen_lo_to_zero(self) -> Self {
            Self { lo: 0, hi: self.hi }
        }

        pub(super) fn exclude_endpoint(self, c: u128) -> (Self, bool) {
            let mut lo = self.lo;
            let mut hi = self.hi;
            let mut tightened = false;
            if lo == c && lo < hi {
                lo += 1;
                tightened = true;
            }
            if hi == c && lo < hi {
                hi -= 1;
                tightened = true;
            }
            (Self { lo, hi }, tightened)
        }

        pub(super) fn saturating_sub(self, trim: u128) -> Self {
            Self {
                lo: self.lo.saturating_sub(trim),
                hi: self.hi.saturating_sub(trim),
            }
        }

        pub(super) const fn shr(self, shift: u32) -> Self {
            Self {
                lo: self.lo >> shift,
                hi: self.hi >> shift,
            }
        }
    }
}

/// Private module enforcing the `lo <= hi` invariant on [`SIv`].
mod siv {
    /// An inclusive signed interval `[lo, hi]` with `lo <= hi` enforced by construction.
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub(super) struct SIv {
        lo: i128,
        hi: i128,
    }

    impl SIv {
        pub(super) const fn try_new(lo: i128, hi: i128) -> Option<Self> {
            if lo <= hi {
                Some(Self { lo, hi })
            } else {
                None
            }
        }

        pub(super) const fn point(value: i128) -> Self {
            Self {
                lo: value,
                hi: value,
            }
        }

        pub(super) const fn full(min: i128, max: i128) -> Self {
            Self { lo: min, hi: max }
        }

        pub(super) const fn lo(self) -> i128 {
            self.lo
        }

        pub(super) const fn hi(self) -> i128 {
            self.hi
        }

        pub(super) fn join(self, other: Self) -> Self {
            Self {
                lo: self.lo.min(other.lo),
                hi: self.hi.max(other.hi),
            }
        }

        pub(super) fn clamp_hi(self, cap: i128) -> Self {
            let hi = self.hi.min(cap);
            Self {
                lo: self.lo.min(hi),
                hi,
            }
        }

        pub(super) fn raise_lo(self, floor: i128) -> Self {
            if floor > self.lo && floor <= self.hi {
                Self {
                    lo: floor,
                    hi: self.hi,
                }
            } else {
                self
            }
        }

        pub(super) fn widen_hi(self, new_hi: i128) -> Self {
            Self {
                lo: self.lo,
                hi: self.hi.max(new_hi),
            }
        }

        pub(super) fn widen_lo(self, new_lo: i128) -> Self {
            Self {
                lo: self.lo.min(new_lo),
                hi: self.hi,
            }
        }

        pub(super) fn exclude_endpoint(self, c: i128) -> (Self, bool) {
            let mut lo = self.lo;
            let mut hi = self.hi;
            let mut tightened = false;
            if lo == c && lo < hi {
                lo += 1;
                tightened = true;
            }
            if hi == c && lo < hi {
                hi -= 1;
                tightened = true;
            }
            (Self { lo, hi }, tightened)
        }
    }
}

/// The `(min, max)` bounds of a two's-complement signed integer of `bits` bits.
fn signed_bounds(bits: u32) -> (i128, i128) {
    if bits >= 128 {
        (i128::MIN, i128::MAX)
    } else if bits == 0 {
        (0, 0)
    } else {
        let half = 1i128 << (bits - 1);
        (-half, half - 1)
    }
}

/// Evaluates `cmp_op` over an exact total ordering.
const fn eval_cmp_ord(op: CmpOp, ord: std::cmp::Ordering) -> bool {
    match op {
        CmpOp::Eq => ord.is_eq(),
        CmpOp::Ne => ord.is_ne(),
        CmpOp::Lt => ord.is_lt(),
        CmpOp::Le => ord.is_le(),
        CmpOp::Gt => ord.is_gt(),
        CmpOp::Ge => ord.is_ge(),
    }
}

/// Evaluates `cmp_op` when every `(x, y) in [a_lo, a_hi] x [b_lo, b_hi]` yields the same boolean.
fn eval_interval_cmp<T: Ord + Copy>(op: CmpOp, a: (T, T), b: (T, T)) -> Option<bool> {
    let (a_lo, a_hi) = a;
    let (b_lo, b_hi) = b;
    match op {
        CmpOp::Lt => {
            if a_hi < b_lo {
                Some(true)
            } else if a_lo >= b_hi {
                Some(false)
            } else {
                None
            }
        }
        CmpOp::Le => {
            if a_hi <= b_lo {
                Some(true)
            } else if a_lo > b_hi {
                Some(false)
            } else {
                None
            }
        }
        CmpOp::Gt => {
            if a_lo > b_hi {
                Some(true)
            } else if a_hi <= b_lo {
                Some(false)
            } else {
                None
            }
        }
        CmpOp::Ge => {
            if a_lo >= b_hi {
                Some(true)
            } else if a_hi < b_lo {
                Some(false)
            } else {
                None
            }
        }
        CmpOp::Eq => {
            if a_lo == a_hi && b_lo == b_hi && a_lo == b_lo {
                Some(true)
            } else if a_hi < b_lo || b_hi < a_lo {
                Some(false)
            } else {
                None
            }
        }
        CmpOp::Ne => {
            if a_hi < b_lo || b_hi < a_lo {
                Some(true)
            } else if a_lo == a_hi && b_lo == b_hi && a_lo == b_lo {
                Some(false)
            } else {
                None
            }
        }
    }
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

/// The largest value of an unsigned integer of `bits` bits.
fn width_max(bits: u32) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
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
#[derive(Clone, Copy, Debug)]
enum Bound {
    Value(ValueId),
    Const(u128),
}

/// One known-true comparison: `x rel y`.
#[derive(Clone, Copy, Debug)]
struct Fact {
    x: Bound,
    rel: Rel,
    y: Bound,
    site: Site,
}

/// The two flood-fill directions of [`Analysis::flood`].
#[derive(Clone, Copy)]
enum Direction {
    Forward(RBlockId),
    Backward(RBlockId),
}

/// One known-true disequality: `v != c`, established at `site`.
#[derive(Clone, Copy, Debug)]
struct NeFact {
    v: ValueId,
    c: u128,
    site: Site,
}

/// Evidence justifying a downward-monotone loop parameter bound.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DownwardOrigin {
    /// Entry argument satisfied a dominating comparison `entry_arg rel len_canon` at `site`.
    EntryFact { site: Site, rel: Rel },
    /// Every entry edge passed `len_canon` directly (`param <= len_canon`), so prove-time attaches
    /// a dominating `param >= 1` / `param != 0` guard when `k_index < 0`.
    EntryEqualsLen,
}

/// Downward-monotone loop parameter `param` bounded by `len_canon` via [`DownwardOrigin`].
#[derive(Clone, Copy, Debug)]
struct DownwardBound {
    param: ValueId,
    header: RBlockId,
    len_canon: ValueId,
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

/// Identifies the storage root of a `Vec<T, Global>` for same-Vec length unification.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum VecRootKey {
    Cell(CellId),
    Value(ValueId),
    Param(usize),
    ParamField(usize, u32),
    CellField(CellId, u32),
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
    affine_defs: BTreeMap<ValueId, AffineDef>,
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
    /// Predecessor blocks, deduplicated.
    preds: IndexVec<RBlockId, Vec<RBlockId>>,
    /// Exact length facts (`Const` / `OneShl` / `Dynamic`) attached during value numbering.
    len_origins: BTreeMap<ValueId, LenOrigin>,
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
    /// Selects between soundness-critical bounds proofs and read-only Smi interval estimates.
    mode: RangeMode,
}

fn has_any_vec_ty(func: &Func, table: &TypeTable) -> bool {
    func.cells.iter().any(|c| is_global_vec_ty(table, c.ty))
        || func.values.iter().any(|v| {
            is_global_vec_ty(table, v.ty)
                || table
                    .pointee(v.ty)
                    .is_some_and(|pt| is_global_vec_ty(table, pt))
        })
}

const fn simple_cast_tag(kind: CastKind) -> (u8, Option<u32>) {
    match kind {
        CastKind::PointerExposeProvenance => (0, None),
        CastKind::PointerWithExposedProvenance => (1, None),
        CastKind::PointerCoercion => (2, None),
        CastKind::IntToInt => (3, None),
        CastKind::FloatToInt => (4, None),
        CastKind::FloatToFloat => (5, None),
        CastKind::IntToFloat => (6, None),
        CastKind::PtrToPtr => (7, None),
        CastKind::FnPtrToPtr => (8, None),
        CastKind::Transmute => (9, None),
        CastKind::Subtype => (10, None),
        CastKind::DynUpcast { slot } => (11, slot),
    }
}

const fn simple_binop_tag(op: BinaryOp) -> u8 {
    match op {
        BinaryOp::Add => 0,
        BinaryOp::AddUnchecked => 1,
        BinaryOp::AddWithOverflow => 2,
        BinaryOp::Sub => 3,
        BinaryOp::SubUnchecked => 4,
        BinaryOp::SubWithOverflow => 5,
        BinaryOp::Mul => 6,
        BinaryOp::MulUnchecked => 7,
        BinaryOp::MulWithOverflow => 8,
        BinaryOp::Div => 9,
        BinaryOp::Rem => 10,
        BinaryOp::BitXor => 11,
        BinaryOp::BitAnd => 12,
        BinaryOp::BitOr => 13,
        BinaryOp::Shl => 14,
        BinaryOp::ShlUnchecked => 15,
        BinaryOp::Shr => 16,
        BinaryOp::ShrUnchecked => 17,
        BinaryOp::Eq => 18,
        BinaryOp::Lt => 19,
        BinaryOp::Le => 20,
        BinaryOp::Ne => 21,
        BinaryOp::Ge => 22,
        BinaryOp::Gt => 23,
        BinaryOp::Cmp => 24,
        BinaryOp::Offset => 25,
    }
}

const fn simple_unop_tag(op: UnaryOp) -> u8 {
    match op {
        UnaryOp::Not => 0,
        UnaryOp::Neg => 1,
        UnaryOp::PtrMetadata => 2,
    }
}

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
enum SimpleGvnKey {
    Scalar(u128, u8, TypeId),
    Binary(u8, u32, u32, TypeId),
    Unary(u8, u32, TypeId),
    Cast((u8, Option<u32>), u32, TypeId, TypeId),
}

impl Analysis {
    fn init(
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
        arena_facts: Option<&ProgramBoundsFacts>,
        effects: Option<&EffectsSummaries>,
        mode: RangeMode,
    ) -> Self {
        let n = func.values.len();
        let n_blocks = func.blocks.len();
        let doms = Dominators::of(func);

        let mut defs: IndexVec<ValueId, Option<OpSite>> = IndexVec::from_elem(None, n);
        let mut def_blocks: IndexVec<ValueId, RBlockId> = IndexVec::from_elem(RBlockId(0), n);
        for (block_id, block) in func.blocks.iter_enumerated() {
            for &param in &block.params {
                def_blocks[param] = block_id;
            }
            for (index, op) in block.all_ops().enumerate() {
                if let Some(result) = op.result {
                    defs[result] = Some(OpSite {
                        block: block_id,
                        index,
                    });
                    def_blocks[result] = block_id;
                }
            }
        }

        let mut preds: IndexVec<RBlockId, Vec<RBlockId>> =
            IndexVec::from_elem(Vec::new(), n_blocks);
        for (block_id, block) in func.blocks.iter_enumerated() {
            for successor in block.term.successors() {
                let list = &mut preds[successor];
                if !list.contains(&block_id) {
                    list.push(block_id);
                }
            }
        }

        let widths: IndexVec<ValueId, Option<u32>> = func
            .values
            .iter()
            .map(|def| match table.int_info(def.ty) {
                Some((false, bits)) => Some(bits),
                _ => None,
            })
            .collect();

        let ctx = RangeInputs {
            func,
            table,
            interns,
            arena_facts,
            effects,
        };
        let mut analysis = Self {
            doms,
            canon: IndexVec::from_fn(n, |v| v),
            defs,
            def_blocks,
            intervals: IndexVec::from_elem(None, n),
            widths,
            affine_defs: BTreeMap::new(),
            facts: Vec::new(),
            entry_facts: IndexVec::from_elem(Vec::new(), n_blocks),
            block_assert_facts: IndexVec::from_elem(Vec::new(), n_blocks),
            ne_facts: Vec::new(),
            entry_ne_facts: IndexVec::from_elem(Vec::new(), n_blocks),
            block_assert_ne_facts: IndexVec::from_elem(Vec::new(), n_blocks),
            preds,
            len_origins: BTreeMap::new(),
            downward_bounds: Vec::new(),
            local_bounded_vecs: Vec::new(),
            load_to_local_vec: BTreeMap::new(),
            arena_len_handle: BTreeMap::new(),
            arena_val_origin: BTreeMap::new(),
            ret_vec_elem_len: BTreeMap::new(),
            mode,
        };
        let no_excluded = BTreeSet::new();
        if mode.is_smi() && arena_facts.is_none() && !has_any_vec_ty(func, table) {
            analysis.number_values_without_vec_tracker(ctx);
        } else {
            analysis.number_values(ctx);
        }
        analysis.collect_affine_defs(func, table, interns);
        analysis.collect_facts(func, table, interns, &no_excluded);
        analysis.scope_facts(func);
        analysis.compute_intervals(ctx);
        analysis
    }

    /// Lightweight value numbering used in `RangeMode::SmiEstimate` when `func` has zero `Vec`
    /// types and no `ProgramBoundsFacts`: produces the bit-exact same `canon` classes while
    /// skipping `VecLenTracker` and `unify_lockstep_slice_params`.
    fn number_values_without_vec_tracker(&mut self, ctx: RangeInputs<'_>) {
        let func = ctx.func;
        let table = ctx.table;
        let interns = ctx.interns;
        let incoming: Option<IndexVec<RBlockId, Vec<Vec<ValueId>>>> =
            (func.blocks.len() > 1).then(|| {
                let mut inc: IndexVec<RBlockId, Vec<Vec<ValueId>>> =
                    IndexVec::from_elem(Vec::new(), func.blocks.len());
                for block in &func.blocks {
                    for (target, args) in block.term.edges() {
                        inc[target].push(args.to_vec());
                    }
                }
                inc
            });
        let mut classes: HashMap<SimpleGvnKey, ValueId> = HashMap::new();
        for &block in &self.doms.rpo.clone() {
            if block.0 != 0 {
                if let Some(ref incoming) = incoming {
                    for (position, param) in func.blocks[block].params.iter().enumerate() {
                        let mut representative: Option<ValueId> = None;
                        let mut equal = true;
                        for args in &incoming[block] {
                            let Some(arg) = args.get(position).copied() else {
                                equal = false;
                                break;
                            };
                            if arg == *param {
                                continue;
                            }
                            let arg = self.canon(arg);
                            match representative {
                                None => representative = Some(arg),
                                Some(known) if known == arg => {}
                                Some(_) => {
                                    equal = false;
                                    break;
                                }
                            }
                        }
                        if equal {
                            if let Some(representative) = representative {
                                self.canon[*param] = representative;
                            }
                        }
                    }
                }
            }
            for op in func.blocks[block].all_ops() {
                let Some(result) = op.result else {
                    continue;
                };
                let ty = func.values[result].ty;
                let key = match &op.kind {
                    OpKind::Copy(v) | OpKind::Move(v) => {
                        self.canon[result] = self.canon(*v);
                        continue;
                    }
                    OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v,
                        from,
                        to,
                    } if matches!(
                        (table.int_info(*from), table.int_info(*to)),
                        (Some((false, fb)), Some((false, tb))) if fb == tb
                    ) =>
                    {
                        self.canon[result] = self.canon(*v);
                        continue;
                    }
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        path,
                        ..
                    } if matches!(path.as_slice(), [Proj::Deref])
                        && is_slice_pointer(table, ty) =>
                    {
                        self.canon[result] = self.canon(*v);
                        continue;
                    }
                    OpKind::Unary {
                        op: UnaryOp::PtrMetadata,
                        v,
                        ty: operand_ty,
                    } => {
                        match self.peel_slice_source(func, table, interns, *v, self.widths[result])
                        {
                            Ok(len) => {
                                self.canon[result] = len;
                                continue;
                            }
                            Err(base) => SimpleGvnKey::Unary(
                                simple_unop_tag(UnaryOp::PtrMetadata),
                                base.0,
                                *operand_ty,
                            ),
                        }
                    }
                    OpKind::Const(ConstTree::Scalar { bits, bytes }) => {
                        SimpleGvnKey::Scalar(*bits, *bytes, ty)
                    }
                    OpKind::Binary {
                        op: binary,
                        l,
                        r,
                        ty: operand_ty,
                    } if *binary != BinaryOp::Offset => SimpleGvnKey::Binary(
                        simple_binop_tag(*binary),
                        self.canon(*l).0,
                        self.canon(*r).0,
                        *operand_ty,
                    ),
                    OpKind::Unary {
                        op: unary,
                        v,
                        ty: operand_ty,
                    } => {
                        SimpleGvnKey::Unary(simple_unop_tag(*unary), self.canon(*v).0, *operand_ty)
                    }
                    OpKind::Cast {
                        kind:
                            kind @ (CastKind::IntToInt
                            | CastKind::FloatToFloat
                            | CastKind::IntToFloat
                            | CastKind::Subtype),
                        v,
                        from,
                        to,
                    } => SimpleGvnKey::Cast(simple_cast_tag(*kind), self.canon(*v).0, *from, *to),
                    _ => continue,
                };
                let entry = classes.entry(key).or_insert(result);
                self.canon[result] = *entry;
            }
        }
    }

    /// Indexes unsigned affine `const * x`, `x << const`, and `x + const` ops once after value
    /// numbering so dominating/same-block facts on `x` can refine derived indices on demand.
    fn collect_affine_defs(&mut self, func: &Func, table: &TypeTable, interns: Option<&Interns>) {
        for &block in &self.doms.rpo {
            for op in func.blocks[block].all_ops() {
                let Some(res) = op.result else { continue };
                let Some(bits) = self.widths[res] else {
                    continue;
                };
                let max = width_max(bits);
                let const_u = |side: ValueId| match self.def_kind(func, self.canon(side)) {
                    Some(OpKind::Const(ConstTree::Scalar { bits: raw, bytes })) => {
                        Some(mask(*raw, *bytes).min(max))
                    }
                    _ => None,
                };
                let affine = match &op.kind {
                    OpKind::Binary {
                        op: BinaryOp::Mul | BinaryOp::MulUnchecked,
                        l,
                        r,
                        ty,
                    } if table.int_info(*ty) == Some((false, bits)) => {
                        match (const_u(*l), const_u(*r)) {
                            (Some(c), None) => Some(AffineDef::Scale {
                                base: *r,
                                scale: c,
                                bits,
                            }),
                            (None, Some(c)) => Some(AffineDef::Scale {
                                base: *l,
                                scale: c,
                                bits,
                            }),
                            _ => None,
                        }
                    }
                    OpKind::Binary {
                        op: BinaryOp::Shl | BinaryOp::ShlUnchecked,
                        l,
                        r,
                        ty,
                    } if table.int_info(*ty) == Some((false, bits)) && bits <= 128 => {
                        match self.def_kind(func, self.canon(*r)) {
                            Some(OpKind::Const(ConstTree::Scalar {
                                bits: shift_raw,
                                bytes,
                            })) => {
                                let shift = (mask(*shift_raw, *bytes) as u32) & (bits - 1);
                                if shift < 128 {
                                    Some(AffineDef::Scale {
                                        base: *l,
                                        scale: 1u128 << shift,
                                        bits,
                                    })
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        }
                    }
                    OpKind::Binary {
                        op: BinaryOp::Add | BinaryOp::AddUnchecked,
                        l,
                        r,
                        ty,
                    } if table.int_info(*ty) == Some((false, bits)) => {
                        match (const_u(*l), const_u(*r)) {
                            (Some(k), None) => Some(AffineDef::AddConst {
                                base: *r,
                                offset: k,
                                bits,
                            }),
                            (None, Some(k)) => Some(AffineDef::AddConst {
                                base: *l,
                                offset: k,
                                bits,
                            }),
                            _ => None,
                        }
                    }
                    OpKind::Intrinsic { name, args, .. } if args.len() == 2 => {
                        let iname = interns.and_then(|i| i.str(*name));
                        match iname {
                            Some("wrapping_mul" | "unchecked_mul")
                                if self.widths[args[0]] == Some(bits)
                                    && self.widths[args[1]] == Some(bits) =>
                            {
                                match (const_u(args[0]), const_u(args[1])) {
                                    (Some(c), None) => Some(AffineDef::Scale {
                                        base: args[1],
                                        scale: c,
                                        bits,
                                    }),
                                    (None, Some(c)) => Some(AffineDef::Scale {
                                        base: args[0],
                                        scale: c,
                                        bits,
                                    }),
                                    _ => None,
                                }
                            }
                            Some("wrapping_add" | "unchecked_add")
                                if self.widths[args[0]] == Some(bits)
                                    && self.widths[args[1]] == Some(bits) =>
                            {
                                match (const_u(args[0]), const_u(args[1])) {
                                    (Some(k), None) => Some(AffineDef::AddConst {
                                        base: args[1],
                                        offset: k,
                                        bits,
                                    }),
                                    (None, Some(k)) => Some(AffineDef::AddConst {
                                        base: args[0],
                                        offset: k,
                                        bits,
                                    }),
                                    _ => None,
                                }
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                };
                if let Some(def) = affine {
                    self.affine_defs.insert(res, def);
                }
            }
        }
    }

    fn intervals_for_smi(func: &Func, table: &TypeTable, interns: &Interns) -> Self {
        Self::init(
            func,
            table,
            Some(interns),
            None,
            None,
            RangeMode::SmiEstimate,
        )
    }

    fn of(
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
        arena_facts: Option<&ProgramBoundsFacts>,
        effects: Option<&EffectsSummaries>,
    ) -> Self {
        let mut analysis = Self::init(
            func,
            table,
            interns,
            arena_facts,
            effects,
            RangeMode::BoundsProof,
        );
        analysis.compute_downward_bounds(func, table);
        analysis.compute_local_bounded_vecs(func, table);
        if let Some(af) = arena_facts {
            analysis.compute_arena_origins(func, table, interns, af);
        }
        analysis
    }

    /// Recomputes guard facts, intervals, and downward-loop bounds while excluding any scheduled
    /// `Assert` deletions in `excluded`, guaranteeing non-circular proofs grounded solely in
    /// surviving asserts and branch edges.
    fn recompute_facts_without(&mut self, ctx: RangeInputs<'_>, excluded: &BTreeSet<OpSite>) {
        self.facts.clear();
        self.ne_facts.clear();
        for f in &mut self.entry_facts {
            f.clear();
        }
        for f in &mut self.block_assert_facts {
            f.clear();
        }
        for f in &mut self.entry_ne_facts {
            f.clear();
        }
        for f in &mut self.block_assert_ne_facts {
            f.clear();
        }
        self.intervals.as_mut_slice().fill(None);
        self.downward_bounds.clear();
        self.collect_facts(ctx.func, ctx.table, ctx.interns, excluded);
        self.scope_facts(ctx.func);
        self.compute_intervals(ctx);
        self.compute_downward_bounds(ctx.func, ctx.table);
    }

    fn canon(&self, v: ValueId) -> ValueId {
        self.canon[v]
    }

    fn def_kind<'f>(&self, func: &'f Func, v: ValueId) -> Option<&'f OpKind> {
        let site = self.defs[v]?;
        func.blocks[site.block].op(site.index).map(|op| &op.kind)
    }

    fn interval(&self, v: ValueId) -> Option<Iv> {
        self.intervals[self.canon(v)]
    }

    /// Dominance-safe interval lookup at `block`: only combines `self.intervals[self.canon(v)]`
    /// when `self.canon(v)`'s defining block dominates `block`, preventing sibling-branch facts
    /// from leaking through non-dominating value-numbering representatives.
    fn interval_at(&self, v: ValueId, block: RBlockId) -> Option<Iv> {
        let c = self.canon(v);
        if c != v && self.doms.dominates(self.def_blocks[c], block) {
            match (self.intervals[v], self.intervals[c]) {
                (Some(a), Some(b)) => {
                    Iv::try_new(a.lo().max(b.lo()), a.hi().min(b.hi())).or(Some(b))
                }
                (a, b) => b.or(a),
            }
        } else {
            self.intervals[v]
        }
    }

    fn exact_len_origin(&self, v: ValueId) -> Option<LenOrigin> {
        self.len_origins
            .get(&v)
            .or_else(|| self.len_origins.get(&self.canon(v)))
            .copied()
    }

    /// A comparison implied by `prefix = length - (length % nonzero)`, if this is one.
    fn aligned_prefix_comparison(
        &self,
        func: &Func,
        table: &TypeTable,
        kind: &OpKind,
    ) -> Option<(ValueId, ValueId, CmpOp, bool)> {
        let OpKind::Binary { op, l, r, ty } = kind else {
            return None;
        };
        let cmp_op = CmpOp::from_binary(*op)?;
        if !matches!(table.int_info(*ty), Some((false, _))) {
            return None;
        }
        let zero = |value: ValueId| {
            matches!(
                self.def_kind(func, self.canon(value)),
                Some(OpKind::Const(ConstTree::Scalar { bits: 0, .. }))
            )
        };
        let relation = if let Some(base) = self.aligned_prefix_base(func, table, *l) {
            if self.canon(*r) == base {
                match cmp_op {
                    CmpOp::Le => Some(true),
                    CmpOp::Gt => Some(false),
                    _ => None,
                }
            } else if zero(*r) {
                match cmp_op {
                    CmpOp::Lt => Some(false),
                    CmpOp::Ge => Some(true),
                    _ => None,
                }
            } else {
                None
            }
        } else if let Some(base) = self.aligned_prefix_base(func, table, *r) {
            if self.canon(*l) == base {
                match cmp_op {
                    CmpOp::Ge => Some(true),
                    CmpOp::Lt => Some(false),
                    _ => None,
                }
            } else if zero(*l) {
                match cmp_op {
                    CmpOp::Gt => Some(false),
                    CmpOp::Le => Some(true),
                    _ => None,
                }
            } else {
                None
            }
        } else {
            None
        }?;
        Some((*l, *r, cmp_op, relation))
    }

    /// The canonical length of `length - (length % nonzero)`.
    fn aligned_prefix_base(
        &self,
        func: &Func,
        table: &TypeTable,
        value: ValueId,
    ) -> Option<ValueId> {
        let OpKind::Binary {
            op: BinaryOp::Sub | BinaryOp::SubUnchecked,
            l: base,
            r: remainder,
            ty,
        } = self.def_kind(func, self.canon(value))?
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
        } = self.def_kind(func, self.canon(*remainder))?
        else {
            return None;
        };
        if remainder_ty != ty || self.canon(*base) != self.canon(*dividend) {
            return None;
        }
        match self.def_kind(func, self.canon(*divisor)) {
            Some(OpKind::Const(ConstTree::Scalar { bits, bytes })) if mask(*bits, *bytes) != 0 => {
                Some(self.canon(*base))
            }
            _ => None,
        }
    }

    /// Collects the known-true comparisons: decided switch edges and executed asserts, plus
    /// `!= const` disequalities for interval refinement and sentinel guards.
    fn collect_facts(
        &mut self,
        func: &Func,
        table: &TypeTable,
        _interns: Option<&Interns>,
        excluded_asserts: &BTreeSet<OpSite>,
    ) {
        let mut facts = Vec::new();
        let mut ne_facts = Vec::new();
        let const_val = |v: ValueId| -> Option<u128> {
            let cv = self.canon(v);
            let max = self.widths[cv].map_or(u128::MAX, width_max);
            match self.def_kind(func, cv) {
                Some(OpKind::Const(ConstTree::Scalar { bits, bytes })) => {
                    Some(mask(*bits, *bytes).min(max))
                }
                _ => None,
            }
        };
        let normalize = |cond: ValueId,
                         positive: bool,
                         site: Site,
                         facts: &mut Vec<Fact>,
                         ne_facts: &mut Vec<NeFact>| {
            let Some(OpKind::Binary { op, l, r, ty }) = self.def_kind(func, self.canon(cond))
            else {
                return;
            };
            if !matches!(table.int_info(*ty), Some((false, _))) {
                return;
            }
            let mut push = |x: ValueId, rel: Rel, y: ValueId| {
                facts.push(Fact {
                    x: Bound::Value(x),
                    rel,
                    y: Bound::Value(y),
                    site,
                });
            };
            match (op, positive) {
                (BinaryOp::Lt, true) => push(*l, Rel::Lt, *r),
                (BinaryOp::Lt, false) => push(*r, Rel::Le, *l),
                (BinaryOp::Le, true) => push(*l, Rel::Le, *r),
                (BinaryOp::Le, false) => push(*r, Rel::Lt, *l),
                (BinaryOp::Gt, true) => push(*r, Rel::Lt, *l),
                (BinaryOp::Gt, false) => push(*l, Rel::Le, *r),
                (BinaryOp::Ge, true) => push(*r, Rel::Le, *l),
                (BinaryOp::Ge, false) => push(*l, Rel::Lt, *r),
                (BinaryOp::Eq, true) | (BinaryOp::Ne, false) => {
                    push(*l, Rel::Le, *r);
                    push(*r, Rel::Le, *l);
                }
                (BinaryOp::Ne, true) | (BinaryOp::Eq, false) => {
                    if let Some(c) = const_val(*r) {
                        ne_facts.push(NeFact { v: *l, c, site });
                    } else if let Some(c) = const_val(*l) {
                        ne_facts.push(NeFact { v: *r, c, site });
                    }
                }
                _ => {}
            }
        };

        for (block_id, block) in func.blocks.iter_enumerated() {
            for (index, op) in block.all_ops().enumerate() {
                if excluded_asserts.contains(&OpSite {
                    block: block_id,
                    index,
                }) {
                    continue;
                }
                if let OpKind::Assert { cond, expected, .. } = &op.kind {
                    normalize(
                        *cond,
                        *expected,
                        Site::Assert {
                            block: block_id,
                            index,
                            cond: *cond,
                        },
                        &mut facts,
                        &mut ne_facts,
                    );
                }
            }
        }

        for (block_id, _block) in func.blocks.iter_enumerated().skip(1) {
            // The edge fact needs every entry into the block to decide the comparison the same
            // way: exactly one predecessor, reaching it over exactly one switch edge.
            let [pred] = self.preds[block_id].as_slice() else {
                continue;
            };
            let RTerm::Switch {
                scrut,
                scrut_ty,
                cases,
                default,
            } = &func.blocks[*pred].term
            else {
                continue;
            };
            let mut entering: Vec<Option<u128>> = cases
                .iter()
                .filter(|case| case.target.block == block_id)
                .map(|case| Some(case.value))
                .collect();
            if default.block == block_id {
                entering.push(None);
            }
            let site = Site::Edge {
                target: block_id,
                cond: *scrut,
            };
            if let [Some(c)] = entering.as_slice() {
                if !matches!(
                    self.def_kind(func, self.canon(*scrut)),
                    Some(OpKind::Binary { .. })
                ) && matches!(table.int_info(*scrut_ty), Some((false, bits)) if *c <= width_max(bits))
                    && (*c > 1 || cases.iter().any(|case| case.value > 1))
                {
                    facts.push(Fact {
                        x: Bound::Const(*c),
                        rel: Rel::Le,
                        y: Bound::Value(*scrut),
                        site,
                    });
                    facts.push(Fact {
                        x: Bound::Value(*scrut),
                        rel: Rel::Le,
                        y: Bound::Const(*c),
                        site,
                    });
                }
            }
            // Switch default edge excludes every case constant on an unsigned integer scrutinee!
            if let [None] = entering.as_slice() {
                if !matches!(
                    self.def_kind(func, self.canon(*scrut)),
                    Some(OpKind::Binary { .. })
                ) {
                    if let Some((false, bits)) = table.int_info(*scrut_ty) {
                        let max = width_max(bits);
                        for case in cases {
                            if case.value <= max {
                                ne_facts.push(NeFact {
                                    v: *scrut,
                                    c: case.value,
                                    site,
                                });
                            }
                        }
                    }
                }
            }
            let positive = match entering.as_slice() {
                // The one case edge with value 0: the condition is false.
                [Some(0)] => false,
                // The one case edge with value 1: true.
                [Some(1)] => true,
                // The default edge, with 0 the only case value: not zero, so true.
                [None] if cases.iter().all(|case| case.value == 0) => true,
                _ => continue,
            };
            normalize(*scrut, positive, site, &mut facts, &mut ne_facts);
        }

        self.facts = facts;
        self.ne_facts = ne_facts;
    }

    /// Distributes fact indices to the blocks they hold in: a fact holds at a block's entry when
    /// its site is an edge into the block or a dominator, or an assert in a strict dominator
    /// (every op of a strict dominator has run by the time the block is entered).
    fn scope_facts(&mut self, func: &Func) {
        let n_blocks = func.blocks.len();
        let mut by_edge_target: IndexVec<RBlockId, Vec<usize>> =
            IndexVec::from_elem(Vec::new(), n_blocks);
        for list in &mut self.block_assert_facts {
            list.clear();
        }
        for (index, fact) in self.facts.iter().enumerate() {
            match fact.site {
                Site::Edge { target, .. } => by_edge_target[target].push(index),
                Site::Assert { block, .. } => self.block_assert_facts[block].push(index),
            }
        }

        let mut ne_by_edge_target: IndexVec<RBlockId, Vec<usize>> =
            IndexVec::from_elem(Vec::new(), n_blocks);
        for list in &mut self.block_assert_ne_facts {
            list.clear();
        }
        for (index, fact) in self.ne_facts.iter().enumerate() {
            match fact.site {
                Site::Edge { target, .. } => ne_by_edge_target[target].push(index),
                Site::Assert { block, .. } => self.block_assert_ne_facts[block].push(index),
            }
        }

        for &block in &self.doms.rpo.clone() {
            let mut list = match self.doms.idom[block] {
                Some(idom) if idom != block => {
                    let parent_entry = &self.entry_facts[idom];
                    let parent_asserts = &self.block_assert_facts[idom];
                    let edges = &by_edge_target[block];
                    let mut inherited =
                        Vec::with_capacity(parent_entry.len() + parent_asserts.len() + edges.len());
                    inherited.extend_from_slice(parent_entry);
                    inherited.extend_from_slice(parent_asserts);
                    inherited
                }
                _ => Vec::with_capacity(by_edge_target[block].len()),
            };
            list.extend_from_slice(&by_edge_target[block]);
            self.entry_facts[block] = list;

            let mut ne_list = match self.doms.idom[block] {
                Some(idom) if idom != block => {
                    let parent_entry = &self.entry_ne_facts[idom];
                    let parent_asserts = &self.block_assert_ne_facts[idom];
                    let edges = &ne_by_edge_target[block];
                    let mut inherited =
                        Vec::with_capacity(parent_entry.len() + parent_asserts.len() + edges.len());
                    inherited.extend_from_slice(parent_entry);
                    inherited.extend_from_slice(parent_asserts);
                    inherited
                }
                _ => Vec::with_capacity(ne_by_edge_target[block].len()),
            };
            ne_list.extend_from_slice(&ne_by_edge_target[block]);
            self.entry_ne_facts[block] = ne_list;
        }
    }

    /// Fact indices that hold at `block`'s terminator: everything at entry plus its own asserts.
    fn term_facts(&self, block: RBlockId) -> Vec<usize> {
        let entry = &self.entry_facts[block];
        let local = &self.block_assert_facts[block];
        let mut list = Vec::with_capacity(entry.len() + local.len());
        list.extend_from_slice(entry);
        list.extend_from_slice(local);
        list
    }

    fn term_ne_facts(&self, block: RBlockId) -> Vec<usize> {
        let entry = &self.entry_ne_facts[block];
        let local = &self.block_assert_ne_facts[block];
        let mut list = Vec::with_capacity(entry.len() + local.len());
        list.extend_from_slice(entry);
        list.extend_from_slice(local);
        list
    }

    /// The interval fixpoint: block parameters join their edge contributions, refined by the
    /// facts at each edge; ops transfer in reverse postorder. A widening round keeps counted
    /// loops from crawling one trip at a time, and a failure to stabilize falls back to full
    /// ranges for every parameter, which one more transfer pass makes consistent.
    fn compute_intervals(&mut self, ctx: RangeInputs<'_>) {
        const WIDEN: usize = 3;
        const CAP: usize = 24;
        let func = ctx.func;

        for &param in &func.blocks[RBlockId(0)].params {
            if let Some(bits) = self.widths[param] {
                self.intervals[param] = Some(Iv::full(width_max(bits)));
            }
        }
        let term_facts: IndexVec<RBlockId, Vec<usize>> =
            IndexVec::from_fn(func.blocks.len(), |b| self.term_facts(b));
        let term_ne_facts: IndexVec<RBlockId, Vec<usize>> =
            IndexVec::from_fn(func.blocks.len(), |b| self.term_ne_facts(b));

        let mut stable = false;
        for round in 0..CAP {
            let mut changed = false;

            // Parameters first: join every edge's refined contribution.
            let mut pending: BTreeMap<ValueId, (Iv, Option<u128>)> = BTreeMap::new();
            for &block in &self.doms.rpo {
                for (target, args) in func.blocks[block].term.edges() {
                    if target.0 == 0 {
                        continue;
                    }
                    let params = &func.blocks[target].params;
                    for (position, arg) in args.iter().enumerate() {
                        let Some(&param) = params.get(position) else {
                            continue;
                        };
                        let Some(_bits) = self.widths[param] else {
                            continue;
                        };
                        let Some((contribution, cap)) = self.refine(
                            ctx,
                            block,
                            *arg,
                            &term_facts[block],
                            &term_ne_facts[block],
                        ) else {
                            continue;
                        };
                        pending
                            .entry(param)
                            .and_modify(|(iv, caps)| {
                                *iv = iv.join(contribution);
                                *caps = (*caps).max(cap);
                            })
                            .or_insert((contribution, cap));
                    }
                }
            }
            for (param, (joined, cap)) in pending {
                let slot = &mut self.intervals[param];
                let mut next = match *slot {
                    Some(old) => old.join(joined),
                    None => joined,
                };
                // The widening round: a parameter still growing jumps to the tightest fact cap
                // among its edges, or its full type range when no fact bounds it, so a counted
                // loop converges instead of crawling one trip per round. Preserve `lo` for upward
                // loops (e.g. `16..64` or `size = 1; while size < n * 4 { size <<= 1; }`) so
                // non-wrapping subtractions (`p - 16`, `size - 1`) remain provable.
                if round >= WIDEN {
                    let bits = self.widths[param].expect("joined params are unsigned");
                    if slot.is_some_and(|old| old.hi() < next.hi()) {
                        next = next.widen_hi(cap.unwrap_or(width_max(bits)));
                    }
                    if slot.is_some_and(|old| next.lo() < old.lo()) {
                        next = next.widen_lo_to_zero();
                    }
                }
                if *slot != Some(next) {
                    *slot = Some(next);
                    changed = true;
                }
            }

            // Then every op, in a dominance order, so operands are already current.
            for &block in &self.doms.rpo {
                for op in func.blocks[block].all_ops() {
                    let Some(result) = op.result else {
                        continue;
                    };
                    let Some(bits) = self.widths[result] else {
                        continue;
                    };
                    let next = self.transfer(ctx, block, result, &op.kind, bits);
                    let slot = &mut self.intervals[result];
                    if *slot != next {
                        *slot = next;
                        changed = true;
                    }
                }
            }

            if !changed {
                stable = true;
                break;
            }
        }

        if !stable {
            // Not converged: give every parameter its full range and make the ops consistent
            // with one more pass, which is a fixpoint because parameters are the only cycles.
            for block in func.blocks.iter().skip(1) {
                for &param in &block.params {
                    if let Some(bits) = self.widths[param] {
                        self.intervals[param] = Some(Iv::full(width_max(bits)));
                    }
                }
            }
            for &block in &self.doms.rpo.clone() {
                for op in func.blocks[block].all_ops() {
                    let Some(result) = op.result else {
                        continue;
                    };
                    let Some(bits) = self.widths[result] else {
                        continue;
                    };
                    self.intervals[result] = self.transfer(ctx, block, result, &op.kind, bits);
                }
            }
        }
    }

    /// Refines `v`'s interval against `facts` and `ne_facts` (both upper and lower bounds),
    /// propagating non-overflowing affine `const * x`, `x << const`, and `x + const` bounds from
    /// facts on `x`.
    fn interval_under(&self, v: ValueId, facts: &[usize], ne_facts: &[usize]) -> Option<Iv> {
        self.interval_under_depth(v, facts, ne_facts, 4)
    }

    fn interval_under_depth(
        &self,
        v: ValueId,
        facts: &[usize],
        ne_facts: &[usize],
        depth: u8,
    ) -> Option<Iv> {
        let mut iv = self.interval(v)?;
        let canon = self.canon(v);
        for &index in facts {
            let fact = &self.facts[index];
            if matches!(fact.x, Bound::Value(x) if self.canon(x) == canon) {
                let bound_hi = match fact.y {
                    Bound::Value(y) => self.interval(y).map(Iv::hi),
                    Bound::Const(c) => Some(c),
                };
                if let Some(bound_hi) = bound_hi {
                    if fact.rel == Rel::Lt && bound_hi == 0 {
                        continue;
                    }
                    let cap = match fact.rel {
                        Rel::Le => bound_hi,
                        Rel::Lt => bound_hi - 1,
                    };
                    iv = iv.clamp_hi(cap);
                }
            }
            if matches!(fact.y, Bound::Value(y) if self.canon(y) == canon) {
                let bound_lo = match fact.x {
                    Bound::Value(x) => self.interval(x).map(Iv::lo),
                    Bound::Const(c) => Some(c),
                };
                if let Some(bound_lo) = bound_lo {
                    let floor = match fact.rel {
                        Rel::Le => Some(bound_lo),
                        Rel::Lt => bound_lo.checked_add(1),
                    };
                    if let Some(floor) = floor {
                        iv = iv.raise_lo(floor);
                    }
                }
            }
        }
        // Short fixpoint over `v != c` disequalities: e.g. `s != 0 && s != 1 => s >= 2` and
        // `n != 0 && n != 1 && n != 2 => n >= 3`.
        for _ in 0..4 {
            let mut tightened = false;
            for &ni in ne_facts {
                let nf = &self.ne_facts[ni];
                if self.canon(nf.v) != canon {
                    continue;
                }
                let (next_iv, did_tighten) = iv.exclude_endpoint(nf.c);
                iv = next_iv;
                tightened |= did_tighten;
            }
            if !tightened {
                break;
            }
        }
        if depth > 0 {
            if let Some(&def) = self
                .affine_defs
                .get(&v)
                .or_else(|| self.affine_defs.get(&canon))
            {
                iv = self.tighten_affine(iv, def, |base| {
                    self.interval_under_depth(base, facts, ne_facts, depth - 1)
                });
            }
        }
        Some(iv)
    }

    /// Dominance-safe counterpart of [`Self::interval_under`] at `block`.
    fn interval_under_in(
        &self,
        v: ValueId,
        block: RBlockId,
        facts: &[usize],
        ne_facts: &[usize],
    ) -> Option<Iv> {
        self.interval_under_in_depth(v, block, facts, ne_facts, 4)
    }

    fn interval_under_in_depth(
        &self,
        v: ValueId,
        block: RBlockId,
        facts: &[usize],
        ne_facts: &[usize],
        depth: u8,
    ) -> Option<Iv> {
        let mut iv = self.interval_at(v, block)?;
        let canon = self.canon(v);
        for &index in facts {
            let fact = &self.facts[index];
            if matches!(fact.x, Bound::Value(x) if self.canon(x) == canon) {
                let bound_hi = match fact.y {
                    Bound::Value(y) => self.interval_at(y, block).map(Iv::hi),
                    Bound::Const(c) => Some(c),
                };
                if let Some(bound_hi) = bound_hi {
                    if fact.rel == Rel::Lt && bound_hi == 0 {
                        continue;
                    }
                    let cap = match fact.rel {
                        Rel::Le => bound_hi,
                        Rel::Lt => bound_hi - 1,
                    };
                    iv = iv.clamp_hi(cap);
                }
            }
            if matches!(fact.y, Bound::Value(y) if self.canon(y) == canon) {
                let bound_lo = match fact.x {
                    Bound::Value(x) => self.interval_at(x, block).map(Iv::lo),
                    Bound::Const(c) => Some(c),
                };
                if let Some(bound_lo) = bound_lo {
                    let floor = match fact.rel {
                        Rel::Le => Some(bound_lo),
                        Rel::Lt => bound_lo.checked_add(1),
                    };
                    if let Some(floor) = floor {
                        iv = iv.raise_lo(floor);
                    }
                }
            }
        }
        for _ in 0..4 {
            let mut tightened = false;
            for &ni in ne_facts {
                let nf = &self.ne_facts[ni];
                if self.canon(nf.v) != canon {
                    continue;
                }
                let (next_iv, did_tighten) = iv.exclude_endpoint(nf.c);
                iv = next_iv;
                tightened |= did_tighten;
            }
            if !tightened {
                break;
            }
        }
        if depth > 0 {
            let def = self.affine_defs.get(&v).copied().or_else(|| {
                (canon != v && self.doms.dominates(self.def_blocks[canon], block))
                    .then(|| self.affine_defs.get(&canon).copied())
                    .flatten()
            });
            if let Some(def) = def {
                let base = match def {
                    AffineDef::Scale { base, .. } | AffineDef::AddConst { base, .. } => base,
                };
                if self.doms.dominates(self.def_blocks[base], block) {
                    iv = self.tighten_affine(iv, def, |b| {
                        self.interval_under_in_depth(b, block, facts, ne_facts, depth - 1)
                    });
                }
            }
        }
        Some(iv)
    }

    fn tighten_affine(
        &self,
        iv: Iv,
        def: AffineDef,
        base_iv_fn: impl FnOnce(ValueId) -> Option<Iv>,
    ) -> Iv {
        let derived = match def {
            AffineDef::Scale { base, scale, bits } => {
                let max = width_max(bits);
                if scale == 0 {
                    Some(Iv::point(0))
                } else {
                    base_iv_fn(base).and_then(|b_iv| {
                        let hi = b_iv.hi().checked_mul(scale)?;
                        if hi <= max {
                            Iv::try_new(b_iv.lo().saturating_mul(scale), hi)
                        } else {
                            None
                        }
                    })
                }
            }
            AffineDef::AddConst { base, offset, bits } => {
                let max = width_max(bits);
                base_iv_fn(base).and_then(|b_iv| {
                    let hi = b_iv.hi().checked_add(offset)?;
                    if hi <= max {
                        Iv::try_new(b_iv.lo() + offset, hi)
                    } else {
                        None
                    }
                })
            }
        };
        match derived {
            Some(d) => Iv::try_new(iv.lo().max(d.lo()), iv.hi().min(d.hi())).unwrap_or(iv),
            None => iv,
        }
    }

    /// Interval of `v` refined by the facts that hold on entry to `block`.
    fn interval_in(&self, v: ValueId, block: RBlockId) -> Option<Iv> {
        self.interval_under_in(
            v,
            block,
            &self.entry_facts[block],
            &self.entry_ne_facts[block],
        )
    }

    /// The contribution of `arg` over an edge whose source block's terminator sees `facts`:
    /// the argument's interval, clamped by any fact bounding it from above (including stepped
    /// induction back-edges `base + k` and doubling back-edges `base << 1` where a fact bounds
    /// `base`). The clamp is also returned as the widening bound for the parameter it feeds.
    fn refine(
        &self,
        ctx: RangeInputs<'_>,
        block: RBlockId,
        arg: ValueId,
        facts: &[usize],
        ne_facts: &[usize],
    ) -> Option<(Iv, Option<u128>)> {
        let func = ctx.func;
        let table = ctx.table;
        let mut iv = self.interval_under_in(arg, block, facts, ne_facts)?;
        let mut cap: Option<u128> = None;
        for &index in facts {
            let fact = &self.facts[index];
            let Bound::Value(x) = fact.x else {
                continue;
            };
            if self.canon(x) != self.canon(arg) {
                continue;
            }
            let bound_hi = match fact.y {
                Bound::Value(y) => {
                    let Some(bound) = self.interval_at(y, block) else {
                        continue;
                    };
                    bound.hi()
                }
                Bound::Const(c) => c,
            };
            if fact.rel == Rel::Lt && bound_hi == 0 {
                continue;
            }
            let bound = match fact.rel {
                Rel::Le => bound_hi,
                Rel::Lt => bound_hi - 1,
            };
            cap = Some(cap.map_or(bound, |current| current.min(bound)));
        }
        // Stepped loop back-edge: `arg = base + k` where `facts` caps `base <= B`, so `arg <= B + k`.
        let stepped_add = match self.def_kind(func, self.canon(arg)) {
            Some(OpKind::Binary {
                op: BinaryOp::Add | BinaryOp::AddUnchecked,
                l,
                r,
                ty,
            }) => Some((*l, *r, *ty)),
            Some(OpKind::Intrinsic { name, args, .. })
                if self.mode.is_smi()
                    && args.len() == 2
                    && ctx
                        .interns
                        .and_then(|i| i.str(*name))
                        .is_some_and(|n| matches!(n, "wrapping_add" | "unchecked_add")) =>
            {
                Some((args[0], args[1], func.values[arg].ty))
            }
            _ => None,
        };
        if let Some((l, r, ty)) = stepped_add {
            if let Some((false, bits)) = table.int_info(ty) {
                let max = width_max(bits);
                let const_of = |side: ValueId| match self.def_kind(func, self.canon(side)) {
                    Some(OpKind::Const(ConstTree::Scalar { bits: v, bytes })) => {
                        Some(mask(*v, *bytes).min(max))
                    }
                    _ => None,
                };
                if let Some((base, k)) = match (const_of(l), const_of(r)) {
                    (None, Some(k)) => Some((l, k)),
                    (Some(k), None) => Some((r, k)),
                    _ => None,
                } {
                    let base_canon = self.canon(base);
                    let mut base_cap: Option<u128> = None;
                    for &index in facts {
                        let fact = &self.facts[index];
                        let Bound::Value(x) = fact.x else { continue };
                        if self.canon(x) != base_canon {
                            continue;
                        }
                        let bound_hi = match fact.y {
                            Bound::Value(y) => self.interval_at(y, block).map(Iv::hi),
                            Bound::Const(c) => Some(c),
                        };
                        let Some(bound_hi) = bound_hi else { continue };
                        if fact.rel == Rel::Lt && bound_hi == 0 {
                            continue;
                        }
                        let b = match fact.rel {
                            Rel::Le => bound_hi,
                            Rel::Lt => bound_hi - 1,
                        };
                        base_cap = Some(base_cap.map_or(b, |c| c.min(b)));
                    }
                    if let Some(b_hi) = base_cap {
                        if let Some(stepped_cap) = b_hi.checked_add(k).filter(|&s| s <= max) {
                            cap = Some(cap.map_or(stepped_cap, |c| c.min(stepped_cap)));
                        }
                    }
                    if let Some(base_iv) = self.interval_under_in(base, block, facts, ne_facts) {
                        if let Some(sum_hi) = base_iv.hi().checked_add(k).filter(|&s| s <= max) {
                            let sum_lo = base_iv.lo() + k;
                            iv = iv.intersect_upper_with_floor(sum_lo, sum_hi);
                        }
                    }
                }
            }
        }
        // Scaling loop back-edge: `arg = base << const_s` or `const_c * base` where `facts` caps
        // `base * scale <= max`.
        if let Some(AffineDef::Scale { base, scale, bits }) = self
            .affine_defs
            .get(&arg)
            .or_else(|| self.affine_defs.get(&self.canon(arg)))
            .copied()
        {
            if scale >= 1 {
                let max = width_max(bits);
                if let Some(base_iv) = self.interval_under_in(base, block, facts, ne_facts) {
                    if let Some(scaled_hi) = base_iv.hi().checked_mul(scale).filter(|&h| h <= max) {
                        let scaled_lo = base_iv.lo().saturating_mul(scale);
                        iv = iv.intersect_upper_with_floor(scaled_lo, scaled_hi);
                        cap = Some(cap.map_or(scaled_hi, |c| c.min(scaled_hi)));
                    }
                }
            }
        }
        if let Some(cap) = cap {
            iv = iv.clamp_hi(cap);
        }
        Some((iv, cap))
    }

    /// The interval an op's result takes from its operands; `None` when an operand is still
    /// unknown (bottom), so optimism survives until the fixpoint fills it in.
    fn transfer(
        &self,
        ctx: RangeInputs<'_>,
        block: RBlockId,
        result: ValueId,
        kind: &OpKind,
        bits: u32,
    ) -> Option<Iv> {
        let func = ctx.func;
        let table = ctx.table;
        let max = width_max(bits);
        let top = Some(Iv::full(max));
        // Exact constant or `1 << k` length attached during value numbering.
        match self.exact_len_origin(result) {
            Some(LenOrigin::Const(c)) => return Some(Iv::point(c.min(max))),
            Some(LenOrigin::OneShl { bits: shl_bits, .. }) => {
                let hi = if shl_bits >= 2 && shl_bits <= bits {
                    1u128 << (shl_bits - 1)
                } else {
                    max
                };
                return Iv::try_new(1, hi).or(top);
            }
            Some(LenOrigin::Dynamic(_)) | None => {}
        }
        match kind {
            OpKind::Const(ConstTree::Scalar { bits: value, bytes }) => {
                Some(Iv::point(mask(*value, *bytes).min(max)))
            }
            OpKind::Copy(v) | OpKind::Move(v) => match self.widths[*v] {
                Some(w) if w == bits => self.interval_in(*v, block),
                _ => top,
            },
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v,
                ..
            } => Some(self.metadata_interval(ctx, block, *v, bits)),
            OpKind::Binary { op, l, r, ty } => {
                if !matches!(table.int_info(*ty), Some((false, w)) if w == bits) {
                    return top;
                }
                self.transfer_unsigned_binary(func, table, block, *op, *l, *r, bits, max)
            }
            OpKind::Intrinsic { name, args, .. } => {
                let Some(iname) = ctx.interns.and_then(|i| i.str(*name)) else {
                    return top;
                };
                if matches!(iname, "wrapping_mul" | "unchecked_mul")
                    && args.len() == 2
                    && self.widths[args[0]] == Some(bits)
                    && self.widths[args[1]] == Some(bits)
                {
                    return self.transfer_unsigned_binary(
                        func,
                        table,
                        block,
                        BinaryOp::Mul,
                        args[0],
                        args[1],
                        bits,
                        max,
                    );
                }
                if !self.mode.is_smi() {
                    return top;
                }
                match iname {
                    "ctlz" | "ctlz_nonzero" | "cttz" | "cttz_nonzero" | "ctpop" => {
                        Some(Iv::full(128u128.min(max)))
                    }
                    "saturating_add" if args.len() == 2 => {
                        let (l_iv, r_iv) = (
                            self.interval_in(args[0], block)?,
                            self.interval_in(args[1], block)?,
                        );
                        Iv::try_new(
                            l_iv.lo().saturating_add(r_iv.lo()).min(max),
                            l_iv.hi().saturating_add(r_iv.hi()).min(max),
                        )
                    }
                    "saturating_sub" if args.len() == 2 => {
                        let (l_iv, r_iv) = (
                            self.interval_in(args[0], block)?,
                            self.interval_in(args[1], block)?,
                        );
                        Iv::try_new(
                            l_iv.lo().saturating_sub(r_iv.hi()),
                            l_iv.hi().saturating_sub(r_iv.lo()),
                        )
                    }
                    _ if args.len() == 2 => {
                        let mapped = match iname {
                            "wrapping_add" | "unchecked_add" => Some(BinaryOp::Add),
                            "wrapping_sub" | "unchecked_sub" => Some(BinaryOp::Sub),
                            "unchecked_div" | "exact_div" => Some(BinaryOp::Div),
                            "unchecked_rem" => Some(BinaryOp::Rem),
                            "disjoint_bitor" => Some(BinaryOp::BitOr),
                            "unchecked_shl" => Some(BinaryOp::Shl),
                            "unchecked_shr" => Some(BinaryOp::Shr),
                            _ => None,
                        };
                        match mapped {
                            Some(bin) if self.widths[args[0]] == Some(bits) => self
                                .transfer_unsigned_binary(
                                    func, table, block, bin, args[0], args[1], bits, max,
                                ),
                            _ => top,
                        }
                    }
                    _ => top,
                }
            }
            OpKind::Call { semantic, args, .. } if self.mode.is_smi() && bits >= 2 => {
                match semantic {
                    CallSemantic::Standard(
                        StandardOperation::StrLen
                        | StandardOperation::StringLen
                        | StandardOperation::NativeStrLen,
                    ) => Some(Iv::full(width_max(bits - 1))),
                    CallSemantic::Standard(StandardOperation::VecLen) if !args.is_empty() => {
                        let vec_ty = table
                            .pointee(func.values[args[0]].ty)
                            .unwrap_or(func.values[args[0]].ty);
                        self.vec_len_bound(table, vec_ty, bits).or(top)
                    }
                    _ => top,
                }
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } if self.mode.is_smi() && bits >= 2 => {
                let base_ty = func.values[*base].ty;
                if ctx
                    .interns
                    .is_some_and(|i| is_vec_len_field(table, i, base_ty, *field))
                {
                    self.vec_len_bound(table, base_ty, bits).or(top)
                } else {
                    top
                }
            }
            OpKind::Deref(ptr) => self
                .const_array_element_interval(func, ctx.arena_facts, *ptr, max)
                .or(top),
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v,
                from,
                ..
            } => {
                if self.mode.is_smi()
                    && matches!(
                        table.get(table.peeled(*from)).map(|d| &d.kind),
                        Some(TypeKind::Bool)
                    )
                {
                    return Some(Iv::full(1u128.min(max)));
                }
                match table.int_info(*from) {
                    Some((false, _)) => {
                        let iv = self.interval_in(*v, block)?;
                        if iv.hi() <= max {
                            Some(iv)
                        } else {
                            top
                        }
                    }
                    _ => top,
                }
            }
            _ => top,
        }
    }

    fn vec_len_bound(&self, table: &TypeTable, vec_ty: TypeId, bits: u32) -> Option<Iv> {
        let elem = global_vec_elem_ty(table, vec_ty)?;
        let desc = table.get(table.peeled(elem))?;
        if desc.layout.is_zst() {
            return None;
        }
        let es = desc.layout.size().unwrap_or(1).max(1);
        Some(Iv::full(width_max(bits - 1) / u128::from(es)))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared unsigned binary interval transfer for Binary ops and wrapping/unchecked intrinsics"
    )]
    fn transfer_unsigned_binary(
        &self,
        func: &Func,
        table: &TypeTable,
        block: RBlockId,
        op: BinaryOp,
        l: ValueId,
        r: ValueId,
        bits: u32,
        max: u128,
    ) -> Option<Iv> {
        let top = Some(Iv::full(max));
        // A mask bounds the result even while the other operand is still bottom: for
        // unsigned integers `x & m <= m`. This matters for shifts whose dynamic amount
        // the interval domain cannot model, followed by a constant array-index mask.
        if op == BinaryOp::BitAnd {
            return Some(bitand_transfer(
                self.interval_in(l, block),
                self.interval_in(r, block),
                max,
            ));
        }
        // Zero multiplier produces `0` even if the other operand is still bottom.
        if matches!(op, BinaryOp::Mul | BinaryOp::MulUnchecked) {
            let is_zero = |side: ValueId| {
                matches!(
                    self.def_kind(func, self.canon(side)),
                    Some(OpKind::Const(ConstTree::Scalar { bits: 0, .. }))
                )
            };
            if is_zero(l) || is_zero(r) {
                return Some(Iv::point(0));
            }
        }
        // Unsigned left shift:
        // - `1 << k` in Rust masks `k` modulo `bits`, so it is ALWAYS in `[1, 1 << (bits - 1)]`!
        // - `x << const_s` with `x.hi <= max >> s` is `[x.lo << s, x.hi << s]`.
        if matches!(op, BinaryOp::Shl | BinaryOp::ShlUnchecked) {
            let l_is_one = matches!(
                self.def_kind(func, self.canon(l)),
                Some(OpKind::Const(ConstTree::Scalar { bits: 1, .. }))
            );
            if let Some(OpKind::Const(ConstTree::Scalar {
                bits: shift_raw,
                bytes,
            })) = self.def_kind(func, self.canon(r))
            {
                let shift = (mask(*shift_raw, *bytes) as u32) & (bits - 1);
                let l_iv = self.interval_in(l, block)?;
                if l_iv.hi() <= (max >> shift) {
                    return Iv::try_new(l_iv.lo() << shift, l_iv.hi() << shift);
                }
            }
            if l_is_one && bits >= 2 {
                return Iv::try_new(1, 1u128 << (bits - 1));
            }
            return top;
        }
        // Unsigned right shift by a constant (even when the shift-amount operand is a
        // signed `i32` or narrower integer type that `widths` does not track).
        if matches!(op, BinaryOp::Shr | BinaryOp::ShrUnchecked) {
            if let Some(OpKind::Const(ConstTree::Scalar {
                bits: shift_raw,
                bytes,
            })) = self.def_kind(func, self.canon(r))
            {
                let shift = (mask(*shift_raw, *bytes) as u32) & (bits - 1);
                let l_iv = self.interval_in(l, block).unwrap_or_else(|| Iv::full(max));
                return Some(l_iv.shr(shift));
            }
            if self.mode.is_smi() && self.widths[r].is_none() {
                let l_iv = self.interval_in(l, block)?;
                return Some(Iv::full(l_iv.hi()));
            }
        }
        let (l_iv, r_iv) = (self.interval_in(l, block)?, self.interval_in(r, block)?);
        let mut out = binary_transfer(op, l_iv, r_iv, max);
        // Same-base non-wrapping cancellation for subtraction:
        // - `(base + c1) - (base + c2)` -> point `c1 - c2` when `c1 >= c2` and no step wraps.
        // - `(r + x) - r` -> `interval_in(x, block)` when `r + x` provably cannot wrap.
        if matches!(op, BinaryOp::Sub | BinaryOp::SubUnchecked) {
            let (l_base, l_off) = self.peel_dom(func, table, block, l);
            let (r_base, r_off) = self.peel_dom(func, table, block, r);
            if l_base == r_base {
                if let Some(diff) = l_off.checked_sub(r_off) {
                    if let Ok(u) = u128::try_from(diff) {
                        if u <= max {
                            return Some(Iv::point(u));
                        }
                    }
                }
            }
            if let Some(OpKind::Binary {
                op: BinaryOp::Add | BinaryOp::AddUnchecked,
                l: al,
                r: ar,
                ty: aty,
            }) = self.def_kind(func, l)
            {
                if table.int_info(*aty) == Some((false, bits)) {
                    if let (Some(al_iv), Some(ar_iv)) =
                        (self.interval_in(*al, block), self.interval_in(*ar, block))
                    {
                        if al_iv.hi().checked_add(ar_iv.hi()).is_some_and(|s| s <= max) {
                            let rc = self.canon(r);
                            if self.canon(*al) == rc {
                                return Some(ar_iv);
                            }
                            if self.canon(*ar) == rc {
                                return Some(al_iv);
                            }
                        }
                    }
                }
            }
        }
        // Relational non-underflowing subtraction under a dominating `r <= l` / `r < l` guard.
        if self.mode.is_smi()
            && matches!(op, BinaryOp::Sub | BinaryOp::SubUnchecked)
            && l_iv.lo() < r_iv.hi()
            && l_iv.hi() >= r_iv.lo()
        {
            let lc = self.canon(l);
            let rc = self.canon(r);
            for &fi in &self.entry_facts[block] {
                let fact = &self.facts[fi];
                if matches!(
                    (fact.x, fact.y),
                    (Bound::Value(vx), Bound::Value(vy))
                        if self.canon(vx) == rc && self.canon(vy) == lc
                ) {
                    let lo = if fact.rel == Rel::Lt && l_iv.hi() > r_iv.lo() {
                        1
                    } else {
                        0
                    };
                    let hi = l_iv.hi() - r_iv.lo();
                    if let Some(refined) = Iv::try_new(lo, hi) {
                        out = refined;
                    }
                    break;
                }
            }
        }
        // Even dividend modulo even constant `m >= 2` is always even, so `<= m - 2`.
        // Wrapping arithmetic modulo `2^bits` preserves parity (since `2^bits` is even).
        if op == BinaryOp::Rem
            && r_iv.lo() == r_iv.hi()
            && r_iv.lo() >= 2
            && (r_iv.lo() & 1) == 0
            && self.is_even_unsigned(func, table, l, 0)
        {
            out = out.clamp_hi(r_iv.lo() - 2);
        }
        Some(out)
    }

    /// Whether an unsigned integer value is provably even (low bit 0). Wrapping arithmetic modulo
    /// `2^bits` (`bits >= 1`) preserves parity, so no overflow precondition is required.
    fn is_even_unsigned(&self, func: &Func, table: &TypeTable, v: ValueId, depth: u8) -> bool {
        if depth >= 6 {
            return false;
        }
        let canon = self.canon(v);
        match self.def_kind(func, canon) {
            Some(OpKind::Const(ConstTree::Scalar { bits: val, bytes })) => {
                (mask(*val, *bytes) & 1) == 0
            }
            Some(OpKind::Copy(src) | OpKind::Move(src)) => {
                self.is_even_unsigned(func, table, *src, depth + 1)
            }
            Some(OpKind::Binary { op, l, r, ty }) if matches!(table.int_info(*ty), Some((false, bits)) if bits >= 1) =>
            {
                let bits = table.int_info(*ty).map_or(32, |(_, b)| b);
                match op {
                    BinaryOp::Add
                    | BinaryOp::AddUnchecked
                    | BinaryOp::Sub
                    | BinaryOp::SubUnchecked => {
                        self.is_even_unsigned(func, table, *l, depth + 1)
                            && self.is_even_unsigned(func, table, *r, depth + 1)
                    }
                    BinaryOp::Mul | BinaryOp::MulUnchecked => {
                        self.is_even_unsigned(func, table, *l, depth + 1)
                            || self.is_even_unsigned(func, table, *r, depth + 1)
                    }
                    BinaryOp::Shl | BinaryOp::ShlUnchecked => {
                        matches!(
                            self.def_kind(func, self.canon(*r)),
                            Some(OpKind::Const(ConstTree::Scalar { bits: s, bytes }))
                                if ((mask(*s, *bytes) as u32) & (bits - 1)) >= 1
                        )
                    }
                    BinaryOp::Rem => {
                        self.is_even_unsigned(func, table, *l, depth + 1)
                            && self.is_even_unsigned(func, table, *r, depth + 1)
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Computes `[min, max]` over all elements when `ptr` indexes a constant or immutable-static
    /// scalar array/slice.
    fn const_array_element_interval(
        &self,
        func: &Func,
        arena_facts: Option<&ProgramBoundsFacts>,
        ptr: ValueId,
        max: u128,
    ) -> Option<Iv> {
        let (root_val, path) = match self.def_kind(func, self.canon(ptr))? {
            OpKind::BorrowView {
                root: Root::Value(v),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(v),
                path,
                ..
            } => (*v, path),
            _ => return None,
        };
        let valid_path = matches!(
            path.as_slice(),
            [Proj::Index(_)] | [Proj::Deref, Proj::Index(_)]
        );
        if !valid_path {
            return None;
        }
        let OpKind::Const(root_tree) = self.def_kind(func, self.canon(root_val))? else {
            return None;
        };
        let mut tree: &ConstTree = root_tree;
        while let ConstTree::Reference(inner) = tree {
            tree = inner.as_ref();
        }
        // Immutable static unsigned scalar arrays/slices (e.g. `fflate::tables::CLIM`).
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
            if let Some(definition) = static_def {
                if let Some(&(lo, hi)) = af.static_array_bounds.get(definition) {
                    return Iv::try_new(lo.min(max), hi.min(max));
                }
            }
        }
        let items = match tree {
            ConstTree::Aggregate(items) | ConstTree::Slice(items) if !items.is_empty() => items,
            _ => return None,
        };
        let mut lo = u128::MAX;
        let mut hi = 0u128;
        for item in items {
            let ConstTree::Scalar { bits: val, bytes } = item else {
                return None;
            };
            let v = mask(*val, *bytes).min(max);
            lo = lo.min(v);
            hi = hi.max(v);
        }
        Iv::try_new(lo, hi)
    }

    /// The length bound of a pointer's metadata: a slice of elements of size `elem_size >= 1`,
    /// or `str`, cannot be longer than `isize::MAX / elem_size`, which certifies `+ k` and
    /// `* elem_size` arithmetic without overflow.
    fn metadata_bound(&self, func: &Func, table: &TypeTable, pointer: ValueId, bits: u32) -> Iv {
        let full = Iv::full(width_max(bits));
        let Some(pointee) = table.pointee(func.values[pointer].ty) else {
            return full;
        };
        let pointee = table.peeled(pointee);
        let elem_size: Option<u64> = match table.get(pointee).map(|descriptor| &descriptor.kind) {
            Some(TypeKind::Slice(element)) => {
                table.get(table.peeled(*element)).and_then(|descriptor| {
                    if descriptor.layout.is_zst() {
                        None
                    } else {
                        Some(descriptor.layout.size().unwrap_or(1).max(1))
                    }
                })
            }
            Some(TypeKind::Str) => Some(1),
            _ => None,
        };
        if let Some(es) = elem_size {
            if bits >= 2 {
                return Iv::full(width_max(bits - 1) / u128::from(es));
            }
        }
        full
    }

    /// Peels slice-length-preserving constructors and wrappers off `pointer`.
    ///
    /// Returns `Ok(len)` when a length-supplying op (`SliceView`, `Aggregate`,
    /// `Intrinsic("aggregate_raw_ptr")`, sysroot `slice_from_parts`, or a slice merge param whose
    /// incoming edges all supply the same length) is reached, or `Err(root)` with the innermost
    /// slice pointer value after peeling copies, whole-slice reborrows, carrier conversions,
    /// aggregate field extracts, lossless slice casts/transmutes, and sysroot `byte_slice_ref`.
    fn peel_slice_source(
        &self,
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
        pointer: ValueId,
        expected_bits: Option<u32>,
    ) -> Result<ValueId, ValueId> {
        self.peel_slice_source_at(func, table, interns, pointer, expected_bits, 0)
    }

    fn peel_slice_source_at(
        &self,
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
        pointer: ValueId,
        expected_bits: Option<u32>,
        depth: u8,
    ) -> Result<ValueId, ValueId> {
        let mut pointer = self.canon(pointer);
        for _ in 0..8 {
            let ptr_ty = func.values[pointer].ty;
            match self.def_kind(func, pointer) {
                Some(OpKind::SliceView { len, .. })
                    if is_slice_pointer(table, ptr_ty)
                        && expected_bits.is_none_or(|b| self.widths[*len] == Some(b))
                        && self.widths[*len].is_some() =>
                {
                    return Ok(self.canon(*len));
                }
                Some(OpKind::Aggregate { ty, fields, .. })
                    if fields.len() == 2
                        && is_slice_pointer(table, *ty)
                        && expected_bits.is_none_or(|b| self.widths[fields[1]] == Some(b))
                        && self.widths[fields[1]].is_some() =>
                {
                    return Ok(self.canon(fields[1]));
                }
                Some(OpKind::Intrinsic { name, args, .. })
                    if args.len() == 2
                        && is_slice_pointer(table, ptr_ty)
                        && expected_bits.is_none_or(|b| self.widths[args[1]] == Some(b))
                        && self.widths[args[1]].is_some()
                        && interns.is_some_and(|i| i.str(*name) == Some("aggregate_raw_ptr")) =>
                {
                    return Ok(self.canon(args[1]));
                }
                Some(OpKind::Intrinsic { name, args, .. })
                    if args.len() == 1
                        && interns.is_some_and(|i| {
                            matches!(i.str(*name), Some("transmute" | "transmute_unchecked"))
                        })
                        && same_slice_or_str_pointer(table, ptr_ty, func.values[args[0]].ty) =>
                {
                    pointer = self.canon(args[0]);
                }
                Some(OpKind::Call {
                    callee:
                        RCallee::Runtime {
                            member,
                            sysroot: true,
                        },
                    semantic: CallSemantic::RawParts,
                    args,
                    ..
                }) if args.len() == 2
                    && is_slice_pointer(table, ptr_ty)
                    && expected_bits.is_none_or(|b| self.widths[args[1]] == Some(b))
                    && self.widths[args[1]].is_some()
                    && interns.is_none_or(|i| i.str(*member) == Some("slice_from_parts")) =>
                {
                    return Ok(self.canon(args[1]));
                }
                Some(OpKind::Call {
                    callee:
                        RCallee::Runtime {
                            member,
                            sysroot: true,
                        },
                    semantic: CallSemantic::Ordinary | CallSemantic::RawParts,
                    args,
                    ..
                }) if args.len() == 1
                    && same_slice_pointer(table, ptr_ty, func.values[args[0]].ty)
                    && interns.is_none_or(|i| i.str(*member) == Some("byte_slice_ref")) =>
                {
                    pointer = self.canon(args[0]);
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
                    && is_slice_pointer(table, ptr_ty)
                    && is_slice_pointer(table, func.values[*source].ty) =>
                {
                    pointer = self.canon(*source);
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
                }) if same_slice_or_str_pointer(table, *to, *from) => {
                    pointer = self.canon(*source);
                }
                Some(OpKind::Field {
                    base,
                    variant,
                    field,
                }) if is_slice_pointer(table, ptr_ty) => {
                    let base_canon = self.canon(*base);
                    if let Some(OpKind::Aggregate {
                        variant: agg_v,
                        active_field: None,
                        fields,
                        ..
                    }) = self.def_kind(func, base_canon)
                    {
                        if variant.unwrap_or(0) == *agg_v
                            && !self.aggregate_base_is_mutated(func, base_canon)
                        {
                            if let Some(&fval) = fields.get(*field as usize) {
                                if same_slice_or_str_pointer(table, ptr_ty, func.values[fval].ty) {
                                    pointer = self.canon(fval);
                                    continue;
                                }
                            }
                        }
                    }
                    break;
                }
                Some(OpKind::Copy(source) | OpKind::Move(source)) => {
                    pointer = self.canon(*source);
                }
                None if depth < 2 && is_slice_pointer(table, ptr_ty) => {
                    if let Some((blk_id, pos)) = find_non_entry_param(func, pointer) {
                        if let Some(common_len) = self.peel_slice_param_len(
                            (func, table, interns),
                            (blk_id, pos, pointer),
                            expected_bits,
                            depth,
                        ) {
                            return Ok(common_len);
                        }
                    }
                    break;
                }
                _ => break,
            }
        }
        Err(pointer)
    }

    fn peel_slice_param_len(
        &self,
        (func, table, interns): (&Func, &TypeTable, Option<&Interns>),
        (blk_id, pos, param): (RBlockId, usize, ValueId),
        expected_bits: Option<u32>,
        depth: u8,
    ) -> Option<ValueId> {
        let preds = &self.preds[blk_id];
        if preds.is_empty() {
            return None;
        }
        let mut common: Option<ValueId> = None;
        for &pred in preds {
            for (target, args) in func.blocks[pred].term.edges() {
                if target != blk_id {
                    continue;
                }
                let &arg = args.get(pos)?;
                let arg_c = self.canon(arg);
                if arg_c == param {
                    continue;
                }
                let Ok(len) = self.peel_slice_source_at(
                    func,
                    table,
                    interns,
                    arg_c,
                    expected_bits,
                    depth + 1,
                ) else {
                    return None;
                };
                match common {
                    None => common = Some(len),
                    Some(prev) if prev == len => {}
                    Some(_) => return None,
                }
            }
        }
        common
    }

    /// The exact/bounded length exposed by a slice view or subslice.
    fn metadata_interval(
        &self,
        ctx: RangeInputs<'_>,
        block: RBlockId,
        pointer: ValueId,
        bits: u32,
    ) -> Iv {
        self.metadata_interval_at(ctx, block, pointer, bits, 0)
    }

    fn metadata_interval_at(
        &self,
        ctx: RangeInputs<'_>,
        block: RBlockId,
        pointer: ValueId,
        bits: u32,
        depth: u8,
    ) -> Iv {
        let func = ctx.func;
        let table = ctx.table;
        let interns = ctx.interns;
        let arena_facts = ctx.arena_facts;
        let max = width_max(bits);
        let mut pointer = self.canon(pointer);
        let mut trim = 0_u128;
        for _ in 0..8 {
            match self.len_origins.get(&pointer).copied() {
                Some(LenOrigin::Const(c)) => {
                    return Iv::point(c.saturating_sub(trim).min(max));
                }
                Some(LenOrigin::OneShl { bits: shl_bits, .. }) => {
                    let hi = if shl_bits >= 2 && shl_bits <= bits {
                        1u128 << (shl_bits - 1)
                    } else {
                        max
                    };
                    if let Some(iv) = Iv::try_new(1, hi) {
                        return iv.saturating_sub(trim);
                    }
                    return Iv::full(max).saturating_sub(trim);
                }
                Some(LenOrigin::Dynamic(_)) | None => {}
            }
            let ptr_ty = func.values[pointer].ty;
            match self.def_kind(func, pointer) {
                Some(OpKind::Const(ConstTree::StaticSlice { length, .. })) => {
                    return Iv::point(u128::from(*length).saturating_sub(trim).min(max));
                }
                Some(OpKind::Const(ConstTree::Slice(items))) => {
                    return Iv::point((items.len() as u128).saturating_sub(trim).min(max));
                }
                Some(OpKind::Const(ConstTree::Global {
                    target: GlobalReference::Static(stat),
                    offset: 0,
                })) => {
                    if let Some(&len) =
                        arena_facts.and_then(|af| af.static_array_lens.get(&stat.definition))
                    {
                        return Iv::point(len.saturating_sub(trim).min(max));
                    }
                }
                Some(OpKind::SliceView { len, .. })
                    if is_slice_pointer(table, ptr_ty) && self.widths[*len] == Some(bits) =>
                {
                    let Some(interval) = self.interval_at(*len, block) else {
                        return self.metadata_bound(func, table, pointer, bits);
                    };
                    return interval.saturating_sub(trim);
                }
                Some(OpKind::Aggregate { ty, fields, .. })
                    if fields.len() == 2
                        && is_slice_pointer(table, *ty)
                        && self.widths[fields[1]] == Some(bits) =>
                {
                    let Some(interval) = self.interval_at(fields[1], block) else {
                        return self.metadata_bound(func, table, pointer, bits);
                    };
                    return interval.saturating_sub(trim);
                }
                Some(OpKind::Intrinsic { name, args, .. })
                    if args.len() == 2
                        && is_slice_pointer(table, ptr_ty)
                        && self.widths[args[1]] == Some(bits)
                        && interns.is_some_and(|i| i.str(*name) == Some("aggregate_raw_ptr")) =>
                {
                    let Some(interval) = self.interval_at(args[1], block) else {
                        return self.metadata_bound(func, table, pointer, bits);
                    };
                    return interval.saturating_sub(trim);
                }
                Some(OpKind::Intrinsic { name, args, .. })
                    if args.len() == 1
                        && interns.is_some_and(|i| {
                            matches!(i.str(*name), Some("transmute" | "transmute_unchecked"))
                        })
                        && same_slice_or_str_pointer(table, ptr_ty, func.values[args[0]].ty) =>
                {
                    pointer = self.canon(args[0]);
                }
                Some(OpKind::Call {
                    callee:
                        RCallee::Runtime {
                            member,
                            sysroot: true,
                        },
                    semantic: CallSemantic::RawParts,
                    args,
                    ..
                }) if args.len() == 2
                    && is_slice_pointer(table, ptr_ty)
                    && self.widths[args[1]] == Some(bits)
                    && interns.is_none_or(|i| i.str(*member) == Some("slice_from_parts")) =>
                {
                    let Some(interval) = self.interval_at(args[1], block) else {
                        return self.metadata_bound(func, table, pointer, bits);
                    };
                    return interval.saturating_sub(trim);
                }
                Some(OpKind::Call {
                    callee:
                        RCallee::Runtime {
                            member,
                            sysroot: true,
                        },
                    semantic: CallSemantic::Ordinary | CallSemantic::RawParts,
                    args,
                    ..
                }) if args.len() == 1
                    && same_slice_pointer(table, ptr_ty, func.values[args[0]].ty)
                    && interns.is_none_or(|i| i.str(*member) == Some("byte_slice_ref")) =>
                {
                    pointer = self.canon(args[0]);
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
                ) => match path.as_slice() {
                    [Proj::Deref] => pointer = self.canon(*source),
                    [Proj::Deref, Proj::Subslice {
                        from,
                        to,
                        from_end: false,
                    }] => {
                        return Iv::point(u128::from(to.saturating_sub(*from)).min(max));
                    }
                    [Proj::Deref, Proj::Subslice {
                        from,
                        to,
                        from_end: true,
                    }] => {
                        let Some(next) = trim.checked_add(u128::from(*from) + u128::from(*to))
                        else {
                            return Iv::full(max);
                        };
                        trim = next;
                        pointer = self.canon(*source);
                    }
                    _ => break,
                },
                Some(OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    from,
                    to,
                    ..
                }) if is_slice_pointer(table, *to) => {
                    if let Some(arr_len) = array_pointer_length(table, *from) {
                        return Iv::point(u128::from(arr_len).saturating_sub(trim).min(max));
                    }
                    if same_slice_or_str_pointer(table, *to, *from) {
                        if let Some(OpKind::Cast { v: source, .. }) = self.def_kind(func, pointer) {
                            pointer = self.canon(*source);
                            continue;
                        }
                    }
                    break;
                }
                Some(OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::Transmute,
                    v: source,
                    from,
                    to,
                }) if same_slice_or_str_pointer(table, *to, *from) => {
                    pointer = self.canon(*source);
                }
                Some(OpKind::Field {
                    base,
                    variant,
                    field,
                }) if is_slice_pointer(table, ptr_ty) => {
                    let base_canon = self.canon(*base);
                    if let Some(OpKind::Aggregate {
                        variant: agg_v,
                        active_field: None,
                        fields,
                        ..
                    }) = self.def_kind(func, base_canon)
                    {
                        if variant.unwrap_or(0) == *agg_v
                            && !self.aggregate_base_is_mutated(func, base_canon)
                        {
                            if let Some(&fval) = fields.get(*field as usize) {
                                if same_slice_or_str_pointer(table, ptr_ty, func.values[fval].ty) {
                                    pointer = self.canon(fval);
                                    continue;
                                }
                            }
                        }
                    }
                    break;
                }
                Some(OpKind::Copy(source) | OpKind::Move(source)) => {
                    pointer = self.canon(*source);
                }
                None if depth < 2 && is_slice_pointer(table, ptr_ty) => {
                    if let Some(iv) =
                        self.metadata_param_interval(ctx, block, pointer, bits, trim, depth)
                    {
                        return iv;
                    }
                    break;
                }
                _ => break,
            }
        }
        self.metadata_bound(func, table, pointer, bits)
            .saturating_sub(trim)
    }

    /// True if `base_canon` (an `Aggregate` SSA value) is mutated anywhere in `func` via
    /// `SetField`, mutable `BorrowView`, or `RawView` (so `Field` cannot soundly peel back to the
    /// initial `Aggregate` operand).
    fn aggregate_base_is_mutated(&self, func: &Func, base_canon: ValueId) -> bool {
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::SetField { base, .. } if self.canon(*base) == base_canon => {
                        return true;
                    }
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        mutable: true,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(v),
                        ..
                    } if self.canon(*v) == base_canon => {
                        return true;
                    }
                    _ => {}
                }
            }
        }
        false
    }

    /// Joins slice-length intervals across incoming edges of an acyclic non-entry block param.
    fn metadata_param_interval(
        &self,
        ctx: RangeInputs<'_>,
        _block: RBlockId,
        pointer: ValueId,
        bits: u32,
        trim: u128,
        depth: u8,
    ) -> Option<Iv> {
        let (blk_id, pos) = find_non_entry_param(ctx.func, pointer)?;
        let preds = &self.preds[blk_id];
        if preds.is_empty() || preds.iter().any(|&p| self.doms.dominates(blk_id, p)) {
            return None;
        }
        let mut joined: Option<Iv> = None;
        for &pred in preds {
            for (target, args) in ctx.func.blocks[pred].term.edges() {
                if target != blk_id {
                    continue;
                }
                let &arg = args.get(pos)?;
                let iv = self.metadata_interval_at(ctx, pred, arg, bits, depth + 1);
                joined = Some(match joined {
                    None => iv,
                    Some(prev) => prev.join(iv),
                });
            }
        }
        Some(joined?.saturating_sub(trim))
    }

    /// Peels a chain of `+ constant` / `- constant` off `v` where the intervals at `block` certify
    /// no step can wrap: the result is `(base, offset)` with `v == base + offset` as mathematical
    /// integers.
    fn peel(&self, func: &Func, table: &TypeTable, block: RBlockId, v: ValueId) -> (ValueId, i128) {
        let mut at = self.canon(v);
        let mut offset = 0i128;
        for _ in 0..8 {
            let Some(OpKind::Binary { op, l, r, ty }) = self.def_kind(func, at) else {
                break;
            };
            let Some((false, bits)) = table.int_info(*ty) else {
                break;
            };
            let max = width_max(bits);
            let constant = |side: ValueId| match self.def_kind(func, self.canon(side)) {
                Some(OpKind::Const(ConstTree::Scalar { bits: value, bytes })) => {
                    Some(mask(*value, *bytes).min(max))
                }
                _ => None,
            };
            match op {
                BinaryOp::Add | BinaryOp::AddUnchecked => {
                    let (base, k) = match (constant(*l), constant(*r)) {
                        (None, Some(k)) => (*l, k),
                        (Some(k), None) => (*r, k),
                        _ => break,
                    };
                    let Some(iv) = self.interval_in(self.canon(base), block) else {
                        break;
                    };
                    let Some(sum) = iv.hi().checked_add(k) else {
                        break;
                    };
                    if sum > max {
                        break;
                    }
                    let Ok(k_i) = i128::try_from(k) else { break };
                    let Some(total) = offset.checked_add(k_i) else {
                        break;
                    };
                    offset = total;
                    at = self.canon(base);
                }
                BinaryOp::Sub | BinaryOp::SubUnchecked => {
                    let Some(k) = constant(*r) else { break };
                    if constant(*l).is_some() {
                        break;
                    }
                    let Some(iv) = self.interval_in(self.canon(*l), block) else {
                        break;
                    };
                    if iv.lo() < k {
                        break;
                    }
                    let Ok(k_i) = i128::try_from(k) else { break };
                    let Some(total) = offset.checked_sub(k_i) else {
                        break;
                    };
                    offset = total;
                    at = self.canon(*l);
                }
                _ => break,
            }
        }
        (at, offset)
    }

    /// Dominance-safe counterpart of [`Self::peel`] using explicit `facts` and `ne_facts` at
    /// `block`: only inspects values whose defining blocks dominate `block`, and peels `Copy`,
    /// `Move`, same-width unsigned `IntToInt`, and provably non-wrapping `+ k` / `- k` steps.
    fn peel_dom_under(
        &self,
        func: &Func,
        table: &TypeTable,
        block: RBlockId,
        v: ValueId,
        facts: &[usize],
        ne_facts: &[usize],
    ) -> (ValueId, i128) {
        let mut at = v;
        let mut offset = 0i128;
        for _ in 0..8 {
            if self.defs[at].is_none() {
                let c = self.canon(at);
                if c != at && self.doms.dominates(self.def_blocks[c], block) {
                    at = c;
                }
            }
            let Some(kind) = self.def_kind(func, at) else {
                break;
            };
            match kind {
                OpKind::Copy(src) | OpKind::Move(src) => {
                    at = *src;
                }
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v: src,
                    from,
                    to,
                } if matches!(
                    (table.int_info(*from), table.int_info(*to)),
                    (Some((false, fb)), Some((false, tb))) if fb == tb
                ) =>
                {
                    at = *src;
                }
                OpKind::Binary { op, l, r, ty } => {
                    let Some((false, bits)) = table.int_info(*ty) else {
                        break;
                    };
                    let max = width_max(bits);
                    let point_of = |side: ValueId| -> Option<u128> {
                        if let Some(OpKind::Const(ConstTree::Scalar { bits: value, bytes })) =
                            self.def_kind(func, self.canon(side))
                        {
                            return Some(mask(*value, *bytes).min(max));
                        }
                        self.interval_under_in(side, block, facts, ne_facts)
                            .and_then(|iv| (iv.lo() == iv.hi()).then_some(iv.lo()))
                    };
                    match op {
                        BinaryOp::Add | BinaryOp::AddUnchecked => {
                            let (base, k) = match (point_of(*l), point_of(*r)) {
                                (None, Some(k)) => (*l, k),
                                (Some(k), None) => (*r, k),
                                _ => break,
                            };
                            let Some(iv) = self.interval_under_in(base, block, facts, ne_facts)
                            else {
                                break;
                            };
                            let Some(sum) = iv.hi().checked_add(k) else {
                                break;
                            };
                            if sum > max {
                                break;
                            }
                            let Ok(k_i) = i128::try_from(k) else { break };
                            let Some(total) = offset.checked_add(k_i) else {
                                break;
                            };
                            offset = total;
                            at = base;
                        }
                        BinaryOp::Sub | BinaryOp::SubUnchecked => {
                            let Some(k) = point_of(*r) else { break };
                            if point_of(*l).is_some() {
                                break;
                            }
                            let Some(iv) = self.interval_under_in(*l, block, facts, ne_facts)
                            else {
                                break;
                            };
                            if iv.lo() < k {
                                break;
                            }
                            let Ok(k_i) = i128::try_from(k) else { break };
                            let Some(total) = offset.checked_sub(k_i) else {
                                break;
                            };
                            offset = total;
                            at = *l;
                        }
                        _ => break,
                    }
                }
                _ => break,
            }
        }
        (self.canon(at), offset)
    }

    fn peel_dom(
        &self,
        func: &Func,
        table: &TypeTable,
        block: RBlockId,
        v: ValueId,
    ) -> (ValueId, i128) {
        self.peel_dom_under(
            func,
            table,
            block,
            v,
            &self.entry_facts[block],
            &self.entry_ne_facts[block],
        )
    }

    /// Collects surviving fact and disequality indices holding just before `op_index` in `block`
    /// (`op_index == usize::MAX` collects all surviving facts holding at `block`'s terminator).
    fn active_facts_at(
        &self,
        block: RBlockId,
        op_index: usize,
        deleted: &BTreeSet<OpSite>,
    ) -> (Vec<usize>, Vec<usize>) {
        let active_facts: Vec<usize> = self.entry_facts[block]
            .iter()
            .copied()
            .filter(|&i| match self.facts[i].site {
                Site::Assert {
                    block: fb,
                    index: fi,
                    ..
                } => !deleted.contains(&OpSite {
                    block: fb,
                    index: fi,
                }),
                Site::Edge { .. } => true,
            })
            .chain(self.block_assert_facts[block].iter().copied().filter(|&i| {
                matches!(
                    self.facts[i].site,
                    Site::Assert { block: fb, index: fi, .. }
                        if fi < op_index && !deleted.contains(&OpSite { block: fb, index: fi })
                )
            }))
            .collect();
        let active_ne: Vec<usize> = self.entry_ne_facts[block]
            .iter()
            .copied()
            .filter(|&i| match self.ne_facts[i].site {
                Site::Assert {
                    block: fb,
                    index: fi,
                    ..
                } => !deleted.contains(&OpSite {
                    block: fb,
                    index: fi,
                }),
                Site::Edge { .. } => true,
            })
            .chain(
                self.block_assert_ne_facts[block]
                    .iter()
                    .copied()
                    .filter(|&i| {
                        matches!(
                            self.ne_facts[i].site,
                            Site::Assert { block: fb, index: fi, .. }
                                if fi < op_index && !deleted.contains(&OpSite { block: fb, index: fi })
                        )
                    }),
            )
            .collect();
        (active_facts, active_ne)
    }

    /// Evaluates an integer comparison `OpKind::Binary { op: Lt | Le | Gt | Ge | Eq | Ne, l, r, ty }`
    /// when proven operand intervals or non-wrapping same-base relations decide the outcome for
    /// every reachable runtime value.
    #[expect(
        clippy::too_many_arguments,
        reason = "evaluates one comparison op against both unsigned and optional signed interval analyses"
    )]
    fn interval_comparison(
        &self,
        func: &Func,
        table: &TypeTable,
        signed: Option<&SignedAnalysis>,
        block: RBlockId,
        op_index: usize,
        deleted: &BTreeSet<OpSite>,
        kind: &OpKind,
    ) -> Option<(bool, Option<Witness>)> {
        let &OpKind::Binary { op, l, r, ty } = kind else {
            return None;
        };
        let cmp_op = CmpOp::from_binary(op)?;
        let (is_signed, bits) = table.int_info(ty)?;
        // Operand signedness and bit-width must match the comparison type exactly.
        if table.int_info(func.values[l].ty) != Some((is_signed, bits))
            || table.int_info(func.values[r].ty) != Some((is_signed, bits))
        {
            return None;
        }
        if is_signed {
            let sa = signed?;
            return sa.interval_comparison(
                func, table, self, block, op_index, deleted, cmp_op, l, r, ty, bits,
            );
        }

        let (active_facts, active_ne) = self.active_facts_at(block, op_index, deleted);
        let l_iv = self.interval_under_in(l, block, &active_facts, &active_ne)?;
        let r_iv = self.interval_under_in(r, block, &active_facts, &active_ne)?;

        // 1. Direct interval comparison (all pairs `(x, y) in Iv(l) x Iv(r)` agree).
        if let Some(result) =
            eval_interval_cmp(cmp_op, (l_iv.lo(), l_iv.hi()), (r_iv.lo(), r_iv.hi()))
        {
            let witness = if l_iv.lo() == l_iv.hi() && r_iv.lo() == r_iv.hi() {
                IntBytes::from_bits(bits).map(|bytes| Witness::ConstFold {
                    op: cmp_op,
                    ty,
                    l: ScalarBits {
                        bits: l_iv.lo(),
                        bytes,
                    },
                    r: ScalarBits {
                        bits: r_iv.lo(),
                        bytes,
                    },
                    result,
                })
            } else {
                None
            };
            return Some((result, witness));
        }

        // 2. Disequality fact `v != c` against a singleton interval.
        if matches!(cmp_op, CmpOp::Eq | CmpOp::Ne) {
            let check_ne = |var: ValueId, pt: u128| {
                let vc = self.canon(var);
                active_ne
                    .iter()
                    .any(|&ni| self.canon(self.ne_facts[ni].v) == vc && self.ne_facts[ni].c == pt)
            };
            let proven_ne = (r_iv.lo() == r_iv.hi() && check_ne(l, r_iv.lo()))
                || (l_iv.lo() == l_iv.hi() && check_ne(r, l_iv.lo()));
            if proven_ne {
                return Some((cmp_op == CmpOp::Ne, None));
            }
        }

        // 3. Same-base non-wrapping offset peeling (e.g. `g = d + 8; g < d` -> `false`).
        let (l_base, l_off) = self.peel_dom_under(func, table, block, l, &active_facts, &active_ne);
        let (r_base, r_off) = self.peel_dom_under(func, table, block, r, &active_facts, &active_ne);
        if l_base == r_base {
            return Some((eval_cmp_ord(cmp_op, l_off.cmp(&r_off)), None));
        }

        // 4. Non-wrapping `(base + delta) op base` or `(base - delta) op base` (and symmetric).
        let max = width_max(bits);
        if let Some(res) = self.nonwrapping_rel_cmp(
            func,
            table,
            block,
            &active_facts,
            &active_ne,
            cmp_op,
            l,
            r,
            bits,
            max,
        ) {
            return Some((res, None));
        }
        let flipped = flip_cmp(cmp_op);
        if let Some(res) = self.nonwrapping_rel_cmp(
            func,
            table,
            block,
            &active_facts,
            &active_ne,
            flipped,
            r,
            l,
            bits,
            max,
        ) {
            return Some((res, None));
        }

        None
    }

    /// Checks whether `lhs` is a non-wrapping `rhs + delta` or non-underflowing `rhs - delta`
    /// whose `delta` interval decides `lhs cmp_op rhs`.
    #[expect(
        clippy::too_many_arguments,
        reason = "relational comparison helper sharing active facts and operand bounds"
    )]
    fn nonwrapping_rel_cmp(
        &self,
        func: &Func,
        table: &TypeTable,
        block: RBlockId,
        facts: &[usize],
        ne_facts: &[usize],
        cmp_op: CmpOp,
        lhs: ValueId,
        rhs: ValueId,
        bits: u32,
        max: u128,
    ) -> Option<bool> {
        let OpKind::Binary { op, l, r, ty } = self.def_kind(func, lhs)? else {
            return None;
        };
        if table.int_info(*ty) != Some((false, bits)) {
            return None;
        }
        let rc = self.canon(rhs);
        match op {
            BinaryOp::Add | BinaryOp::AddUnchecked => {
                let (a_iv, b_iv) = (
                    self.interval_under_in(*l, block, facts, ne_facts)?,
                    self.interval_under_in(*r, block, facts, ne_facts)?,
                );
                if a_iv.hi().checked_add(b_iv.hi()).is_none_or(|s| s > max) {
                    return None;
                }
                let delta = if self.canon(*l) == rc {
                    b_iv
                } else if self.canon(*r) == rc {
                    a_iv
                } else {
                    return None;
                };
                // `(rhs + delta) op rhs` <=> `delta op 0`.
                eval_interval_cmp(cmp_op, (delta.lo(), delta.hi()), (0, 0))
            }
            BinaryOp::Sub | BinaryOp::SubUnchecked => {
                if self.canon(*l) != rc {
                    return None;
                }
                let (a_iv, b_iv) = (
                    self.interval_under_in(*l, block, facts, ne_facts)?,
                    self.interval_under_in(*r, block, facts, ne_facts)?,
                );
                if a_iv.lo() < b_iv.hi() {
                    return None;
                }
                // `(rhs - delta) op rhs` <=> `0 op delta`.
                eval_interval_cmp(cmp_op, (0, 0), (b_iv.lo(), b_iv.hi()))
            }
            _ => None,
        }
    }

    /// Tries to fold an `RTerm::Switch` whose scrutinee is a folded boolean comparison or has a
    /// proven interval selecting a unique target arm (including proving all cases out of range).
    #[expect(
        clippy::too_many_arguments,
        reason = "evaluates one Switch terminator against folded bools and unsigned/signed intervals"
    )]
    fn try_fold_switch(
        &self,
        func: &Func,
        table: &TypeTable,
        signed: Option<&SignedAnalysis>,
        block: RBlockId,
        deleted: &BTreeSet<OpSite>,
        folded_bools: &BTreeMap<ValueId, bool>,
        scrut: ValueId,
        scrut_ty: TypeId,
        cases: &[SwitchCase],
        default: &BlockTarget,
    ) -> Option<(BlockTarget, Witness, bool)> {
        let bytes = scrut_byte_width(table, scrut_ty)?;
        let raw_bytes = bytes.as_u8();
        let make_witness = |sample_bits: u128, taken: &BlockTarget| Witness::BranchFold {
            scrut: sample_bits,
            bytes,
            cases: cases
                .iter()
                .map(|case| (case.value, case.target.block))
                .collect(),
            default: default.block,
            taken: taken.block,
        };

        // 1. Folded boolean comparison (or `Not` thereof).
        if is_bool_ty(table, scrut_ty) {
            if let Some(b) = resolve_folded_bool(func, self, folded_bools, scrut) {
                let bits = u128::from(b);
                let masked = mask(bits, raw_bytes);
                let taken = cases
                    .iter()
                    .find(|case| mask(case.value, raw_bytes) == masked)
                    .map(|case| case.target.clone())
                    .unwrap_or_else(|| default.clone());
                let witness = make_witness(bits, &taken);
                return Some((taken, witness, true));
            }
        }

        // 2. Integer interval unique-target / out-of-range switch folding.
        let (is_signed, bits) = table.int_info(scrut_ty)?;
        if table.int_info(func.values[scrut].ty) != Some((is_signed, bits)) {
            return None;
        }
        if !is_signed {
            let (term_facts, term_ne_facts) = self.active_facts_at(block, usize::MAX, deleted);
            let iv = self.interval_under_in(scrut, block, &term_facts, &term_ne_facts)?;
            let (taken, sample_bits) =
                unique_unsigned_switch_target(iv, bits, raw_bytes, cases, default)?;
            let witness = make_witness(sample_bits, &taken);
            Some((taken, witness, false))
        } else {
            let sa = signed?;
            let siv = sa.interval_at_term(self, block, deleted, scrut)?;
            let (taken, sample_bits) =
                unique_signed_switch_target(siv, bits, raw_bytes, cases, default)?;
            let witness = make_witness(sample_bits, &taken);
            Some((taken, witness, false))
        }
    }

    /// Infers downward-monotone loop parameters: a loop header param `p` whose non-backedge
    /// incoming arguments all satisfy a dominating fact `arg < L` (or `arg <= L`) and whose
    /// backedge incoming arguments decrement `p` by a non-underflowing constant (`p - k` with
    /// `p >= k` at the backedge) maintains `p < L` (or `p <= L`) inside the loop!
    fn compute_downward_bounds(&mut self, func: &Func, table: &TypeTable) {
        let incoming = Cfg::incoming_edges(func);
        let term_facts: IndexVec<RBlockId, Vec<usize>> =
            IndexVec::from_fn(func.blocks.len(), |b| self.term_facts(b));
        let term_ne_facts: IndexVec<RBlockId, Vec<usize>> =
            IndexVec::from_fn(func.blocks.len(), |b| self.term_ne_facts(b));

        for &header in &self.doms.rpo {
            if header.0 == 0 {
                continue;
            }
            let h = header.0 as usize;
            if incoming[h].len() < 2 {
                continue;
            }
            for (pos, &param) in func.blocks[header].params.iter().enumerate() {
                let Some(bits) = self.widths[param] else {
                    continue;
                };
                let max = width_max(bits);
                let param_c = self.canon(param);
                let mut entry_args: Vec<(RBlockId, ValueId)> = Vec::new();
                let mut has_back = false;
                let mut back_ok = true;

                for (pred, args) in &incoming[h] {
                    let Some(&arg) = args.get(pos) else {
                        back_ok = false;
                        break;
                    };
                    let is_back = self.doms.dominates(header, *pred);
                    if !is_back {
                        entry_args.push((*pred, arg));
                        continue;
                    }
                    has_back = true;
                    let arg_c = self.canon(arg);
                    if arg_c == param_c {
                        continue;
                    }
                    // Backedge must be `param - k` with `param >= k` proven at `pred`!
                    let dec_ok = match self.def_kind(func, arg_c) {
                        Some(OpKind::Binary {
                            op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                            l,
                            r,
                            ty,
                        }) if matches!(table.int_info(*ty), Some((false, _)))
                            && self.canon(*l) == param_c =>
                        {
                            match self.def_kind(func, self.canon(*r)) {
                                Some(OpKind::Const(ConstTree::Scalar { bits: kb, bytes })) => {
                                    let k = mask(*kb, *bytes).min(max);
                                    k >= 1
                                        && self
                                            .interval_under(
                                                param,
                                                &term_facts[*pred],
                                                &term_ne_facts[*pred],
                                            )
                                            .is_some_and(|iv| iv.lo() >= k)
                                }
                                _ => false,
                            }
                        }
                        _ => false,
                    };
                    if !dec_ok {
                        back_ok = false;
                        break;
                    }
                }

                if !has_back || !back_ok || entry_args.is_empty() {
                    continue;
                }

                // Check if every entry edge shares a dominating upper bound `(len_canon, rel)`
                // (either via a dominating `Fact` on `entry_arg`, or `entry_arg == len_canon`!).
                let Some((first_pred, first_arg)) = entry_args.first().copied() else {
                    continue;
                };
                let first_c = self.canon(first_arg);
                // Candidate 1: `first_arg` is bounded by a dominating `Fact` at `first_pred`.
                for &fi in &term_facts[first_pred] {
                    let fact = &self.facts[fi];
                    let (Bound::Value(fx), Bound::Value(fy)) = (fact.x, fact.y) else {
                        continue;
                    };
                    if self.canon(fx) != first_c {
                        continue;
                    }
                    let fact_block = match fact.site {
                        Site::Edge { target, .. } => target,
                        Site::Assert { block, .. } => block,
                    };
                    if !self.doms.dominates(fact_block, header) {
                        continue;
                    }
                    let len_c = self.canon(fy);
                    let strict = fact.rel == Rel::Lt;
                    let all_match = entry_args.iter().skip(1).all(|&(ep, ea)| {
                        let eac = self.canon(ea);
                        eac == first_c
                            || term_facts[ep].iter().any(|&efi| {
                                let ef = &self.facts[efi];
                                matches!((ef.x, ef.y), (Bound::Value(x), Bound::Value(y))
                                    if self.canon(x) == eac
                                        && self.canon(y) == len_c
                                        && (!strict || ef.rel == Rel::Lt))
                            })
                    });
                    if all_match {
                        self.downward_bounds.push(DownwardBound {
                            param: param_c,
                            header,
                            len_canon: len_c,
                            origin: DownwardOrigin::EntryFact {
                                site: fact.site,
                                rel: fact.rel,
                            },
                        });
                    }
                }
                // Candidate 2: every entry edge passes the EXACT same canonical value `L` (e.g.
                // `let mut k = s; while k > 0 { k -= 1; a[k]; }`): then `param <= L` holds in
                // `header`, so in any `param >= 1` branch `param - 1 < L`!
                if entry_args.iter().all(|&(_, ea)| self.canon(ea) == first_c) {
                    self.downward_bounds.push(DownwardBound {
                        param: param_c,
                        header,
                        len_canon: first_c,
                        origin: DownwardOrigin::EntryEqualsLen,
                    });
                }
            }
        }
    }
}

/// Whether a call semantic cannot change any `Vec` length.
fn is_vec_len_preserving_call(semantic: &CallSemantic) -> bool {
    matches!(
        semantic,
        CallSemantic::Standard(
            StandardOperation::VecLen
                | StandardOperation::VecIsEmpty
                | StandardOperation::VecCapacity
                | StandardOperation::NativeVecCapacity
                | StandardOperation::VecAsSlice
                | StandardOperation::NativeVecAsSlice
                | StandardOperation::VecAsMutSlice
                | StandardOperation::NativeVecAsMutSlice
                | StandardOperation::VecIndex
                | StandardOperation::VecIndexMut
                | StandardOperation::VecIter
                | StandardOperation::VecIterMut
                | StandardOperation::VecClone
                | StandardOperation::VecDrop
                | StandardOperation::VecReserve
                | StandardOperation::VecReserveExact
                | StandardOperation::NativeVecReserve
                | StandardOperation::NativeVecReserveExact
                | StandardOperation::NativeVecTryReserve
                | StandardOperation::NativeVecTryReserveExact
                | StandardOperation::VecShrinkToFit
                | StandardOperation::NativeVecShrinkTo
                | StandardOperation::NativeVecTryShrinkTo
                | StandardOperation::SliceSwap
                | StandardOperation::SliceSort
                | StandardOperation::SliceSortCmp
        )
    )
}

/// Whether `ty` is a reference or raw pointer to a slice or `str`.
pub(super) fn is_slice_pointer(table: &TypeTable, ty: TypeId) -> bool {
    slice_pointee_element(table, ty).is_some()
}

fn slice_pointee_element(table: &TypeTable, ty: TypeId) -> Option<Option<TypeId>> {
    let pointee = table.pointee(ty)?;
    match table.get(table.peeled(pointee)).map(|d| &d.kind) {
        Some(TypeKind::Slice(element)) => Some(Some(*element)),
        Some(TypeKind::Str) => Some(None),
        _ => None,
    }
}

fn array_pointer_length(table: &TypeTable, ty: TypeId) -> Option<u64> {
    let pointee = table.pointee(ty)?;
    match table.get(table.peeled(pointee)).map(|d| &d.kind) {
        Some(TypeKind::Array { length, .. }) => Some(*length),
        _ => None,
    }
}

fn find_non_entry_param(func: &Func, value: ValueId) -> Option<(RBlockId, usize)> {
    func.blocks
        .iter_enumerated()
        .skip(1)
        .find_map(|(block_id, block)| {
            block
                .params
                .iter()
                .position(|&p| p == value)
                .map(|pos| (block_id, pos))
        })
}

fn same_slice_pointer(table: &TypeTable, a: TypeId, b: TypeId) -> bool {
    matches!(
        (slice_pointee_element(table, a), slice_pointee_element(table, b)),
        (Some(Some(ea)), Some(Some(eb))) if table.peeled(ea) == table.peeled(eb)
    )
}

fn same_slice_or_str_pointer(table: &TypeTable, a: TypeId, b: TypeId) -> bool {
    match (
        slice_pointee_element(table, a),
        slice_pointee_element(table, b),
    ) {
        (Some(Some(ea)), Some(Some(eb))) => table.peeled(ea) == table.peeled(eb),
        (Some(None), Some(None)) => true,
        (Some(None), Some(Some(elem))) | (Some(Some(elem)), Some(None)) => {
            table.int_info(table.peeled(elem)) == Some((false, 8))
        }
        _ => false,
    }
}

/// The interval of `l op r` at an unsigned type whose largest value is `max`; anything that
/// could wrap is the full range.
fn binary_transfer(op: BinaryOp, l: Iv, r: Iv, max: u128) -> Iv {
    let full = Iv::full(max);
    match op {
        BinaryOp::Add | BinaryOp::AddUnchecked => match l.hi().checked_add(r.hi()) {
            Some(hi) if hi <= max => Iv::try_new(l.lo() + r.lo(), hi).unwrap_or(full),
            _ => full,
        },
        BinaryOp::Sub | BinaryOp::SubUnchecked => {
            if l.lo() >= r.hi() {
                Iv::try_new(l.lo() - r.hi(), l.hi() - r.lo()).unwrap_or(full)
            } else {
                full
            }
        }
        BinaryOp::Mul | BinaryOp::MulUnchecked => match l.hi().checked_mul(r.hi()) {
            Some(hi) if hi <= max => Iv::try_new(l.lo().saturating_mul(r.lo()), hi).unwrap_or(full),
            _ => full,
        },
        BinaryOp::Div => {
            if r.lo() >= 1 {
                Iv::try_new(l.lo() / r.hi(), l.hi() / r.lo()).unwrap_or(full)
            } else {
                full
            }
        }
        BinaryOp::Rem => {
            if r.lo() >= 1 {
                Iv::full((r.hi() - 1).min(l.hi()))
            } else {
                full
            }
        }
        BinaryOp::BitAnd => Iv::full(l.hi().min(r.hi())),
        BinaryOp::BitOr | BinaryOp::BitXor => {
            let cover = l.hi().max(r.hi());
            Iv::full(if cover == 0 {
                0
            } else {
                u128::MAX >> cover.leading_zeros()
            })
        }
        BinaryOp::Shr | BinaryOp::ShrUnchecked => {
            if r.lo() == r.hi() && r.lo() < 128 {
                l.shr(r.lo() as u32)
            } else {
                Iv::full(l.hi())
            }
        }
        _ => full,
    }
}

fn bitand_transfer(left: Option<Iv>, right: Option<Iv>, max: u128) -> Iv {
    let left = left.unwrap_or_else(|| Iv::full(max));
    let right = right.unwrap_or_else(|| Iv::full(max));
    Iv::full(left.hi().min(right.hi()))
}

const fn flip_cmp(op: CmpOp) -> CmpOp {
    match op {
        CmpOp::Eq => CmpOp::Eq,
        CmpOp::Ne => CmpOp::Ne,
        CmpOp::Lt => CmpOp::Gt,
        CmpOp::Le => CmpOp::Ge,
        CmpOp::Gt => CmpOp::Lt,
        CmpOp::Ge => CmpOp::Le,
    }
}

/// Returns `(taken, sample_bits)` iff every unsigned value in `[iv.lo(), iv.hi()]` selects the
/// exact same [`BlockTarget`] (`block` and `args`) in `Switch(cases, default)`.
fn unique_unsigned_switch_target(
    iv: Iv,
    bits: u32,
    raw_bytes: u8,
    cases: &[SwitchCase],
    default: &BlockTarget,
) -> Option<(BlockTarget, u128)> {
    let lo = iv.lo();
    let hi = iv.hi();
    if lo == hi {
        let masked = mask_bits(mask(lo, raw_bytes), bits);
        let taken = cases
            .iter()
            .find(|case| mask_bits(mask(case.value, raw_bytes), bits) == masked)
            .map(|case| case.target.clone())
            .unwrap_or_else(|| default.clone());
        return Some((taken, masked));
    }
    let mut seen: BTreeSet<u128> = BTreeSet::new();
    let mut covered: u128 = 0;
    let mut unique: Option<&BlockTarget> = None;
    for case in cases {
        let val = mask_bits(mask(case.value, raw_bytes), bits);
        if !seen.insert(val) {
            continue;
        }
        if val >= lo && val <= hi {
            covered += 1;
            match unique {
                None => unique = Some(&case.target),
                Some(prev) if prev == &case.target => {}
                Some(_) => return None,
            }
        }
    }
    let default_reachable = (hi - lo) >= covered;
    if default_reachable {
        match unique {
            None => unique = Some(default),
            Some(prev) if prev == default => {}
            Some(_) => return None,
        }
    }
    let taken = unique?.clone();
    Some((taken, mask_bits(mask(lo, raw_bytes), bits)))
}

/// Returns `(taken, sample_bits)` iff every signed value in `[siv.lo(), siv.hi()]` selects the
/// exact same [`BlockTarget`] (`block` and `args`) in `Switch(cases, default)`.
fn unique_signed_switch_target(
    siv: SIv,
    bits: u32,
    raw_bytes: u8,
    cases: &[SwitchCase],
    default: &BlockTarget,
) -> Option<(BlockTarget, u128)> {
    let lo = siv.lo();
    let hi = siv.hi();
    if lo == hi {
        let sample = mask(lo as u128, raw_bytes);
        let taken = cases
            .iter()
            .find(|case| mask(case.value, raw_bytes) == sample)
            .map(|case| case.target.clone())
            .unwrap_or_else(|| default.clone());
        return Some((taken, sample));
    }
    let mut seen: BTreeSet<u128> = BTreeSet::new();
    let mut covered: u128 = 0;
    let mut unique: Option<&BlockTarget> = None;
    for case in cases {
        let raw = mask(case.value, raw_bytes);
        if !seen.insert(raw) {
            continue;
        }
        let sval = sign_extend(mask_bits(raw, bits), bits);
        if sval >= lo && sval <= hi {
            covered += 1;
            match unique {
                None => unique = Some(&case.target),
                Some(prev) if prev == &case.target => {}
                Some(_) => return None,
            }
        }
    }
    let default_reachable = hi.abs_diff(lo) >= covered;
    if default_reachable {
        match unique {
            None => unique = Some(default),
            Some(prev) if prev == default => {}
            Some(_) => return None,
        }
    }
    let taken = unique?.clone();
    Some((taken, mask(lo as u128, raw_bytes)))
}

/// One side of a signed comparison fact.
#[derive(Clone, Copy, Debug)]
enum SBound {
    Value(ValueId),
    Const(i128),
}

/// One known-true signed comparison `x rel y`.
#[derive(Clone, Copy, Debug)]
struct SFact {
    x: SBound,
    rel: Rel,
    y: SBound,
    site: Site,
}

/// One known-true signed disequality `v != c`.
#[derive(Clone, Copy, Debug)]
struct SNeFact {
    v: ValueId,
    c: i128,
    site: Site,
}

/// Lightweight signed integer interval analysis computed lazily only when a function contains
/// signed integer comparisons or signed integer switches.
struct SignedAnalysis {
    intervals: IndexVec<ValueId, Option<SIv>>,
    widths: IndexVec<ValueId, Option<u32>>,
    facts: Vec<SFact>,
    entry_facts: IndexVec<RBlockId, Vec<usize>>,
    block_assert_facts: IndexVec<RBlockId, Vec<usize>>,
    ne_facts: Vec<SNeFact>,
    entry_ne_facts: IndexVec<RBlockId, Vec<usize>>,
    block_assert_ne_facts: IndexVec<RBlockId, Vec<usize>>,
}

impl SignedAnalysis {
    fn of(
        func: &Func,
        table: &TypeTable,
        unsigned: &Analysis,
        excluded_asserts: &BTreeSet<OpSite>,
    ) -> Self {
        let n = func.values.len();
        let n_blocks = func.blocks.len();
        let widths: IndexVec<ValueId, Option<u32>> = func
            .values
            .iter()
            .map(|def| match table.int_info(def.ty) {
                Some((true, bits)) => Some(bits),
                _ => None,
            })
            .collect();
        let mut sa = Self {
            intervals: IndexVec::from_elem(None, n),
            widths,
            facts: Vec::new(),
            entry_facts: IndexVec::from_elem(Vec::new(), n_blocks),
            block_assert_facts: IndexVec::from_elem(Vec::new(), n_blocks),
            ne_facts: Vec::new(),
            entry_ne_facts: IndexVec::from_elem(Vec::new(), n_blocks),
            block_assert_ne_facts: IndexVec::from_elem(Vec::new(), n_blocks),
        };
        sa.collect_facts(func, table, unsigned, excluded_asserts);
        sa.scope_facts(unsigned);
        sa.compute_intervals(func, table, unsigned);
        sa
    }

    fn collect_facts(
        &mut self,
        func: &Func,
        table: &TypeTable,
        unsigned: &Analysis,
        excluded_asserts: &BTreeSet<OpSite>,
    ) {
        let mut facts = Vec::new();
        let mut ne_facts = Vec::new();
        let const_val = |v: ValueId| -> Option<i128> {
            let cv = unsigned.canon(v);
            let bits = self.widths[cv]?;
            match unsigned.def_kind(func, cv) {
                Some(OpKind::Const(ConstTree::Scalar { bits: raw, bytes })) => {
                    Some(sign_extend(mask_bits(mask(*raw, *bytes), bits), bits))
                }
                _ => None,
            }
        };
        let normalize = |cond: ValueId,
                         positive: bool,
                         site: Site,
                         facts: &mut Vec<SFact>,
                         ne_facts: &mut Vec<SNeFact>| {
            let Some(OpKind::Binary { op, l, r, ty }) =
                unsigned.def_kind(func, unsigned.canon(cond))
            else {
                return;
            };
            let Some((true, bits)) = table.int_info(*ty) else {
                return;
            };
            if table.int_info(func.values[*l].ty) != Some((true, bits))
                || table.int_info(func.values[*r].ty) != Some((true, bits))
            {
                return;
            }
            let mut push = |x: ValueId, rel: Rel, y: ValueId| {
                facts.push(SFact {
                    x: SBound::Value(x),
                    rel,
                    y: SBound::Value(y),
                    site,
                });
            };
            match (op, positive) {
                (BinaryOp::Lt, true) => push(*l, Rel::Lt, *r),
                (BinaryOp::Lt, false) => push(*r, Rel::Le, *l),
                (BinaryOp::Le, true) => push(*l, Rel::Le, *r),
                (BinaryOp::Le, false) => push(*r, Rel::Lt, *l),
                (BinaryOp::Gt, true) => push(*r, Rel::Lt, *l),
                (BinaryOp::Gt, false) => push(*l, Rel::Le, *r),
                (BinaryOp::Ge, true) => push(*r, Rel::Le, *l),
                (BinaryOp::Ge, false) => push(*l, Rel::Lt, *r),
                (BinaryOp::Eq, true) | (BinaryOp::Ne, false) => {
                    push(*l, Rel::Le, *r);
                    push(*r, Rel::Le, *l);
                }
                (BinaryOp::Ne, true) | (BinaryOp::Eq, false) => {
                    if let Some(c) = const_val(*r) {
                        ne_facts.push(SNeFact { v: *l, c, site });
                    } else if let Some(c) = const_val(*l) {
                        ne_facts.push(SNeFact { v: *r, c, site });
                    }
                }
                _ => {}
            }
        };

        for (block_id, block) in func.blocks.iter_enumerated() {
            for (index, op) in block.all_ops().enumerate() {
                if excluded_asserts.contains(&OpSite {
                    block: block_id,
                    index,
                }) {
                    continue;
                }
                if let OpKind::Assert { cond, expected, .. } = &op.kind {
                    normalize(
                        *cond,
                        *expected,
                        Site::Assert {
                            block: block_id,
                            index,
                            cond: *cond,
                        },
                        &mut facts,
                        &mut ne_facts,
                    );
                }
            }
        }

        for (block_id, _block) in func.blocks.iter_enumerated().skip(1) {
            let [pred] = unsigned.preds[block_id].as_slice() else {
                continue;
            };
            let RTerm::Switch {
                scrut,
                scrut_ty,
                cases,
                default,
            } = &func.blocks[*pred].term
            else {
                continue;
            };
            let mut entering: Vec<Option<u128>> = cases
                .iter()
                .filter(|case| case.target.block == block_id)
                .map(|case| Some(case.value))
                .collect();
            if default.block == block_id {
                entering.push(None);
            }
            let site = Site::Edge {
                target: block_id,
                cond: *scrut,
            };
            if let Some((true, bits)) = table.int_info(*scrut_ty) {
                if table.int_info(func.values[*scrut].ty) == Some((true, bits)) {
                    match entering.as_slice() {
                        [Some(c)] => {
                            let sval = sign_extend(mask_bits(*c, bits), bits);
                            facts.push(SFact {
                                x: SBound::Const(sval),
                                rel: Rel::Le,
                                y: SBound::Value(*scrut),
                                site,
                            });
                            facts.push(SFact {
                                x: SBound::Value(*scrut),
                                rel: Rel::Le,
                                y: SBound::Const(sval),
                                site,
                            });
                        }
                        [None] => {
                            for case in cases {
                                let sval = sign_extend(mask_bits(case.value, bits), bits);
                                ne_facts.push(SNeFact {
                                    v: *scrut,
                                    c: sval,
                                    site,
                                });
                            }
                        }
                        _ => {}
                    }
                }
            }
            if !is_bool_ty(table, *scrut_ty) {
                continue;
            }
            let positive = match entering.as_slice() {
                [Some(0)] => false,
                [Some(1)] => true,
                [None] if cases.iter().all(|case| case.value == 0) => true,
                _ => continue,
            };
            normalize(*scrut, positive, site, &mut facts, &mut ne_facts);
        }

        self.facts = facts;
        self.ne_facts = ne_facts;
    }

    fn scope_facts(&mut self, unsigned: &Analysis) {
        let n_blocks = self.entry_facts.len();
        let mut by_edge: IndexVec<RBlockId, Vec<usize>> = IndexVec::from_elem(Vec::new(), n_blocks);
        for (i, fact) in self.facts.iter().enumerate() {
            match fact.site {
                Site::Edge { target, .. } => by_edge[target].push(i),
                Site::Assert { block, .. } => self.block_assert_facts[block].push(i),
            }
        }
        let mut ne_by_edge: IndexVec<RBlockId, Vec<usize>> =
            IndexVec::from_elem(Vec::new(), n_blocks);
        for (i, fact) in self.ne_facts.iter().enumerate() {
            match fact.site {
                Site::Edge { target, .. } => ne_by_edge[target].push(i),
                Site::Assert { block, .. } => self.block_assert_ne_facts[block].push(i),
            }
        }
        for &block in &unsigned.doms.rpo {
            let mut list = match unsigned.doms.idom[block] {
                Some(idom) if idom != block => {
                    let mut inherited = Vec::with_capacity(
                        self.entry_facts[idom].len()
                            + self.block_assert_facts[idom].len()
                            + by_edge[block].len(),
                    );
                    inherited.extend_from_slice(&self.entry_facts[idom]);
                    inherited.extend_from_slice(&self.block_assert_facts[idom]);
                    inherited
                }
                _ => Vec::with_capacity(by_edge[block].len()),
            };
            list.extend_from_slice(&by_edge[block]);
            self.entry_facts[block] = list;

            let mut ne_list = match unsigned.doms.idom[block] {
                Some(idom) if idom != block => {
                    let mut inherited = Vec::with_capacity(
                        self.entry_ne_facts[idom].len()
                            + self.block_assert_ne_facts[idom].len()
                            + ne_by_edge[block].len(),
                    );
                    inherited.extend_from_slice(&self.entry_ne_facts[idom]);
                    inherited.extend_from_slice(&self.block_assert_ne_facts[idom]);
                    inherited
                }
                _ => Vec::with_capacity(ne_by_edge[block].len()),
            };
            ne_list.extend_from_slice(&ne_by_edge[block]);
            self.entry_ne_facts[block] = ne_list;
        }
    }

    fn active_facts_at(
        &self,
        block: RBlockId,
        op_index: usize,
        deleted: &BTreeSet<OpSite>,
    ) -> (Vec<usize>, Vec<usize>) {
        let active_facts: Vec<usize> = self.entry_facts[block]
            .iter()
            .copied()
            .filter(|&i| match self.facts[i].site {
                Site::Assert {
                    block: fb,
                    index: fi,
                    ..
                } => !deleted.contains(&OpSite {
                    block: fb,
                    index: fi,
                }),
                Site::Edge { .. } => true,
            })
            .chain(self.block_assert_facts[block].iter().copied().filter(|&i| {
                matches!(
                    self.facts[i].site,
                    Site::Assert { block: fb, index: fi, .. }
                        if fi < op_index && !deleted.contains(&OpSite { block: fb, index: fi })
                )
            }))
            .collect();
        let active_ne: Vec<usize> = self.entry_ne_facts[block]
            .iter()
            .copied()
            .filter(|&i| match self.ne_facts[i].site {
                Site::Assert {
                    block: fb,
                    index: fi,
                    ..
                } => !deleted.contains(&OpSite {
                    block: fb,
                    index: fi,
                }),
                Site::Edge { .. } => true,
            })
            .chain(
                self.block_assert_ne_facts[block]
                    .iter()
                    .copied()
                    .filter(|&i| {
                        matches!(
                            self.ne_facts[i].site,
                            Site::Assert { block: fb, index: fi, .. }
                                if fi < op_index && !deleted.contains(&OpSite { block: fb, index: fi })
                        )
                    }),
            )
            .collect();
        (active_facts, active_ne)
    }

    fn interval_at(&self, unsigned: &Analysis, v: ValueId, block: RBlockId) -> Option<SIv> {
        let c = unsigned.canon(v);
        if c != v && unsigned.doms.dominates(unsigned.def_blocks[c], block) {
            match (self.intervals[v], self.intervals[c]) {
                (Some(a), Some(b)) => {
                    SIv::try_new(a.lo().max(b.lo()), a.hi().min(b.hi())).or(Some(b))
                }
                (a, b) => b.or(a),
            }
        } else {
            self.intervals[v]
        }
    }

    fn interval_under_in(
        &self,
        unsigned: &Analysis,
        v: ValueId,
        block: RBlockId,
        facts: &[usize],
        ne_facts: &[usize],
    ) -> Option<SIv> {
        let mut iv = self.interval_at(unsigned, v, block)?;
        let canon = unsigned.canon(v);
        for &index in facts {
            let fact = &self.facts[index];
            if matches!(fact.x, SBound::Value(x) if unsigned.canon(x) == canon) {
                let bound_hi = match fact.y {
                    SBound::Value(y) => self.interval_at(unsigned, y, block).map(SIv::hi),
                    SBound::Const(c) => Some(c),
                };
                if let Some(bound_hi) = bound_hi {
                    let cap = match fact.rel {
                        Rel::Le => Some(bound_hi),
                        Rel::Lt => bound_hi.checked_sub(1),
                    };
                    if let Some(cap) = cap {
                        iv = iv.clamp_hi(cap);
                    }
                }
            }
            if matches!(fact.y, SBound::Value(y) if unsigned.canon(y) == canon) {
                let bound_lo = match fact.x {
                    SBound::Value(x) => self.interval_at(unsigned, x, block).map(SIv::lo),
                    SBound::Const(c) => Some(c),
                };
                if let Some(bound_lo) = bound_lo {
                    let floor = match fact.rel {
                        Rel::Le => Some(bound_lo),
                        Rel::Lt => bound_lo.checked_add(1),
                    };
                    if let Some(floor) = floor {
                        iv = iv.raise_lo(floor);
                    }
                }
            }
        }
        for _ in 0..4 {
            let mut tightened = false;
            for &ni in ne_facts {
                let nf = &self.ne_facts[ni];
                if unsigned.canon(nf.v) != canon {
                    continue;
                }
                let (next_iv, did_tighten) = iv.exclude_endpoint(nf.c);
                iv = next_iv;
                tightened |= did_tighten;
            }
            if !tightened {
                break;
            }
        }
        Some(iv)
    }

    fn interval_in(&self, unsigned: &Analysis, v: ValueId, block: RBlockId) -> Option<SIv> {
        self.interval_under_in(
            unsigned,
            v,
            block,
            &self.entry_facts[block],
            &self.entry_ne_facts[block],
        )
    }

    fn interval_at_term(
        &self,
        unsigned: &Analysis,
        block: RBlockId,
        deleted: &BTreeSet<OpSite>,
        v: ValueId,
    ) -> Option<SIv> {
        let (facts, ne_facts) = self.active_facts_at(block, usize::MAX, deleted);
        self.interval_under_in(unsigned, v, block, &facts, &ne_facts)
    }

    fn compute_intervals(&mut self, func: &Func, table: &TypeTable, unsigned: &Analysis) {
        const WIDEN: usize = 3;
        const CAP: usize = 24;

        for &param in &func.blocks[RBlockId(0)].params {
            if let Some(bits) = self.widths[param] {
                let (smin, smax) = signed_bounds(bits);
                self.intervals[param] = Some(SIv::full(smin, smax));
            }
        }
        let empty = BTreeSet::new();
        let term_facts: IndexVec<RBlockId, Vec<usize>> =
            IndexVec::from_fn(func.blocks.len(), |b| {
                self.active_facts_at(b, usize::MAX, &empty).0
            });
        let term_ne_facts: IndexVec<RBlockId, Vec<usize>> =
            IndexVec::from_fn(func.blocks.len(), |b| {
                self.active_facts_at(b, usize::MAX, &empty).1
            });

        let mut stable = false;
        for round in 0..CAP {
            let mut changed = false;

            let mut pending: BTreeMap<ValueId, SIv> = BTreeMap::new();
            for &block in &unsigned.doms.rpo {
                for (target, args) in func.blocks[block].term.edges() {
                    if target.0 == 0 {
                        continue;
                    }
                    let params = &func.blocks[target].params;
                    for (position, arg) in args.iter().enumerate() {
                        let Some(&param) = params.get(position) else {
                            continue;
                        };
                        if self.widths[param].is_none() {
                            continue;
                        }
                        let Some(contribution) = self.interval_under_in(
                            unsigned,
                            *arg,
                            block,
                            &term_facts[block],
                            &term_ne_facts[block],
                        ) else {
                            continue;
                        };
                        pending
                            .entry(param)
                            .and_modify(|iv| *iv = iv.join(contribution))
                            .or_insert(contribution);
                    }
                }
            }
            for (param, joined) in pending {
                let slot = &mut self.intervals[param];
                let mut next = match *slot {
                    Some(old) => old.join(joined),
                    None => joined,
                };
                if round >= WIDEN {
                    let bits = self.widths[param].expect("joined params are signed");
                    let (smin, smax) = signed_bounds(bits);
                    if slot.is_some_and(|old| old.hi() < next.hi()) {
                        next = next.widen_hi(smax);
                    }
                    if slot.is_some_and(|old| next.lo() < old.lo()) {
                        next = next.widen_lo(smin);
                    }
                }
                if *slot != Some(next) {
                    *slot = Some(next);
                    changed = true;
                }
            }

            for &block in &unsigned.doms.rpo {
                for op in func.blocks[block].all_ops() {
                    let Some(result) = op.result else {
                        continue;
                    };
                    let Some(bits) = self.widths[result] else {
                        continue;
                    };
                    let next = self.transfer(func, table, unsigned, block, &op.kind, bits);
                    let slot = &mut self.intervals[result];
                    if *slot != next {
                        *slot = next;
                        changed = true;
                    }
                }
            }

            if !changed {
                stable = true;
                break;
            }
        }

        if !stable {
            for block in func.blocks.iter().skip(1) {
                for &param in &block.params {
                    if let Some(bits) = self.widths[param] {
                        let (smin, smax) = signed_bounds(bits);
                        self.intervals[param] = Some(SIv::full(smin, smax));
                    }
                }
            }
            for &block in &unsigned.doms.rpo {
                for op in func.blocks[block].all_ops() {
                    let Some(result) = op.result else {
                        continue;
                    };
                    let Some(bits) = self.widths[result] else {
                        continue;
                    };
                    self.intervals[result] =
                        self.transfer(func, table, unsigned, block, &op.kind, bits);
                }
            }
        }
    }

    fn transfer(
        &self,
        func: &Func,
        table: &TypeTable,
        unsigned: &Analysis,
        block: RBlockId,
        kind: &OpKind,
        bits: u32,
    ) -> Option<SIv> {
        let (smin, smax) = signed_bounds(bits);
        let top = Some(SIv::full(smin, smax));
        match kind {
            OpKind::Const(ConstTree::Scalar { bits: raw, bytes }) => Some(SIv::point(sign_extend(
                mask_bits(mask(*raw, *bytes), bits),
                bits,
            ))),
            OpKind::Copy(v) | OpKind::Move(v) => match self.widths[*v] {
                Some(w) if w == bits => self.interval_in(unsigned, *v, block),
                _ => top,
            },
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v,
                from,
                ..
            } => {
                if is_bool_ty(table, *from) {
                    return SIv::try_new(0, 1.min(smax)).or(top);
                }
                match table.int_info(*from) {
                    Some((false, _)) => {
                        let uiv = unsigned.interval_in(*v, block)?;
                        let lo = i128::try_from(uiv.lo()).ok()?;
                        let hi = i128::try_from(uiv.hi()).ok()?;
                        if hi <= smax {
                            SIv::try_new(lo, hi).or(top)
                        } else {
                            top
                        }
                    }
                    Some((true, _)) => {
                        let siv = self.interval_in(unsigned, *v, block)?;
                        if siv.lo() >= smin && siv.hi() <= smax {
                            Some(siv)
                        } else {
                            top
                        }
                    }
                    None => top,
                }
            }
            OpKind::Binary { op, l, r, ty } => {
                if table.int_info(*ty) != Some((true, bits)) {
                    return top;
                }
                self.transfer_signed_binary(
                    func, table, unsigned, block, *op, *l, *r, bits, smin, smax,
                )
            }
            _ => top,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "signed binary interval transfer mirrors unsigned transfer_unsigned_binary"
    )]
    fn transfer_signed_binary(
        &self,
        func: &Func,
        table: &TypeTable,
        unsigned: &Analysis,
        block: RBlockId,
        op: BinaryOp,
        l: ValueId,
        r: ValueId,
        bits: u32,
        smin: i128,
        smax: i128,
    ) -> Option<SIv> {
        let top = Some(SIv::full(smin, smax));
        if op == BinaryOp::BitAnd {
            return Some(bitand_signed_transfer(
                self.interval_in(unsigned, l, block),
                self.interval_in(unsigned, r, block),
                smin,
                smax,
            ));
        }
        if matches!(op, BinaryOp::Shr | BinaryOp::ShrUnchecked) {
            if let Some(OpKind::Const(ConstTree::Scalar {
                bits: shift_raw,
                bytes,
            })) = unsigned.def_kind(func, unsigned.canon(r))
            {
                let shift = (mask(*shift_raw, *bytes) as u32) & (bits - 1);
                let l_iv = self
                    .interval_in(unsigned, l, block)
                    .unwrap_or_else(|| SIv::full(smin, smax));
                return SIv::try_new(l_iv.lo() >> shift, l_iv.hi() >> shift).or(top);
            }
            return top;
        }
        if matches!(op, BinaryOp::Shl | BinaryOp::ShlUnchecked) {
            if let Some(OpKind::Const(ConstTree::Scalar {
                bits: shift_raw,
                bytes,
            })) = unsigned.def_kind(func, unsigned.canon(r))
            {
                let shift = (mask(*shift_raw, *bytes) as u32) & (bits - 1);
                let l_iv = self.interval_in(unsigned, l, block)?;
                if shift == 0 {
                    return Some(l_iv);
                }
                if l_iv.lo() >= 0 && l_iv.hi() <= (smax >> shift) {
                    return SIv::try_new(l_iv.lo() << shift, l_iv.hi() << shift).or(top);
                }
            }
            return top;
        }
        let l_iv = self.interval_in(unsigned, l, block)?;
        let r_iv = self.interval_in(unsigned, r, block)?;
        if matches!(op, BinaryOp::Sub | BinaryOp::SubUnchecked) {
            let (l_base, l_off) = self.peel_signed_under(
                func,
                table,
                unsigned,
                block,
                l,
                &self.entry_facts[block],
                &self.entry_ne_facts[block],
            );
            let (r_base, r_off) = self.peel_signed_under(
                func,
                table,
                unsigned,
                block,
                r,
                &self.entry_facts[block],
                &self.entry_ne_facts[block],
            );
            if l_base == r_base {
                if let Some(diff) = l_off.checked_sub(r_off) {
                    if diff >= smin && diff <= smax {
                        return Some(SIv::point(diff));
                    }
                }
            }
        }
        Some(signed_binary_transfer(op, l_iv, r_iv, smin, smax))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "signed offset peeling shares analysis state and active block facts"
    )]
    fn peel_signed_under(
        &self,
        func: &Func,
        table: &TypeTable,
        unsigned: &Analysis,
        block: RBlockId,
        v: ValueId,
        facts: &[usize],
        ne_facts: &[usize],
    ) -> (ValueId, i128) {
        let mut at = v;
        let mut offset = 0i128;
        for _ in 0..8 {
            if unsigned.defs[at].is_none() {
                let c = unsigned.canon(at);
                if c != at && unsigned.doms.dominates(unsigned.def_blocks[c], block) {
                    at = c;
                }
            }
            let Some(kind) = unsigned.def_kind(func, at) else {
                break;
            };
            match kind {
                OpKind::Copy(src) | OpKind::Move(src) => {
                    at = *src;
                }
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v: src,
                    from,
                    to,
                } if matches!(
                    (table.int_info(*from), table.int_info(*to)),
                    (Some((true, fb)), Some((true, tb))) if fb == tb
                ) =>
                {
                    at = *src;
                }
                OpKind::Binary { op, l, r, ty } => {
                    let Some((true, bits)) = table.int_info(*ty) else {
                        break;
                    };
                    let (smin, smax) = signed_bounds(bits);
                    let point_of = |side: ValueId| -> Option<i128> {
                        if let Some(OpKind::Const(ConstTree::Scalar { bits: raw, bytes })) =
                            unsigned.def_kind(func, unsigned.canon(side))
                        {
                            return Some(sign_extend(mask_bits(mask(*raw, *bytes), bits), bits));
                        }
                        self.interval_under_in(unsigned, side, block, facts, ne_facts)
                            .and_then(|iv| (iv.lo() == iv.hi()).then_some(iv.lo()))
                    };
                    match op {
                        BinaryOp::Add | BinaryOp::AddUnchecked => {
                            let (base, k) = match (point_of(*l), point_of(*r)) {
                                (None, Some(k)) => (*l, k),
                                (Some(k), None) => (*r, k),
                                _ => break,
                            };
                            let Some(iv) =
                                self.interval_under_in(unsigned, base, block, facts, ne_facts)
                            else {
                                break;
                            };
                            let (Some(lo), Some(hi)) =
                                (iv.lo().checked_add(k), iv.hi().checked_add(k))
                            else {
                                break;
                            };
                            if lo < smin || hi > smax {
                                break;
                            }
                            let Some(total) = offset.checked_add(k) else {
                                break;
                            };
                            offset = total;
                            at = base;
                        }
                        BinaryOp::Sub | BinaryOp::SubUnchecked => {
                            let Some(k) = point_of(*r) else { break };
                            if point_of(*l).is_some() {
                                break;
                            }
                            let Some(iv) =
                                self.interval_under_in(unsigned, *l, block, facts, ne_facts)
                            else {
                                break;
                            };
                            let (Some(lo), Some(hi)) =
                                (iv.lo().checked_sub(k), iv.hi().checked_sub(k))
                            else {
                                break;
                            };
                            if lo < smin || hi > smax {
                                break;
                            }
                            let Some(total) = offset.checked_sub(k) else {
                                break;
                            };
                            offset = total;
                            at = *l;
                        }
                        _ => break,
                    }
                }
                _ => break,
            }
        }
        (unsigned.canon(at), offset)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "evaluates one signed integer comparison using proven signed intervals and peels"
    )]
    fn interval_comparison(
        &self,
        func: &Func,
        table: &TypeTable,
        unsigned: &Analysis,
        block: RBlockId,
        op_index: usize,
        deleted: &BTreeSet<OpSite>,
        cmp_op: CmpOp,
        l: ValueId,
        r: ValueId,
        ty: TypeId,
        bits: u32,
    ) -> Option<(bool, Option<Witness>)> {
        let (active_facts, active_ne) = self.active_facts_at(block, op_index, deleted);
        let l_iv = self.interval_under_in(unsigned, l, block, &active_facts, &active_ne)?;
        let r_iv = self.interval_under_in(unsigned, r, block, &active_facts, &active_ne)?;
        if let Some(result) =
            eval_interval_cmp(cmp_op, (l_iv.lo(), l_iv.hi()), (r_iv.lo(), r_iv.hi()))
        {
            let witness = if l_iv.lo() == l_iv.hi() && r_iv.lo() == r_iv.hi() {
                IntBytes::from_bits(bits).map(|bytes| Witness::ConstFold {
                    op: cmp_op,
                    ty,
                    l: ScalarBits {
                        bits: mask_bits(l_iv.lo() as u128, bits),
                        bytes,
                    },
                    r: ScalarBits {
                        bits: mask_bits(r_iv.lo() as u128, bits),
                        bytes,
                    },
                    result,
                })
            } else {
                None
            };
            return Some((result, witness));
        }
        if matches!(cmp_op, CmpOp::Eq | CmpOp::Ne) {
            let check_ne = |var: ValueId, pt: i128| {
                let vc = unsigned.canon(var);
                active_ne.iter().any(|&ni| {
                    unsigned.canon(self.ne_facts[ni].v) == vc && self.ne_facts[ni].c == pt
                })
            };
            let proven_ne = (r_iv.lo() == r_iv.hi() && check_ne(l, r_iv.lo()))
                || (l_iv.lo() == l_iv.hi() && check_ne(r, l_iv.lo()));
            if proven_ne {
                return Some((cmp_op == CmpOp::Ne, None));
            }
        }
        let (l_base, l_off) =
            self.peel_signed_under(func, table, unsigned, block, l, &active_facts, &active_ne);
        let (r_base, r_off) =
            self.peel_signed_under(func, table, unsigned, block, r, &active_facts, &active_ne);
        if l_base == r_base {
            return Some((eval_cmp_ord(cmp_op, l_off.cmp(&r_off)), None));
        }
        None
    }
}

fn bitand_signed_transfer(left: Option<SIv>, right: Option<SIv>, smin: i128, smax: i128) -> SIv {
    let full = SIv::full(smin, smax);
    match (left, right) {
        (Some(l), Some(r)) if l.lo() >= 0 && r.lo() >= 0 => {
            SIv::try_new(0, l.hi().min(r.hi())).unwrap_or(full)
        }
        (Some(l), _) if l.lo() >= 0 => SIv::try_new(0, l.hi()).unwrap_or(full),
        (_, Some(r)) if r.lo() >= 0 => SIv::try_new(0, r.hi()).unwrap_or(full),
        _ => full,
    }
}

fn signed_binary_transfer(op: BinaryOp, l: SIv, r: SIv, smin: i128, smax: i128) -> SIv {
    let full = SIv::full(smin, smax);
    let in_bounds = |lo: i128, hi: i128| {
        if lo >= smin && hi <= smax {
            SIv::try_new(lo, hi).unwrap_or(full)
        } else {
            full
        }
    };
    match op {
        BinaryOp::Add | BinaryOp::AddUnchecked => {
            match (l.lo().checked_add(r.lo()), l.hi().checked_add(r.hi())) {
                (Some(lo), Some(hi)) => in_bounds(lo, hi),
                _ => full,
            }
        }
        BinaryOp::Sub | BinaryOp::SubUnchecked => {
            match (l.lo().checked_sub(r.hi()), l.hi().checked_sub(r.lo())) {
                (Some(lo), Some(hi)) => in_bounds(lo, hi),
                _ => full,
            }
        }
        BinaryOp::Mul | BinaryOp::MulUnchecked => {
            let (Some(p0), Some(p1), Some(p2), Some(p3)) = (
                l.lo().checked_mul(r.lo()),
                l.lo().checked_mul(r.hi()),
                l.hi().checked_mul(r.lo()),
                l.hi().checked_mul(r.hi()),
            ) else {
                return full;
            };
            let lo = p0.min(p1).min(p2).min(p3);
            let hi = p0.max(p1).max(p2).max(p3);
            in_bounds(lo, hi)
        }
        BinaryOp::Div => {
            if r.lo() > 0 {
                let lo = if l.lo() >= 0 {
                    l.lo() / r.hi()
                } else {
                    l.lo() / r.lo()
                };
                let hi = if l.hi() >= 0 {
                    l.hi() / r.lo()
                } else {
                    l.hi() / r.hi()
                };
                in_bounds(lo, hi)
            } else {
                full
            }
        }
        BinaryOp::Rem => {
            if r.lo() > 0 {
                let bound = r.hi() - 1;
                let lo = if l.lo() >= 0 { 0 } else { l.lo().max(-bound) };
                let hi = if l.hi() <= 0 { 0 } else { l.hi().min(bound) };
                in_bounds(lo, hi)
            } else {
                full
            }
        }
        BinaryOp::BitAnd => bitand_signed_transfer(Some(l), Some(r), smin, smax),
        _ => full,
    }
}
