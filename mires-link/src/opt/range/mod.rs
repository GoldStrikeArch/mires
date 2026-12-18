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
//! [`Witness::BoundsRemoved`] evidence stays checkable against the final function.

mod arena_origins;
mod bounds;
mod facts;
mod gvn;
mod intervals;
mod iv;
mod local_vecs;
mod metadata;
mod signed;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::{BuildHasherDefault, Hasher};

use mires_object::index_vec::IndexVec;

use crate::analysis::arena::{ArenaHandle, ProgramBoundsFacts};
use crate::analysis::effects::Summaries as EffectsSummaries;
use crate::jir::interns::Interns;
use crate::jir::repr::{
    BlockTarget, CellId, Dominators, Func, NativeMapAction, OpKind, RAssertMessage, RBlockId,
    RTerm, SwitchCase, ValueId,
};
use crate::jir::semantic::{BinaryOp, CastKind, ConstTree, DefinitionId, ItemId, TypeId, UnaryOp};
use crate::jir::types::{IntRepr, TypeDescriptor, TypeKind};
use crate::jir::TypeTable;

#[derive(Default)]
pub(super) struct FastHasher(u64);

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        const K: u64 = 0x517c_c1b7_2722_0a95;
        let mut h = self.0;
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &chunk in chunks {
            h = (h.rotate_left(5) ^ u64::from_ne_bytes(chunk)).wrapping_mul(K);
        }
        for &b in rem {
            h = (h.rotate_left(5) ^ u64::from(b)).wrapping_mul(K);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_u128(&mut self, i: u128) {
        self.write_u64(i as u64);
        self.write_u64((i >> 64) as u64);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
}

pub(super) type FastBuildHasher = BuildHasherDefault<FastHasher>;
pub(super) type FastMap<K, V> = HashMap<K, V, FastBuildHasher>;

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
    ArenaIndexSource, BoundsFact, ChainStep, CmpOp, GuardSite, IntBytes, LocalVecRoot, MinBridge,
    SentinelGuard, SubOffset, SumBaseRel, Witness,
};
use gvn::LenOrigin;
use iv::{width_max, Iv};
use metadata::is_vec_len_preserving_call;
pub(super) use metadata::{is_slice_pointer, same_slice_or_str_pointer};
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
pub fn run(func: &mut Func, table: &TypeTable, witnesses: &mut Vec<Witness>) -> RangeStats {
    run_impl(func, table, None, None, None, witnesses, None)
}

/// Test helper running the pass with explicit [`ProgramBoundsFacts`].
#[cfg(test)]
pub fn run_with_facts(
    func: &mut Func,
    table: &TypeTable,
    arena_facts: &ProgramBoundsFacts,
    witnesses: &mut Vec<Witness>,
) -> RangeStats {
    run_impl(func, table, None, Some(arena_facts), None, witnesses, None)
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
    run_impl(
        func,
        table,
        Some(interns),
        arena_facts,
        None,
        witnesses,
        None,
    )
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
    run_impl(
        func,
        table,
        Some(interns),
        arena_facts,
        effects,
        witnesses,
        None,
    )
}

/// Runs the range pass, optionally recording eliminated `BoundsCheck` sites for post-witness
/// dynamic shadow check materialization (`MIRES_DYNAMIC_WITNESS=1`).
pub(crate) fn run_with_dynamic_witnesses(
    func: &mut Func,
    table: &TypeTable,
    interns: &Interns,
    arena_facts: Option<&ProgramBoundsFacts>,
    effects: Option<&EffectsSummaries>,
    witnesses: &mut Vec<Witness>,
    bce_shadows: Option<&mut Vec<BceShadowSite>>,
) -> RangeStats {
    run_impl(
        func,
        table,
        Some(interns),
        arena_facts,
        effects,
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
}

#[expect(
    clippy::too_many_lines,
    reason = "two-phase range driver: bounds-check proof, comparison/switch folding, and hash-capacity check elision"
)]
fn run_impl(
    func: &mut Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    arena_facts: Option<&ProgramBoundsFacts>,
    effects: Option<&EffectsSummaries>,
    witnesses: &mut Vec<Witness>,
    bce_shadows: Option<&mut Vec<BceShadowSite>>,
) -> RangeStats {
    let mut any_bounds_assert = false;
    let mut any_int_cmp = false;
    let mut any_int_switch = false;
    let mut any_native_map_with_cap = false;
    let mut has_signed_cmp_or_switch = false;
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Assert {
                    expected: true,
                    msg: RAssertMessage::BoundsCheck { .. },
                    ..
                } => any_bounds_assert = true,
                OpKind::NativeMap(m)
                    if m.meta.checks_hash_capacity
                        && matches!(m.action, NativeMapAction::WithCapacity { .. }) =>
                {
                    any_native_map_with_cap = true;
                }
                OpKind::Binary { op, ty, .. }
                    if (!any_int_cmp || !has_signed_cmp_or_switch)
                        && CmpOp::from_binary(*op).is_some() =>
                {
                    if let Some((signed, _)) = table.int_info(*ty) {
                        any_int_cmp = true;
                        has_signed_cmp_or_switch |= signed;
                    }
                }
                _ => {}
            }
        }
        if (!any_int_switch || !has_signed_cmp_or_switch)
            && matches!(block.term, RTerm::Switch { .. })
        {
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
    }
    if !any_bounds_assert && !any_int_cmp && !any_int_switch && !any_native_map_with_cap {
        return RangeStats::default();
    }
    let mut analysis = Analysis::of(
        func,
        table,
        interns,
        arena_facts,
        effects,
        any_bounds_assert,
    );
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
    let shadow_protected = (bce_shadows.is_some() || dynamic_witness::enabled())
        .then(|| dynamic_witness::collect_shadow_protected(func, interns));

    // Phase 2: Fold aligned-prefix comparisons, interval/peel-decided integer comparisons,
    // boolean `Not` over folded comparisons, and statically-decided `RTerm::Switch` terminators
    // using facts strictly from surviving (non-deleted) asserts and branch edges.
    let signed =
        has_signed_cmp_or_switch.then(|| SignedAnalysis::of(func, table, &analysis, &deleted));
    let mut folded_ops: Vec<(RBlockId, usize, bool)> = Vec::new();
    let mut op_witnesses: Vec<Witness> = Vec::new();
    let mut folded_bools: BTreeMap<ValueId, bool> = BTreeMap::new();
    let mut folded_switches: Vec<(RBlockId, BlockTarget, Witness, bool)> = Vec::new();
    let mut elided_hash_caps: Vec<(RBlockId, usize, ValueId, u128)> = Vec::new();

    for &block_id in &analysis.doms.rpo {
        let block = &func.blocks[block_id];
        if any_int_cmp {
            for (index, op) in block.plain_ops.iter().enumerate() {
                let Some(result) = op.result else {
                    continue;
                };
                let is_cmp = matches!(&op.kind, OpKind::Binary { op, .. } if CmpOp::from_binary(*op).is_some());
                let is_not = !is_cmp
                    && !folded_bools.is_empty()
                    && matches!(
                        &op.kind,
                        OpKind::Unary {
                            op: UnaryOp::Not,
                            ..
                        }
                    );
                if !is_cmp && !is_not {
                    continue;
                }
                if protected.is_value_protected(result, analysis.canon(result))
                    || (!deleted_only_assert_conds.is_empty()
                        && deleted_only_assert_conds.contains(&result))
                    || shadow_protected
                        .as_ref()
                        .is_some_and(|sp| sp.values.contains(&result))
                {
                    continue;
                }
                if is_cmp {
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
                        interns,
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
                    }
                } else if let OpKind::Unary {
                    op: UnaryOp::Not,
                    v,
                    ty,
                } = &op.kind
                {
                    if is_bool_ty(table, *ty) {
                        if let Some(inner) = resolve_folded_bool(func, &analysis, &folded_bools, *v)
                        {
                            let value = !inner;
                            folded_ops.push((block_id, index, value));
                            folded_bools.insert(result, value);
                        }
                    }
                }
            }
        }

        if any_native_map_with_cap {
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
                let (active_facts, active_ne) = analysis.active_facts_at(block_id, index, &deleted);
                let bound_hi = analysis
                    .interval_under_in(cap, block_id, &active_facts, &active_ne)
                    .map(Iv::hi)
                    .filter(|&hi| hi <= HASH_MAX_ITEMS_32)
                    .or_else(|| {
                        analysis
                            .container_len_upper_bound(func, table, interns, cap)
                            .filter(|&hi| hi <= HASH_MAX_ITEMS_32)
                    });
                if let Some(cap_hi) = bound_hi {
                    elided_hash_caps.push((block_id, index, cap, cap_hi));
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
            if (any_int_switch || !folded_bools.is_empty() || cases.is_empty())
                && !protected.switch_touches_guard(cases, default)
                && !shadow_protected
                    .as_ref()
                    .is_some_and(|sp| sp.blocks.contains(&block_id))
            {
                if let Some((taken, witness, from_folded_bool)) = analysis.try_fold_switch(
                    func,
                    table,
                    interns,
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

    for &(block, index, cap, cap_hi) in &elided_hash_caps {
        if let OpKind::NativeMap(m) = &mut func.blocks[block].plain_ops[index].kind {
            m.meta.checks_hash_capacity = false;
            if !m.meta.kind.is_tier1() {
                m.action = NativeMapAction::New;
            }
            witnesses.push(Witness::HashCapacityCheckElided { block, cap, cap_hi });
            stats.comparisons_folded += 1;
        }
    }

    if !deleted.is_empty() {
        witnesses.extend(verified_witnesses);
        apply_bounds_deletions(func, &deleted, bce_shadows);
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

    fn collect(witnesses: &[Witness], func: &Func, table: &TypeTable, analysis: &Analysis) -> Self {
        let mut info = Self {
            values: BTreeSet::new(),
            guard_blocks: BTreeSet::new(),
            blocks: BTreeSet::new(),
            downward_headers: BTreeSet::new(),
            dominance_pairs: Vec::new(),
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
    /// True for derived interval/relational facts (reverse-subtraction `a - k < C` bounds and
    /// `min(a, b)` merge-param bounds) that refine intervals and chains but must not be emitted
    /// directly as single-guard `BoundsFact::Dominating` witnesses.
    synthetic_interval_only: bool,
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
    /// Selects between soundness-critical bounds proofs and read-only Smi interval estimates.
    mode: RangeMode,
}

#[cfg(test)]
mod guard_tests {
    use super::*;
    use crate::jir::origin::{CallerLocation, OriginId};
    use crate::jir::repr::FuncBuilder;
    use crate::jir::semantic::{AbiSignature, InlineHint, Signature};
    use crate::jir::types::{IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm};
    use crate::opt::witness;

    const O: OriginId = OriginId(0);
    const U32: TypeId = TypeId(1);
    const I32: TypeId = TypeId(2);
    const BOOL: TypeId = TypeId(3);
    const U8: TypeId = TypeId(4);
    const SLICE_U8: TypeId = TypeId(5);
    const REF_SLICE_U8: TypeId = TypeId(6);

    fn base_js(id: TypeId) -> JsFacts {
        JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        }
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
            js.int = Some(IntFacts { signed, width });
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
        ref_js.pointer_form = Some(PointerForm::FatSlice);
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
            OpKind::Const(ConstTree::Scalar { bits: 5, bytes: 4 }),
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
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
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
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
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

        let mut witnesses = Vec::new();
        let stats = run(&mut func, &table, &mut witnesses);
        assert_eq!(
            stats.asserts_removed, 1,
            "downward-loop bounds check must be proved and removed"
        );
        assert!(
            witnesses.iter().any(|w| matches!(
                w,
                Witness::BoundsRemoved {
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
        witness::check_all(&witnesses, &func, &table)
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
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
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
