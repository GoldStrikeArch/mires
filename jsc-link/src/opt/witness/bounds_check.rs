//! Independent bounds-check and slice-cursor witness verification.
//!
//! Shares no analysis code with `opt/range` or `opt/slice_iter`: every `BoundsFact` and
//! `Witness::SliceCursorLoop` claim is independently re-derived from the surviving JIR-R
//! function, its `TypeTable`, and (when applicable) certified whole-program arena facts.

use std::collections::{BTreeMap, BTreeSet};

use crate::analysis::arena::{ArenaFieldKind, ArenaHandle, ProgramBoundsFacts, ReturnVecElemBound};
use crate::analysis::heap::{
    global_vec_elem_ty, is_direct_global_vec_ty, is_global_vec_ty, is_vec_len_field,
};
use crate::jir::interns::Interns;
use crate::jir::repr::{Carrier, CellId, Func, OpKind, Proj, RBlockId, RTerm, Root, ValueId};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, Callee, CastKind, ConstTree, DefinitionId, ItemId, StandardOperation,
    TypeId, UnaryOp,
};
use crate::jir::types::{NominalForm, TypeKind};
use crate::jir::TypeTable;

use super::super::cfg::{mask, mask_bits, Cfg};
use super::intervals::{effect_between_site, width_max, WBound, WRel, WitnessIntervals};
use super::{
    assert_len_matches_target, peel_transparent, same_one_shl_term, ArenaIndexSource, BoundsFact,
    BoundsSite, LocalVecRoot, SentinelGuard, SubOffset, WitnessCheckCx, WitnessError,
};

pub(super) fn check_bounds(
    cx: &WitnessCheckCx<'_>,
    table: &TypeTable,
    arena_facts: Option<&ProgramBoundsFacts>,
    site: BoundsSite,
    fact: &BoundsFact,
) -> Result<(), WitnessError> {
    let func = cx.func;
    if func.blocks.get(site.block).is_none() {
        return Err(WitnessError::MissingBlock(site.block));
    }
    if (site.index.0 as usize) >= func.values.len() || (site.length.0 as usize) >= func.values.len()
    {
        return Err(WitnessError::OperandsOutOfRange);
    }

    match fact {
        BoundsFact::Numeric {
            index_hi,
            length_lo,
        } => check_bounds_numeric(cx, table, site, *index_hi, *length_lo),
        BoundsFact::Dominating {
            block: fact_block,
            cond,
            offset_index,
            offset_fact,
            strict,
        } => check_bounds_dominating(
            cx,
            table,
            site,
            *fact_block,
            *cond,
            *offset_index,
            *offset_fact,
            *strict,
        ),
        BoundsFact::DownwardLoop {
            header,
            param,
            guard_block,
            guard_cond,
            sub_offset,
            strict,
        } => check_bounds_downward_loop(
            cx,
            table,
            site,
            *header,
            *param,
            *guard_block,
            *guard_cond,
            *sub_offset,
            *strict,
        ),
        BoundsFact::Bitmask {
            and_val,
            mask_val,
            len_val,
            nonzero_site,
        } => check_bounds_bitmask(
            cx,
            table,
            arena_facts,
            site,
            (*and_val, *mask_val, *len_val, *nonzero_site),
        ),
        BoundsFact::MonotoneArena {
            elem_def,
            sentinel,
            source,
        } => {
            check_bounds_monotone_arena(cx, table, arena_facts, site, *elem_def, *sentinel, *source)
        }
        BoundsFact::LocalBoundedVec {
            vec_root,
            load_val,
            sub_offset,
        } => check_bounds_local_bounded_vec(cx, table, site, *vec_root, *load_val, *sub_offset),
    }
}

/// Decodes `v` as an unsigned integer constant when it transparently peels to a direct
/// `OpKind::Const(ConstTree::Scalar { .. })` of an unsigned integer type.
fn const_unsigned_int(cx: &WitnessCheckCx<'_>, table: &TypeTable, v: ValueId) -> Option<u128> {
    let peeled = peel_transparent(cx, table, v);
    let (false, width) = table.int_info(table.peeled(cx.func.values.get(peeled)?.ty))? else {
        return None;
    };
    let OpKind::Const(ConstTree::Scalar { bits, bytes }) = cx.def_kind(peeled)? else {
        return None;
    };
    Some(mask_bits(mask(*bits, *bytes), width))
}

fn const_index_offset(func: &Func, intervals: &WitnessIntervals, v: ValueId) -> Option<u64> {
    let canon = intervals.canon(v);
    for blk in &func.blocks {
        for op in blk.all_ops() {
            if op.result == Some(canon) {
                return match &op.kind {
                    OpKind::Const(ConstTree::Scalar { bits, bytes }) => {
                        u64::try_from(mask(*bits, *bytes)).ok()
                    }
                    _ => None,
                };
            }
        }
    }
    None
}

/// Estimates the operation index inside `site.block` where the deleted bounds check stood.
///
/// Prefers the earliest `Lt(site.index, site.length)` op's successor or the first indexing use
/// (`BorrowView`/`RawView` with `Proj::Index` or `Proj::ConstantIndex`, or `VecIndex`/`VecIndexMut`)
/// in `site.block` so surviving asserts *after* the deleted check cannot retroactively justify it,
/// and effectful ops *after* the deleted check do not trigger false-positive intervening-effect failures.
fn estimate_site_pos(func: &Func, intervals: &WitnessIntervals, site: BoundsSite) -> Option<usize> {
    let blk = func.blocks.get(site.block)?;
    let const_idx = const_index_offset(func, intervals, site.index);

    let mut surviving_bounds_conds: BTreeSet<ValueId> = BTreeSet::new();
    for op in blk.all_ops() {
        if let OpKind::Assert {
            cond,
            expected: true,
            msg: rcgjs_object::jir::repr::RAssertMessage::BoundsCheck { .. },
            ..
        } = &op.kind
        {
            surviving_bounds_conds.insert(*cond);
        }
    }

    let mut orphan_exact_lt_after: Option<usize> = None;
    let mut orphan_lt_after: Option<usize> = None;
    let mut any_lt_after: Option<usize> = None;
    let mut index_use_at: Option<usize> = None;
    let mut def_after: usize = 0;

    for (pos, op) in blk.all_ops().enumerate() {
        if let Some(res) = op.result {
            if res == site.index || res == site.length {
                def_after = def_after.max(pos + 1);
            }
        }
        if let OpKind::Binary {
            op: BinaryOp::Lt,
            l,
            r,
            ..
        } = &op.kind
        {
            let exact_match = *l == site.index && *r == site.length;
            if exact_match
                || (intervals.same_term(*l, site.index) && intervals.same_term(*r, site.length))
            {
                let is_orphan = op
                    .result
                    .is_some_and(|res| !surviving_bounds_conds.contains(&res));
                if is_orphan {
                    if exact_match && orphan_exact_lt_after.is_none() {
                        orphan_exact_lt_after = Some(pos + 1);
                    }
                    if orphan_lt_after.is_none() {
                        orphan_lt_after = Some(pos + 1);
                    }
                }
                if any_lt_after.is_none() {
                    any_lt_after = Some(pos + 1);
                }
            }
        }
        if index_use_at.is_none() {
            let is_idx_use = match &op.kind {
                OpKind::BorrowView { path, .. } | OpKind::RawView { path, .. } => {
                    path.iter().any(|p| match p {
                        Proj::Index(v) => intervals.same_term(*v, site.index),
                        Proj::ConstantIndex {
                            offset,
                            from_end: false,
                            ..
                        } => const_idx == Some(*offset),
                        _ => false,
                    })
                }
                OpKind::Call {
                    semantic:
                        CallSemantic::Standard(
                            StandardOperation::VecIndex | StandardOperation::VecIndexMut,
                        ),
                    args,
                    ..
                } => args
                    .get(1)
                    .is_some_and(|&v| intervals.same_term(v, site.index)),
                _ => false,
            };
            if is_idx_use {
                index_use_at = Some(pos);
            }
        }
    }

    if let Some(pos) = orphan_exact_lt_after.or(orphan_lt_after).or(any_lt_after) {
        return Some(pos.max(def_after));
    }
    if let Some(pos) = index_use_at {
        return Some(pos.max(def_after));
    }
    None
}

/// When a same-block surviving `Assert(cond)` at `assert_pos` justifies a deleted `BoundsCheck`
/// that shared the same `cond` (no orphaned `Lt(index, length)` exists in `site.block`),
/// `estimate_site_pos` can fall back to `cond`'s own `Lt` (`<= assert_pos`) or an earlier array's
/// `Proj::Index(index)` before `assert_pos`. In that exact case, locate the deleted check at an
/// indexing use strictly after `assert_pos` only when no orphaned `Lt` and no unguarded indexing
/// use of `site.index` appears between `cond`'s definition and `assert_pos`.
fn same_block_shared_cond_site_pos(
    func: &Func,
    intervals: &WitnessIntervals,
    site: BoundsSite,
    cond: ValueId,
    assert_pos: usize,
) -> Option<usize> {
    let blk = func.blocks.get(site.block)?;
    let const_idx = const_index_offset(func, intervals, site.index);
    let mut surviving_bounds_conds: BTreeSet<ValueId> = BTreeSet::new();
    for op in blk.all_ops() {
        if let OpKind::Assert {
            cond: c,
            expected: true,
            msg: rcgjs_object::jir::repr::RAssertMessage::BoundsCheck { .. },
            ..
        } = &op.kind
        {
            surviving_bounds_conds.insert(*c);
        }
    }

    let mut cond_def_pos: Option<usize> = None;
    let mut after_uses: Vec<usize> = Vec::new();
    let mut def_after: usize = 0;

    for (pos, op) in blk.all_ops().enumerate() {
        if let Some(res) = op.result {
            if res == cond {
                cond_def_pos = Some(pos);
            }
            if res == site.index || res == site.length {
                def_after = def_after.max(pos + 1);
            }
        }
        if let OpKind::Binary {
            op: BinaryOp::Lt,
            l,
            r,
            ..
        } = &op.kind
        {
            let matches_pair = (*l == site.index && *r == site.length)
                || (intervals.same_term(*l, site.index) && intervals.same_term(*r, site.length));
            if matches_pair
                && op
                    .result
                    .is_some_and(|res| !surviving_bounds_conds.contains(&res))
            {
                // An orphaned `Lt` exists: `estimate_site_pos` already placed the deleted check
                // precisely at it, so do not override its position.
                return None;
            }
        }
        let is_idx_use = match &op.kind {
            OpKind::BorrowView { path, .. } | OpKind::RawView { path, .. } => {
                path.iter().any(|p| match p {
                    Proj::Index(v) => intervals.same_term(*v, site.index),
                    Proj::ConstantIndex {
                        offset,
                        from_end: false,
                        ..
                    } => const_idx == Some(*offset),
                    _ => false,
                })
            }
            OpKind::Call {
                semantic:
                    CallSemantic::Standard(StandardOperation::VecIndex | StandardOperation::VecIndexMut),
                args,
                ..
            } => args
                .get(1)
                .is_some_and(|&v| intervals.same_term(v, site.index)),
            _ => false,
        };
        if is_idx_use {
            if pos > assert_pos {
                after_uses.push(pos);
            } else if cond_def_pos.is_some_and(|def_p| pos > def_p) {
                // An indexing use appears between `cond`'s definition and the surviving `Assert`:
                // fail closed so a later assert cannot retroactively justify an earlier site.
                return None;
            }
        }
    }

    // Prefer the second indexing use after `assert_pos` (the first belongs to the surviving
    // guard), falling back to the first post-guard use if GVN/DCE merged the indexing op too.
    let chosen = after_uses
        .get(1)
        .copied()
        .or_else(|| after_uses.first().copied())?;
    let pos = chosen.max(def_after);
    (pos > assert_pos).then_some(pos)
}

fn check_bounds_numeric(
    cx: &WitnessCheckCx<'_>,
    table: &TypeTable,
    site: BoundsSite,
    index_hi: u128,
    length_lo: u128,
) -> Result<(), WitnessError> {
    if index_hi >= length_lo {
        return Err(WitnessError::NumericBoundInvalid {
            index_hi,
            length_lo,
        });
    }
    if let Some(const_idx) = const_unsigned_int(cx, table, site.index) {
        if const_idx > index_hi {
            return Err(WitnessError::NumericIndexConstExceedsBound {
                actual: const_idx,
                index_hi,
            });
        }
    }
    if let Some(const_len) = const_unsigned_int(cx, table, site.length) {
        if const_len < length_lo {
            return Err(WitnessError::NumericLengthConstBelowBound {
                actual: const_len,
                length_lo,
            });
        }
    }

    let intervals = cx.intervals();
    let site_pos = estimate_site_pos(cx.func, intervals, site);
    let Some(idx_iv) = intervals.interval_at_site(site.index, site.block, site_pos) else {
        return Err(WitnessError::NumericBoundUnproven {
            claimed_index_hi: index_hi,
            claimed_length_lo: length_lo,
            derived_index_hi: None,
            derived_length_lo: intervals
                .interval_at_site(site.length, site.block, site_pos)
                .map(|iv| iv.lo),
        });
    };
    let Some(len_iv) = intervals.interval_at_site(site.length, site.block, site_pos) else {
        return Err(WitnessError::NumericBoundUnproven {
            claimed_index_hi: index_hi,
            claimed_length_lo: length_lo,
            derived_index_hi: Some(idx_iv.hi),
            derived_length_lo: None,
        });
    };
    if idx_iv.hi <= index_hi && len_iv.lo >= length_lo {
        return Ok(());
    }
    // Same-block shared-`cond` fallback (mirroring `check_bounds_dominating`): when a constant
    // length causes `range::prove` to emit `BoundsFact::Numeric` for a second bounds check in
    // `site.block` that shared `cond = Lt(site.index, site.length)` with an earlier surviving
    // `Assert(cond)` in the same block, `estimate_site_pos` falls back to `cond`'s `Lt` before
    // the surviving assert. Re-locate strictly after the surviving assert only when
    // `same_block_shared_cond_site_pos` proves no orphaned `Lt` and no pre-assert indexing use.
    for (assert_pos, op) in cx.func.blocks[site.block].all_ops().enumerate() {
        let OpKind::Assert {
            cond,
            expected: true,
            msg: rcgjs_object::jir::repr::RAssertMessage::BoundsCheck { .. },
            ..
        } = &op.kind
        else {
            continue;
        };
        if site_pos.is_some_and(|p| assert_pos < p) {
            continue;
        }
        let cond_matches_site = matches!(
            cx.def_kind(intervals.canon(*cond)),
            Some(OpKind::Binary {
                op: BinaryOp::Lt,
                l,
                r,
                ..
            }) if intervals.same_term(*l, site.index) && intervals.same_term(*r, site.length)
        );
        if !cond_matches_site {
            continue;
        }
        if let Some(refined) =
            same_block_shared_cond_site_pos(cx.func, intervals, site, *cond, assert_pos)
        {
            if let (Some(r_idx), Some(r_len)) = (
                intervals.interval_at_site(site.index, site.block, Some(refined)),
                intervals.interval_at_site(site.length, site.block, Some(refined)),
            ) {
                if r_idx.hi <= index_hi && r_len.lo >= length_lo {
                    return Ok(());
                }
            }
        }
    }
    Err(WitnessError::NumericBoundUnproven {
        claimed_index_hi: index_hi,
        claimed_length_lo: length_lo,
        derived_index_hi: Some(idx_iv.hi),
        derived_length_lo: Some(len_iv.lo),
    })
}

#[allow(
    clippy::too_many_arguments,
    reason = "unpacks BoundsFact::Dominating payload directly for independent replay"
)]
fn check_bounds_dominating(
    cx: &WitnessCheckCx<'_>,
    table: &TypeTable,
    site: BoundsSite,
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
        return Err(WitnessError::DominatingOffsetNotImplied {
            offset_index,
            offset_fact,
        });
    }
    cx.check_dominating_guard("dominating fact", fact_block, cond, site.block)?;

    let intervals = cx.intervals();
    let established = intervals.facts_established_at(fact_block, cond);
    if established.is_empty() {
        return Err(WitnessError::DominatingGuardMismatch {
            fact_block,
            cond,
            detail: "condition does not establish an unsigned comparison at guard block",
        });
    }

    let expected_rel = if strict { WRel::Lt } else { WRel::Le };
    let (idx_base, k_idx) =
        intervals.peel_offset(cx.func, table, cx.def_use(), site.block, site.index);
    let site_pos_opt = estimate_site_pos(cx.func, intervals, site);
    let site_pos = site_pos_opt.unwrap_or_else(|| cx.func.blocks[site.block].all_ops().count());

    let mut matched_relation = false;
    let mut blocked_by_effect = false;

    for fact in &established {
        if fact.rel != expected_rel {
            continue;
        }
        let WBound::Value(fy) = fact.y else {
            continue;
        };
        if !intervals.same_term(fy, site.length) {
            continue;
        }
        let lhs_matches = match fact.x {
            WBound::Value(fx) => {
                let (fx_base, k_fx) =
                    intervals.peel_offset(cx.func, table, cx.def_use(), site.block, fx);
                let direct_peel = if fx_base == idx_base {
                    let shift = k_idx.min(k_fx);
                    let oi = k_idx
                        .checked_sub(shift)
                        .and_then(|v| u128::try_from(v).ok());
                    let of = k_fx.checked_sub(shift).and_then(|v| u128::try_from(v).ok());
                    oi == Some(offset_index) && of == Some(offset_fact)
                } else {
                    false
                };
                let interval_bridge = if !direct_peel {
                    match (
                        intervals.interval_at_site(site.index, site.block, site_pos_opt),
                        intervals.interval_at_site(fx, site.block, site_pos_opt),
                    ) {
                        (Some(iv_idx), Some(iv_fx)) => {
                            let bridge_ok = if strict {
                                iv_idx.hi <= iv_fx.lo
                            } else {
                                iv_idx.hi < iv_fx.lo
                            };
                            bridge_ok && iv_idx.hi <= offset_index && iv_fx.lo >= offset_fact
                        }
                        _ => false,
                    }
                } else {
                    false
                };
                direct_peel || interval_bridge
            }
            WBound::Const(c_fact) => intervals
                .interval_at_site(site.index, site.block, site_pos_opt)
                .is_some_and(|iv_idx| {
                    let cmp_ok = if strict {
                        iv_idx.hi <= c_fact
                    } else {
                        iv_idx.hi < c_fact
                    };
                    cmp_ok && iv_idx.hi <= offset_index && c_fact >= offset_fact
                }),
        };
        if !lhs_matches {
            continue;
        }
        matched_relation = true;
        let mut eff_site_pos = site_pos;
        if let Some(assert_pos) = fact.site.assert_pos() {
            if fact_block == site.block && assert_pos >= eff_site_pos {
                if let Some(refined) =
                    same_block_shared_cond_site_pos(cx.func, intervals, site, cond, assert_pos)
                {
                    eff_site_pos = refined;
                } else {
                    blocked_by_effect = true;
                    continue;
                }
            }
        }
        if effect_between_site(
            cx.func,
            table,
            cx.interns,
            cx.effects,
            cx.cfg(),
            fact_block,
            fact.site.assert_pos(),
            site.block,
            eff_site_pos,
        ) {
            blocked_by_effect = true;
            continue;
        }
        return Ok(());
    }

    if matched_relation && blocked_by_effect {
        Err(WitnessError::DominatingGuardMismatch {
            fact_block,
            cond,
            detail: "intervening effect or invalid assert order between guard and site",
        })
    } else {
        Err(WitnessError::DominatingGuardMismatch {
            fact_block,
            cond,
            detail: "guard comparison does not imply site index < site length with claimed offsets",
        })
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "unpacks BoundsFact::DownwardLoop payload directly for independent replay"
)]
fn check_bounds_downward_loop(
    cx: &WitnessCheckCx<'_>,
    table: &TypeTable,
    site: BoundsSite,
    header: RBlockId,
    param: ValueId,
    guard_block: RBlockId,
    guard_cond: ValueId,
    sub_offset: u128,
    strict: bool,
) -> Result<(), WitnessError> {
    let func = cx.func;
    if func.blocks.get(header).is_none() {
        return Err(WitnessError::MissingBlock(header));
    }
    if (param.0 as usize) >= func.values.len() {
        return Err(WitnessError::OperandsOutOfRange);
    }
    if !strict && sub_offset == 0 {
        return Err(WitnessError::DownwardLoopUnproven {
            header,
            param,
            detail: "non-strict downward loop bound requires sub_offset >= 1",
        });
    }
    if !cx.cfg().doms.dominates(header, site.block) {
        return Err(WitnessError::BlockDoesNotDominate {
            role: "downward loop header",
            dominator: header,
            target: site.block,
        });
    }
    let Some((p_blk, pos)) = cx.def_use().param_site(param) else {
        return Err(WitnessError::NotBlockParam(param));
    };
    if p_blk != header || header.0 == 0 {
        return Err(WitnessError::DownwardLoopUnproven {
            header,
            param,
            detail: "parameter does not belong to non-entry header block",
        });
    }
    let intervals = cx.intervals();
    let Some(bits) = intervals.widths.get(param.0 as usize).copied().flatten() else {
        return Err(WitnessError::DownwardLoopUnproven {
            header,
            param,
            detail: "header parameter is not an unsigned integer",
        });
    };
    let max = width_max(bits);

    // Check `site.index == param - sub_offset` without underflow at `site.block`.
    let (idx_base, k_idx) =
        intervals.peel_offset(func, table, cx.def_use(), site.block, site.index);
    let expected_k = i128::try_from(sub_offset).ok().and_then(i128::checked_neg);
    if !intervals.same_term(idx_base, param) || Some(k_idx) != expected_k {
        return Err(WitnessError::DownwardLoopUnproven {
            header,
            param,
            detail: "site index does not peel to param - sub_offset without underflow",
        });
    }

    // Verify all incoming edges to `header`: backedges must preserve or decrement without underflow.
    let incoming = Cfg::incoming_edges(func);
    let edges = &incoming[header.0 as usize];
    let mut entry_args: Vec<(RBlockId, ValueId)> = Vec::new();
    let mut has_backedge = false;
    for &(pred, args) in edges {
        let Some(&arg) = args.get(pos) else {
            return Err(WitnessError::DownwardLoopUnproven {
                header,
                param,
                detail: "header incoming edge missing argument for loop parameter",
            });
        };
        if !cx.cfg().doms.dominates(header, pred) {
            entry_args.push((pred, arg));
            continue;
        }
        has_backedge = true;
        if intervals.same_term(arg, param) {
            continue;
        }
        let dec_ok = match cx.def_kind(intervals.canon(arg)) {
            Some(OpKind::Binary {
                op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                l,
                r,
                ty,
            }) if matches!(table.int_info(*ty), Some((false, _)))
                && intervals.same_term(*l, param) =>
            {
                match cx.def_kind(intervals.canon(*r)) {
                    Some(OpKind::Const(ConstTree::Scalar { bits: kb, bytes })) => {
                        let k = mask(*kb, *bytes).min(max);
                        k >= 1
                            && intervals
                                .interval_at_term(param, pred)
                                .is_some_and(|iv| iv.lo >= k)
                    }
                    _ => false,
                }
            }
            _ => false,
        };
        if !dec_ok {
            return Err(WitnessError::DownwardLoopUnproven {
                header,
                param,
                detail: "backedge does not perform a non-underflowing decrement of param",
            });
        }
    }
    if !has_backedge || entry_args.is_empty() {
        return Err(WitnessError::DownwardLoopUnproven {
            header,
            param,
            detail: "header is missing entry edge or backedge",
        });
    }

    cx.check_dominating_guard("downward loop guard", guard_block, guard_cond, site.block)?;

    // Mode 1: pre-loop dominating guard proving `entry_arg < site.length` (or `<=` when `!strict`).
    let mode1_ok = if cx.cfg().doms.dominates(guard_block, header) {
        let first_arg = entry_args[0].1;
        let expected_rel = if strict { WRel::Lt } else { WRel::Le };
        let first_proven = intervals
            .facts_established_at(guard_block, guard_cond)
            .into_iter()
            .any(|f| {
                (f.rel == expected_rel || (!strict && f.rel == WRel::Lt))
                    && matches!(f.x, WBound::Value(fx) if intervals.same_term(fx, first_arg))
                    && matches!(f.y, WBound::Value(fy) if intervals.same_term(fy, site.length))
            });
        first_proven
            && entry_args.iter().skip(1).all(|&(ep, ea)| {
                intervals.same_term(ea, first_arg)
                || intervals.term_facts(ep).into_iter().any(|fi| {
                    let f = intervals.facts[fi];
                    (!strict || f.rel == WRel::Lt)
                        && matches!(f.x, WBound::Value(fx) if intervals.same_term(fx, ea))
                        && matches!(f.y, WBound::Value(fy) if intervals.same_term(fy, site.length))
                })
            })
    } else {
        false
    };
    if mode1_ok {
        return Ok(());
    }

    // Mode 2: `!strict` with every entry edge passing `site.length`, and `guard_block` proving
    // `param >= sub_offset` (or `param != 0` / `param > 0` combined with interval `param.lo >= sub_offset`).
    let site_pos = estimate_site_pos(func, intervals, site);
    let mode2_ok = !strict
        && entry_args
            .iter()
            .all(|&(_, ea)| intervals.same_term(ea, site.length))
        && intervals
            .interval_at_site(param, site.block, site_pos)
            .is_some_and(|iv| iv.lo >= sub_offset)
        && guard_proves_min(intervals, guard_block, guard_cond, param, 1);
    if mode2_ok {
        return Ok(());
    }

    Err(WitnessError::DownwardLoopUnproven {
        header,
        param,
        detail: "guard does not prove entry upper bound or non-underflow lower bound",
    })
}

/// Checks whether `(guard_block, guard_cond)` establishes `target >= min_val` (for `min_val >= 1`).
fn guard_proves_min(
    intervals: &WitnessIntervals,
    guard_block: RBlockId,
    guard_cond: ValueId,
    target: ValueId,
    min_val: u128,
) -> bool {
    if min_val == 0 {
        return true;
    }
    if min_val == 1
        && intervals
            .ne_facts_established_at(guard_block, guard_cond)
            .into_iter()
            .any(|nf| intervals.same_term(nf.v, target) && nf.c == 0)
    {
        return true;
    }
    intervals
        .facts_established_at(guard_block, guard_cond)
        .into_iter()
        .any(|f| {
            matches!(f.y, WBound::Value(fy) if intervals.same_term(fy, target))
                && match (f.x, f.rel) {
                    (WBound::Const(c), WRel::Lt) => c.saturating_add(1) >= min_val,
                    (WBound::Const(c), WRel::Le) => c >= min_val,
                    (WBound::Value(fx), WRel::Lt) => intervals
                        .base_interval(fx)
                        .is_some_and(|iv| iv.lo.saturating_add(1) >= min_val),
                    (WBound::Value(fx), WRel::Le) => intervals
                        .base_interval(fx)
                        .is_some_and(|iv| iv.lo >= min_val),
                }
        })
}

fn check_bounds_bitmask(
    cx: &WitnessCheckCx<'_>,
    table: &TypeTable,
    arena_facts: Option<&ProgramBoundsFacts>,
    site: BoundsSite,
    (and_val, mask_val, len_val, nonzero_site): (
        ValueId,
        ValueId,
        ValueId,
        Option<(RBlockId, ValueId)>,
    ),
) -> Result<(), WitnessError> {
    let func = cx.func;
    if (and_val.0 as usize) >= func.values.len()
        || (mask_val.0 as usize) >= func.values.len()
        || (len_val.0 as usize) >= func.values.len()
    {
        return Err(WitnessError::BitmaskOperandOutOfRange);
    }
    let intervals = cx.intervals();
    let p_idx = peel_transparent(cx, table, site.index);
    let p_and = peel_transparent(cx, table, and_val);
    if p_idx != p_and && !intervals.same_term(site.index, and_val) {
        return Err(WitnessError::BitmaskIndexMismatch {
            index: site.index,
            and_val,
        });
    }
    let Some(OpKind::Binary {
        op: BinaryOp::BitAnd,
        l,
        r,
        ty,
    }) = cx.def_kind(p_and)
    else {
        return Err(WitnessError::NotBitAnd(p_and));
    };
    if !matches!(table.int_info(*ty), Some((false, _))) {
        return Err(WitnessError::BitmaskNotUnsigned);
    }
    let p_mask = peel_transparent(cx, table, mask_val);
    if peel_transparent(cx, table, *l) != p_mask
        && peel_transparent(cx, table, *r) != p_mask
        && !intervals.same_term(*l, mask_val)
        && !intervals.same_term(*r, mask_val)
    {
        return Err(WitnessError::BitmaskMaskNotOperand {
            mask: mask_val,
            and_val,
        });
    }
    let mut nz_guard_proves_pos = false;
    if let Some((nz_blk, nz_cond)) = nonzero_site {
        cx.check_dominating_guard("bitmask nonzero", nz_blk, nz_cond, site.block)?;
        nz_guard_proves_pos = guard_proves_min(intervals, nz_blk, nz_cond, len_val, 1)
            || guard_proves_min(intervals, nz_blk, nz_cond, site.length, 1);
    }
    let p_len = peel_transparent(cx, table, len_val);
    let p_assert_len = peel_transparent(cx, table, site.length);
    let len_matches_assert = p_len == p_assert_len
        || intervals.same_term(len_val, site.length)
        || same_one_shl_term(cx, table, p_len, p_assert_len)
        || assert_len_matches_target(cx, table, arena_facts, p_assert_len, p_len);
    if !len_matches_assert {
        return Err(WitnessError::BitmaskLengthMismatch {
            len_val,
            assert_len: site.length,
        });
    }
    let site_pos = estimate_site_pos(func, intervals, site);
    let len_proven_nonzero = nz_guard_proves_pos
        || is_one_shl(cx, table, p_len)
        || matches!(
            cx.def_kind(p_len),
            Some(OpKind::Const(ConstTree::Scalar { bits, bytes })) if mask(*bits, *bytes) >= 1
        )
        || is_positive_doubling_param(cx, table, p_len)
        || intervals
            .interval_at_site(len_val, site.block, site_pos)
            .is_some_and(|iv| iv.lo >= 1);
    let sub_one_match = len_proven_nonzero
        && match cx.def_kind(p_mask) {
            Some(OpKind::Binary {
                op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                l: sub_l,
                r: sub_r,
                ..
            }) => {
                let is_one = matches!(
                    cx.def_kind(peel_transparent(cx, table, *sub_r)),
                    Some(OpKind::Const(ConstTree::Scalar { bits: 1, .. }))
                );
                if !is_one {
                    false
                } else {
                    let p_sub_l = peel_transparent(cx, table, *sub_l);
                    p_sub_l == p_len
                        || intervals.same_term(*sub_l, len_val)
                        || intervals.same_term(*sub_l, site.length)
                        || same_one_shl_term(cx, table, p_sub_l, p_len)
                        || p_sub_l == p_assert_len
                }
            }
            _ => false,
        };
    let const_match = match (cx.def_kind(p_mask), cx.def_kind(p_len)) {
        (
            Some(OpKind::Const(ConstTree::Scalar {
                bits: mb,
                bytes: mby,
            })),
            Some(OpKind::Const(ConstTree::Scalar {
                bits: lb,
                bytes: lby,
            })),
        ) => mask(*mb, *mby) < mask(*lb, *lby),
        (
            Some(OpKind::Const(ConstTree::Scalar { bits: 0, .. })),
            Some(OpKind::Binary {
                op: BinaryOp::Shl | BinaryOp::ShlUnchecked,
                l: shl_l,
                ..
            }),
        ) => matches!(
            cx.def_kind(peel_transparent(cx, table, *shl_l)),
            Some(OpKind::Const(ConstTree::Scalar { bits: 1, .. }))
        ),
        _ => false,
    };
    if sub_one_match || const_match {
        Ok(())
    } else {
        Err(WitnessError::BitmaskNotProvenBelow { mask_val, len_val })
    }
}

fn is_one_shl(cx: &WitnessCheckCx<'_>, table: &TypeTable, v: ValueId) -> bool {
    matches!(
        cx.def_kind(peel_transparent(cx, table, v)),
        Some(OpKind::Binary {
            op: BinaryOp::Shl | BinaryOp::ShlUnchecked,
            l,
            ty,
            ..
        }) if matches!(table.int_info(*ty), Some((false, _)))
            && matches!(
                cx.def_kind(peel_transparent(cx, table, *l)),
                Some(OpKind::Const(ConstTree::Scalar { bits: 1, .. }))
            )
    )
}

fn is_positive_doubling_param(cx: &WitnessCheckCx<'_>, table: &TypeTable, v: ValueId) -> bool {
    let Some((header_id, pos)) = cx.def_use().param_site(v).filter(|(b, _)| b.0 != 0) else {
        return false;
    };
    let mut has_pos_init = false;
    let mut all_ok = true;
    for &pred_id in &cx.cfg().preds[header_id.0 as usize] {
        let b = &cx.func.blocks[pred_id];
        for (target, args) in b.term.edges() {
            if target != header_id {
                continue;
            }
            let Some(&arg) = args.get(pos) else {
                return false;
            };
            if arg == v {
                continue;
            }
            let pa = peel_transparent(cx, table, arg);
            if matches!(
                cx.def_kind(pa),
                Some(OpKind::Const(ConstTree::Scalar { bits, bytes })) if mask(*bits, *bytes) >= 1
            ) || is_one_shl(cx, table, pa)
            {
                has_pos_init = true;
                continue;
            }
            let is_dbl = matches!(
                cx.def_kind(pa),
                Some(OpKind::Binary {
                    op: BinaryOp::Shl | BinaryOp::ShlUnchecked,
                    l,
                    r,
                    ..
                }) if peel_transparent(cx, table, *l) == v
                    && matches!(
                        cx.def_kind(peel_transparent(cx, table, *r)),
                        Some(OpKind::Const(ConstTree::Scalar { bits: 1, .. }))
                    )
            ) || matches!(
                cx.def_kind(pa),
                Some(OpKind::Binary {
                    op: BinaryOp::Mul | BinaryOp::MulUnchecked,
                    l,
                    r,
                    ..
                }) if (peel_transparent(cx, table, *l) == v
                    && matches!(
                        cx.def_kind(peel_transparent(cx, table, *r)),
                        Some(OpKind::Const(ConstTree::Scalar { bits: 2, .. }))
                    ))
                    || (peel_transparent(cx, table, *r) == v
                        && matches!(
                            cx.def_kind(peel_transparent(cx, table, *l)),
                            Some(OpKind::Const(ConstTree::Scalar { bits: 2, .. }))
                        ))
            );
            if !is_dbl {
                all_ok = false;
            }
        }
    }
    has_pos_init && all_ok
}

// ---------------------------------------------------------------------------
// Independent MonotoneArena provenance verifier
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum WArenaRef {
    Arena {
        elem_def: DefinitionId,
        handle: ArenaHandle,
    },
    Elem {
        elem_def: DefinitionId,
        handle: ArenaHandle,
    },
    Field {
        elem_def: DefinitionId,
        field: u32,
        handle: ArenaHandle,
    },
    InnerVecSlice {
        elem_def: DefinitionId,
        field: u32,
        handle: ArenaHandle,
    },
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum WHolderRoot {
    Param(usize),
    Cell(CellId),
}

impl WHolderRoot {
    fn arena_handle(self, field: u32) -> ArenaHandle {
        match self {
            Self::Param(pi) => ArenaHandle::ParamHolder(pi, field),
            Self::Cell(c) => ArenaHandle::HolderCell(c, field),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct WArenaValOrigin {
    elem_def: DefinitionId,
    handle: ArenaHandle,
    sentinel: Option<u128>,
    source: ArenaIndexSource,
}

struct WitnessArenaOrigins {
    len_handles: BTreeMap<ValueId, Vec<(DefinitionId, ArenaHandle)>>,
    val_origins: BTreeMap<ValueId, WArenaValOrigin>,
    ret_vec_elem_len: BTreeMap<ValueId, (ValueId, ItemId)>,
}

fn adt_def(table: &TypeTable, ty: TypeId) -> Option<DefinitionId> {
    match table.get(table.peeled(ty)).map(|d| &d.kind) {
        Some(TypeKind::Adt { def, .. }) => Some(*def),
        _ => None,
    }
}

fn slice_adt_def(table: &TypeTable, ty: TypeId) -> Option<DefinitionId> {
    let pt = table.pointee(ty)?;
    match table.get(table.peeled(pt)).map(|d| &d.kind) {
        Some(TypeKind::Slice(e)) => adt_def(table, *e),
        _ => None,
    }
}

fn vec_adt_def(table: &TypeTable, ty: TypeId) -> Option<DefinitionId> {
    adt_def(table, global_vec_elem_ty(table, ty)?)
}

fn vec_ref_adt_def(table: &TypeTable, ty: TypeId) -> Option<DefinitionId> {
    vec_adt_def(table, table.pointee(ty)?)
}

impl WitnessArenaOrigins {
    #[allow(
        clippy::too_many_lines,
        reason = "independent arena-handle and element-origin fixpoint scan over all op shapes"
    )]
    fn compute(
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
        af: &ProgramBoundsFacts,
        cfg: &Cfg,
        intervals: &WitnessIntervals,
    ) -> Self {
        let mut this = Self {
            len_handles: BTreeMap::new(),
            val_origins: BTreeMap::new(),
            ret_vec_elem_len: BTreeMap::new(),
        };

        let mut arena_refs: BTreeMap<ValueId, WArenaRef> = BTreeMap::new();
        let mut local_vec_cells: BTreeMap<CellId, DefinitionId> = BTreeMap::new();
        let mut holder_ref: BTreeMap<ValueId, WHolderRoot> = BTreeMap::new();
        let mut ret_vec_val: BTreeMap<ValueId, (ValueId, ItemId)> = BTreeMap::new();
        let mut ret_vec_cell: BTreeMap<CellId, (ValueId, ItemId)> = BTreeMap::new();
        let mut ret_vec_elem_ref: BTreeMap<ValueId, (ValueId, ItemId)> = BTreeMap::new();

        for (ci, cell) in func.cells.iter().enumerate() {
            let cid = CellId(ci as u32);
            if let Some(def) = vec_adt_def(table, cell.ty) {
                if af.arenas.contains_key(&def) {
                    local_vec_cells.insert(cid, def);
                }
            }
        }
        for (pi, &pv) in func.params.iter().enumerate() {
            let pty = func.values[pv].ty;
            if let Some(def) = slice_adt_def(table, pty)
                .or_else(|| vec_ref_adt_def(table, pty))
                .or_else(|| vec_adt_def(table, pty))
            {
                if af.arenas.contains_key(&def) {
                    arena_refs.insert(
                        pv,
                        WArenaRef::Arena {
                            elem_def: def,
                            handle: ArenaHandle::Param(pi),
                        },
                    );
                }
            }
            let base = table.pointee(pty).unwrap_or(pty);
            if matches!(
                table.get(table.peeled(base)).map(|d| &d.kind),
                Some(TypeKind::Adt {
                    form: NominalForm::Struct,
                    ..
                })
            ) {
                holder_ref.insert(pv, WHolderRoot::Param(pi));
            }
        }
        if let Some(plist) = af.param_arena_indices.get(&func.item) {
            for p in plist {
                if let Some(&pv) = func.params.get(p.idx_param) {
                    let handle = match p.holder_field {
                        Some(hf) => ArenaHandle::ParamHolder(p.arena_param, hf),
                        None => ArenaHandle::Param(p.arena_param),
                    };
                    this.val_origins.insert(
                        intervals.canon(pv),
                        WArenaValOrigin {
                            elem_def: p.elem_def,
                            handle,
                            sentinel: p.sentinel,
                            source: ArenaIndexSource::Param {
                                idx_param: p.idx_param,
                            },
                        },
                    );
                }
            }
        }

        let incoming = Cfg::incoming_edges(func);
        for _ in 0..3 {
            for &b in &cfg.doms.rpo {
                if b.0 != 0 && !incoming[b.0 as usize].is_empty() {
                    let edges = &incoming[b.0 as usize];
                    propagate_param_tag(
                        &func.blocks[b].params,
                        edges,
                        intervals,
                        &mut holder_ref,
                        |_| true,
                    );
                    propagate_param_tag(
                        &func.blocks[b].params,
                        edges,
                        intervals,
                        &mut arena_refs,
                        |r| matches!(r, WArenaRef::Arena { .. }),
                    );
                }
                for op in func.blocks[b].all_ops() {
                    if let OpKind::CellStore { cell, v } = &op.kind {
                        if let Some(&rb) = ret_vec_val
                            .get(v)
                            .or_else(|| ret_vec_val.get(&intervals.canon(*v)))
                        {
                            ret_vec_cell.insert(*cell, rb);
                        }
                    }
                    let Some(res) = op.result else { continue };
                    let res_c = intervals.canon(res);
                    match &op.kind {
                        OpKind::Copy(s) | OpKind::Move(s) => {
                            if let Some(&hr) = holder_ref.get(s) {
                                holder_ref.insert(res, hr);
                            }
                            if let Some(&ar) = arena_refs.get(s) {
                                arena_refs.insert(res, ar);
                            }
                            if let Some(&rb) = ret_vec_val.get(s) {
                                ret_vec_val.insert(res, rb);
                            }
                            if let Some(&rb) = ret_vec_elem_ref.get(s) {
                                ret_vec_elem_ref.insert(res, rb);
                            }
                        }
                        OpKind::Cast {
                            kind: CastKind::Subtype | CastKind::PointerCoercion,
                            v,
                            ..
                        } => {
                            if let Some(&hr) = holder_ref.get(v) {
                                holder_ref.insert(res, hr);
                            }
                            if let Some(&ar) = arena_refs
                                .get(v)
                                .filter(|r| !matches!(r, WArenaRef::InnerVecSlice { .. }))
                            {
                                arena_refs.insert(res, ar);
                            }
                            if let Some(&rb) = ret_vec_val.get(v) {
                                ret_vec_val.insert(res, rb);
                            }
                        }
                        OpKind::CellLoad(c) => {
                            if let Some(&def) = local_vec_cells.get(c) {
                                arena_refs.insert(
                                    res,
                                    WArenaRef::Arena {
                                        elem_def: def,
                                        handle: ArenaHandle::VecCell(*c),
                                    },
                                );
                            }
                            if let Some(&rb) = ret_vec_cell.get(c) {
                                ret_vec_val.insert(res, rb);
                            }
                        }
                        OpKind::BorrowView { root, path, .. } => match (root, path.as_slice()) {
                            (Root::Cell(c), []) => {
                                holder_ref.insert(res, WHolderRoot::Cell(*c));
                                if let Some(&def) = local_vec_cells.get(c) {
                                    arena_refs.insert(
                                        res,
                                        WArenaRef::Arena {
                                            elem_def: def,
                                            handle: ArenaHandle::VecCell(*c),
                                        },
                                    );
                                }
                                if let Some(&rb) = ret_vec_cell.get(c) {
                                    ret_vec_val.insert(res, rb);
                                }
                            }
                            (Root::Cell(c), [Proj::Field { field, ty }]) => {
                                if let Some(def) = vec_adt_def(table, *ty) {
                                    if af.arenas.contains_key(&def) {
                                        arena_refs.insert(
                                            res,
                                            WArenaRef::Arena {
                                                elem_def: def,
                                                handle: ArenaHandle::HolderCell(*c, *field),
                                            },
                                        );
                                    }
                                }
                            }
                            (Root::Value(v), [] | [Proj::Deref]) => {
                                let vc = intervals.canon(*v);
                                if let Some(&hr) = holder_ref.get(v).or_else(|| holder_ref.get(&vc))
                                {
                                    holder_ref.insert(res, hr);
                                }
                                if let Some(&ar) = arena_refs.get(v).or_else(|| arena_refs.get(&vc))
                                {
                                    arena_refs.insert(res, ar);
                                } else if let Some(&rb) =
                                    ret_vec_val.get(v).or_else(|| ret_vec_val.get(&vc))
                                {
                                    ret_vec_val.insert(res, rb);
                                }
                            }
                            (
                                Root::Value(v),
                                [Proj::Deref, Proj::Field { field, ty }]
                                | [Proj::Field { field, ty }],
                            ) => {
                                let vc = intervals.canon(*v);
                                if let Some(def) = vec_adt_def(table, *ty) {
                                    if af.arenas.contains_key(&def) {
                                        if let Some(&hr) =
                                            holder_ref.get(v).or_else(|| holder_ref.get(&vc))
                                        {
                                            arena_refs.insert(
                                                res,
                                                WArenaRef::Arena {
                                                    elem_def: def,
                                                    handle: hr.arena_handle(*field),
                                                },
                                            );
                                        }
                                    }
                                }
                                if let Some(&WArenaRef::Elem { elem_def, handle }) =
                                    arena_refs.get(v).or_else(|| arena_refs.get(&vc))
                                {
                                    arena_refs.insert(
                                        res,
                                        WArenaRef::Field {
                                            elem_def,
                                            field: *field,
                                            handle,
                                        },
                                    );
                                }
                            }
                            (
                                Root::Value(v),
                                [Proj::Deref, Proj::Index(_)]
                                | [Proj::Deref, Proj::ConstantIndex { .. }],
                            ) => {
                                let vc = intervals.canon(*v);
                                match arena_refs.get(v).or_else(|| arena_refs.get(&vc)).copied() {
                                    Some(WArenaRef::Arena { elem_def, handle }) => {
                                        arena_refs
                                            .insert(res, WArenaRef::Elem { elem_def, handle });
                                    }
                                    Some(WArenaRef::InnerVecSlice {
                                        elem_def,
                                        field,
                                        handle,
                                    }) => {
                                        arena_refs.insert(
                                            res,
                                            WArenaRef::Field {
                                                elem_def,
                                                field,
                                                handle,
                                            },
                                        );
                                    }
                                    _ => {
                                        if let Some(&rb) =
                                            ret_vec_val.get(v).or_else(|| ret_vec_val.get(&vc))
                                        {
                                            ret_vec_elem_ref.insert(res, rb);
                                        }
                                    }
                                }
                            }
                            (
                                Root::Value(v),
                                [Proj::Deref, Proj::Index(_), Proj::Field { field, .. }]
                                | [Proj::Deref, Proj::ConstantIndex { .. }, Proj::Field { field, .. }],
                            ) => {
                                let vc = intervals.canon(*v);
                                if let Some(&WArenaRef::Arena { elem_def, handle }) =
                                    arena_refs.get(v).or_else(|| arena_refs.get(&vc))
                                {
                                    arena_refs.insert(
                                        res,
                                        WArenaRef::Field {
                                            elem_def,
                                            field: *field,
                                            handle,
                                        },
                                    );
                                }
                            }
                            _ => {}
                        },
                        OpKind::Unary {
                            op: UnaryOp::PtrMetadata,
                            v,
                            ..
                        } => {
                            let vc = intervals.canon(*v);
                            if let Some(&WArenaRef::Arena { elem_def, handle }) =
                                arena_refs.get(v).or_else(|| arena_refs.get(&vc))
                            {
                                this.record_len(res_c, (elem_def, handle));
                            }
                        }
                        OpKind::Field { base, field, .. } => {
                            let bty = func.values[*base].ty;
                            if interns.is_some_and(|i| {
                                is_direct_global_vec_ty(table, bty)
                                    && is_vec_len_field(table, i, bty, *field)
                            }) {
                                if let Some(&WArenaRef::Arena { elem_def, handle }) =
                                    arena_refs.get(base)
                                {
                                    this.record_len(res_c, (elem_def, handle));
                                }
                            } else if let Some(&WArenaRef::Elem { elem_def, handle }) =
                                arena_refs.get(base)
                            {
                                if let Some(inv) = af.arenas.get(&elem_def) {
                                    if let Some(&fk) = inv.fields.get(field) {
                                        match fk {
                                            ArenaFieldKind::AlwaysValid => {
                                                this.val_origins.insert(
                                                    res_c,
                                                    WArenaValOrigin {
                                                        elem_def,
                                                        handle,
                                                        sentinel: None,
                                                        source: ArenaIndexSource::Field(*field),
                                                    },
                                                );
                                            }
                                            ArenaFieldKind::ValidOrSentinel { sentinel } => {
                                                this.val_origins.insert(
                                                    res_c,
                                                    WArenaValOrigin {
                                                        elem_def,
                                                        handle,
                                                        sentinel: Some(sentinel),
                                                        source: ArenaIndexSource::Field(*field),
                                                    },
                                                );
                                            }
                                            ArenaFieldKind::VecOfValidIndices => {}
                                        }
                                    }
                                }
                            }
                        }
                        OpKind::Deref(ptr) => match arena_refs.get(ptr).copied() {
                            Some(ar @ WArenaRef::Elem { .. }) => {
                                arena_refs.insert(res, ar);
                            }
                            Some(WArenaRef::Field {
                                elem_def,
                                field,
                                handle,
                            }) => {
                                if let Some(inv) = af.arenas.get(&elem_def) {
                                    if let Some(&fk) = inv.fields.get(&field) {
                                        let (sentinel, source) = match fk {
                                            ArenaFieldKind::AlwaysValid => {
                                                (None, ArenaIndexSource::Field(field))
                                            }
                                            ArenaFieldKind::ValidOrSentinel { sentinel } => {
                                                (Some(sentinel), ArenaIndexSource::Field(field))
                                            }
                                            ArenaFieldKind::VecOfValidIndices => {
                                                (None, ArenaIndexSource::VecField(field))
                                            }
                                        };
                                        this.val_origins.insert(
                                            res_c,
                                            WArenaValOrigin {
                                                elem_def,
                                                handle,
                                                sentinel,
                                                source,
                                            },
                                        );
                                    }
                                }
                            }
                            _ => {
                                if let Some(&(len_c, callee)) = ret_vec_elem_ref.get(ptr) {
                                    this.ret_vec_elem_len.insert(res_c, (len_c, callee));
                                }
                            }
                        },
                        OpKind::Call {
                            callee,
                            semantic,
                            args,
                            ..
                        } => match semantic {
                            CallSemantic::Standard(
                                StandardOperation::VecAsSlice
                                | StandardOperation::NativeVecAsSlice
                                | StandardOperation::VecAsMutSlice
                                | StandardOperation::NativeVecAsMutSlice,
                            ) if !args.is_empty() => match arena_refs.get(&args[0]).copied() {
                                Some(ar @ WArenaRef::Arena { .. }) => {
                                    arena_refs.insert(res, ar);
                                }
                                Some(WArenaRef::Field {
                                    elem_def,
                                    field,
                                    handle,
                                }) => {
                                    arena_refs.insert(
                                        res,
                                        WArenaRef::InnerVecSlice {
                                            elem_def,
                                            field,
                                            handle,
                                        },
                                    );
                                }
                                _ => {
                                    if let Some(&rb) = ret_vec_val.get(&args[0]) {
                                        ret_vec_val.insert(res, rb);
                                    }
                                }
                            },
                            CallSemantic::Standard(StandardOperation::VecLen)
                                if !args.is_empty() =>
                            {
                                if let Some(&WArenaRef::Arena { elem_def, handle }) =
                                    arena_refs.get(&args[0])
                                {
                                    this.record_len(res_c, (elem_def, handle));
                                }
                            }
                            CallSemantic::Standard(
                                StandardOperation::VecIndex | StandardOperation::VecIndexMut,
                            ) if !args.is_empty() => match arena_refs.get(&args[0]).copied() {
                                Some(WArenaRef::Arena { elem_def, handle }) => {
                                    arena_refs.insert(res, WArenaRef::Elem { elem_def, handle });
                                }
                                Some(ar @ WArenaRef::Field { .. }) => {
                                    arena_refs.insert(res, ar);
                                }
                                _ => {
                                    if let Some(&rb) = ret_vec_val.get(&args[0]) {
                                        ret_vec_elem_ref.insert(res, rb);
                                    }
                                }
                            },
                            CallSemantic::Ordinary => {
                                if let Callee::Direct { item, .. } = callee {
                                    if let Some(ret_idx) = af.return_arena_index.get(item) {
                                        if let Some(&arg_a) = args.get(ret_idx.arena_param) {
                                            let ac = intervals.canon(arg_a);
                                            let matched = match ret_idx.holder_field {
                                                None => match arena_refs.get(&arg_a) {
                                                    Some(&WArenaRef::Arena {
                                                        elem_def,
                                                        handle,
                                                    }) if elem_def == ret_idx.elem_def => {
                                                        Some(handle)
                                                    }
                                                    _ => None,
                                                },
                                                Some(hf) => holder_ref
                                                    .get(&arg_a)
                                                    .or_else(|| holder_ref.get(&ac))
                                                    .map(|hr| hr.arena_handle(hf)),
                                            };
                                            if let Some(handle) = matched {
                                                this.val_origins.insert(
                                                    res_c,
                                                    WArenaValOrigin {
                                                        elem_def: ret_idx.elem_def,
                                                        handle,
                                                        sentinel: ret_idx.sentinel,
                                                        source: ArenaIndexSource::CallReturn {
                                                            callee: *item,
                                                        },
                                                    },
                                                );
                                            }
                                        }
                                    }
                                    if let Some(ret_eb) = af.return_vec_elem_bound.get(item) {
                                        let ReturnVecElemBound::LtParamSliceLen { slice_param } =
                                            *ret_eb;
                                        if let Some(&sa) = args.get(slice_param) {
                                            let sa_c = intervals.canon(sa);
                                            if let Some(len_c) =
                                                find_slice_len_canon(func, intervals, sa_c)
                                            {
                                                ret_vec_val.insert(res, (len_c, *item));
                                                if let Some(&WArenaRef::Arena {
                                                    elem_def,
                                                    handle,
                                                }) = arena_refs.get(&sa)
                                                {
                                                    this.record_len(len_c, (elem_def, handle));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            _ => {}
                        },
                        _ => {}
                    }
                }
            }
        }

        // Greatest fixpoint + grounding for loop/merge block parameters!
        this.solve_block_param_cursors(func, cfg, intervals, &incoming);
        this
    }

    fn record_len(&mut self, len_c: ValueId, pair: (DefinitionId, ArenaHandle)) {
        let entry = self.len_handles.entry(len_c).or_default();
        if !entry.contains(&pair) {
            entry.push(pair);
        }
    }

    fn solve_block_param_cursors(
        &mut self,
        func: &Func,
        cfg: &Cfg,
        intervals: &WitnessIntervals,
        incoming: &[Vec<(RBlockId, &[ValueId])>],
    ) {
        let term_ne: Vec<Vec<usize>> = (0..func.blocks.len())
            .map(|b| intervals.term_ne_facts(RBlockId(b as u32)))
            .collect();
        let mut active: Vec<(DefinitionId, ArenaHandle)> = Vec::new();
        for orig in self.val_origins.values() {
            let pair = (orig.elem_def, orig.handle);
            if !active.contains(&pair) {
                active.push(pair);
            }
        }
        let base_origins = self.val_origins.clone();
        for (target_def, target_handle) in active {
            let mut param_state: BTreeMap<ValueId, Option<u128>> = BTreeMap::new();
            let mut param_loc: Vec<(RBlockId, usize, ValueId, ValueId)> = Vec::new();
            for &b in &cfg.doms.rpo {
                if b.0 == 0 || incoming[b.0 as usize].is_empty() {
                    continue;
                }
                for (pos, &param) in func.blocks[b].params.iter().enumerate() {
                    if intervals.widths[param.0 as usize].is_none() {
                        continue;
                    }
                    let pc = intervals.canon(param);
                    if base_origins.contains_key(&pc) || self.val_origins.contains_key(&pc) {
                        continue;
                    }
                    param_state.insert(pc, None);
                    param_loc.push((b, pos, param, pc));
                }
            }
            if param_state.is_empty() {
                continue;
            }
            let def_use = super::super::cfg::DefUse::of(func);
            loop {
                let mut changed = false;
                for &(b, pos, _, pc) in &param_loc {
                    let Some(&cur_sent) = param_state.get(&pc) else {
                        continue;
                    };
                    let mut merged_sent = cur_sent;
                    let mut ok = true;
                    for (pred, args) in &incoming[b.0 as usize] {
                        let Some(&arg) = args.get(pos) else {
                            ok = false;
                            break;
                        };
                        let ac = intervals.canon(arg);
                        if ac == pc {
                            continue;
                        }
                        let edge_sent = if let Some(&orig) = base_origins.get(&ac) {
                            if orig.elem_def != target_def || orig.handle != target_handle {
                                ok = false;
                                break;
                            }
                            orig.sentinel.filter(|&s| {
                                !term_ne[pred.0 as usize].iter().any(|&ni| {
                                    intervals.same_term(intervals.ne_facts[ni].v, ac)
                                        && intervals.ne_facts[ni].c == s
                                })
                            })
                        } else if let Some(&ps) = param_state.get(&ac) {
                            ps.filter(|&s| {
                                !term_ne[pred.0 as usize].iter().any(|&ni| {
                                    intervals.same_term(intervals.ne_facts[ni].v, ac)
                                        && intervals.ne_facts[ni].c == s
                                })
                            })
                        } else if let Some(OpKind::Const(ConstTree::Scalar { bits, bytes })) =
                            def_use.def_kind(func, ac)
                        {
                            let max = intervals.widths[ac.0 as usize].map_or(u128::MAX, width_max);
                            Some(mask(*bits, *bytes).min(max))
                        } else {
                            ok = false;
                            break;
                        };
                        match (merged_sent, edge_sent) {
                            (_, None) => {}
                            (None, Some(s)) => merged_sent = Some(s),
                            (Some(x), Some(y)) if x == y => {}
                            _ => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if !ok {
                        param_state.remove(&pc);
                        changed = true;
                    } else if merged_sent != cur_sent {
                        param_state.insert(pc, merged_sent);
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
            let mut grounded: BTreeSet<ValueId> = base_origins
                .iter()
                .filter(|(_, o)| o.elem_def == target_def && o.handle == target_handle)
                .map(|(&k, _)| k)
                .collect();
            loop {
                let mut g_changed = false;
                for &(b, pos, _, pc) in &param_loc {
                    if !param_state.contains_key(&pc) || grounded.contains(&pc) {
                        continue;
                    }
                    let has_grounded = incoming[b.0 as usize].iter().any(|(_, args)| {
                        args.get(pos)
                            .is_some_and(|&a| grounded.contains(&intervals.canon(a)))
                    });
                    if has_grounded && grounded.insert(pc) {
                        g_changed = true;
                    }
                }
                if !g_changed {
                    break;
                }
            }
            for &(_, _, param, pc) in &param_loc {
                if grounded.contains(&pc) {
                    if let Some(&sent) = param_state.get(&pc) {
                        self.val_origins.insert(
                            pc,
                            WArenaValOrigin {
                                elem_def: target_def,
                                handle: target_handle,
                                sentinel: sent,
                                source: ArenaIndexSource::BlockParam { param },
                            },
                        );
                    }
                }
            }
        }
    }
}

fn propagate_param_tag<T: Copy + Eq>(
    params: &[ValueId],
    edges: &[(RBlockId, &[ValueId])],
    intervals: &WitnessIntervals,
    map: &mut BTreeMap<ValueId, T>,
    allow: impl Fn(T) -> bool,
) {
    for (pos, &param) in params.iter().enumerate() {
        if map.contains_key(&param) {
            continue;
        }
        let pc = intervals.canon(param);
        let mut first: Option<T> = None;
        let mut ok = true;
        for (_, args) in edges {
            let Some(&arg) = args.get(pos) else {
                ok = false;
                break;
            };
            let ac = intervals.canon(arg);
            if ac == pc {
                continue;
            }
            if let Some(&val) = map
                .get(&arg)
                .or_else(|| map.get(&ac))
                .filter(|&&val| allow(val))
            {
                match first {
                    None => first = Some(val),
                    Some(prev) if prev == val => {}
                    Some(_) => {
                        ok = false;
                        break;
                    }
                }
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            if let Some(val) = first {
                map.insert(param, val);
                map.insert(pc, val);
            }
        }
    }
}

fn find_slice_len_canon(
    func: &Func,
    intervals: &WitnessIntervals,
    slice_canon: ValueId,
) -> Option<ValueId> {
    for b in &func.blocks {
        for op in b.all_ops() {
            let Some(res) = op.result else { continue };
            if let OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v,
                ..
            } = op.kind
            {
                if intervals.canon(v) == slice_canon {
                    return Some(intervals.canon(res));
                }
            }
        }
    }
    None
}

fn check_bounds_monotone_arena(
    cx: &WitnessCheckCx<'_>,
    table: &TypeTable,
    arena_facts: Option<&ProgramBoundsFacts>,
    site: BoundsSite,
    elem_def: DefinitionId,
    sentinel: Option<SentinelGuard>,
    source: ArenaIndexSource,
) -> Result<(), WitnessError> {
    let func = cx.func;
    let Some(facts) = arena_facts else {
        return Err(WitnessError::ArenaFactsMissing);
    };
    if !matches!(
        table.int_info(table.peeled(func.values[site.index].ty)),
        Some((false, _))
    ) {
        return Err(WitnessError::ArenaIndexNotUnsigned);
    }
    let intervals = cx.intervals();
    if let Some(guard) = sentinel {
        cx.check_dominating_guard("sentinel guard", guard.block, guard.cond, site.block)?;
        let sentinel_ruled_out = intervals
            .ne_facts_established_at(guard.block, guard.cond)
            .into_iter()
            .any(|nf| intervals.same_term(nf.v, site.index) && nf.c == guard.value)
            || intervals
                .facts_established_at(guard.block, guard.cond)
                .into_iter()
                .any(|f| {
                    (matches!((f.x, f.rel, f.y), (WBound::Value(x), WRel::Lt, WBound::Const(c))
                        if intervals.same_term(x, site.index) && c == guard.value))
                        || (matches!((f.x, f.rel, f.y), (WBound::Const(c), WRel::Lt, WBound::Value(y))
                            if intervals.same_term(y, site.index) && c == guard.value))
                });
        if !sentinel_ruled_out {
            return Err(WitnessError::ArenaProvenanceMismatch {
                detail: "sentinel guard does not rule out sentinel value on site index",
            });
        }
    }
    let sentinel_val = sentinel.map(|g| g.value);

    // First keep crisp metadata errors for missing invariants/fields/params/callees.
    match source {
        ArenaIndexSource::Field(f) => {
            let inv = facts
                .arenas
                .get(&elem_def)
                .ok_or(WitnessError::ArenaNotProven(elem_def))?;
            match inv.fields.get(&f) {
                Some(ArenaFieldKind::AlwaysValid) => {}
                Some(ArenaFieldKind::ValidOrSentinel { sentinel: s }) => {
                    if sentinel_val != Some(*s) {
                        return Err(WitnessError::ArenaSentinelMismatch {
                            field: f,
                            expected: *s,
                            actual: sentinel_val,
                        });
                    }
                }
                _ => {
                    return Err(WitnessError::ArenaFieldNotProven {
                        field: f,
                        kind: "scalar arena",
                    });
                }
            }
        }
        ArenaIndexSource::VecField(f) => {
            let inv = facts
                .arenas
                .get(&elem_def)
                .ok_or(WitnessError::ArenaNotProven(elem_def))?;
            if !matches!(inv.fields.get(&f), Some(ArenaFieldKind::VecOfValidIndices)) {
                return Err(WitnessError::ArenaFieldNotProven {
                    field: f,
                    kind: "VecOfValidIndices",
                });
            }
        }
        ArenaIndexSource::Param { idx_param } => {
            let Some(list) = facts.param_arena_indices.get(&func.item) else {
                return Err(WitnessError::ArenaParamNotCertified {
                    idx_param: None,
                    elem_def,
                });
            };
            let ok = list.iter().any(|p| {
                p.idx_param == idx_param
                    && p.elem_def == elem_def
                    && (p.sentinel.is_none() || p.sentinel == sentinel_val)
            });
            if !ok {
                return Err(WitnessError::ArenaParamNotCertified {
                    idx_param: Some(idx_param),
                    elem_def,
                });
            }
        }
        ArenaIndexSource::CallReturn { callee } => {
            let Some(ret) = facts.return_arena_index.get(&callee) else {
                return Err(WitnessError::ArenaCalleeMismatch {
                    callee,
                    detail: "has no certified ReturnArenaIndex",
                });
            };
            if ret.elem_def != elem_def || (ret.sentinel.is_some() && ret.sentinel != sentinel_val)
            {
                return Err(WitnessError::ArenaCalleeMismatch {
                    callee,
                    detail: "return arena summary does not match witness",
                });
            }
        }
        ArenaIndexSource::ReturnVecElem { callee } => {
            if !facts.return_vec_elem_bound.contains_key(&callee) {
                return Err(WitnessError::ArenaCalleeMismatch {
                    callee,
                    detail: "has no certified ReturnVecElemBound",
                });
            }
        }
        ArenaIndexSource::BlockParam { param } => {
            if !facts.arenas.contains_key(&elem_def) {
                return Err(WitnessError::ArenaNotProven(elem_def));
            }
            if !cx
                .def_use()
                .param_site(param)
                .is_some_and(|(blk, _)| blk.0 != 0)
            {
                return Err(WitnessError::NotBlockParam(param));
            }
        }
    }

    // Independently verify provenance of `site.index` AND match against `site.length`'s arena!
    let origins = WitnessArenaOrigins::compute(func, table, cx.interns, facts, cx.cfg(), intervals);
    let idx_c = intervals.canon(site.index);
    let len_c = intervals.canon(site.length);

    if let ArenaIndexSource::ReturnVecElem { callee } = source {
        let Some(&(bound_len, bound_callee)) = origins
            .ret_vec_elem_len
            .get(&idx_c)
            .or_else(|| origins.ret_vec_elem_len.get(&site.index))
        else {
            return Err(WitnessError::ArenaProvenanceMismatch {
                detail: "site index does not originate from a certified ReturnVecElem load",
            });
        };
        if bound_callee != callee || !intervals.same_term(bound_len, len_c) {
            return Err(WitnessError::ArenaProvenanceMismatch {
                detail: "ReturnVecElem callee or target slice length does not match site",
            });
        }
        return Ok(());
    }

    let Some(orig) = origins
        .val_origins
        .get(&idx_c)
        .or_else(|| origins.val_origins.get(&site.index))
    else {
        return Err(WitnessError::ArenaProvenanceMismatch {
            detail: "site index has no independently verified arena provenance",
        });
    };
    if orig.elem_def != elem_def {
        return Err(WitnessError::ArenaProvenanceMismatch {
            detail: "site index arena element definition does not match witness",
        });
    }
    if let Some(req_sent) = orig.sentinel {
        if sentinel_val != Some(req_sent) {
            return Err(WitnessError::ArenaProvenanceMismatch {
                detail: "site index requires sentinel guard matching proven arena origin",
            });
        }
    }
    let source_ok = match (source, orig.source) {
        (ArenaIndexSource::BlockParam { param }, ArenaIndexSource::BlockParam { param: op }) => {
            intervals.same_term(site.index, param) && intervals.same_term(param, op)
        }
        // Single-predecessor block params collapse via GVN to their unique grounded incoming value.
        (ArenaIndexSource::BlockParam { param }, _) => intervals.same_term(site.index, param),
        (a, b) => a == b,
    };
    if !source_ok {
        return Err(WitnessError::ArenaProvenanceMismatch {
            detail: "site index provenance kind does not match witness source",
        });
    }
    let len_matches = origins
        .len_handles
        .get(&len_c)
        .is_some_and(|handles| handles.contains(&(orig.elem_def, orig.handle)));
    if !len_matches {
        return Err(WitnessError::ArenaProvenanceMismatch {
            detail: "site length does not come from the same arena handle as site index",
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Independent LocalBoundedVec provenance & write-bound verifier
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum WLocalBound {
    Lt,
    Le,
    LePlusOne,
}

#[derive(Clone, Copy)]
struct WLocalWrite {
    block: RBlockId,
    op_idx: usize,
    val: ValueId,
}

#[derive(Default)]
struct WLocalVecTracker {
    root_borrows: BTreeMap<ValueId, LocalVecRoot>,
    slice_to_root: BTreeMap<ValueId, LocalVecRoot>,
    elem_ref_to_root: BTreeMap<ValueId, LocalVecRoot>,
    init_zeroed_block: BTreeMap<LocalVecRoot, (RBlockId, bool)>,
    disq: BTreeSet<LocalVecRoot>,
    root_writes: BTreeMap<LocalVecRoot, Vec<WLocalWrite>>,
    load_to_root: BTreeMap<ValueId, LocalVecRoot>,
}

impl WLocalVecTracker {
    fn root_of(&self, v: ValueId) -> Option<LocalVecRoot> {
        self.root_borrows
            .get(&v)
            .or_else(|| self.slice_to_root.get(&v))
            .or_else(|| self.elem_ref_to_root.get(&v))
            .copied()
    }

    fn disqualify_value(&mut self, v: ValueId) {
        if self.init_zeroed_block.contains_key(&LocalVecRoot::Value(v)) {
            self.disq.insert(LocalVecRoot::Value(v));
        }
        if let Some(r) = self.root_of(v) {
            self.disq.insert(r);
        }
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "independent local Vec root, escape, init, and write-site collector"
)]
fn scan_local_vecs(
    cx: &WitnessCheckCx<'_>,
    table: &TypeTable,
    intervals: &WitnessIntervals,
) -> WLocalVecTracker {
    let func = cx.func;
    let mut tracker = WLocalVecTracker::default();
    let mut cell_stores: BTreeMap<CellId, usize> = BTreeMap::new();

    let is_unsigned_vec = |ty: TypeId| {
        global_vec_elem_ty(table, ty)
            .and_then(|e| table.int_info(table.peeled(e)))
            .is_some_and(|(signed, _)| !signed)
    };
    let init_kind_of = |v: ValueId| -> Option<bool> {
        match cx.def_kind(intervals.canon(v)) {
            Some(OpKind::Call {
                semantic:
                    CallSemantic::Standard(
                        StandardOperation::VecNew
                        | StandardOperation::NativeVecNew
                        | StandardOperation::VecWithCapacity
                        | StandardOperation::NativeVecWithCapacity,
                    ),
                ..
            }) => Some(true),
            Some(OpKind::Call {
                semantic: CallSemantic::Standard(StandardOperation::NativeVecFromElemZeroed),
                ..
            }) => Some(false),
            Some(OpKind::Call {
                semantic: CallSemantic::Standard(StandardOperation::VecFromElem),
                args,
                ..
            }) if !args.is_empty()
                && matches!(
                    cx.def_kind(intervals.canon(args[0])),
                    Some(OpKind::Const(ConstTree::Scalar { bits: 0, .. }))
                ) =>
            {
                Some(false)
            }
            _ => None,
        }
    };

    for (ci, cell) in func.cells.iter().enumerate() {
        let cid = CellId(ci as u32);
        if !is_unsigned_vec(cell.ty) {
            tracker.disq.insert(LocalVecRoot::Cell(cid));
        }
    }

    for &b in &cx.cfg().doms.rpo {
        for op in func.blocks[b].all_ops() {
            if let Some(res) = op.result {
                if is_unsigned_vec(func.values[res].ty) {
                    if let Some(is_empty) = init_kind_of(res) {
                        tracker
                            .init_zeroed_block
                            .insert(LocalVecRoot::Value(res), (b, is_empty));
                    }
                }
            }
            match &op.kind {
                OpKind::RawView { root, .. } => match root {
                    Root::Cell(c) => {
                        tracker.disq.insert(LocalVecRoot::Cell(*c));
                    }
                    Root::Value(v) => {
                        tracker.disq.insert(LocalVecRoot::Value(*v));
                        if let Some(r) = tracker.root_of(*v) {
                            tracker.disq.insert(r);
                        }
                    }
                },
                OpKind::CellStore { cell, v }
                    if !tracker.disq.contains(&LocalVecRoot::Cell(*cell)) =>
                {
                    tracker.disq.insert(LocalVecRoot::Value(*v));
                    let cnt = cell_stores.entry(*cell).or_insert(0);
                    *cnt += 1;
                    if *cnt > 1 {
                        tracker.disq.insert(LocalVecRoot::Cell(*cell));
                    } else if let Some(is_empty) = init_kind_of(*v) {
                        tracker
                            .init_zeroed_block
                            .insert(LocalVecRoot::Cell(*cell), (b, is_empty));
                    } else {
                        tracker.disq.insert(LocalVecRoot::Cell(*cell));
                    }
                }
                OpKind::CellLoad(c) if !tracker.disq.contains(&LocalVecRoot::Cell(*c)) => {
                    tracker.disq.insert(LocalVecRoot::Cell(*c));
                }
                OpKind::BorrowView { root, path, .. } => {
                    if let Some(res) = op.result {
                        match (root, path.as_slice()) {
                            (Root::Cell(c), [])
                                if !tracker.disq.contains(&LocalVecRoot::Cell(*c)) =>
                            {
                                tracker.root_borrows.insert(res, LocalVecRoot::Cell(*c));
                            }
                            (Root::Cell(c), _) => {
                                tracker.disq.insert(LocalVecRoot::Cell(*c));
                            }
                            (Root::Value(v), [])
                                if tracker
                                    .init_zeroed_block
                                    .contains_key(&LocalVecRoot::Value(*v))
                                    && !tracker.disq.contains(&LocalVecRoot::Value(*v)) =>
                            {
                                tracker.root_borrows.insert(res, LocalVecRoot::Value(*v));
                            }
                            (Root::Value(v), [] | [Proj::Deref]) => {
                                if let Some(&r) = tracker.slice_to_root.get(v) {
                                    tracker.slice_to_root.insert(res, r);
                                } else if let Some(&r) = tracker.root_borrows.get(v) {
                                    tracker.root_borrows.insert(res, r);
                                } else if let Some(&r) = tracker.elem_ref_to_root.get(v) {
                                    tracker.elem_ref_to_root.insert(res, r);
                                }
                            }
                            (
                                Root::Value(v),
                                [Proj::Deref, Proj::Index(_)]
                                | [Proj::Deref, Proj::ConstantIndex { .. }],
                            ) => {
                                if let Some(&r) = tracker.slice_to_root.get(v) {
                                    tracker.elem_ref_to_root.insert(res, r);
                                }
                            }
                            (Root::Value(v), _) => {
                                tracker.disq.insert(LocalVecRoot::Value(*v));
                                if let Some(r) = tracker.root_of(*v) {
                                    tracker.disq.insert(r);
                                }
                            }
                        }
                    }
                }
                OpKind::Copy(s) | OpKind::Move(s) => {
                    if let Some(res) = op.result {
                        if let Some(&r) = tracker.root_borrows.get(s) {
                            tracker.root_borrows.insert(res, r);
                        }
                        if let Some(&r) = tracker.slice_to_root.get(s) {
                            tracker.slice_to_root.insert(res, r);
                        }
                        if let Some(&r) = tracker.elem_ref_to_root.get(s) {
                            tracker.elem_ref_to_root.insert(res, r);
                        }
                    }
                }
                OpKind::Call {
                    semantic:
                        CallSemantic::Standard(
                            StandardOperation::VecAsSlice
                            | StandardOperation::NativeVecAsSlice
                            | StandardOperation::VecAsMutSlice
                            | StandardOperation::NativeVecAsMutSlice,
                        ),
                    args,
                    ..
                } => {
                    if let (Some(res), Some(&a0)) = (op.result, args.first()) {
                        if let Some(&r) = tracker.root_borrows.get(&a0) {
                            tracker.slice_to_root.insert(res, r);
                        }
                    }
                }
                OpKind::Call {
                    semantic:
                        CallSemantic::Standard(
                            StandardOperation::VecIndex | StandardOperation::VecIndexMut,
                        ),
                    args,
                    ..
                } => {
                    if let (Some(res), Some(&a0)) = (op.result, args.first()) {
                        if let Some(&r) = tracker.root_borrows.get(&a0) {
                            tracker.elem_ref_to_root.insert(res, r);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    for &b in &cx.cfg().doms.rpo {
        let blk = &func.blocks[b];
        blk.term.for_each_use(|u| tracker.disqualify_value(u));
        for (oi, op) in blk.all_ops().enumerate() {
            match &op.kind {
                OpKind::Deref(ptr) => {
                    if let (Some(res), Some(&r)) = (op.result, tracker.elem_ref_to_root.get(ptr)) {
                        tracker.load_to_root.insert(res, r);
                        tracker.load_to_root.insert(intervals.canon(res), r);
                    }
                }
                OpKind::StoreThrough { ptr, v } => {
                    if let Some(&r) = tracker.elem_ref_to_root.get(ptr) {
                        tracker.root_writes.entry(r).or_default().push(WLocalWrite {
                            block: b,
                            op_idx: oi,
                            val: *v,
                        });
                    } else if let Some(&r) = tracker
                        .root_borrows
                        .get(ptr)
                        .or_else(|| tracker.slice_to_root.get(ptr))
                    {
                        tracker.disq.insert(r);
                    }
                }
                OpKind::Call { semantic, args, .. } => {
                    let first_root = args
                        .first()
                        .and_then(|a| {
                            tracker
                                .root_borrows
                                .get(a)
                                .or_else(|| tracker.slice_to_root.get(a))
                        })
                        .copied();
                    let allowed_on_first = matches!(
                        semantic,
                        CallSemantic::Standard(
                            StandardOperation::VecAsSlice
                                | StandardOperation::NativeVecAsSlice
                                | StandardOperation::VecAsMutSlice
                                | StandardOperation::NativeVecAsMutSlice
                                | StandardOperation::VecLen
                                | StandardOperation::VecIsEmpty
                                | StandardOperation::VecIndex
                                | StandardOperation::VecIndexMut
                                | StandardOperation::VecPush
                                | StandardOperation::NativeVecPush
                                | StandardOperation::VecPop
                                | StandardOperation::NativeVecPop
                                | StandardOperation::VecClear
                                | StandardOperation::VecTruncate
                                | StandardOperation::VecReserve
                                | StandardOperation::VecReserveExact
                                | StandardOperation::NativeVecReserve
                                | StandardOperation::NativeVecReserveExact
                                | StandardOperation::SliceSwap
                                | StandardOperation::SliceSort
                                | StandardOperation::SliceSortCmp
                                | StandardOperation::VecDrop
                        )
                    );
                    if let Some(r) = first_root {
                        if !allowed_on_first {
                            tracker.disq.insert(r);
                        } else if matches!(
                            semantic,
                            CallSemantic::Standard(
                                StandardOperation::VecPush | StandardOperation::NativeVecPush
                            )
                        ) && args.len() >= 2
                        {
                            tracker.root_writes.entry(r).or_default().push(WLocalWrite {
                                block: b,
                                op_idx: oi,
                                val: args[1],
                            });
                        }
                    }
                    for (ai, &a) in args.iter().enumerate() {
                        if ai == 0 && first_root.is_some() {
                            continue;
                        }
                        tracker.disqualify_value(a);
                    }
                }
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    ..
                }
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::BorrowView { .. }
                | OpKind::Drop { .. } => {}
                _ => {
                    op.kind.for_each_use(|u| tracker.disqualify_value(u));
                }
            }
        }
    }
    tracker
}

#[allow(
    clippy::too_many_arguments,
    reason = "verifies one local Vec write against intervals, proven roots, and target length"
)]
fn local_write_satisfies(
    cx: &WitnessCheckCx<'_>,
    table: &TypeTable,
    intervals: &WitnessIntervals,
    tracker: &WLocalVecTracker,
    proven: &BTreeMap<LocalVecRoot, WLocalBound>,
    self_root: LocalVecRoot,
    write: WLocalWrite,
    len_c: ValueId,
    bound: WLocalBound,
) -> bool {
    let cv = intervals.canon(write.val);
    if local_value_satisfies(
        cx,
        table,
        intervals,
        tracker,
        proven,
        self_root,
        write.block,
        write.op_idx,
        cv,
        len_c,
        bound,
    ) {
        return true;
    }
    if let Some(OpKind::Cast {
        kind: CastKind::IntToInt,
        v: src,
        from,
        to,
    }) = cx.def_kind(cv)
    {
        if matches!(
            (table.int_info(*from), table.int_info(*to)),
            (Some((false, _)), Some((false, _)))
        ) {
            return local_value_satisfies(
                cx,
                table,
                intervals,
                tracker,
                proven,
                self_root,
                write.block,
                write.op_idx,
                *src,
                len_c,
                bound,
            );
        }
    }
    false
}

#[allow(
    clippy::too_many_arguments,
    reason = "verifies one local Vec written value against intervals, proven roots, and target length"
)]
fn local_value_satisfies(
    cx: &WitnessCheckCx<'_>,
    table: &TypeTable,
    intervals: &WitnessIntervals,
    tracker: &WLocalVecTracker,
    proven: &BTreeMap<LocalVecRoot, WLocalBound>,
    self_root: LocalVecRoot,
    block: RBlockId,
    op_idx: usize,
    inner: ValueId,
    len_c: ValueId,
    bound: WLocalBound,
) -> bool {
    let ic = intervals.canon(inner);
    if tracker.load_to_root.get(&ic) == Some(&self_root) {
        return true;
    }
    if let Some(&other_r) = tracker.load_to_root.get(&ic) {
        if let Some(&ob) = proven.get(&other_r) {
            if matches!(
                (ob, bound),
                (WLocalBound::Lt, _)
                    | (WLocalBound::Le, WLocalBound::Le | WLocalBound::LePlusOne)
                    | (WLocalBound::LePlusOne, WLocalBound::LePlusOne)
            ) {
                return true;
            }
        }
    }

    if let Some(OpKind::Const(ConstTree::Scalar { bits, bytes })) = cx.def_kind(ic) {
        let max = intervals.widths[ic.0 as usize].map_or(u128::MAX, width_max);
        let c = mask(*bits, *bytes).min(max);
        let len_lo = intervals
            .interval_at_site(len_c, block, Some(op_idx))
            .map_or(0, |iv| iv.lo);
        return match bound {
            WLocalBound::Lt => c < len_lo,
            WLocalBound::Le => c <= len_lo,
            WLocalBound::LePlusOne => c <= len_lo.saturating_add(1),
        };
    }

    let is_lt_len = |x: ValueId| -> bool {
        let xc = intervals.canon(x);
        if let (Some(xiv), Some(liv)) = (
            intervals.interval_at_site(xc, block, Some(op_idx)),
            intervals.interval_at_site(len_c, block, Some(op_idx)),
        ) {
            if xiv.hi < liv.lo {
                return true;
            }
        }
        let b = block.0 as usize;
        let has_lt_fact = intervals.entry_facts[b]
            .iter()
            .copied()
            .chain(intervals.facts.iter().enumerate().filter_map(|(i, f)| {
                matches!(f.site, super::intervals::WSite::Assert { block: fb, index: fi, .. }
                    if fb == block && fi < op_idx)
                .then_some(i)
            }))
            .any(|fi| {
                let f = intervals.facts[fi];
                f.rel == WRel::Lt
                    && matches!(f.x, WBound::Value(fx) if intervals.same_term(fx, xc))
                    && matches!(f.y, WBound::Value(fy) if intervals.same_term(fy, len_c))
            });
        if has_lt_fact {
            return true;
        }
        if let Some(OpKind::Binary {
            op: BinaryOp::Sub | BinaryOp::SubUnchecked,
            l,
            r,
            ty,
        }) = cx.def_kind(xc)
        {
            if matches!(table.int_info(*ty), Some((false, _))) {
                if let Some(OpKind::Const(ConstTree::Scalar { bits: kb, bytes })) =
                    cx.def_kind(intervals.canon(*r))
                {
                    let k = mask(*kb, *bytes);
                    let lc = intervals.canon(*l);
                    if let Some(&or) = tracker.load_to_root.get(&lc) {
                        if let Some(&ob) = proven.get(&or) {
                            let liv = intervals.interval_at_site(lc, block, Some(op_idx));
                            if (ob == WLocalBound::Le && k == 1 && liv.is_some_and(|iv| iv.lo >= 1))
                                || (ob == WLocalBound::LePlusOne
                                    && k == 2
                                    && liv.is_some_and(|iv| iv.lo >= 2))
                            {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        if let Some(&or) = tracker.load_to_root.get(&xc) {
            if proven.get(&or) == Some(&WLocalBound::Lt) {
                return true;
            }
        }
        false
    };

    let is_add_const_lt_len = |expected_k: u128| -> bool {
        let Some(OpKind::Binary {
            op: BinaryOp::Add | BinaryOp::AddUnchecked,
            l,
            r,
            ty,
        }) = cx.def_kind(ic)
        else {
            return false;
        };
        if !matches!(table.int_info(*ty), Some((false, _))) {
            return false;
        }
        let is_k = |v: ValueId| {
            matches!(
                cx.def_kind(intervals.canon(v)),
                Some(OpKind::Const(ConstTree::Scalar { bits, .. })) if *bits == expected_k
            )
        };
        (is_k(*r) && is_lt_len(*l)) || (is_k(*l) && is_lt_len(*r))
    };

    match bound {
        WLocalBound::Lt => is_lt_len(ic),
        WLocalBound::Le => is_lt_len(ic) || is_add_const_lt_len(1),
        WLocalBound::LePlusOne => is_lt_len(ic) || is_add_const_lt_len(2),
    }
}

fn check_bounds_local_bounded_vec(
    cx: &WitnessCheckCx<'_>,
    table: &TypeTable,
    site: BoundsSite,
    vec_root: LocalVecRoot,
    load_val: ValueId,
    sub_offset: SubOffset,
) -> Result<(), WitnessError> {
    let func = cx.func;
    match vec_root {
        LocalVecRoot::Cell(cell) => {
            let Some(cdef) = func.cells.get(cell) else {
                return Err(WitnessError::LocalVecRootInvalid {
                    root: vec_root,
                    detail: "is gone",
                });
            };
            if !is_global_vec_ty(table, cdef.ty) {
                return Err(WitnessError::LocalVecRootInvalid {
                    root: vec_root,
                    detail: "is not a Vec<T, Global>",
                });
            }
            if func.blocks.iter().any(|b| {
                b.all_ops().any(|op| {
                    matches!(&op.kind, OpKind::RawView { root: Root::Cell(c), .. } if *c == cell)
                })
            }) {
                return Err(WitnessError::LocalVecRootInvalid {
                    root: vec_root,
                    detail: "has an unsafe RawView",
                });
            }
        }
        LocalVecRoot::Value(val) => {
            let Some(vdef) = func.values.get(val) else {
                return Err(WitnessError::LocalVecRootInvalid {
                    root: vec_root,
                    detail: "is gone",
                });
            };
            if !is_global_vec_ty(table, vdef.ty) {
                return Err(WitnessError::LocalVecRootInvalid {
                    root: vec_root,
                    detail: "is not a Vec<T, Global>",
                });
            }
            if func.blocks.iter().any(|b| {
                b.all_ops().any(|op| {
                    matches!(&op.kind, OpKind::RawView { root: Root::Value(v), .. } if *v == val)
                })
            }) {
                return Err(WitnessError::LocalVecRootInvalid {
                    root: vec_root,
                    detail: "has an unsafe RawView",
                });
            }
        }
    }
    if (load_val.0 as usize) >= func.values.len() {
        return Err(WitnessError::LoadValOutOfRange(load_val));
    }
    let p_load = peel_transparent(cx, table, load_val);
    if !matches!(cx.def_kind(p_load), Some(OpKind::Deref(_))) {
        return Err(WitnessError::LoadValNotDeref(load_val));
    }
    let intervals = cx.intervals();
    let p_idx = peel_transparent(cx, table, site.index);
    let required_bound = match sub_offset {
        SubOffset::Zero => {
            if p_idx != p_load && !intervals.same_term(site.index, load_val) {
                return Err(WitnessError::LocalVecIndexMismatch {
                    index: site.index,
                    load_val,
                    sub_offset: None,
                });
            }
            WLocalBound::Lt
        }
        SubOffset::Guarded {
            offset,
            block: guard_block,
            cond: guard_cond,
        } => {
            let sub_ok = matches!(
                cx.def_kind(p_idx),
                Some(OpKind::Binary {
                    op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                    l,
                    r,
                    ..
                }) if (peel_transparent(cx, table, *l) == p_load || intervals.same_term(*l, load_val))
                    && matches!(
                        cx.def_kind(peel_transparent(cx, table, *r)),
                        Some(OpKind::Const(ConstTree::Scalar { bits, bytes }))
                            if mask(*bits, *bytes) == offset.get()
                    )
            );
            if !sub_ok {
                return Err(WitnessError::LocalVecIndexMismatch {
                    index: site.index,
                    load_val,
                    sub_offset: Some(offset),
                });
            }
            cx.check_dominating_guard(
                "LocalBoundedVec guard",
                guard_block,
                guard_cond,
                site.block,
            )?;
            let site_pos = estimate_site_pos(func, intervals, site);
            let k = offset.get();
            let guard_ok = intervals
                .interval_at_site(load_val, site.block, site_pos)
                .is_some_and(|iv| iv.lo >= k)
                && (guard_proves_min(intervals, guard_block, guard_cond, load_val, 1)
                    || intervals
                        .ne_facts_established_at(guard_block, guard_cond)
                        .into_iter()
                        .any(|nf| intervals.same_term(nf.v, load_val) && nf.c == k - 1));
            if !guard_ok {
                return Err(WitnessError::LocalVecWriteUnproven {
                    root: vec_root,
                    detail: "sub_offset guard does not prove load_val >= offset",
                });
            }
            match k {
                1 => WLocalBound::Le,
                2 => WLocalBound::LePlusOne,
                _ => {
                    return Err(WitnessError::LocalVecWriteUnproven {
                        root: vec_root,
                        detail: "unsupported LocalBoundedVec sub_offset (expected 1 or 2)",
                    });
                }
            }
        }
    };

    // Independently discover local vecs, check non-escape, check `load_val` comes from `vec_root`,
    // and check ALL writes to `vec_root` obey `required_bound` relative to `site.length`!
    let tracker = scan_local_vecs(cx, table, intervals);
    if tracker.disq.contains(&vec_root) || !tracker.init_zeroed_block.contains_key(&vec_root) {
        return Err(WitnessError::LocalVecRootInvalid {
            root: vec_root,
            detail: "escaped or lacks verified zeroed/empty initialization",
        });
    }
    let load_root = tracker
        .load_to_root
        .get(&load_val)
        .or_else(|| tracker.load_to_root.get(&p_load))
        .or_else(|| tracker.load_to_root.get(&intervals.canon(load_val)))
        .copied();
    if load_root != Some(vec_root) {
        return Err(WitnessError::LocalVecWriteUnproven {
            root: vec_root,
            detail: "load_val does not read an element of vec_root",
        });
    }

    let len_c = intervals.canon(site.length);
    let surviving_roots: Vec<LocalVecRoot> = tracker
        .init_zeroed_block
        .keys()
        .copied()
        .filter(|r| !tracker.disq.contains(r) && tracker.root_writes.contains_key(r))
        .collect();

    let mut proven: BTreeMap<LocalVecRoot, WLocalBound> = BTreeMap::new();
    for _round in 0..3 {
        let mut changed = false;
        for &root in &surviving_roots {
            if proven.contains_key(&root) {
                continue;
            }
            let Some(&(init_b, is_empty)) = tracker.init_zeroed_block.get(&root) else {
                continue;
            };
            let Some(writes) = tracker.root_writes.get(&root) else {
                continue;
            };
            for bound in [WLocalBound::Lt, WLocalBound::Le, WLocalBound::LePlusOne] {
                if !is_empty && bound == WLocalBound::Lt {
                    let len_pos = intervals
                        .interval_at_entry(len_c, init_b)
                        .is_some_and(|iv| iv.lo >= 1);
                    if !len_pos {
                        continue;
                    }
                }
                let len_max_ok = match bound {
                    WLocalBound::Lt => true,
                    WLocalBound::Le => {
                        let w = intervals.widths[len_c.0 as usize].unwrap_or(32);
                        intervals
                            .base_interval(len_c)
                            .is_some_and(|iv| iv.hi < width_max(w))
                    }
                    WLocalBound::LePlusOne => {
                        let w = intervals.widths[len_c.0 as usize].unwrap_or(32);
                        intervals
                            .base_interval(len_c)
                            .is_some_and(|iv| iv.hi.saturating_add(1) < width_max(w))
                    }
                };
                if !len_max_ok {
                    continue;
                }
                if writes.iter().all(|&w| {
                    local_write_satisfies(
                        cx, table, intervals, &tracker, &proven, root, w, len_c, bound,
                    )
                }) {
                    proven.insert(root, bound);
                    changed = true;
                    break;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let ok = proven.get(&vec_root).is_some_and(|&b| {
        matches!(
            (b, required_bound),
            (WLocalBound::Lt, _)
                | (WLocalBound::Le, WLocalBound::Le | WLocalBound::LePlusOne)
                | (WLocalBound::LePlusOne, WLocalBound::LePlusOne)
        )
    });
    if ok {
        Ok(())
    } else {
        Err(WitnessError::LocalVecWriteUnproven {
            root: vec_root,
            detail: "not all writes to vec_root are proven bounded by site length",
        })
    }
}

// ---------------------------------------------------------------------------
// Independent SliceCursorLoop verifier
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub(super) struct SliceCursorClaim {
    pub preheader: RBlockId,
    pub header: RBlockId,
    pub direct: RBlockId,
    pub body: RBlockId,
    pub exit: RBlockId,
    pub source: ValueId,
    pub len: ValueId,
    pub bound_len: ValueId,
    pub cursor: ValueId,
    pub body_cursor: ValueId,
    pub next: ValueId,
}

pub(super) fn check_slice_cursor_loop(
    cx: &WitnessCheckCx<'_>,
    table: &TypeTable,
    claim: SliceCursorClaim,
) -> Result<(), WitnessError> {
    let func = cx.func;
    for blk in [
        claim.preheader,
        claim.header,
        claim.direct,
        claim.body,
        claim.exit,
    ] {
        if func.blocks.get(blk).is_none() {
            return Err(WitnessError::MissingBlock(blk));
        }
    }
    for val in [
        claim.source,
        claim.len,
        claim.bound_len,
        claim.cursor,
        claim.body_cursor,
        claim.next,
    ] {
        if (val.0 as usize) >= func.values.len() {
            return Err(WitnessError::OperandsOutOfRange);
        }
    }

    let doms = &cx.cfg().doms;
    if !doms.dominates(claim.preheader, claim.header) {
        return Err(WitnessError::BlockDoesNotDominate {
            role: "slice cursor preheader",
            dominator: claim.preheader,
            target: claim.header,
        });
    }
    if !doms.dominates(claim.header, claim.direct) {
        return Err(WitnessError::BlockDoesNotDominate {
            role: "slice cursor header",
            dominator: claim.header,
            target: claim.direct,
        });
    }

    // 1. `source` must be an immutable reference to a sized, non-ZST slice.
    let src_def = &func.values[claim.source];
    let src_is_immut_slice = matches!(src_def.carrier, Carrier::Baseline | Carrier::SliceView)
        && matches!(
            table.get(src_def.ty).map(|d| &d.kind),
            Some(TypeKind::Reference {
                pointee,
                mutable: false,
            }) if matches!(
                table.get(*pointee).map(|d| &d.kind),
                Some(TypeKind::Slice(elem))
                    if table
                        .get(table.peeled(*elem))
                        .is_some_and(|d| d.layout.sized && !d.layout.zst)
            )
        );
    if !src_is_immut_slice {
        return Err(WitnessError::SliceCursorInvalid(
            "source is not an immutable non-ZST slice reference",
        ));
    }

    // 2. `cursor` is a header block parameter; non-backedges come from `preheader` passing const 0,
    //    and every backedge passes `next`.
    let Some((h_blk, cursor_pos)) = cx.def_use().param_site(claim.cursor) else {
        return Err(WitnessError::NotBlockParam(claim.cursor));
    };
    if h_blk != claim.header || claim.header.0 == 0 {
        return Err(WitnessError::SliceCursorInvalid(
            "cursor is not a parameter of header",
        ));
    }
    let cursor_ty = func.values[claim.cursor].ty;
    if table.int_info(cursor_ty).is_none() {
        return Err(WitnessError::SliceCursorInvalid(
            "cursor does not have an integer type",
        ));
    }
    let incoming = Cfg::incoming_edges(func);
    let edges = &incoming[claim.header.0 as usize];
    let mut saw_preheader = false;
    let mut saw_backedge = false;
    for &(pred, args) in edges {
        let Some(&arg) = args.get(cursor_pos) else {
            return Err(WitnessError::SliceCursorInvalid(
                "header incoming edge missing cursor argument",
            ));
        };
        if doms.dominates(claim.header, pred) {
            saw_backedge = true;
            if peel_transparent(cx, table, arg) != peel_transparent(cx, table, claim.next) {
                return Err(WitnessError::SliceCursorInvalid(
                    "loop backedge does not pass cursor next value",
                ));
            }
        } else {
            if pred != claim.preheader {
                return Err(WitnessError::SliceCursorInvalid(
                    "header has non-preheader entry edge",
                ));
            }
            saw_preheader = true;
            let is_zero = matches!(
                cx.def_kind(peel_transparent(cx, table, arg)),
                Some(OpKind::Const(ConstTree::Scalar { bits: 0, .. }))
            );
            if !is_zero {
                return Err(WitnessError::SliceCursorInvalid(
                    "preheader does not initialize cursor to 0",
                ));
            }
        }
    }
    if !saw_preheader || !saw_backedge {
        return Err(WitnessError::SliceCursorInvalid(
            "header lacks preheader or backedge",
        ));
    }

    // 3. `header` computes `cond = Lt(cursor, bound_len)` and switches `0 -> exit, default -> direct(cursor)`.
    let header_blk = &func.blocks[claim.header];
    let RTerm::Switch {
        scrut,
        cases,
        default: (def_target, def_args),
        ..
    } = &header_blk.term
    else {
        return Err(WitnessError::SliceCursorInvalid(
            "header does not terminate in Switch",
        ));
    };
    if *def_target != claim.direct
        || def_args.as_slice() != [claim.cursor]
        || cases.len() != 1
        || cases[0].0 != 0
        || cases[0].1 != claim.exit
    {
        return Err(WitnessError::SliceCursorInvalid(
            "header Switch targets or arm values do not match cursor loop",
        ));
    }
    let cond_ok = matches!(
        cx.def_kind(*scrut),
        Some(OpKind::Binary {
            op: BinaryOp::Lt,
            l,
            r,
            ty,
        }) if *l == claim.cursor && *r == claim.bound_len && *ty == cursor_ty
    );
    if !cond_ok {
        return Err(WitnessError::SliceCursorInvalid(
            "header Switch scrutinee is not Lt(cursor, bound_len)",
        ));
    }

    // 4. `bound_len` matches `len` (directly or via `IntToInt` cast), and `len` is the slice length
    //    of `source` (directly via `PtrMetadata`, or equivalent through copies/reborrows/`&str -> &[u8]`).
    let bound_ok = claim.bound_len == claim.len
        || matches!(
            cx.def_kind(claim.bound_len),
            Some(OpKind::Cast {
                kind: CastKind::IntToInt,
                v,
                from,
                to,
            }) if *v == claim.len
                && matches!(table.int_info(*from), Some((false, _)))
                && *to == cursor_ty
        );
    if !bound_ok {
        return Err(WitnessError::SliceCursorInvalid(
            "bound_len is not len or IntToInt cast of len",
        ));
    }
    if !len_matches_slice_source(cx, table, claim.len, claim.source) {
        return Err(WitnessError::SliceCursorInvalid(
            "len is not derived from source slice length",
        ));
    }

    // 5. `direct` receives `[body_cursor]`, accesses `source[body_cursor]` via immutable BorrowView,
    //    computes `next = body_cursor + 1`, and jumps to `body`.
    let direct_blk = &func.blocks[claim.direct];
    if direct_blk.params.as_slice() != [claim.body_cursor] {
        return Err(WitnessError::SliceCursorInvalid(
            "direct block parameters do not match [body_cursor]",
        ));
    }
    if !matches!(&direct_blk.term, RTerm::Goto(target, _) if *target == claim.body) {
        return Err(WitnessError::SliceCursorInvalid(
            "direct block does not jump to body",
        ));
    }
    let intervals = cx.intervals();
    let has_elem_borrow = direct_blk.plain_ops.iter().any(|op| {
        matches!(
            &op.kind,
            OpKind::BorrowView {
                root: Root::Value(root_v),
                path,
                mutable: false,
            } if intervals.same_term(*root_v, claim.source)
                && matches!(path.as_slice(), [Proj::Deref, Proj::Index(idx)] if *idx == claim.body_cursor)
        )
    });
    if !has_elem_borrow {
        return Err(WitnessError::SliceCursorInvalid(
            "direct block does not borrow source[body_cursor]",
        ));
    }
    let next_ok = direct_blk.plain_ops.iter().any(|op| {
        op.result == Some(claim.next)
            && matches!(
                &op.kind,
                OpKind::Binary {
                    op: BinaryOp::Add | BinaryOp::AddUnchecked,
                    l,
                    r,
                    ty,
                } if *l == claim.body_cursor
                    && *ty == cursor_ty
                    && matches!(
                        cx.def_kind(peel_transparent(cx, table, *r)),
                        Some(OpKind::Const(ConstTree::Scalar { bits: 1, .. }))
                    )
            )
    });
    if !next_ok {
        return Err(WitnessError::SliceCursorInvalid(
            "direct block does not compute next = body_cursor + 1",
        ));
    }

    Ok(())
}

/// Checks whether `len` denotes the length of slice `source` (tracing through `PtrMetadata`,
/// `SliceView`, `Copy`/`Move`, reborrows, `&str -> &[u8]` casts, and `WitnessIntervals::same_term`).
fn len_matches_slice_source(
    cx: &WitnessCheckCx<'_>,
    table: &TypeTable,
    len: ValueId,
    source: ValueId,
) -> bool {
    let intervals = cx.intervals();
    let peel_slice = |mut v: ValueId| -> ValueId {
        for _ in 0..12 {
            match cx.def_kind(v) {
                Some(OpKind::Copy(s) | OpKind::Move(s)) => v = *s,
                Some(OpKind::BorrowView {
                    root: Root::Value(s),
                    path,
                    ..
                }) if matches!(path.as_slice(), [] | [Proj::Deref]) => v = *s,
                Some(OpKind::Cast {
                    kind: CastKind::Subtype | CastKind::PtrToPtr | CastKind::PointerCoercion,
                    v: s,
                    ..
                }) => v = *s,
                _ => break,
            }
        }
        v
    };

    let src_root = peel_slice(source);
    let len_p = peel_transparent(cx, table, len);

    // Direct `SliceView { len: l }` defining `source`.
    if let Some(OpKind::SliceView { len: sv_len, .. }) = cx.def_kind(src_root) {
        if intervals.same_term(*sv_len, len) || peel_transparent(cx, table, *sv_len) == len_p {
            return true;
        }
    }
    // `len` is `PtrMetadata(p)` where `p` peels to `source` (or same canonical term).
    if let Some(OpKind::Unary {
        op: UnaryOp::PtrMetadata,
        v: meta_v,
        ..
    }) = cx.def_kind(len_p)
    {
        let meta_root = peel_slice(*meta_v);
        if meta_root == src_root
            || intervals.same_term(meta_root, src_root)
            || intervals.same_term(*meta_v, source)
        {
            return true;
        }
    }
    // Any `PtrMetadata(p)` in `func` on `source` that GVN unified with `len`.
    for blk in &cx.func.blocks {
        for op in blk.all_ops() {
            let Some(res) = op.result else { continue };
            if let OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: meta_v,
                ..
            } = op.kind
            {
                let meta_root = peel_slice(meta_v);
                if (meta_root == src_root || intervals.same_term(meta_root, src_root))
                    && intervals.same_term(res, len)
                {
                    return true;
                }
            }
        }
    }
    // `source` comes from `VecAsSlice(v)` and `len` is `VecLen(v)` or unified with `v`'s length.
    if let Some(OpKind::Call {
        semantic:
            CallSemantic::Standard(
                StandardOperation::VecAsSlice
                | StandardOperation::NativeVecAsSlice
                | StandardOperation::VecAsMutSlice
                | StandardOperation::NativeVecAsMutSlice,
            ),
        args,
        ..
    }) = cx.def_kind(src_root)
    {
        if let Some(&vec_arg) = args.first() {
            if let Some(OpKind::Call {
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
                args: len_args,
                ..
            }) = cx.def_kind(len_p)
            {
                if let Some(&lv) = len_args.first() {
                    if peel_slice(lv) == peel_slice(vec_arg) || intervals.same_term(lv, vec_arg) {
                        return true;
                    }
                }
            }
        }
    }
    // `source` is constructed via sysroot `slice_from_parts` / `sfp` `(ptr, len)`.
    if let Some(OpKind::Call {
        callee: Callee::Runtime {
            member,
            sysroot: true,
        },
        args,
        ..
    }) = cx.def_kind(src_root)
    {
        if cx
            .interns
            .and_then(|i| i.str(*member))
            .is_some_and(|m| matches!(m, "sfp" | "slice_from_parts"))
            && args.get(1).is_some_and(|&a| {
                intervals.same_term(a, len) || peel_transparent(cx, table, a) == len_p
            })
        {
            return true;
        }
    }
    // Fallback: single-edge block param or `BorrowView` of a fixed array `[T; N]`.
    if let Some(OpKind::Const(ConstTree::Scalar { bits, bytes })) = cx.def_kind(len_p) {
        let const_len = mask(*bits, *bytes);
        if let Some(OpKind::Cast {
            kind: CastKind::PointerCoercion,
            from,
            ..
        }) = cx.def_kind(source)
        {
            if let Some(pt) = table.pointee(*from) {
                if let Some(TypeKind::Array { length, .. }) =
                    table.get(table.peeled(pt)).map(|d| &d.kind)
                {
                    if u128::from(*length) == const_len {
                        return true;
                    }
                }
            }
        }
    }
    false
}
