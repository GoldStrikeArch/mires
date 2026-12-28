//! Verification of [`super::AnchoredWitness::BoundsRemoved`] proofs across all [`BoundsFact`] kinds.

use crate::analysis::arena::{ArenaFieldKind, ProgramBoundsFacts};
use crate::analysis::heap::is_global_vec_ty;
use crate::jir::repr::{OpKind, RBlockId, RTerm, Root, ValueId};
use crate::jir::semantic::{BinaryOp, DefinitionId, TypeId};
use crate::jir::types::TypeKind;

use super::anchored::{width_max, GuardPolarity, WitnessCheckCx};
use super::bounds_eval::witness_upper_bound_at;
use super::value_equiv::{same_length_value, same_ssa_value, witness_peel_affine};
use super::{
    ArenaIndexSource, BoundsFact, ChainStep, GuardSite, LocalVecRoot, MinBridge, SentinelGuard,
    SubOffset, SumBaseRel, WitnessFailure,
};

/// Lightweight structural and guard verification for [`AnchoredWitness::BoundsRemoved`].
pub(super) fn check_bounds(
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
        } => check_bounds_arena(
            cx,
            arena_facts,
            block,
            index,
            length,
            elem_def,
            sentinel,
            source,
        ),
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

#[derive(Clone, Copy)]
struct RelGuard {
    role: &'static str,
    guard: GuardSite,
    block: RBlockId,
    lhs: ValueId,
    rhs: ValueId,
    strict: bool,
}

fn guard_proves_rel(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    req: RelGuard,
) -> Result<(), WitnessFailure> {
    let pairs = guard_directed_pairs(cx, req.role, req.guard, req.block, req.strict)?;
    let matched = pairs.iter().any(|&(fx, fy)| {
        affine_le_match(cx, req.lhs, fx)
            && (same_ssa_value(cx, fy, req.rhs, 0)
                || same_length_value(cx, arena_facts, fy, req.rhs))
    });
    matched.then_some(()).ok_or(WitnessFailure::GuardInvalid {
        role: req.role,
        guard: req.guard,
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
        RelGuard {
            role: "min param",
            guard: other_guard,
            block: other_pred,
            lhs: other_arg,
            rhs,
            strict: false,
        },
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

fn check_bounds_chain(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    block: RBlockId,
    index: ValueId,
    length: ValueId,
    steps: &[ChainStep],
) -> Result<(), WitnessFailure> {
    if steps.is_empty() || steps.len() > 6 {
        return Err(WitnessFailure::BoundsInvalid(
            "relational chain must have 1..=6 steps",
        ));
    }
    let mut verifier = ChainVerifier {
        cx,
        arena_facts,
        block,
        cur: index,
        cur_add: 0,
        any_strict: false,
    };
    for &step in steps {
        verifier.check_step(step)?;
    }
    verifier.finish(length)
}

/// Sequential verifier for [`BoundsFact::Chain`] steps sharing cursor and pending offset state.
struct ChainVerifier<'a> {
    cx: &'a WitnessCheckCx<'a>,
    arena_facts: Option<&'a ProgramBoundsFacts>,
    block: RBlockId,
    cur: ValueId,
    cur_add: u128,
    any_strict: bool,
}

impl ChainVerifier<'_> {
    fn req(ok: bool, msg: &'static str) -> Result<(), WitnessFailure> {
        ok.then_some(()).ok_or(WitnessFailure::BoundsInvalid(msg))
    }

    fn check_in_range(&self, vals: &[ValueId]) -> Result<(), WitnessFailure> {
        if vals
            .iter()
            .any(|v| (v.0 as usize) >= self.cx.func.values.len())
        {
            Err(WitnessFailure::OperandsOutOfRange)
        } else {
            Ok(())
        }
    }

    fn proves_rel(
        &self,
        role: &'static str,
        guard: GuardSite,
        lhs: ValueId,
        rhs: ValueId,
        strict: bool,
    ) -> Result<(), WitnessFailure> {
        guard_proves_rel(
            self.cx,
            self.arena_facts,
            RelGuard {
                role,
                guard,
                block: self.block,
                lhs,
                rhs,
                strict,
            },
        )
    }

    fn check_step(&mut self, step: ChainStep) -> Result<(), WitnessFailure> {
        if self.cur_add > 0 && !matches!(step, ChainStep::Guard { .. }) {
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
            } => self.step_guard(guard, lhs, rhs, strict),
            ChainStep::BitAndMask { lhs, mask } => self.step_bitand_mask(lhs, mask),
            ChainStep::MinParam {
                lhs,
                rhs,
                other_guard,
            } => self.step_min_param(lhs, rhs, other_guard),
            ChainStep::MinIntrinsic { lhs, rhs } => self.step_min_intrinsic(lhs, rhs),
            ChainStep::SubMonotone {
                lhs,
                minuend,
                sub_guard,
                bridge_min,
            } => self.step_sub_monotone(lhs, minuend, sub_guard, bridge_min),
            ChainStep::AddSubMonotone {
                lhs,
                base,
                offset,
                sub_guard,
                bridge_min,
            } => self.step_add_sub_monotone(lhs, base, offset, sub_guard, bridge_min),
            ChainStep::SumCancel { .. } => self.step_sum_cancel(step),
        }
    }

    fn step_guard(
        &mut self,
        guard: GuardSite,
        lhs: ValueId,
        rhs: ValueId,
        strict: bool,
    ) -> Result<(), WitnessFailure> {
        self.check_in_range(&[lhs, rhs])?;
        Self::req(
            affine_le_match_shifted(self.cx, self.cur, self.cur_add, lhs),
            "chain Guard step lhs does not connect to previous value",
        )?;
        if self.cur_add > 0 {
            let (lhs_base, lhs_k) = witness_peel_affine(self.cx, lhs);
            if let Ok(lhs_k_u) = u128::try_from(lhs_k) {
                if let Some(bits) = self.cx.unsigned_bits(lhs_base) {
                    let nonwrap = width_max(bits).checked_sub(lhs_k_u).is_some_and(|lim| {
                        witness_upper_bound_at(self.cx, self.arena_facts, self.block, lhs_base)
                            .is_some_and(|hi| hi <= lim)
                    });
                    Self::req(nonwrap, "chain AddSubMonotone guard offset may wrap")?;
                }
            }
        }
        self.proves_rel("chain guard", guard, lhs, rhs, strict)?;
        self.cur = rhs;
        self.cur_add = 0;
        self.any_strict |= strict;
        Ok(())
    }

    fn step_bitand_mask(&mut self, lhs: ValueId, mask: ValueId) -> Result<(), WitnessFailure> {
        self.check_in_range(&[lhs, mask])?;
        Self::req(
            same_ssa_value(self.cx, self.cur, lhs, 0),
            "chain BitAndMask lhs does not connect to previous value",
        )?;
        let is_and = matches!(
            self.cx.def_kind(self.cx.peel(lhs)),
            Some(OpKind::Binary {
                op: BinaryOp::BitAnd,
                l,
                r,
                ty,
            }) if matches!(self.cx.table.int_info(*ty), Some((false, _)))
                && (same_ssa_value(self.cx, *l, mask, 0) || same_ssa_value(self.cx, *r, mask, 0))
        );
        Self::req(is_and, "chain BitAndMask step is not an unsigned BitAnd")?;
        self.cur = mask;
        Ok(())
    }

    fn step_min_param(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
        other_guard: GuardSite,
    ) -> Result<(), WitnessFailure> {
        self.check_in_range(&[lhs, rhs])?;
        Self::req(
            same_ssa_value(self.cx, self.cur, lhs, 0),
            "chain MinParam lhs does not connect to previous value",
        )?;
        check_min_param_step(self.cx, self.arena_facts, self.block, lhs, rhs, other_guard)?;
        self.cur = rhs;
        Ok(())
    }

    fn step_min_intrinsic(&mut self, lhs: ValueId, rhs: ValueId) -> Result<(), WitnessFailure> {
        self.check_in_range(&[lhs, rhs])?;
        Self::req(
            same_ssa_value(self.cx, self.cur, lhs, 0),
            "chain MinIntrinsic lhs does not connect to previous value",
        )?;
        check_min_intrinsic_step(self.cx, self.arena_facts, lhs, rhs)?;
        self.cur = rhs;
        Ok(())
    }

    fn step_sub_monotone(
        &mut self,
        lhs: ValueId,
        minuend: ValueId,
        sub_guard: GuardSite,
        bridge_min: Option<MinBridge>,
    ) -> Result<(), WitnessFailure> {
        self.check_in_range(&[lhs, minuend])?;
        Self::req(
            same_ssa_value(self.cx, self.cur, lhs, 0),
            "chain SubMonotone lhs does not connect to previous value",
        )?;
        let Some(OpKind::Binary {
            op: BinaryOp::Sub | BinaryOp::SubUnchecked,
            l,
            r,
            ty,
        }) = self.cx.def_kind(self.cx.peel(lhs))
        else {
            return Err(WitnessFailure::BoundsInvalid(
                "chain SubMonotone is not an unsigned subtraction",
            ));
        };
        Self::req(
            matches!(self.cx.table.int_info(*ty), Some((false, _)))
                && same_ssa_value(self.cx, *l, minuend, 0),
            "chain SubMonotone minuend mismatch",
        )?;
        // `subtrahend <= base` where `base` is `minuend` or a non-wrapping addend of `minuend`.
        let mut valid_bases = vec![minuend];
        if let Some(OpKind::Binary {
            op: BinaryOp::Add | BinaryOp::AddUnchecked,
            l: al,
            r: ar,
            ty: aty,
        }) = self.cx.def_kind(self.cx.peel(minuend))
        {
            if matches!(self.cx.table.int_info(*aty), Some((false, _))) {
                valid_bases.push(*al);
                valid_bases.push(*ar);
            }
        }
        let sub_ok = if let Some(bridge) = bridge_min {
            let mid = match bridge {
                MinBridge::Param { mid, .. } | MinBridge::Intrinsic { mid } => mid,
            };
            self.proves_rel("sub monotone", sub_guard, *r, mid, false)
                .is_ok()
                && valid_bases.iter().any(|&base| {
                    check_min_bridge(self.cx, self.arena_facts, self.block, bridge, base).is_ok()
                })
        } else {
            valid_bases.iter().any(|&base| {
                self.proves_rel("sub monotone", sub_guard, *r, base, false)
                    .is_ok()
            })
        };
        Self::req(
            sub_ok,
            "chain SubMonotone could not certify subtrahend <= minuend",
        )?;
        self.cur = minuend;
        Ok(())
    }

    fn step_add_sub_monotone(
        &mut self,
        lhs: ValueId,
        base: ValueId,
        offset: u128,
        sub_guard: GuardSite,
        bridge_min: Option<MinBridge>,
    ) -> Result<(), WitnessFailure> {
        self.check_in_range(&[lhs, base])?;
        Self::req(offset > 0, "chain AddSubMonotone requires nonzero offset")?;
        Self::req(
            same_ssa_value(self.cx, self.cur, lhs, 0),
            "chain AddSubMonotone lhs does not connect to previous value",
        )?;
        let Some((add_l, add_r, add_ty)) = extract_unsigned_add(self.cx, lhs) else {
            return Err(WitnessFailure::BoundsInvalid(
                "chain AddSubMonotone lhs is not an unsigned addition",
            ));
        };
        let Some((false, bits)) = self.cx.table.int_info(add_ty) else {
            return Err(WitnessFailure::BoundsInvalid(
                "chain AddSubMonotone addition is not unsigned",
            ));
        };
        let sub_val = if self.cx.const_unsigned(add_r) == Some(offset) {
            add_l
        } else if self.cx.const_unsigned(add_l) == Some(offset) {
            add_r
        } else {
            return Err(WitnessFailure::BoundsInvalid(
                "chain AddSubMonotone offset does not match addition operand",
            ));
        };
        let Some((sub_l, sub_r, sub_ty)) = extract_unsigned_sub(self.cx, sub_val) else {
            return Err(WitnessFailure::BoundsInvalid(
                "chain AddSubMonotone inner operand is not an unsigned subtraction",
            ));
        };
        Self::req(
            self.cx.table.int_info(sub_ty) == Some((false, bits))
                && same_ssa_value(self.cx, sub_l, base, 0),
            "chain AddSubMonotone base mismatch",
        )?;
        let nonwrap = width_max(bits).checked_sub(offset).is_some_and(|lim| {
            witness_upper_bound_at(self.cx, self.arena_facts, self.block, base)
                .is_some_and(|hi| hi <= lim)
        });
        Self::req(
            nonwrap,
            "chain AddSubMonotone base + offset is not certified non-wrapping",
        )?;
        let sub_ok = if let Some(bridge) = bridge_min {
            let mid = match bridge {
                MinBridge::Param { mid, .. } | MinBridge::Intrinsic { mid } => mid,
            };
            self.proves_rel("add-sub monotone", sub_guard, sub_r, mid, false)
                .is_ok()
                && check_min_bridge(self.cx, self.arena_facts, self.block, bridge, base).is_ok()
        } else {
            self.proves_rel("add-sub monotone", sub_guard, sub_r, base, false)
                .is_ok()
        };
        Self::req(
            sub_ok,
            "chain AddSubMonotone could not certify subtrahend <= base",
        )?;
        self.cur = base;
        self.cur_add = offset;
        Ok(())
    }

    fn step_sum_cancel(&mut self, step: ChainStep) -> Result<(), WitnessFailure> {
        let ChainStep::SumCancel {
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
        } = step
        else {
            unreachable!("step_sum_cancel called only for SumCancel");
        };
        self.check_in_range(&[lhs, base, x, diff, rhs])?;
        Self::req(
            same_ssa_value(self.cx, self.cur, lhs, 0),
            "chain SumCancel lhs does not connect to previous value",
        )?;
        let Some((add_l, add_r, add_ty)) = extract_unsigned_add(self.cx, lhs) else {
            return Err(WitnessFailure::BoundsInvalid(
                "chain SumCancel lhs is not base + x",
            ));
        };
        let add_ok = (same_ssa_value(self.cx, add_l, base, 0)
            && same_ssa_value(self.cx, add_r, x, 0))
            || (same_ssa_value(self.cx, add_r, base, 0) && same_ssa_value(self.cx, add_l, x, 0));
        Self::req(add_ok, "chain SumCancel lhs is not base + x")?;
        let sub_base = self.verify_sum_base_rel(base, base_rel, add_ty)?;
        let Some((sub_l, sub_r, sub_ty)) = extract_unsigned_sub(self.cx, diff) else {
            return Err(WitnessFailure::BoundsInvalid(
                "chain SumCancel diff is not rhs - base",
            ));
        };
        let diff_ok = self.cx.table.int_info(sub_ty) == self.cx.table.int_info(add_ty)
            && same_ssa_value(self.cx, sub_l, rhs, 0)
            && same_ssa_value(self.cx, sub_r, sub_base, 0);
        Self::req(diff_ok, "chain SumCancel diff is not rhs - base")?;
        self.verify_bridged_guard(
            "sum cancel base",
            base_guard,
            sub_base,
            rhs,
            false,
            base_bridge_min,
        )?;
        self.verify_bridged_guard("sum cancel x", x_guard, x, diff, x_strict, bridge_min)?;
        self.cur = rhs;
        self.any_strict |= x_strict;
        Ok(())
    }

    fn verify_sum_base_rel(
        &self,
        base: ValueId,
        base_rel: SumBaseRel,
        add_ty: TypeId,
    ) -> Result<ValueId, WitnessFailure> {
        match base_rel {
            SumBaseRel::Same => Ok(base),
            SumBaseRel::LeGuard { sub_base, guard } => {
                self.check_in_range(&[sub_base])?;
                self.proves_rel("sum cancel base<=sub_base", guard, base, sub_base, false)?;
                Ok(sub_base)
            }
            SumBaseRel::SubMonotone {
                sub_base,
                dist_guard,
            } => {
                self.check_in_range(&[sub_base])?;
                let Some((bl, br, bty)) = extract_unsigned_sub(self.cx, base) else {
                    return Err(WitnessFailure::BoundsInvalid(
                        "chain SumCancel SubMonotone base is not unsigned subtraction",
                    ));
                };
                Self::req(
                    self.cx.table.int_info(bty) == self.cx.table.int_info(add_ty)
                        && same_ssa_value(self.cx, bl, sub_base, 0),
                    "chain SumCancel SubMonotone minuend mismatch",
                )?;
                self.proves_rel("sum cancel dist<=sub_base", dist_guard, br, sub_base, false)?;
                Ok(sub_base)
            }
        }
    }

    fn verify_bridged_guard(
        &self,
        role: &'static str,
        guard: GuardSite,
        lhs: ValueId,
        rhs: ValueId,
        strict: bool,
        bridge: Option<MinBridge>,
    ) -> Result<(), WitnessFailure> {
        let target = match bridge {
            Some(bridge) => check_min_bridge(self.cx, self.arena_facts, self.block, bridge, rhs)?,
            None => rhs,
        };
        self.proves_rel(role, guard, lhs, target, strict)
    }

    fn finish(self, length: ValueId) -> Result<(), WitnessFailure> {
        Self::req(
            self.cur_add == 0,
            "relational chain ended with unconsumed AddSubMonotone offset",
        )?;
        Self::req(
            self.any_strict,
            "relational chain has no strict inequality step",
        )?;
        Self::req(
            same_length_value(self.cx, self.arena_facts, self.cur, length),
            "relational chain endpoint does not match assert length",
        )
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "verifies MonotoneArena and NonEmptySliceField bounds facts against ProgramBoundsFacts"
)]
fn check_bounds_arena(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    block: RBlockId,
    index: ValueId,
    length: ValueId,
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
            ArenaIndexSource::NonEmptySliceField { variant, field } => {
                sentinel.is_none()
                    && facts
                        .nonempty_adt_slice_fields
                        .contains(&(elem_def, variant, field))
                    && witness_upper_bound_at(cx, arena_facts, block, index) == Some(0)
                    && crate::analysis::arena::adt_slice_field_of_len(
                        cx.func,
                        cx.table,
                        cx.interns,
                        &|v| cx.def_kind(v),
                        length,
                    ) == Some((elem_def, variant, field))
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

#[cfg(test)]
mod nonempty_slice_field_witness_tests {
    use super::*;
    use crate::jir::repr::{FuncBuilder, Proj, RTerm};
    use crate::jir::semantic::{AbiSignature, ConstTree, ItemId, Signature, UnaryOp};
    use crate::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts,
        NominalAbi, PinnedBoundary, PointerForm, StructMeta, TypeDescriptor,
    };
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::OriginId;
    use std::num::NonZeroU64;

    #[test]
    fn nonempty_slice_field_witness_accepts_zero_index_and_rejects_bad_index_or_field() {
        let mut interns = Interns::new();
        let s_node = interns.intern_str("Node");
        let s_f0 = interns.intern_str("a");
        let s_f1 = interns.intern_str("b");

        let u16_ty = TypeId(1);
        let usize_ty = TypeId(2);
        let slice_u16 = TypeId(3);
        let ref_slice_u16 = TypeId(4);
        let node_ty = TypeId(5);
        let ref_node_ty = TypeId(6);
        let node_def = DefinitionId {
            crate_id: 9,
            local_hash: 777,
        };

        let mk = |id, kind, int: Option<IntFacts>, size, ptr: Option<PointerForm>| TypeDescriptor {
            id,
            name: None,
            kind,
            layout: match size {
                Some(s) => LayoutFacts::sized(s, NonZeroU64::MIN),
                None => LayoutFacts::unknown(false),
            },
            js: JsFacts {
                shape: if let Some(i) = int {
                    JsShape::Int(i)
                } else if let Some(p) = ptr {
                    JsShape::Pointer(p)
                } else {
                    JsShape::Plain
                },
                ..JsFacts::plain(id)
            },
        };
        interns.types.insert(mk(
            u16_ty,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            },
            Some(IntFacts {
                signed: false,
                width: IntWidth::W16,
            }),
            Some(2),
            None,
        ));
        interns.types.insert(mk(
            usize_ty,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            Some(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            Some(4),
            None,
        ));
        interns
            .types
            .insert(mk(slice_u16, TypeKind::Slice(u16_ty), None, None, None));
        interns.types.insert(mk(
            ref_slice_u16,
            TypeKind::Reference {
                pointee: slice_u16,
                mutable: false,
            },
            None,
            Some(8),
            Some(PointerForm::FatSlice),
        ));
        interns.types.insert(mk(
            node_ty,
            TypeKind::Adt {
                def: node_def,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_node,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: ref_slice_u16,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_f1),
                            ty: ref_slice_u16,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            None,
            Some(16),
            None,
        ));
        interns.types.insert(mk(
            ref_node_ty,
            TypeKind::Reference {
                pointee: node_ty,
                mutable: false,
            },
            None,
            Some(4),
            Some(PointerForm::Thin),
        ));

        let o = OriginId(0);
        let mut fb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 778,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![ref_node_ty],
                result: usize_ty,
            },
        );
        let p = fb.param(ref_node_ty, o);
        let e = FuncBuilder::ENTRY;
        let f0_ref = fb.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: ref_slice_u16,
                    },
                ],
                mutable: false,
            },
            ref_slice_u16,
            o,
        );
        let len0 = fb.op(
            e,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: f0_ref,
                ty: ref_slice_u16,
            },
            usize_ty,
            o,
        );
        let zero = fb.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            usize_ty,
            o,
        );
        let one = fb.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            usize_ty,
            o,
        );
        fb.terminate(e, RTerm::Return(Some(len0)));
        let func = fb.finish();
        let cx = WitnessCheckCx::new(&func, &interns.types, Some(&interns));

        let mut facts = ProgramBoundsFacts::default();
        facts.nonempty_adt_slice_fields.insert((node_def, 0, 0));

        let good_fact = BoundsFact::MonotoneArena {
            elem_def: node_def,
            sentinel: None,
            source: ArenaIndexSource::NonEmptySliceField {
                variant: 0,
                field: 0,
            },
        };
        assert!(
            check_bounds(&cx, Some(&facts), e, zero, len0, &good_fact).is_ok(),
            "valid NonEmptySliceField witness (index == 0, matching field 0) must verify"
        );
        assert!(
            check_bounds(&cx, Some(&facts), e, one, len0, &good_fact).is_err(),
            "NonEmptySliceField with non-zero index MUST fail witness verification"
        );
        let wrong_field_fact = BoundsFact::MonotoneArena {
            elem_def: node_def,
            sentinel: None,
            source: ArenaIndexSource::NonEmptySliceField {
                variant: 0,
                field: 1,
            },
        };
        facts.nonempty_adt_slice_fields.insert((node_def, 0, 1));
        assert!(
            check_bounds(&cx, Some(&facts), e, zero, len0, &wrong_field_fact).is_err(),
            "NonEmptySliceField pointing to mismatched field index MUST fail witness verification"
        );
        assert!(
            check_bounds(&cx, None, e, zero, len0, &good_fact).is_err(),
            "NonEmptySliceField without ProgramBoundsFacts MUST fail witness verification"
        );
    }
}
