//! Verification of [`super::AnchoredWitness::BoundsRemoved`] proofs across all [`BoundsFact`] kinds.

use std::collections::{BTreeMap, BTreeSet};

use crate::analysis::arena::{
    adt_slice_field_of_len, ArenaFieldKind, ProgramBoundsFacts, ReturnVecElemBound,
};
use crate::analysis::heap::{global_vec_elem_ty, is_global_vec_ty};
use crate::jir::repr::{CellId, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, DefinitionId, ItemId, StandardOperation, TypeId, UnaryOp,
};
use crate::jir::types::TypeKind;

use super::anchored::{width_max, GuardPolarity, WitnessCheckCx};
use super::bounds_eval::{witness_lower_bound_at, witness_upper_bound_at};
use super::value_equiv::{
    extract_const_sub_peeled, peel_transparent_int, peel_witness_slice_source, same_length_value,
    same_ssa_value, witness_one_shl_shift, witness_peel_affine, witness_vec_len_meta,
};
use super::{
    ArenaIndexSource, BoundsFact, ChainStep, GuardSite, LocalVecRoot, MinBridge, NumericBound,
    SentinelGuard, SubOffset, SumBaseRel, WitnessFailure,
};

/// Independent verification for [`super::AnchoredWitness::BoundsRemoved`].
pub(super) fn check_bounds(
    cx: &WitnessCheckCx<'_>,
    block: RBlockId,
    index: ValueId,
    length: ValueId,
    fact: &BoundsFact,
) -> Result<(), WitnessFailure> {
    let arena_facts = cx.arena_facts;
    let func = cx.func;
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
        BoundsFact::Numeric(bound) => check_bounds_numeric(
            cx,
            arena_facts,
            NumericSite {
                block,
                index,
                length,
                idx_bits,
                len_bits,
                bound,
            },
        ),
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
        } => check_bounds_downward_loop(
            cx,
            arena_facts,
            DownwardLoopSite {
                block,
                index,
                length,
                header,
                param,
                guard,
                sub_offset,
                strict,
            },
        ),
        BoundsFact::Bitmask {
            and_val,
            mask_val,
            len_val,
            nonzero_guard,
        } => check_bounds_bitmask(
            cx,
            arena_facts,
            BitmaskSite {
                block,
                index,
                length,
                and_val,
                mask_val,
                len_val,
                nonzero_guard,
            },
        ),
        BoundsFact::MonotoneArena {
            elem_def,
            sentinel,
            source,
        } => check_bounds_arena(
            cx,
            arena_facts,
            ArenaSite {
                block,
                index,
                length,
                elem_def,
                sentinel,
                source,
            },
        ),
        BoundsFact::LocalBoundedVec {
            vec_root,
            load_val,
            sub_offset,
        } => check_bounds_local_vec(
            cx,
            arena_facts,
            LocalVecSite {
                block,
                index,
                length,
                len_bits,
                vec_root,
                load_val,
                sub_offset,
            },
        ),
        BoundsFact::Chain(ref steps) => {
            check_bounds_chain(cx, arena_facts, block, index, length, steps)
        }
    }
}

struct NumericSite {
    block: RBlockId,
    index: ValueId,
    length: ValueId,
    idx_bits: u32,
    len_bits: u32,
    bound: NumericBound,
}

fn check_bounds_numeric(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    site: NumericSite,
) -> Result<(), WitnessFailure> {
    let req = |ok: bool, msg| ok.then_some(()).ok_or(WitnessFailure::BoundsInvalid(msg));
    let index_hi = site.bound.index_hi();
    let length_lo = site.bound.length_lo();
    req(
        index_hi < length_lo
            && index_hi <= width_max(site.idx_bits)
            && length_lo <= width_max(site.len_bits),
        "numeric bounds invalid for operand widths",
    )?;
    if let Some(c) = cx.const_unsigned(site.index) {
        req(c <= index_hi, "constant index exceeds claimed index_hi")?;
    }
    if let Some(c) = cx.const_unsigned(site.length) {
        req(c >= length_lo, "constant length is below claimed length_lo")?;
    }
    let derived_idx_hi = witness_upper_bound_at(cx, arena_facts, site.block, site.index).ok_or(
        WitnessFailure::BoundsInvalid("could not independently derive index upper bound"),
    )?;
    let derived_len_lo = witness_lower_bound_at(cx, arena_facts, site.block, site.length).ok_or(
        WitnessFailure::BoundsInvalid("could not independently derive length lower bound"),
    )?;
    req(
        derived_idx_hi < derived_len_lo,
        "derived index upper bound is not strictly below derived length lower bound",
    )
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
                || (fact_k >= 0 && u128::try_from(fact_k).is_ok_and(|k| k >= offset_fact))
                || witness_lower_bound_at(cx, arena_facts, block, fact_x)
                    .is_some_and(|lo| lo >= offset_fact);
            idx_hi_ok && fact_lo_ok
        });
        req(
            operands_match,
            "guard operands and direction do not establish index < length",
        )
    } else {
        check_switch_dominating(cx, arena_facts, site, &polarities)
    }
}

fn check_switch_dominating(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    site: DominatingBoundsSite,
    polarities: &[GuardPolarity],
) -> Result<(), WitnessFailure> {
    let req = |ok: bool, detail| {
        ok.then_some(()).ok_or(WitnessFailure::GuardInvalid {
            role: "dominating fact",
            guard: site.guard,
            detail,
        })
    };
    let matches_len = same_length_value(cx, arena_facts, site.guard.cond, site.length);
    let idx_hi_ok = !cx
        .const_unsigned(site.index)
        .is_some_and(|ci| ci > site.offset_index)
        && witness_upper_bound_at(cx, arena_facts, site.block, site.index)
            .is_some_and(|hi| hi <= site.offset_index);
    req(
        matches_len && idx_hi_ok,
        "switch guard scrutinee does not establish length bound for index",
    )?;

    if polarities.contains(&GuardPolarity::Bool(true)) {
        let ok = if site.strict {
            site.offset_fact == 0
        } else {
            site.offset_fact <= 1
        };
        return req(
            ok,
            "switch nonzero arm only proves length >= 1 (offset_fact out of range)",
        );
    }

    if polarities.contains(&GuardPolarity::IntCase) {
        req(!site.strict, "switch IntCase arm only proves non-strict <=")?;
        let min_case = switch_case_min_for_block(cx, site.guard.block, site.guard.cond);
        return req(
            min_case.is_some_and(|mc| site.offset_fact <= mc),
            "switch IntCase arm offset_fact exceeds minimum matched case value",
        );
    }

    Err(WitnessFailure::GuardInvalid {
        role: "dominating fact",
        guard: site.guard,
        detail: "switch arm does not establish positive length bound",
    })
}

fn switch_case_min_for_block(
    cx: &WitnessCheckCx<'_>,
    guard_block: RBlockId,
    cond: ValueId,
) -> Option<u128> {
    if guard_block.0 == 0 {
        return None;
    }
    let [pred] = cx.cfg().preds[guard_block].as_slice() else {
        return None;
    };
    let RTerm::Switch {
        scrut,
        cases,
        default,
        ..
    } = &cx.func.blocks[*pred].term
    else {
        return None;
    };
    if *scrut != cond || default.block == guard_block {
        return None;
    }
    cases
        .iter()
        .filter(|c| c.target.block == guard_block)
        .map(|c| c.value)
        .min()
}

fn switch_case_excludes_val(
    cx: &WitnessCheckCx<'_>,
    guard_block: RBlockId,
    cond: ValueId,
    excluded: u128,
) -> bool {
    if guard_block.0 == 0 {
        return false;
    }
    let [pred] = cx.cfg().preds[guard_block].as_slice() else {
        return false;
    };
    let RTerm::Switch {
        scrut,
        cases,
        default,
        ..
    } = &cx.func.blocks[*pred].term
    else {
        return false;
    };
    if *scrut != cond {
        return false;
    }
    if default.block == guard_block {
        // Default arm excludes `excluded` iff some case matches `excluded` to a different block
        // and no case matching `excluded` targets `guard_block`.
        cases
            .iter()
            .any(|c| c.value == excluded && c.target.block != guard_block)
            && !cases
                .iter()
                .any(|c| c.value == excluded && c.target.block == guard_block)
    } else {
        let mut any = false;
        for c in cases {
            if c.target.block == guard_block {
                any = true;
                if c.value == excluded {
                    return false;
                }
            }
        }
        any
    }
}

/// Checks whether `guard` (dominating `block`) proves `target >= 1`.
fn guard_proves_ge_one(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    role: &'static str,
    guard: GuardSite,
    block: RBlockId,
    target: ValueId,
) -> Result<(), WitnessFailure> {
    let polarities = cx.check_dominating_guard(role, guard, block)?;
    let matches_target = |v: ValueId| {
        same_ssa_value(cx, v, target, 0)
            || same_ssa_value(
                cx,
                peel_transparent_int(cx, v),
                peel_transparent_int(cx, target),
                0,
            )
            || same_length_value(cx, arena_facts, v, target)
    };
    if let Some(OpKind::Binary { op, l, r, ty }) = cx.def_kind(cx.peel(guard.cond)) {
        if !matches!(cx.table.int_info(*ty), Some((false, _))) {
            return Err(WitnessFailure::GuardInvalid {
                role,
                guard,
                detail: "nonzero guard comparison is not unsigned",
            });
        }
        let ok = polarities.iter().any(|&pol| match (pol, op) {
            (GuardPolarity::Bool(true), BinaryOp::Ne)
            | (GuardPolarity::Bool(false), BinaryOp::Eq) => {
                (matches_target(*l) && cx.const_unsigned(*r) == Some(0))
                    || (matches_target(*r) && cx.const_unsigned(*l) == Some(0))
            }
            (GuardPolarity::Bool(true), BinaryOp::Gt)
            | (GuardPolarity::Bool(false), BinaryOp::Le) => matches_target(*l),
            (GuardPolarity::Bool(true), BinaryOp::Lt)
            | (GuardPolarity::Bool(false), BinaryOp::Ge) => matches_target(*r),
            (GuardPolarity::Bool(true), BinaryOp::Ge)
            | (GuardPolarity::Bool(false), BinaryOp::Lt) => {
                matches_target(*l)
                    && witness_lower_bound_at(cx, arena_facts, block, *r).is_some_and(|lo| lo >= 1)
            }
            (GuardPolarity::Bool(true), BinaryOp::Le)
            | (GuardPolarity::Bool(false), BinaryOp::Gt) => {
                matches_target(*r)
                    && witness_lower_bound_at(cx, arena_facts, block, *l).is_some_and(|lo| lo >= 1)
            }
            (GuardPolarity::Bool(true), BinaryOp::Eq)
            | (GuardPolarity::Bool(false), BinaryOp::Ne) => {
                (matches_target(*l)
                    && witness_lower_bound_at(cx, arena_facts, block, *r).is_some_and(|lo| lo >= 1))
                    || (matches_target(*r)
                        && witness_lower_bound_at(cx, arena_facts, block, *l)
                            .is_some_and(|lo| lo >= 1))
            }
            _ => false,
        });
        return ok.then_some(()).ok_or(WitnessFailure::GuardInvalid {
            role,
            guard,
            detail: "guard does not prove target >= 1",
        });
    }
    if matches_target(guard.cond) {
        let ok = polarities.contains(&GuardPolarity::Bool(true))
            || (polarities.contains(&GuardPolarity::IntCase)
                && switch_case_min_for_block(cx, guard.block, guard.cond).is_some_and(|m| m >= 1))
            || (polarities.contains(&GuardPolarity::IntDefault)
                && switch_case_excludes_val(cx, guard.block, guard.cond, 0));
        if ok {
            return Ok(());
        }
    }
    Err(WitnessFailure::GuardInvalid {
        role,
        guard,
        detail: "switch guard does not prove target >= 1",
    })
}

/// Checks whether `guard` (dominating `block`) proves `target != excluded`.
fn guard_proves_ne(
    cx: &WitnessCheckCx<'_>,
    role: &'static str,
    guard: GuardSite,
    block: RBlockId,
    target: ValueId,
    excluded: u128,
) -> Result<(), WitnessFailure> {
    let polarities = cx.check_dominating_guard(role, guard, block)?;
    let target_p = peel_transparent_int(cx, target);
    let matches_target = |v: ValueId| same_ssa_value(cx, peel_transparent_int(cx, v), target_p, 0);
    if let Some(OpKind::Binary { op, l, r, ty }) = cx.def_kind(cx.peel(guard.cond)) {
        if !matches!(cx.table.int_info(*ty), Some((false, _))) {
            return Err(WitnessFailure::GuardInvalid {
                role,
                guard,
                detail: "disequality guard comparison is not unsigned",
            });
        }
        let ok = polarities.iter().any(|&pol| match (pol, op) {
            (GuardPolarity::Bool(true), BinaryOp::Ne)
            | (GuardPolarity::Bool(false), BinaryOp::Eq) => {
                (matches_target(*l) && cx.const_unsigned(*r) == Some(excluded))
                    || (matches_target(*r) && cx.const_unsigned(*l) == Some(excluded))
            }
            (GuardPolarity::Bool(true), BinaryOp::Eq)
            | (GuardPolarity::Bool(false), BinaryOp::Ne) => {
                (matches_target(*l) && cx.const_unsigned(*r).is_some_and(|c| c != excluded))
                    || (matches_target(*r) && cx.const_unsigned(*l).is_some_and(|c| c != excluded))
            }
            (GuardPolarity::Bool(true), BinaryOp::Lt)
            | (GuardPolarity::Bool(false), BinaryOp::Ge) => {
                (matches_target(*l) && cx.const_unsigned(*r).is_some_and(|c| c <= excluded))
                    || (matches_target(*r) && cx.const_unsigned(*l).is_some_and(|c| c >= excluded))
            }
            (GuardPolarity::Bool(true), BinaryOp::Gt)
            | (GuardPolarity::Bool(false), BinaryOp::Le) => {
                (matches_target(*l) && cx.const_unsigned(*r).is_some_and(|c| c >= excluded))
                    || (matches_target(*r) && cx.const_unsigned(*l).is_some_and(|c| c <= excluded))
            }
            (GuardPolarity::Bool(true), BinaryOp::Le)
            | (GuardPolarity::Bool(false), BinaryOp::Gt) => {
                (matches_target(*l) && cx.const_unsigned(*r).is_some_and(|c| c < excluded))
                    || (matches_target(*r) && cx.const_unsigned(*l).is_some_and(|c| c > excluded))
            }
            (GuardPolarity::Bool(true), BinaryOp::Ge)
            | (GuardPolarity::Bool(false), BinaryOp::Lt) => {
                (matches_target(*l) && cx.const_unsigned(*r).is_some_and(|c| c > excluded))
                    || (matches_target(*r) && cx.const_unsigned(*l).is_some_and(|c| c < excluded))
            }
            _ => false,
        });
        return ok.then_some(()).ok_or(WitnessFailure::GuardInvalid {
            role,
            guard,
            detail: "guard does not prove index != excluded value",
        });
    }
    if matches_target(guard.cond) {
        let ok = (polarities.contains(&GuardPolarity::Bool(true)) && excluded == 0)
            || (polarities.contains(&GuardPolarity::Bool(false)) && excluded != 0)
            || switch_case_excludes_val(cx, guard.block, guard.cond, excluded);
        if ok {
            return Ok(());
        }
    }
    Err(WitnessFailure::GuardInvalid {
        role,
        guard,
        detail: "switch guard does not prove index != excluded value",
    })
}

struct DownwardLoopSite {
    block: RBlockId,
    index: ValueId,
    length: ValueId,
    header: RBlockId,
    param: ValueId,
    guard: GuardSite,
    sub_offset: u128,
    strict: bool,
}

#[derive(Clone, Copy)]
struct DownwardCandidate {
    len_val: ValueId,
    loop_sub_k: u128,
    inv_strict: bool,
}

fn check_bounds_downward_loop(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    site: DownwardLoopSite,
) -> Result<(), WitnessFailure> {
    let req = |ok: bool, msg| ok.then_some(()).ok_or(WitnessFailure::BoundsInvalid(msg));
    req(
        site.strict || site.sub_offset > 0,
        "non-strict downward loop requires sub_offset >= 1",
    )?;
    if cx.func.blocks.get(site.header).is_none() {
        return Err(WitnessFailure::MissingBlock(site.header));
    }
    req(
        cx.cfg().doms.dominates(site.header, site.block),
        "downward loop header does not dominate site",
    )?;
    let Some((pblk, pos)) = cx.def_use().param_site(site.param) else {
        return Err(WitnessFailure::BoundsInvalid(
            "downward loop param is not a block parameter",
        ));
    };
    let Some(param_bits) = cx.unsigned_bits(site.param) else {
        return Err(WitnessFailure::BoundsInvalid(
            "downward loop param is not unsigned",
        ));
    };
    req(
        pblk == site.header && site.header.0 != 0,
        "downward loop param does not belong to non-entry header",
    )?;
    let param_p = peel_transparent_int(cx, site.param);
    let idx_matches = if site.sub_offset == 0 {
        same_ssa_value(cx, peel_transparent_int(cx, site.index), param_p, 0)
            || (cx.unsigned_bits(site.index) == Some(param_bits) && {
                let (base, off) = witness_peel_affine(cx, site.index);
                off == 0 && same_ssa_value(cx, peel_transparent_int(cx, base), param_p, 0)
            })
    } else {
        extract_const_sub_peeled(cx, site.index).is_some_and(|(base, k, sb)| {
            sb == param_bits && k == site.sub_offset && same_ssa_value(cx, base, param_p, 0)
        }) || {
            let (base, off) = witness_peel_affine(cx, site.index);
            i128::try_from(site.sub_offset).ok() == off.checked_neg()
                && same_ssa_value(cx, peel_transparent_int(cx, base), param_p, 0)
        }
    };
    req(
        idx_matches,
        "downward loop index does not match (param, sub_offset)",
    )?;

    let mut entry_edges: Vec<(RBlockId, ValueId)> = Vec::new();
    let mut back_edges: Vec<(RBlockId, ValueId)> = Vec::new();
    for &pred in &cx.cfg().preds[site.header] {
        let is_back = cx.cfg().doms.dominates(site.header, pred);
        for (target, args) in cx.func.blocks[pred].term.edges() {
            if target != site.header {
                continue;
            }
            let Some(&arg) = args.get(pos) else {
                return Err(WitnessFailure::BoundsInvalid(
                    "downward loop edge missing parameter argument",
                ));
            };
            if is_back {
                back_edges.push((pred, arg));
            } else {
                entry_edges.push((pred, arg));
            }
        }
    }
    req(
        !entry_edges.is_empty() && !back_edges.is_empty(),
        "downward loop header lacks entry or backedge",
    )?;

    cx.check_dominating_guard("downward loop", site.guard, site.block)?;

    let candidates = downward_entry_candidates(cx, arena_facts, &site, &entry_edges, param_bits);
    let mut any_verified = false;
    for cand in candidates {
        // Verify `cand.len_val` connects to `site.length` at `site.block` and check strictness.
        let Some(bridge_strict) =
            downward_len_connects(cx, arena_facts, site.block, cand.len_val, site.length)
        else {
            continue;
        };
        let eff_strict = cand.inv_strict || bridge_strict;
        if site.strict && !eff_strict {
            continue;
        }
        if !eff_strict && site.sub_offset == 0 {
            continue;
        }
        // When `loop_sub_k == 0` and `sub_offset > 0`, verify `param - sub_offset` cannot underflow
        // at `site.block`.
        if cand.loop_sub_k == 0 && site.sub_offset > 0 {
            let param_lo = witness_lower_bound_at(cx, arena_facts, site.block, site.param)
                .unwrap_or(0)
                .max(witness_lower_bound_at(cx, arena_facts, site.block, param_p).unwrap_or(0));
            if param_lo < site.sub_offset {
                continue;
            }
        }
        if verify_downward_backedges(
            cx,
            arena_facts,
            &site,
            param_p,
            param_bits,
            cand,
            &back_edges,
        ) {
            any_verified = true;
            break;
        }
    }
    req(
        any_verified,
        "downward loop invariant and backedges are not independently certified",
    )
}

/// Collects `(lhs, rhs, strict)` unsigned ordering facts established by dominating `Assert`s and
/// `Switch` edges at `block`.
fn dominating_rel_facts(cx: &WitnessCheckCx<'_>, block: RBlockId) -> Vec<(ValueId, ValueId, bool)> {
    let mut out = Vec::new();
    let mut observe = |cond: ValueId, pols: &[GuardPolarity]| {
        let Some(OpKind::Binary { op, l, r, ty }) = cx.def_kind(cx.peel(cond)) else {
            return;
        };
        if !matches!(cx.table.int_info(*ty), Some((false, _))) {
            return;
        }
        for &pol in pols {
            match (pol, op) {
                (GuardPolarity::Bool(true), BinaryOp::Lt)
                | (GuardPolarity::Bool(false), BinaryOp::Ge) => out.push((*l, *r, true)),
                (GuardPolarity::Bool(true), BinaryOp::Gt)
                | (GuardPolarity::Bool(false), BinaryOp::Le) => out.push((*r, *l, true)),
                (GuardPolarity::Bool(true), BinaryOp::Le)
                | (GuardPolarity::Bool(false), BinaryOp::Gt) => out.push((*l, *r, false)),
                (GuardPolarity::Bool(true), BinaryOp::Ge)
                | (GuardPolarity::Bool(false), BinaryOp::Lt) => out.push((*r, *l, false)),
                (GuardPolarity::Bool(true), BinaryOp::Eq)
                | (GuardPolarity::Bool(false), BinaryOp::Ne) => {
                    out.push((*l, *r, false));
                    out.push((*r, *l, false));
                }
                _ => {}
            }
        }
    };
    let mut cur = Some(block);
    while let Some(b) = cur {
        for op in cx.func.blocks[b].all_ops() {
            if let OpKind::Assert { cond, expected, .. } = &op.kind {
                observe(*cond, &[GuardPolarity::Bool(*expected)]);
            }
        }
        if b.0 != 0 {
            if let [pred] = cx.cfg().preds[b].as_slice() {
                if let RTerm::Switch { scrut, .. } = &cx.func.blocks[*pred].term {
                    let pols = cx.established_polarities(b, *scrut);
                    observe(*scrut, &pols);
                }
            }
        }
        cur = cx.cfg().doms.idom[b];
    }
    out
}

/// Checks whether `val` is proven `< len_val` (`strict`) or `<= len_val` (`!strict`) at `at_blk`
/// via direct/2-hop dominating guards, bitmask, zero with `len_val >= 1`, or `val == len_val`.
fn value_bounded_by_len_at(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    at_blk: RBlockId,
    val: ValueId,
    len_val: ValueId,
    strict: bool,
) -> bool {
    let val_p = peel_transparent_int(cx, val);
    let matches_len = |v: ValueId| {
        same_ssa_value(cx, v, len_val, 0) || same_length_value(cx, arena_facts, v, len_val)
    };
    if !strict
        && (same_ssa_value(cx, val, len_val, 0) || same_length_value(cx, arena_facts, val, len_val))
    {
        return true;
    }
    if strict
        && cx.const_unsigned(val) == Some(0)
        && witness_lower_bound_at(cx, arena_facts, at_blk, len_val).is_some_and(|lo| lo >= 1)
    {
        return true;
    }
    if extract_const_sub_peeled(cx, val).is_some_and(|(base, k, _)| {
        k >= 1
            && matches_len(base)
            && witness_lower_bound_at(cx, arena_facts, at_blk, len_val).is_some_and(|lo| lo >= k)
    }) {
        return true;
    }
    let facts = dominating_rel_facts(cx, at_blk);
    // Bitmask `x & mask` where `mask == len_val - 1` (`len_val >= 1`) or `mask </<= len_val`.
    if let Some(OpKind::Binary {
        op: BinaryOp::BitAnd,
        l,
        r,
        ty,
    }) = cx.def_kind(cx.peel(val))
    {
        if matches!(cx.table.int_info(*ty), Some((false, _))) {
            for mask_side in [*l, *r] {
                if extract_const_sub_peeled(cx, mask_side).is_some_and(|(base, k, _)| {
                    k == 1
                        && matches_len(base)
                        && witness_lower_bound_at(cx, arena_facts, at_blk, len_val)
                            .is_some_and(|lo| lo >= 1)
                }) {
                    return true;
                }
                if facts.iter().any(|&(fx, fy, fs)| {
                    (!strict || fs) && same_ssa_value(cx, fx, mask_side, 0) && matches_len(fy)
                }) {
                    return true;
                }
            }
        }
    }
    let val_const = cx.const_unsigned(val);
    for &(fx, fy, fs) in &facts {
        let first_match = same_ssa_value(cx, peel_transparent_int(cx, fx), val_p, 0)
            || val_const.is_some_and(|c| {
                cx.const_unsigned(fx)
                    .is_some_and(|fc| if strict && !fs { c < fc } else { c <= fc })
            });
        if !first_match {
            continue;
        }
        let first_strict =
            fs || val_const.is_some_and(|c| cx.const_unsigned(fx).is_some_and(|fc| c < fc));
        if matches_len(fy) && (!strict || first_strict) {
            return true;
        }
        // 2-hop transitive `val </<= fy </<= len_val`.
        if facts.iter().any(|&(fx2, fy2, fs2)| {
            same_ssa_value(cx, fx2, fy, 0) && matches_len(fy2) && (!strict || first_strict || fs2)
        }) {
            return true;
        }
    }
    false
}

fn value_sub_bounded_by_len_at(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    at_blk: RBlockId,
    val: ValueId,
    sub_k: u128,
    bits: u32,
    len_val: ValueId,
) -> bool {
    let val_p = peel_transparent_int(cx, val);
    let matches_len = |v: ValueId| {
        same_ssa_value(cx, v, len_val, 0) || same_length_value(cx, arena_facts, v, len_val)
    };
    dominating_rel_facts(cx, at_blk)
        .into_iter()
        .any(|(fx, fy, fs)| {
            fs && matches_len(fy)
                && extract_const_sub_peeled(cx, fx).is_some_and(|(base, k, sb)| {
                    sb == bits && k == sub_k && same_ssa_value(cx, base, val_p, 0)
                })
        })
}

fn downward_entry_candidates(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    site: &DownwardLoopSite,
    entry_edges: &[(RBlockId, ValueId)],
    param_bits: u32,
) -> Vec<DownwardCandidate> {
    let mut out: Vec<DownwardCandidate> = Vec::new();
    let (_, first_arg) = entry_edges[0];
    let first_p = peel_transparent_int(cx, first_arg);

    // Candidate A: `EntryEqualsLen` — every entry edge passes the same value `L` (so `param <= L`).
    if entry_edges
        .iter()
        .all(|&(_, ea)| same_ssa_value(cx, ea, first_arg, 0))
    {
        let guard_ok = if site.strict {
            // Bridge-strict shape: `guard` proves `first_arg < site.length`.
            guard_proves_rel(
                cx,
                arena_facts,
                RelGuard {
                    role: "downward entry bridge",
                    guard: site.guard,
                    block: site.block,
                    lhs: first_arg,
                    rhs: site.length,
                    strict: true,
                },
            )
            .is_ok()
        } else {
            // Non-strict `param <= L` with `sub_offset >= 1`: `guard` proves `param >= 1`.
            guard_proves_ge_one(
                cx,
                arena_facts,
                "downward loop nonzero",
                site.guard,
                site.block,
                site.param,
            )
            .is_ok()
        };
        if guard_ok {
            out.push(DownwardCandidate {
                len_val: first_arg,
                loop_sub_k: 0,
                inv_strict: false,
            });
        }
    }

    // Candidate B: `EntryFact` — `site.guard` dominates `site.header` and bounds every entry edge.
    if !cx.cfg().doms.dominates(site.guard.block, site.header) {
        return out;
    }
    let pols = cx.established_polarities(site.guard.block, site.guard.cond);
    let mut guard_rels: Vec<(ValueId, ValueId, bool)> = Vec::new();
    if let Some(OpKind::Binary { op, l, r, ty }) = cx.def_kind(cx.peel(site.guard.cond)) {
        if matches!(cx.table.int_info(*ty), Some((false, _))) {
            for &pol in &pols {
                match (pol, op) {
                    (GuardPolarity::Bool(true), BinaryOp::Lt)
                    | (GuardPolarity::Bool(false), BinaryOp::Ge) => guard_rels.push((*l, *r, true)),
                    (GuardPolarity::Bool(true), BinaryOp::Gt)
                    | (GuardPolarity::Bool(false), BinaryOp::Le) => guard_rels.push((*r, *l, true)),
                    (GuardPolarity::Bool(true), BinaryOp::Le)
                    | (GuardPolarity::Bool(false), BinaryOp::Gt) => {
                        guard_rels.push((*l, *r, false));
                    }
                    (GuardPolarity::Bool(true), BinaryOp::Ge)
                    | (GuardPolarity::Bool(false), BinaryOp::Lt) => {
                        guard_rels.push((*r, *l, false));
                    }
                    (GuardPolarity::Bool(true), BinaryOp::Eq)
                    | (GuardPolarity::Bool(false), BinaryOp::Ne) => {
                        guard_rels.push((*l, *r, false));
                        guard_rels.push((*r, *l, false));
                    }
                    _ => {}
                }
            }
        }
    }

    for &(fx, fy, fs) in &guard_rels {
        // B1: direct `entry </<= L`.
        if same_ssa_value(cx, peel_transparent_int(cx, fx), first_p, 0) {
            let all_ok = entry_edges.iter().skip(1).all(|&(ep, ea)| {
                same_ssa_value(cx, peel_transparent_int(cx, ea), first_p, 0)
                    || value_bounded_by_len_at(cx, arena_facts, ep, ea, fy, fs)
            });
            if all_ok {
                out.push(DownwardCandidate {
                    len_val: fy,
                    loop_sub_k: 0,
                    inv_strict: fs,
                });
            }
        }
        // B2: shifted 1-based `(entry - sub_offset) < L`.
        if fs && site.sub_offset > 0 {
            if let Some((sb, sk, sbits)) = extract_const_sub_peeled(cx, fx) {
                if sk == site.sub_offset
                    && sbits == param_bits
                    && same_ssa_value(cx, sb, first_p, 0)
                {
                    let all_ok = entry_edges.iter().skip(1).all(|&(ep, ea)| {
                        same_ssa_value(cx, peel_transparent_int(cx, ea), first_p, 0)
                            || value_sub_bounded_by_len_at(
                                cx,
                                arena_facts,
                                ep,
                                ea,
                                site.sub_offset,
                                param_bits,
                                fy,
                            )
                    });
                    if all_ok {
                        out.push(DownwardCandidate {
                            len_val: fy,
                            loop_sub_k: site.sub_offset,
                            inv_strict: true,
                        });
                    }
                }
            }
        }
        // B3: constant entry `c` bounded by `Const(fc) </<= L`.
        if let Some(fc) = cx.const_unsigned(fx) {
            if let Some(max_c) = entry_edges.iter().try_fold(0u128, |acc, &(_, ea)| {
                cx.const_unsigned(ea).map(|c| acc.max(c))
            }) {
                let inv_strict = if (fs && max_c <= fc) || (!fs && max_c < fc) {
                    Some(true)
                } else if !fs && max_c == fc {
                    Some(false)
                } else {
                    None
                };
                if let Some(is) = inv_strict {
                    out.push(DownwardCandidate {
                        len_val: fy,
                        loop_sub_k: 0,
                        inv_strict: is,
                    });
                }
            }
        }
        // B4: masked entry `x & mask` where `guard` proves `mask < L`.
        if fs {
            if let Some(OpKind::Binary {
                op: BinaryOp::BitAnd,
                l,
                r,
                ty,
            }) = cx.def_kind(cx.peel(first_arg))
            {
                if matches!(cx.table.int_info(*ty), Some((false, _)))
                    && (same_ssa_value(cx, *l, fx, 0) || same_ssa_value(cx, *r, fx, 0))
                {
                    let all_ok = entry_edges.iter().skip(1).all(|&(ep, ea)| {
                        same_ssa_value(cx, peel_transparent_int(cx, ea), first_p, 0)
                            || value_bounded_by_len_at(cx, arena_facts, ep, ea, fy, true)
                    });
                    if all_ok {
                        out.push(DownwardCandidate {
                            len_val: fy,
                            loop_sub_k: 0,
                            inv_strict: true,
                        });
                    }
                }
            }
        }
    }

    // B5: zero entry `0` or masked `x & (L - 1)` where `guard` proves `L >= 1`.
    downward_nonzero_entry_candidates(cx, arena_facts, site, entry_edges, &pols, &mut out);

    out
}

fn downward_nonzero_entry_candidates(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    site: &DownwardLoopSite,
    entry_edges: &[(RBlockId, ValueId)],
    pols: &[GuardPolarity],
    out: &mut Vec<DownwardCandidate>,
) {
    let mut nonzero_lens: Vec<ValueId> = Vec::new();
    if let Some(OpKind::Binary { op, l, r, ty }) = cx.def_kind(cx.peel(site.guard.cond)) {
        if matches!(cx.table.int_info(*ty), Some((false, _))) {
            for &pol in pols {
                match (pol, op) {
                    (GuardPolarity::Bool(true), BinaryOp::Ne)
                    | (GuardPolarity::Bool(false), BinaryOp::Eq) => {
                        if cx.const_unsigned(*r) == Some(0) {
                            nonzero_lens.push(*l);
                        } else if cx.const_unsigned(*l) == Some(0) {
                            nonzero_lens.push(*r);
                        }
                    }
                    (GuardPolarity::Bool(true), BinaryOp::Gt)
                    | (GuardPolarity::Bool(false), BinaryOp::Le) => nonzero_lens.push(*l),
                    (GuardPolarity::Bool(true), BinaryOp::Lt)
                    | (GuardPolarity::Bool(false), BinaryOp::Ge) => nonzero_lens.push(*r),
                    (GuardPolarity::Bool(true), BinaryOp::Ge)
                    | (GuardPolarity::Bool(false), BinaryOp::Lt)
                        if witness_lower_bound_at(cx, arena_facts, site.header, *r)
                            .is_some_and(|lo| lo >= 1) =>
                    {
                        nonzero_lens.push(*l);
                    }
                    (GuardPolarity::Bool(true), BinaryOp::Le)
                    | (GuardPolarity::Bool(false), BinaryOp::Gt)
                        if witness_lower_bound_at(cx, arena_facts, site.header, *l)
                            .is_some_and(|lo| lo >= 1) =>
                    {
                        nonzero_lens.push(*r);
                    }
                    _ => {}
                }
            }
        }
    } else if pols.contains(&GuardPolarity::Bool(true))
        || (pols.contains(&GuardPolarity::IntCase)
            && switch_case_min_for_block(cx, site.guard.block, site.guard.cond)
                .is_some_and(|m| m >= 1))
        || (pols.contains(&GuardPolarity::IntDefault)
            && switch_case_excludes_val(cx, site.guard.block, site.guard.cond, 0))
    {
        nonzero_lens.push(site.guard.cond);
    }

    for len_v in nonzero_lens {
        let all_zero = entry_edges
            .iter()
            .all(|&(_, ea)| cx.const_unsigned(ea) == Some(0));
        let all_masked_or_zero = !all_zero
            && entry_edges.iter().all(|&(ep, ea)| {
                cx.const_unsigned(ea) == Some(0)
                    || value_bounded_by_len_at(cx, arena_facts, ep, ea, len_v, true)
                    || extract_const_sub_peeled(cx, ea).is_some_and(|(base, k, _)| {
                        k == 1
                            && (same_ssa_value(cx, base, len_v, 0)
                                || same_length_value(cx, arena_facts, base, len_v))
                    })
                    || matches!(
                        cx.def_kind(cx.peel(ea)),
                        Some(OpKind::Binary { op: BinaryOp::BitAnd, l, r, ty })
                            if matches!(cx.table.int_info(*ty), Some((false, _)))
                                && [*l, *r].into_iter().any(|side| {
                                    extract_const_sub_peeled(cx, side).is_some_and(|(base, k, _)| {
                                        k == 1
                                            && (same_ssa_value(cx, base, len_v, 0)
                                                || same_length_value(cx, arena_facts, base, len_v))
                                    })
                                })
                    )
            });
        if all_zero || all_masked_or_zero {
            out.push(DownwardCandidate {
                len_val: len_v,
                loop_sub_k: 0,
                inv_strict: true,
            });
        }
    }
}

/// Checks whether `cand_len` connects to `site_len` at `block` (returning `Some(bridge_strict)`):
/// `same_length_value(cand_len, site_len)` -> `Some(false)`, dominating `cand_len </<= site_len`
/// -> `Some(strict)`, or `cand_len = integer_min(_, site_len)` / `MinParam(_, site_len)` ->
/// `Some(false)`.
fn downward_len_connects(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    block: RBlockId,
    cand_len: ValueId,
    site_len: ValueId,
) -> Option<bool> {
    if same_length_value(cx, arena_facts, cand_len, site_len) {
        return Some(false);
    }
    let mut best: Option<bool> = None;
    for (fx, fy, fs) in dominating_rel_facts(cx, block) {
        if (same_ssa_value(cx, fx, cand_len, 0) || same_length_value(cx, arena_facts, fx, cand_len))
            && same_length_value(cx, arena_facts, fy, site_len)
        {
            best = Some(best.is_some_and(|p| p) || fs);
        }
    }
    if best.is_some() {
        return best;
    }
    if check_min_intrinsic_step(cx, arena_facts, cand_len, site_len).is_ok() {
        return Some(false);
    }
    // Check 2-edge `MinParam` merge `cand_len = min(other, site_len)` dominating `block`.
    if let Some((mblk, mpos)) = cx
        .def_use()
        .param_site(cx.peel(cand_len))
        .filter(|(b, _)| b.0 != 0 && cx.cfg().doms.dominates(*b, block))
    {
        let mut incoming: Vec<(RBlockId, ValueId)> = Vec::new();
        for &pred in &cx.cfg().preds[mblk] {
            for (target, args) in cx.func.blocks[pred].term.edges() {
                if target == mblk {
                    if let Some(&a) = args.get(mpos) {
                        incoming.push((pred, a));
                    }
                }
            }
        }
        if incoming.len() == 2 {
            let other = if same_length_value(cx, arena_facts, incoming[0].1, site_len) {
                Some(incoming[1])
            } else if same_length_value(cx, arena_facts, incoming[1].1, site_len) {
                Some(incoming[0])
            } else {
                None
            };
            if let Some((opred, oarg)) = other {
                if value_bounded_by_len_at(cx, arena_facts, opred, oarg, site_len, false) {
                    return Some(false);
                }
            }
        }
    }
    None
}

fn verify_downward_backedges(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    site: &DownwardLoopSite,
    param_p: ValueId,
    param_bits: u32,
    cand: DownwardCandidate,
    back_edges: &[(RBlockId, ValueId)],
) -> bool {
    let max = width_max(param_bits);
    let mut visited: BTreeSet<ValueId> = BTreeSet::new();
    visited.insert(site.param);
    visited.insert(param_p);
    let mut work: Vec<(RBlockId, ValueId)> = back_edges.to_vec();

    while let Some((pred, arg)) = work.pop() {
        let raw_arg = cx.peel(arg);
        let arg_p = peel_transparent_int(cx, arg);
        if visited.contains(&raw_arg) || visited.contains(&arg_p) {
            continue;
        }

        // Rule 1: decrement `prev - k` with `prev in visited` and no underflow (`prev >= loop_sub_k + k`).
        if let Some((prev_p, step_k, step_bits)) = extract_const_sub_peeled(cx, arg) {
            if step_bits == param_bits && step_k >= 1 && visited.contains(&prev_p) {
                if let Some(need) = cand.loop_sub_k.checked_add(step_k).filter(|&n| n <= max) {
                    let raw_l = extract_unsigned_sub(cx, peel_transparent_int(cx, arg))
                        .map(|(l, _, _)| l)
                        .or_else(|| match cx.def_kind(peel_transparent_int(cx, arg)) {
                            Some(OpKind::Intrinsic { args, .. }) if args.len() == 2 => {
                                Some(args[0])
                            }
                            _ => None,
                        });
                    let mut lo = witness_lower_bound_at(cx, arena_facts, pred, prev_p).unwrap_or(0);
                    if let Some(rl) = raw_l {
                        lo = lo.max(witness_lower_bound_at(cx, arena_facts, pred, rl).unwrap_or(0));
                    }
                    if prev_p == param_p {
                        lo = lo.max(
                            witness_lower_bound_at(cx, arena_facts, pred, site.param).unwrap_or(0),
                        );
                    }
                    if lo >= need {
                        continue;
                    }
                }
            }
        }

        // Rule 2: bounded re-entry at `pred`.
        let bounded = if cand.loop_sub_k == 0 {
            value_bounded_by_len_at(cx, arena_facts, pred, arg, cand.len_val, cand.inv_strict)
        } else {
            value_sub_bounded_by_len_at(
                cx,
                arena_facts,
                pred,
                arg,
                cand.loop_sub_k,
                param_bits,
                cand.len_val,
            )
        };
        if bounded {
            continue;
        }

        // Rule 3: unwind an inner dominated merge block parameter (up to 32 visited params).
        let mb_info = cx
            .def_use()
            .param_site(raw_arg)
            .or_else(|| cx.def_use().param_site(arg_p));
        if let Some((mb, mpos)) = mb_info {
            if mb != site.header
                && visited.len() < 32
                && cx.cfg().doms.dominates(site.header, mb)
                && !cx.cfg().preds[mb].is_empty()
                && cx.cfg().preds[mb]
                    .iter()
                    .all(|&mp| cx.cfg().doms.dominates(site.header, mp))
            {
                let mb_param = cx.func.blocks[mb].params[mpos];
                if !visited.insert(mb_param) {
                    continue;
                }
                let mut pushed_any = false;
                for &mp in &cx.cfg().preds[mb] {
                    for (target, m_args) in cx.func.blocks[mp].term.edges() {
                        if target != mb {
                            continue;
                        }
                        let Some(&ma) = m_args.get(mpos) else {
                            return false;
                        };
                        work.push((mp, ma));
                        pushed_any = true;
                    }
                }
                if pushed_any {
                    continue;
                }
            }
        }

        return false;
    }
    true
}

struct BitmaskSite {
    block: RBlockId,
    index: ValueId,
    length: ValueId,
    and_val: ValueId,
    mask_val: ValueId,
    len_val: ValueId,
    nonzero_guard: Option<GuardSite>,
}

fn check_bounds_bitmask(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    site: BitmaskSite,
) -> Result<(), WitnessFailure> {
    let req = |ok: bool, msg| ok.then_some(()).ok_or(WitnessFailure::BoundsInvalid(msg));
    if [site.and_val, site.mask_val, site.len_val]
        .iter()
        .any(|v| (v.0 as usize) >= cx.func.values.len())
    {
        return Err(WitnessFailure::OperandsOutOfRange);
    }
    req(
        same_ssa_value(cx, site.index, site.and_val, 0),
        "bitmask index does not match and_val",
    )?;
    let Some(OpKind::Binary {
        op: BinaryOp::BitAnd,
        l,
        r,
        ty,
    }) = cx.def_kind(cx.peel(site.and_val))
    else {
        return Err(WitnessFailure::BoundsInvalid(
            "bitmask and_val is not a BitAnd op",
        ));
    };
    req(
        matches!(cx.table.int_info(*ty), Some((false, _)))
            && cx.unsigned_bits(site.len_val).is_some(),
        "bitmask operands are not unsigned integers",
    )?;
    req(
        same_ssa_value(cx, *l, site.mask_val, 0) || same_ssa_value(cx, *r, site.mask_val, 0),
        "bitmask and_val does not use mask_val",
    )?;

    // Verify `mask_val == len_val - 1`.
    let mask_matches_len =
        extract_const_sub_peeled(cx, site.mask_val).is_some_and(|(base, k, _)| {
            k == 1 && same_ssa_value(cx, base, peel_transparent_int(cx, site.len_val), 0)
        }) || matches!(
            (cx.const_unsigned(site.len_val), cx.const_unsigned(site.mask_val)),
            (Some(lv), Some(mv)) if lv >= 1 && mv == lv - 1
        );
    req(mask_matches_len, "bitmask mask_val is not len_val - 1")?;

    // Case A: `len_val` equals `length` (or matching `1 << shift`) and `len_val >= 1`.
    let len_matches = same_length_value(cx, arena_facts, site.len_val, site.length)
        || matches!(
            (
                witness_one_shl_shift(cx, arena_facts, site.len_val),
                witness_one_shl_shift(cx, arena_facts, site.length),
            ),
            (Some(a), Some(b)) if same_ssa_value(cx, a, b, 0)
        );
    if len_matches {
        if let Some(guard) = site.nonzero_guard {
            guard_proves_ge_one(
                cx,
                arena_facts,
                "bitmask nonzero",
                guard,
                site.block,
                site.len_val,
            )?;
            return Ok(());
        }
        let lo_ge_one = witness_lower_bound_at(cx, arena_facts, site.block, site.len_val)
            .is_some_and(|lo| lo >= 1);
        return req(lo_ge_one, "bitmask length is not proven >= 1");
    }

    // Case B: `len_val <= length` certified by `nonzero_guard` and `len_val >= 1` statically.
    let Some(guard) = site.nonzero_guard else {
        return Err(WitnessFailure::BoundsInvalid(
            "bitmask len_val does not match assert length and has no <= guard",
        ));
    };
    guard_proves_rel(
        cx,
        arena_facts,
        RelGuard {
            role: "bitmask sub_l <= length",
            guard,
            block: site.block,
            lhs: site.len_val,
            rhs: site.length,
            strict: false,
        },
    )?;
    let lo_ge_one =
        witness_lower_bound_at(cx, arena_facts, site.block, site.len_val).is_some_and(|lo| lo >= 1);
    req(
        lo_ge_one,
        "bitmask sub-length len_val <= length is not proven >= 1",
    )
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
        (affine_le_match(cx, req.lhs, fx) || same_length_value(cx, arena_facts, req.lhs, fx))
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
                    Some(None) if !cases.is_empty() && cases.iter().all(|c| c.value == 0) => {
                        Some(true)
                    }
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
            affine_le_match_shifted(self.cx, self.cur, self.cur_add, lhs)
                || (self.cur_add == 0
                    && same_length_value(self.cx, self.arena_facts, self.cur, lhs)),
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

struct ArenaSite {
    block: RBlockId,
    index: ValueId,
    length: ValueId,
    elem_def: DefinitionId,
    sentinel: Option<SentinelGuard>,
    source: ArenaIndexSource,
}

fn adt_def_of_ty(cx: &WitnessCheckCx<'_>, ty: TypeId) -> Option<DefinitionId> {
    match &cx.table.get(cx.table.peeled(ty))?.kind {
        TypeKind::Adt { def, .. } => Some(*def),
        _ => None,
    }
}

/// Extracts the element ADT `DefinitionId` of a `Vec<Elem>` or `&[Elem]` length expression.
fn witness_len_elem_def(cx: &WitnessCheckCx<'_>, length: ValueId) -> Option<DefinitionId> {
    if let (_, Some(def), _) = witness_vec_len_meta(cx, length) {
        return Some(def);
    }
    let p = cx.peel(length);
    if let Some(OpKind::Unary {
        op: UnaryOp::PtrMetadata,
        v: slice,
        ..
    }) = cx.def_kind(p)
    {
        if let Some(pt) = cx.table.pointee(cx.func.values.get(*slice)?.ty) {
            if let Some(TypeKind::Slice(elem)) = cx.table.get(cx.table.peeled(pt)).map(|d| &d.kind)
            {
                if let Some(def) = adt_def_of_ty(cx, *elem) {
                    return Some(def);
                }
            }
        }
        if let Ok(inner_len) = peel_witness_slice_source(cx, *slice) {
            if inner_len != p {
                return witness_vec_len_meta(cx, inner_len).1;
            }
        }
    }
    None
}

fn check_bounds_arena(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    site: ArenaSite,
) -> Result<(), WitnessFailure> {
    let facts = arena_facts.ok_or(WitnessFailure::BoundsInvalid(
        "MonotoneArena witness requires whole-program arena facts",
    ))?;
    if let Some(SentinelGuard { value, guard }) = site.sentinel {
        guard_proves_ne(cx, "arena sentinel", guard, site.block, site.index, value)?;
    }
    let sentinel_val = site.sentinel.map(|g| g.value);

    // For arena invariants keyed by `elem_def`, verify `length` belongs to a `Vec<elem_def>` /
    // `&[elem_def]` container.
    if !matches!(
        site.source,
        ArenaIndexSource::ReturnVecElem { .. } | ArenaIndexSource::NonEmptySliceField { .. }
    ) && witness_len_elem_def(cx, site.length) != Some(site.elem_def)
    {
        return Err(WitnessFailure::BoundsInvalid(
            "MonotoneArena length does not belong to elem_def Vec/slice",
        ));
    }

    let ok = match site.source {
        ArenaIndexSource::Field(f) => {
            facts
                .arenas
                .get(&site.elem_def)
                .is_some_and(|inv| match inv.fields.get(&f) {
                    Some(ArenaFieldKind::AlwaysValid) => true,
                    Some(ArenaFieldKind::ValidOrSentinel { sentinel: s }) => {
                        sentinel_val == Some(*s)
                    }
                    _ => false,
                })
                && index_has_arena_field_origin(cx, site.index, site.elem_def, f)
        }
        ArenaIndexSource::VecField(f) => {
            facts.arenas.get(&site.elem_def).is_some_and(|inv| {
                matches!(inv.fields.get(&f), Some(ArenaFieldKind::VecOfValidIndices))
            }) && index_has_arena_vec_field_origin(cx, site.index, site.elem_def, f)
        }
        ArenaIndexSource::Param { idx_param } => {
            facts
                .param_arena_indices
                .get(&cx.func.item)
                .is_some_and(|list| {
                    list.iter().any(|p| {
                        p.idx_param == idx_param
                            && p.elem_def == site.elem_def
                            && (p.sentinel.is_none() || p.sentinel == sentinel_val)
                    })
                })
                && cx.func.params().get(idx_param).is_some_and(|&pv| {
                    same_ssa_value(
                        cx,
                        peel_transparent_int(cx, site.index),
                        peel_transparent_int(cx, pv),
                        0,
                    )
                })
        }
        ArenaIndexSource::CallReturn { callee } => {
            facts.return_arena_index.get(&callee).is_some_and(|ret| {
                ret.elem_def == site.elem_def
                    && (ret.sentinel.is_none() || ret.sentinel == sentinel_val)
            }) && index_has_arena_call_origin(cx, site.index, callee)
        }
        ArenaIndexSource::ReturnVecElem { callee } => {
            verify_return_vec_elem_origin(cx, arena_facts, facts, site.index, site.length, callee)
        }
        ArenaIndexSource::BlockParam { param } => {
            facts.arenas.contains_key(&site.elem_def)
                && same_ssa_value(
                    cx,
                    peel_transparent_int(cx, site.index),
                    peel_transparent_int(cx, param),
                    0,
                )
                && verify_arena_block_param(cx, facts, site.elem_def, sentinel_val, param)
        }
        ArenaIndexSource::NonEmptySliceField { variant, field } => {
            site.sentinel.is_none()
                && facts
                    .nonempty_adt_slice_fields
                    .contains(&(site.elem_def, variant, field))
                && witness_upper_bound_at(cx, arena_facts, site.block, site.index) == Some(0)
                && adt_slice_field_of_len(
                    cx.func,
                    cx.table,
                    cx.interns,
                    &|v| cx.def_kind(v),
                    site.length,
                ) == Some((site.elem_def, variant, field))
        }
    };
    ok.then_some(()).ok_or(WitnessFailure::BoundsInvalid(
        "MonotoneArena fact is not certified",
    ))
}

fn borrow_path_parent_elem_def(
    cx: &WitnessCheckCx<'_>,
    root: Root,
    path: &[Proj],
    target_field: u32,
) -> Option<DefinitionId> {
    let mut cur_ty = match root {
        Root::Cell(c) => cx.func.cells.get(c)?.ty,
        Root::Value(v) => cx.func.values.get(v)?.ty,
    };
    let last_idx = path.len().checked_sub(1)?;
    for (idx, step) in path.iter().enumerate() {
        if idx == last_idx {
            if let Proj::Field { field, .. } = step {
                if *field == target_field {
                    return adt_def_of_ty(cx, cur_ty);
                }
            }
            return None;
        }
        cur_ty = match step {
            Proj::Deref => cx.table.pointee(cur_ty)?,
            Proj::Field { ty, .. } => *ty,
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                match &cx.table.get(cx.table.peeled(cur_ty))?.kind {
                    TypeKind::Slice(e) | TypeKind::Array { element: e, .. } => *e,
                    _ => return None,
                }
            }
            _ => return None,
        };
    }
    None
}

fn index_has_arena_field_origin(
    cx: &WitnessCheckCx<'_>,
    index: ValueId,
    elem_def: DefinitionId,
    target_field: u32,
) -> bool {
    let p = peel_transparent_int(cx, index);
    match cx.def_kind(p) {
        Some(OpKind::Field { base, field, .. }) => {
            *field == target_field
                && cx
                    .func
                    .values
                    .get(*base)
                    .and_then(|d| adt_def_of_ty(cx, d.ty))
                    == Some(elem_def)
        }
        Some(OpKind::Deref(ptr)) => {
            let mut cur = cx.peel(*ptr);
            for _ in 0..4 {
                match cx.def_kind(cur) {
                    Some(OpKind::BorrowView { root, path, .. }) => {
                        if path.is_empty() || path.as_slice() == [Proj::Deref] {
                            if let Root::Value(v) = *root {
                                cur = cx.peel(v);
                                continue;
                            }
                        }
                        return borrow_path_parent_elem_def(cx, *root, path, target_field)
                            == Some(elem_def);
                    }
                    _ => break,
                }
            }
            false
        }
        _ => false,
    }
}

fn index_has_arena_vec_field_origin(
    cx: &WitnessCheckCx<'_>,
    index: ValueId,
    elem_def: DefinitionId,
    target_field: u32,
) -> bool {
    let Some(OpKind::Deref(ptr)) = cx.def_kind(peel_transparent_int(cx, index)) else {
        return false;
    };
    let mut cur = cx.peel(*ptr);
    for _ in 0..8 {
        match cx.def_kind(cur) {
            Some(OpKind::BorrowView { root, path, .. }) => {
                if let Some(def) = borrow_path_parent_elem_def(cx, *root, path, target_field) {
                    if def == elem_def {
                        return true;
                    }
                }
                if let Root::Value(v) = *root {
                    cur = cx.peel(v);
                    continue;
                }
                break;
            }
            Some(OpKind::Call {
                semantic:
                    CallSemantic::Standard(
                        StandardOperation::VecIndex
                        | StandardOperation::VecIndexMut
                        | StandardOperation::VecAsSlice
                        | StandardOperation::NativeVecAsSlice
                        | StandardOperation::VecAsMutSlice
                        | StandardOperation::NativeVecAsMutSlice,
                    ),
                args,
                ..
            }) if !args.is_empty() => {
                cur = cx.peel(args[0]);
            }
            Some(OpKind::NativeVec(nv))
                if matches!(
                    nv.action,
                    mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                        | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
                ) =>
            {
                if let Some(vec) = nv.action.vec_recv() {
                    cur = cx.peel(vec);
                } else {
                    break;
                }
            }
            Some(OpKind::SoaVec(soa))
                if matches!(
                    soa.action,
                    mires_jir_ssa::repr::SoaVecAction::AsSlice { .. }
                        | mires_jir_ssa::repr::SoaVecAction::AsMutSlice { .. }
                ) =>
            {
                if let Some(vec) = soa.action.vec_recv() {
                    cur = cx.peel(vec);
                } else {
                    break;
                }
            }
            Some(OpKind::Cast {
                kind: CastKind::Subtype | CastKind::PointerCoercion,
                v,
                ..
            }) => {
                cur = cx.peel(*v);
            }
            _ => break,
        }
    }
    false
}

fn index_has_arena_call_origin(cx: &WitnessCheckCx<'_>, index: ValueId, callee: ItemId) -> bool {
    matches!(
        cx.def_kind(peel_transparent_int(cx, index)),
        Some(OpKind::Call {
            callee: RCallee::Direct { item, .. },
            semantic: CallSemantic::Ordinary,
            ..
        }) if *item == callee
    )
}

fn verify_return_vec_elem_origin(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    facts: &ProgramBoundsFacts,
    index: ValueId,
    length: ValueId,
    callee: ItemId,
) -> bool {
    let Some(ReturnVecElemBound::LtParamSliceLen { slice_param }) =
        facts.return_vec_elem_bound.get(&callee).copied()
    else {
        return false;
    };
    let Some(OpKind::Deref(ptr)) = cx.def_kind(peel_transparent_int(cx, index)) else {
        return false;
    };
    let mut cur = cx.peel(*ptr);
    for _ in 0..10 {
        match cx.def_kind(cur) {
            Some(OpKind::Call {
                callee: RCallee::Direct { item, .. },
                semantic: CallSemantic::Ordinary,
                args,
                ..
            }) if *item == callee => {
                let Some(&slice_arg) = args.get(slice_param) else {
                    return false;
                };
                if let Ok(arg_len) = peel_witness_slice_source(cx, slice_arg) {
                    if same_length_value(cx, arena_facts, arg_len, length) {
                        return true;
                    }
                }
                if let Some(arg_root) = super::value_equiv::vec_container_root(cx, slice_arg) {
                    if let Some(len_root) = super::value_equiv::vec_container_root(cx, length) {
                        if super::value_equiv::same_vec_container_root(cx, &arg_root, &len_root) {
                            return true;
                        }
                    }
                }
                return false;
            }
            Some(OpKind::Call {
                semantic:
                    CallSemantic::Standard(
                        StandardOperation::VecIndex
                        | StandardOperation::VecIndexMut
                        | StandardOperation::VecAsSlice
                        | StandardOperation::NativeVecAsSlice
                        | StandardOperation::VecAsMutSlice
                        | StandardOperation::NativeVecAsMutSlice,
                    ),
                args,
                ..
            }) if !args.is_empty() => {
                cur = cx.peel(args[0]);
            }
            Some(OpKind::NativeVec(nv))
                if matches!(
                    nv.action,
                    mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                        | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
                ) =>
            {
                if let Some(vec) = nv.action.vec_recv() {
                    cur = cx.peel(vec);
                } else {
                    break;
                }
            }
            Some(OpKind::SoaVec(soa))
                if matches!(
                    soa.action,
                    mires_jir_ssa::repr::SoaVecAction::AsSlice { .. }
                        | mires_jir_ssa::repr::SoaVecAction::AsMutSlice { .. }
                ) =>
            {
                if let Some(vec) = soa.action.vec_recv() {
                    cur = cx.peel(vec);
                } else {
                    break;
                }
            }
            Some(OpKind::BorrowView { root, .. }) => match *root {
                Root::Value(v) => cur = cx.peel(v),
                Root::Cell(cid) => {
                    let Some(stored) = unique_cell_store_val(cx, cid) else {
                        return false;
                    };
                    cur = cx.peel(stored);
                }
            },
            Some(OpKind::CellLoad(cid)) => {
                let Some(stored) = unique_cell_store_val(cx, *cid) else {
                    return false;
                };
                cur = cx.peel(stored);
            }
            Some(OpKind::Cast {
                kind: CastKind::Subtype | CastKind::PointerCoercion,
                v,
                ..
            }) => cur = cx.peel(*v),
            _ => break,
        }
    }
    false
}

fn unique_cell_store_val(cx: &WitnessCheckCx<'_>, cid: CellId) -> Option<ValueId> {
    let mut found: Option<ValueId> = None;
    for blk in &cx.func.blocks {
        for op in blk.all_ops() {
            if let OpKind::CellStore { cell, v } = &op.kind {
                if *cell == cid {
                    if found.is_some() {
                        return None;
                    }
                    found = Some(*v);
                }
            }
        }
    }
    found
}

fn value_proves_ne_at(
    cx: &WitnessCheckCx<'_>,
    block: RBlockId,
    target: ValueId,
    excluded: u128,
) -> bool {
    let mut cur = Some(block);
    while let Some(b) = cur {
        for op in cx.func.blocks[b].all_ops() {
            if let OpKind::Assert { cond, .. } = &op.kind {
                if guard_proves_ne(
                    cx,
                    "arena edge sentinel",
                    GuardSite {
                        block: b,
                        cond: *cond,
                    },
                    block,
                    target,
                    excluded,
                )
                .is_ok()
                {
                    return true;
                }
            }
        }
        if b.0 != 0 {
            if let [pred] = cx.cfg().preds[b].as_slice() {
                if let RTerm::Switch { scrut, .. } = &cx.func.blocks[*pred].term {
                    if guard_proves_ne(
                        cx,
                        "arena edge sentinel",
                        GuardSite {
                            block: b,
                            cond: *scrut,
                        },
                        block,
                        target,
                        excluded,
                    )
                    .is_ok()
                    {
                        return true;
                    }
                }
            }
        }
        cur = cx.cfg().doms.idom[b];
    }
    false
}

fn verify_arena_block_param(
    cx: &WitnessCheckCx<'_>,
    facts: &ProgramBoundsFacts,
    elem_def: DefinitionId,
    sentinel_val: Option<u128>,
    param: ValueId,
) -> bool {
    let Some(inv) = facts.arenas.get(&elem_def) else {
        return false;
    };
    let Some((root_blk, root_pos)) = cx.def_use().param_site(param).filter(|(b, _)| b.0 != 0)
    else {
        return false;
    };
    let mut candidate_sentinels: BTreeSet<u128> = BTreeSet::new();
    for &fk in inv.fields.values() {
        if let ArenaFieldKind::ValidOrSentinel { sentinel: s } = fk {
            candidate_sentinels.insert(s);
        }
    }
    if let Some(list) = facts.param_arena_indices.get(&cx.func.item) {
        for p in list {
            if p.elem_def == elem_def {
                if let Some(s) = p.sentinel {
                    candidate_sentinels.insert(s);
                }
            }
        }
    }

    let mut visited: BTreeSet<(ValueId, Option<u128>)> = BTreeSet::new();
    let mut work: Vec<(RBlockId, usize, ValueId, Option<u128>)> =
        vec![(root_blk, root_pos, param, sentinel_val)];
    let mut saw_real_origin = false;

    let origin_matches =
        |pred: RBlockId, v: ValueId, allowed_sent: Option<u128>| -> Option<bool> {
            let sent_ok = |s: Option<u128>| match s {
                None => true,
                Some(sv) => allowed_sent == Some(sv) || value_proves_ne_at(cx, pred, v, sv),
            };
            if let Some(s) = allowed_sent {
                if cx.const_unsigned(v) == Some(s) {
                    return Some(false);
                }
            }
            for (&f, &fk) in &inv.fields {
                match fk {
                    ArenaFieldKind::AlwaysValid => {
                        if index_has_arena_field_origin(cx, v, elem_def, f) {
                            return Some(true);
                        }
                    }
                    ArenaFieldKind::ValidOrSentinel { sentinel: s } if sent_ok(Some(s)) => {
                        if index_has_arena_field_origin(cx, v, elem_def, f) {
                            return Some(true);
                        }
                    }
                    ArenaFieldKind::VecOfValidIndices
                        if index_has_arena_vec_field_origin(cx, v, elem_def, f) =>
                    {
                        return Some(true);
                    }
                    _ => {}
                }
            }
            if let Some(list) = facts.param_arena_indices.get(&cx.func.item) {
                let vp = peel_transparent_int(cx, v);
                for p in list {
                    if p.elem_def == elem_def
                        && sent_ok(p.sentinel)
                        && cx.func.params().get(p.idx_param).is_some_and(|&pv| {
                            same_ssa_value(cx, vp, peel_transparent_int(cx, pv), 0)
                        })
                    {
                        return Some(true);
                    }
                }
            }
            if let Some(OpKind::Call {
                callee: RCallee::Direct { item, .. },
                semantic: CallSemantic::Ordinary,
                ..
            }) = cx.def_kind(peel_transparent_int(cx, v))
            {
                if facts
                    .return_arena_index
                    .get(item)
                    .is_some_and(|ret| ret.elem_def == elem_def && sent_ok(ret.sentinel))
                {
                    return Some(true);
                }
            }
            None
        };

    while let Some((blk, pos, pval, allowed_sent)) = work.pop() {
        let pval_p = peel_transparent_int(cx, pval);
        if !visited.insert((pval_p, allowed_sent)) {
            continue;
        }
        if visited.len() > 32 {
            return false;
        }
        let mut any_edge = false;
        for &pred in &cx.cfg().preds[blk] {
            for (target, args) in cx.func.blocks[pred].term.edges() {
                if target != blk {
                    continue;
                }
                any_edge = true;
                let Some(&arg) = args.get(pos) else {
                    return false;
                };
                let arg_p = peel_transparent_int(cx, arg);
                if arg_p == pval_p || visited.contains(&(arg_p, allowed_sent)) {
                    continue;
                }
                if let Some(is_real) = origin_matches(pred, arg, allowed_sent) {
                    saw_real_origin |= is_real;
                    continue;
                }
                if let Some((nb, npos)) = cx
                    .def_use()
                    .param_site(cx.peel(arg))
                    .or_else(|| cx.def_use().param_site(arg_p))
                    .filter(|(b, _)| b.0 != 0)
                {
                    let next_sent = allowed_sent.or_else(|| {
                        candidate_sentinels
                            .iter()
                            .copied()
                            .find(|&s| value_proves_ne_at(cx, pred, arg, s))
                    });
                    if !visited.contains(&(arg_p, next_sent)) {
                        work.push((nb, npos, arg, next_sent));
                    }
                    continue;
                }
                return false;
            }
        }
        if !any_edge {
            return false;
        }
    }
    saw_real_origin
}

struct LocalVecSite {
    block: RBlockId,
    index: ValueId,
    length: ValueId,
    len_bits: u32,
    vec_root: LocalVecRoot,
    load_val: ValueId,
    sub_offset: SubOffset,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum WitnessLocalBound {
    Lt,
    Le,
    LePlusOne,
}

#[derive(Clone, Copy)]
enum WitnessVecInit {
    Empty,
    ZeroedAt(RBlockId),
}

enum WitnessVecState {
    Tracked {
        init: WitnessVecInit,
        writes: Vec<(RBlockId, ValueId)>,
    },
    Disqualified,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum WitnessVecRole {
    RootBorrow(LocalVecRoot),
    Slice(LocalVecRoot),
    ElemRef(LocalVecRoot),
    LoadedElem(LocalVecRoot),
}

impl WitnessVecRole {
    const fn aliasing_root(self) -> Option<LocalVecRoot> {
        match self {
            Self::RootBorrow(r) | Self::Slice(r) | Self::ElemRef(r) => Some(r),
            Self::LoadedElem(_) => None,
        }
    }
}

#[derive(Default)]
struct WitnessLocalVecTracker {
    roots: BTreeMap<LocalVecRoot, WitnessVecState>,
    roles: BTreeMap<ValueId, WitnessVecRole>,
}

impl WitnessLocalVecTracker {
    fn is_disqualified(&self, r: LocalVecRoot) -> bool {
        matches!(self.roots.get(&r), Some(WitnessVecState::Disqualified))
    }

    fn is_tracked(&self, r: LocalVecRoot) -> bool {
        matches!(self.roots.get(&r), Some(WitnessVecState::Tracked { .. }))
    }

    fn track(&mut self, r: LocalVecRoot, init: WitnessVecInit) {
        self.roots.insert(
            r,
            WitnessVecState::Tracked {
                init,
                writes: Vec::new(),
            },
        );
    }

    fn disqualify(&mut self, r: LocalVecRoot) {
        self.roots.insert(r, WitnessVecState::Disqualified);
    }

    fn disqualify_value(&mut self, v: ValueId) {
        if self.is_tracked(LocalVecRoot::Value(v)) {
            self.disqualify(LocalVecRoot::Value(v));
        }
        if let Some(r) = self
            .roles
            .get(&v)
            .copied()
            .and_then(WitnessVecRole::aliasing_root)
        {
            self.disqualify(r);
        }
    }

    fn record_write(&mut self, r: LocalVecRoot, block: RBlockId, val: ValueId) {
        if let Some(WitnessVecState::Tracked { writes, .. }) = self.roots.get_mut(&r) {
            writes.push((block, val));
        }
    }

    fn loaded_root(&self, cx: &WitnessCheckCx<'_>, v: ValueId) -> Option<LocalVecRoot> {
        match self
            .roles
            .get(&v)
            .or_else(|| self.roles.get(&cx.peel(v)))
            .copied()
        {
            Some(WitnessVecRole::LoadedElem(r)) => Some(r),
            _ => None,
        }
    }
}

fn build_local_vec_tracker(cx: &WitnessCheckCx<'_>) -> WitnessLocalVecTracker {
    let mut tracker = discover_local_vec_roots(cx);
    collect_local_vec_writes(cx, &mut tracker);
    tracker
}

fn discover_local_vec_roots(cx: &WitnessCheckCx<'_>) -> WitnessLocalVecTracker {
    let mut tracker = WitnessLocalVecTracker::default();
    let mut cell_stores: BTreeMap<CellId, usize> = BTreeMap::new();
    let is_unsigned_vec = |ty: TypeId| {
        global_vec_elem_ty(cx.table, ty)
            .and_then(|e| cx.table.int_info(cx.table.peeled(e)))
            .is_some_and(|(signed, _)| !signed)
    };
    let init_kind_of = |v: ValueId, block: RBlockId| -> Option<WitnessVecInit> {
        match cx.def_kind(cx.peel(v)) {
            Some(OpKind::Call {
                semantic:
                    CallSemantic::Standard(
                        StandardOperation::VecNew
                        | StandardOperation::NativeVecNew
                        | StandardOperation::VecWithCapacity
                        | StandardOperation::NativeVecWithCapacity,
                    ),
                ..
            }) => Some(WitnessVecInit::Empty),
            Some(OpKind::Call {
                semantic: CallSemantic::Standard(StandardOperation::NativeVecFromElemZeroed),
                ..
            }) => Some(WitnessVecInit::ZeroedAt(block)),
            Some(OpKind::Call {
                semantic: CallSemantic::Standard(StandardOperation::VecFromElem),
                args,
                ..
            }) if args
                .first()
                .is_some_and(|&a| cx.const_unsigned(a) == Some(0)) =>
            {
                Some(WitnessVecInit::ZeroedAt(block))
            }
            Some(OpKind::NativeVec(nv)) => match nv.action {
                mires_jir_ssa::repr::NativeVecAction::New
                | mires_jir_ssa::repr::NativeVecAction::WithCapacity { .. } => {
                    Some(WitnessVecInit::Empty)
                }
                mires_jir_ssa::repr::NativeVecAction::FromElemZeroed { .. } => {
                    Some(WitnessVecInit::ZeroedAt(block))
                }
                mires_jir_ssa::repr::NativeVecAction::FromElem { elem, .. }
                    if cx.const_unsigned(elem) == Some(0) =>
                {
                    Some(WitnessVecInit::ZeroedAt(block))
                }
                _ => None,
            },
            Some(OpKind::SoaVec(soa)) => match soa.action {
                mires_jir_ssa::repr::SoaVecAction::New
                | mires_jir_ssa::repr::SoaVecAction::WithCapacity { .. } => {
                    Some(WitnessVecInit::Empty)
                }
                mires_jir_ssa::repr::SoaVecAction::FromElemZeroed { .. } => {
                    Some(WitnessVecInit::ZeroedAt(block))
                }
                _ => None,
            },
            _ => None,
        }
    };

    for (cid, cell) in cx.func.cells.iter_enumerated() {
        if !is_unsigned_vec(cell.ty) {
            tracker.disqualify(LocalVecRoot::Cell(cid));
        }
    }
    for &b in &cx.cfg().doms.rpo {
        for op in cx.func.blocks[b].all_ops() {
            if let Some(res) = op.result {
                if is_unsigned_vec(cx.func.values[res].ty) {
                    if let Some(init) = init_kind_of(res, b) {
                        tracker.track(LocalVecRoot::Value(res), init);
                    }
                }
            }
            match &op.kind {
                OpKind::RawView { root, .. } => match *root {
                    Root::Cell(c) => tracker.disqualify(LocalVecRoot::Cell(c)),
                    Root::Value(v) => tracker.disqualify_value(v),
                },
                OpKind::CellStore { cell, v }
                    if !tracker.is_disqualified(LocalVecRoot::Cell(*cell)) =>
                {
                    tracker.disqualify(LocalVecRoot::Value(*v));
                    let cnt = cell_stores.entry(*cell).or_insert(0);
                    *cnt += 1;
                    if *cnt > 1 {
                        tracker.disqualify(LocalVecRoot::Cell(*cell));
                    } else if let Some(init) = init_kind_of(*v, b) {
                        tracker.track(LocalVecRoot::Cell(*cell), init);
                    } else {
                        tracker.disqualify(LocalVecRoot::Cell(*cell));
                    }
                }
                OpKind::CellLoad(c) if !tracker.is_disqualified(LocalVecRoot::Cell(*c)) => {
                    tracker.disqualify(LocalVecRoot::Cell(*c));
                }
                OpKind::BorrowView { root, path, .. } => {
                    if let Some(res) = op.result {
                        match (root, path.as_slice()) {
                            (Root::Cell(c), [])
                                if !tracker.is_disqualified(LocalVecRoot::Cell(*c)) =>
                            {
                                tracker.roles.insert(
                                    res,
                                    WitnessVecRole::RootBorrow(LocalVecRoot::Cell(*c)),
                                );
                            }
                            (Root::Cell(c), _) => tracker.disqualify(LocalVecRoot::Cell(*c)),
                            (Root::Value(v), []) if tracker.is_tracked(LocalVecRoot::Value(*v)) => {
                                tracker.roles.insert(
                                    res,
                                    WitnessVecRole::RootBorrow(LocalVecRoot::Value(*v)),
                                );
                            }
                            (Root::Value(v), [] | [Proj::Deref]) => {
                                if let Some(role) = tracker.roles.get(v).copied() {
                                    if role.aliasing_root().is_some() {
                                        tracker.roles.insert(res, role);
                                    }
                                }
                            }
                            (
                                Root::Value(v),
                                [Proj::Deref, Proj::Index(_)]
                                | [Proj::Deref, Proj::ConstantIndex { .. }],
                            ) => {
                                if let Some(WitnessVecRole::Slice(r)) =
                                    tracker.roles.get(v).copied()
                                {
                                    tracker.roles.insert(res, WitnessVecRole::ElemRef(r));
                                }
                            }
                            (Root::Value(v), _) => tracker.disqualify_value(*v),
                        }
                    }
                }
                OpKind::Copy(s) | OpKind::Move(s) => {
                    if let Some(res) = op.result {
                        if let Some(role) = tracker.roles.get(s).copied() {
                            if role.aliasing_root().is_some() {
                                tracker.roles.insert(res, role);
                            }
                        }
                    }
                }
                OpKind::NativeVec(nv)
                    if matches!(
                        nv.action,
                        mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                            | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
                    ) =>
                {
                    if let (Some(res), Some(vec)) = (op.result, nv.action.vec_recv()) {
                        if let Some(WitnessVecRole::RootBorrow(r)) =
                            tracker.roles.get(&vec).copied()
                        {
                            tracker.roles.insert(res, WitnessVecRole::Slice(r));
                        }
                    }
                }
                OpKind::SoaVec(soa)
                    if matches!(
                        soa.action,
                        mires_jir_ssa::repr::SoaVecAction::AsSlice { .. }
                            | mires_jir_ssa::repr::SoaVecAction::AsMutSlice { .. }
                    ) =>
                {
                    if let (Some(res), Some(vec)) = (op.result, soa.action.vec_recv()) {
                        if let Some(WitnessVecRole::RootBorrow(r)) =
                            tracker.roles.get(&vec).copied()
                        {
                            tracker.roles.insert(res, WitnessVecRole::Slice(r));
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
                        if let Some(WitnessVecRole::RootBorrow(r)) = tracker.roles.get(&a0).copied()
                        {
                            tracker.roles.insert(res, WitnessVecRole::Slice(r));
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
                        if let Some(WitnessVecRole::RootBorrow(r)) = tracker.roles.get(&a0).copied()
                        {
                            tracker.roles.insert(res, WitnessVecRole::ElemRef(r));
                        }
                    }
                }
                _ => {}
            }
        }
    }
    tracker
}

fn collect_local_vec_writes(cx: &WitnessCheckCx<'_>, tracker: &mut WitnessLocalVecTracker) {
    for &b in &cx.cfg().doms.rpo {
        let blk = &cx.func.blocks[b];
        blk.term.for_each_use(|u| tracker.disqualify_value(u));
        for op in blk.all_ops() {
            match &op.kind {
                OpKind::Deref(ptr) => {
                    if let (Some(res), Some(WitnessVecRole::ElemRef(r))) =
                        (op.result, tracker.roles.get(ptr).copied())
                    {
                        tracker.roles.insert(res, WitnessVecRole::LoadedElem(r));
                    }
                }
                OpKind::StoreThrough { ptr, v } => match tracker.roles.get(ptr).copied() {
                    Some(WitnessVecRole::ElemRef(r)) => tracker.record_write(r, b, *v),
                    Some(WitnessVecRole::RootBorrow(r) | WitnessVecRole::Slice(r)) => {
                        tracker.disqualify(r);
                    }
                    Some(WitnessVecRole::LoadedElem(_)) | None => {}
                },
                OpKind::NativeVec(nv) => {
                    use mires_jir_ssa::repr::NativeVecAction as A;
                    let mut buf = [ValueId(0); 3];
                    let args = nv.action.args_buf(&mut buf);
                    let first_root =
                        args.first()
                            .and_then(|a| match tracker.roles.get(a).copied() {
                                Some(WitnessVecRole::RootBorrow(r) | WitnessVecRole::Slice(r)) => {
                                    Some(r)
                                }
                                _ => None,
                            });
                    let allowed_on_first = matches!(
                        nv.action,
                        A::AsSlice { .. }
                            | A::AsMutSlice { .. }
                            | A::Len { .. }
                            | A::IsEmpty { .. }
                            | A::Push { .. }
                            | A::Pop { .. }
                            | A::Clear { .. }
                            | A::Truncate { .. }
                            | A::Reserve { .. }
                            | A::ReserveExact { .. }
                    );
                    if let Some(r) = first_root {
                        if !allowed_on_first {
                            tracker.disqualify(r);
                        } else if let A::Push { elem, .. } = nv.action {
                            tracker.record_write(r, b, elem);
                        }
                    }
                    for (ai, &a) in args.iter().enumerate() {
                        if ai == 0 && first_root.is_some() {
                            continue;
                        }
                        tracker.disqualify_value(a);
                    }
                }
                OpKind::SoaVec(soa) => {
                    use mires_jir_ssa::repr::SoaVecAction as A;
                    let mut buf = [ValueId(0); 3];
                    let args = soa.action.args_buf(&mut buf);
                    let first_root =
                        args.first()
                            .and_then(|a| match tracker.roles.get(a).copied() {
                                Some(WitnessVecRole::RootBorrow(r) | WitnessVecRole::Slice(r)) => {
                                    Some(r)
                                }
                                _ => None,
                            });
                    let allowed_on_first = matches!(
                        soa.action,
                        A::AsSlice { .. }
                            | A::AsMutSlice { .. }
                            | A::Push { .. }
                            | A::Pop { .. }
                            | A::Clear { .. }
                            | A::Truncate { .. }
                            | A::Reserve { .. }
                            | A::ReserveExact { .. }
                    );
                    if let Some(r) = first_root {
                        if !allowed_on_first {
                            tracker.disqualify(r);
                        } else if let A::Push { elem, .. } = soa.action {
                            tracker.record_write(r, b, elem);
                        }
                    }
                    for (ai, &a) in args.iter().enumerate() {
                        if ai == 0 && first_root.is_some() {
                            continue;
                        }
                        tracker.disqualify_value(a);
                    }
                }
                OpKind::Call { semantic, args, .. } => {
                    let first_root =
                        args.first()
                            .and_then(|a| match tracker.roles.get(a).copied() {
                                Some(WitnessVecRole::RootBorrow(r) | WitnessVecRole::Slice(r)) => {
                                    Some(r)
                                }
                                _ => None,
                            });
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
                            tracker.disqualify(r);
                        } else if matches!(
                            semantic,
                            CallSemantic::Standard(
                                StandardOperation::VecPush | StandardOperation::NativeVecPush
                            )
                        ) && args.len() >= 2
                        {
                            tracker.record_write(r, b, args[1]);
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
                _ => op.kind.for_each_use(|u| tracker.disqualify_value(u)),
            }
        }
    }
}

struct LocalVecWriteCx<'a> {
    cx: &'a WitnessCheckCx<'a>,
    arena_facts: Option<&'a ProgramBoundsFacts>,
    tracker: &'a WitnessLocalVecTracker,
    proven: &'a BTreeMap<LocalVecRoot, WitnessLocalBound>,
    length: ValueId,
}

impl LocalVecWriteCx<'_> {
    fn write_ok(
        &self,
        self_root: LocalVecRoot,
        wblk: RBlockId,
        wval: ValueId,
        bound: WitnessLocalBound,
    ) -> bool {
        let cx = self.cx;
        let inner = match cx.def_kind(cx.peel(wval)) {
            Some(OpKind::Cast {
                kind: CastKind::IntToInt,
                v: src,
                from,
                to,
            }) if matches!(
                (cx.table.int_info(*from), cx.table.int_info(*to)),
                (Some((false, _)), Some((false, _)))
            ) =>
            {
                *src
            }
            _ => wval,
        };
        let val_lt_len = |x: ValueId| -> bool {
            if let (Some(xh), Some(ll)) = (
                witness_upper_bound_at(cx, self.arena_facts, wblk, x),
                witness_lower_bound_at(cx, self.arena_facts, wblk, self.length),
            ) {
                if xh < ll {
                    return true;
                }
            }
            if value_bounded_by_len_at(cx, self.arena_facts, wblk, x, self.length, true) {
                return true;
            }
            if let Some(or) = self.tracker.loaded_root(cx, x) {
                if self.proven.get(&or) == Some(&WitnessLocalBound::Lt) {
                    return true;
                }
            }
            if let Some((base, k, _)) = extract_const_sub_peeled(cx, x) {
                if let Some(or) = self.tracker.loaded_root(cx, base) {
                    let pb = self.proven.get(&or).copied();
                    let lo = witness_lower_bound_at(cx, self.arena_facts, wblk, base).unwrap_or(0);
                    if (matches!(pb, Some(WitnessLocalBound::Lt | WitnessLocalBound::Le))
                        && k == 1
                        && lo >= 1)
                        || (matches!(
                            pb,
                            Some(
                                WitnessLocalBound::Lt
                                    | WitnessLocalBound::Le
                                    | WitnessLocalBound::LePlusOne
                            )
                        ) && k == 2
                            && lo >= 2)
                    {
                        return true;
                    }
                }
            }
            false
        };

        if self.tracker.loaded_root(cx, inner) == Some(self_root) {
            return true;
        }
        if let Some(other_r) = self.tracker.loaded_root(cx, inner) {
            if let Some(&ob) = self.proven.get(&other_r) {
                if matches!(
                    (ob, bound),
                    (WitnessLocalBound::Lt, _)
                        | (
                            WitnessLocalBound::Le,
                            WitnessLocalBound::Le | WitnessLocalBound::LePlusOne
                        )
                        | (WitnessLocalBound::LePlusOne, WitnessLocalBound::LePlusOne)
                ) {
                    return true;
                }
            }
        }
        if let Some(c) = cx.const_unsigned(inner) {
            let len_lo =
                witness_lower_bound_at(cx, self.arena_facts, wblk, self.length).unwrap_or(0);
            return match bound {
                WitnessLocalBound::Lt => c < len_lo,
                WitnessLocalBound::Le => c <= len_lo,
                WitnessLocalBound::LePlusOne => c <= len_lo.saturating_add(1),
            };
        }
        let is_add_const_lt = |expected_k: u128| {
            extract_unsigned_add(cx, inner).is_some_and(|(l, r, _)| {
                (cx.const_unsigned(r) == Some(expected_k) && val_lt_len(l))
                    || (cx.const_unsigned(l) == Some(expected_k) && val_lt_len(r))
            })
        };
        match bound {
            WitnessLocalBound::Lt => val_lt_len(inner),
            WitnessLocalBound::Le => val_lt_len(inner) || is_add_const_lt(1),
            WitnessLocalBound::LePlusOne => {
                val_lt_len(inner) || is_add_const_lt(1) || is_add_const_lt(2)
            }
        }
    }
}

fn check_bounds_local_vec(
    cx: &WitnessCheckCx<'_>,
    arena_facts: Option<&ProgramBoundsFacts>,
    site: LocalVecSite,
) -> Result<(), WitnessFailure> {
    let req = |ok: bool, msg| ok.then_some(()).ok_or(WitnessFailure::BoundsInvalid(msg));
    let root_ty = match site.vec_root {
        LocalVecRoot::Cell(cell) => cx.func.cells.get(cell).map(|c| c.ty),
        LocalVecRoot::Value(val) => cx.func.values.get(val).map(|v| v.ty),
    }
    .ok_or(WitnessFailure::BoundsInvalid("local vec root is missing"))?;
    req(
        is_global_vec_ty(cx.table, root_ty),
        "local vec root is not Vec<T, Global>",
    )?;
    req(
        (site.load_val.0 as usize) < cx.func.values.len()
            && matches!(cx.def_kind(cx.peel(site.load_val)), Some(OpKind::Deref(_))),
        "local vec load_val is missing or not a Deref",
    )?;

    // Verify `index` matches `(load_val, sub_offset)` and determine required bound.
    let required_bound = match site.sub_offset {
        SubOffset::Zero => {
            req(
                same_ssa_value(cx, site.index, site.load_val, 0),
                "local vec Zero sub_offset index does not match load_val",
            )?;
            WitnessLocalBound::Lt
        }
        SubOffset::Guarded { offset, guard } => {
            let k = offset.get();
            req(k == 1 || k == 2, "local vec sub_offset must be 1 or 2")?;
            let sub_ok = extract_const_sub_peeled(cx, site.index).is_some_and(|(base, sk, _)| {
                sk == k && same_ssa_value(cx, base, peel_transparent_int(cx, site.load_val), 0)
            });
            req(sub_ok, "local vec index is not load_val - sub_offset")?;
            let guard_ok = guard_proves_ne(
                cx,
                "local vec sub-offset",
                guard,
                site.block,
                site.load_val,
                k - 1,
            )
            .is_ok()
                || guard_proves_ge_one(
                    cx,
                    arena_facts,
                    "local vec sub-offset",
                    guard,
                    site.block,
                    site.load_val,
                )
                .is_ok();
            req(
                guard_ok,
                "local vec sub-offset guard does not prevent underflow",
            )?;
            let lo_ok = witness_lower_bound_at(cx, arena_facts, site.block, site.load_val)
                .is_some_and(|lo| lo >= k);
            req(lo_ok, "local vec load_val is not proven >= sub_offset")?;
            if k == 1 {
                WitnessLocalBound::Le
            } else {
                WitnessLocalBound::LePlusOne
            }
        }
    };

    let tracker = build_local_vec_tracker(cx);
    req(
        tracker.is_tracked(site.vec_root),
        "local vec root is not a valid non-escaping unsigned local Vec",
    )?;
    req(
        tracker.loaded_root(cx, site.load_val) == Some(site.vec_root),
        "local vec load_val does not load from claimed vec_root",
    )?;

    // Check headroom on `length` for `Le` / `LePlusOne`.
    let len_max = width_max(site.len_bits);
    let len_hi =
        witness_upper_bound_at(cx, arena_facts, site.block, site.length).unwrap_or(len_max);
    let bound_headroom_ok = |b: WitnessLocalBound| match b {
        WitnessLocalBound::Lt => true,
        WitnessLocalBound::Le => len_hi < len_max,
        WitnessLocalBound::LePlusOne => len_hi.checked_add(1).is_some_and(|h| h < len_max),
    };
    req(
        bound_headroom_ok(required_bound),
        "local vec length lacks headroom for sub_offset",
    )?;

    let weaken_bound = |b: WitnessLocalBound| match b {
        WitnessLocalBound::Lt if bound_headroom_ok(WitnessLocalBound::Le) => {
            Some(WitnessLocalBound::Le)
        }
        WitnessLocalBound::Le if bound_headroom_ok(WitnessLocalBound::LePlusOne) => {
            Some(WitnessLocalBound::LePlusOne)
        }
        _ => None,
    };

    // Greatest-fixpoint co-induction over all tracked non-escaping local vecs against
    // `site.length`: initialize each root to the tightest bound permitted by its initialization
    // and length headroom, then monotonically weaken any root with an uncertified write until all
    // surviving roots are mutually self-consistent (terminates in <= 3 * |roots| + 1 rounds).
    let mut proven: BTreeMap<LocalVecRoot, WitnessLocalBound> = BTreeMap::new();
    for (&root, state) in &tracker.roots {
        let WitnessVecState::Tracked { init, writes } = state else {
            continue;
        };
        if writes.is_empty() {
            continue;
        }
        let init_lt_ok = match *init {
            WitnessVecInit::Empty => true,
            WitnessVecInit::ZeroedAt(init_blk) => {
                witness_lower_bound_at(cx, arena_facts, init_blk, site.length)
                    .is_some_and(|lo| lo >= 1)
            }
        };
        let initial = if init_lt_ok {
            Some(WitnessLocalBound::Lt)
        } else if bound_headroom_ok(WitnessLocalBound::Le) {
            Some(WitnessLocalBound::Le)
        } else {
            None
        };
        if let Some(b) = initial {
            proven.insert(root, b);
        }
    }

    let mut converged = false;
    let max_rounds = proven.len().saturating_mul(3).saturating_add(1);
    for _ in 0..max_rounds {
        let mut to_weaken: Vec<(LocalVecRoot, Option<WitnessLocalBound>)> = Vec::new();
        for (&root, &cand_bound) in &proven {
            let Some(WitnessVecState::Tracked { writes, .. }) = tracker.roots.get(&root) else {
                to_weaken.push((root, None));
                continue;
            };
            let wcx = LocalVecWriteCx {
                cx,
                arena_facts,
                tracker: &tracker,
                proven: &proven,
                length: site.length,
            };
            let ok = writes
                .iter()
                .all(|&(wblk, wval)| wcx.write_ok(root, wblk, wval, cand_bound));
            if !ok {
                to_weaken.push((root, weaken_bound(cand_bound)));
            }
        }
        if to_weaken.is_empty() {
            converged = true;
            break;
        }
        for (root, next) in to_weaken {
            match next {
                Some(b) => {
                    proven.insert(root, b);
                }
                None => {
                    proven.remove(&root);
                }
            }
        }
    }

    let satisfied = converged
        && proven.get(&site.vec_root).is_some_and(|&pb| {
            matches!(
                (pb, required_bound),
                (WitnessLocalBound::Lt, _)
                    | (
                        WitnessLocalBound::Le,
                        WitnessLocalBound::Le | WitnessLocalBound::LePlusOne
                    )
                    | (WitnessLocalBound::LePlusOne, WitnessLocalBound::LePlusOne)
            )
        });
    req(
        satisfied,
        "local vec writes are not independently certified bounded by length",
    )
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
        let cx_with_f0 =
            WitnessCheckCx::with_arena_facts(&func, &interns.types, Some(&interns), Some(&facts));
        assert!(
            check_bounds(&cx_with_f0, e, zero, len0, &good_fact).is_ok(),
            "valid NonEmptySliceField witness (index == 0, matching field 0) must verify"
        );
        assert!(
            check_bounds(&cx_with_f0, e, one, len0, &good_fact).is_err(),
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
        let cx_with_both =
            WitnessCheckCx::with_arena_facts(&func, &interns.types, Some(&interns), Some(&facts));
        assert!(
            check_bounds(&cx_with_both, e, zero, len0, &wrong_field_fact).is_err(),
            "NonEmptySliceField pointing to mismatched field index MUST fail witness verification"
        );
        let cx_none = WitnessCheckCx::new(&func, &interns.types, Some(&interns));
        assert!(
            check_bounds(&cx_none, e, zero, len0, &good_fact).is_err(),
            "NonEmptySliceField without ProgramBoundsFacts MUST fail witness verification"
        );
    }
}
