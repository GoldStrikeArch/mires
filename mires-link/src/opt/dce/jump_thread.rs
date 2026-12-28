//! CFG and merge-shape optimizations over JIR-R: discriminant jump-threading, payload merge
//! splitting, and unreachable-block pruning.

use std::collections::{BTreeMap, BTreeSet};

use mires_object::index_vec::IndexVec;

use crate::jir::interns::Interns;
use crate::jir::repr::{
    BlockTarget, Carrier, Func, FuncMut, Op, OpKind, RBlock, RBlockId, RTerm, ValueId,
};
use crate::jir::semantic::{CastKind, ConstTree, DropGlue};
use crate::jir::types::{AdtKind, EnumRepr, TypeKind, WireEnumRepr};
use crate::jir::TypeTable;

use super::super::cfg::mask;
use super::super::witness::{ClosedWitness, IntBytes};
use super::const_fold::{
    compute_discr_aliases, find_discr_load_loc, is_safe_payload_read_enum_repr, is_tag_enum_repr,
    op_may_clobber_discr, resolve_discr_place, uninhabited, DiscrPlace, DiscrRoot,
};
use super::{CfgCache, CfgMutation, OpPresence, RoundCache};

/// Discriminant jump-threading: a block that immediately switches on the discriminant of its own
/// parameter has each incoming edge with a statically known variant retargeted to its arm.
///
/// This is the variant-per-path mechanism: an enum built as `Some(..)` on one edge and `None` on
/// another, merged into a parameter and matched at once, never actually merges — each creation
/// site jumps straight to its arm, and the escape analysis then scalarizes each site's aggregate,
/// which the merged parameter's unknown variant forbade.
///
/// Nothing is duplicated: the rule only retargets edges, and a merge block some edges still need
/// stays for them (a fully threaded one becomes unreachable and the next rule deletes it). The
/// conditions, each load-bearing:
///
/// * the merge block's ops are exactly one `Discriminant` of one of its own parameters, and the
///   terminator switches on its result — anything else in the block would run on the threaded edges
///   too, and is refused rather than duplicated;
/// * the incoming argument is defined by an enum `Aggregate` whose value never escapes: a use
///   outside `Discriminant`/`Field`/`Copy`/edge arguments (a borrow, a store, a call, a drop, a
///   non-baseline carrier) pins the value, because storage that escapes can have its variant
///   changed behind the ssa name;
/// * every use of a merge-defined value outside the merge is first rewritten to flow through an arm
///   parameter ([`localize_merge_values`]), so a retargeted edge leaves no use behind that the
///   merge no longer dominates — a merge whose values cannot be localized (the discriminant itself
///   used below, or a use outside a single-predecessor arm) is refused whole.
///
/// One merge is processed per iteration, because localizing rewrites the arms other candidates
/// may share; the scan restarts until nothing threads.
pub(super) fn thread_variant_switches(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    witnesses: &mut Vec<ClosedWitness>,
    cfg: &mut CfgCache,
    cache: &mut RoundCache,
) -> bool {
    let mut changed = false;
    for _ in 0..8 {
        if contract_variant_switch_trampolines(func, table, cfg) {
            cache.record_ops(true, OpPresence::NON_ENTRY_PARAMS | OpPresence::DISCR);
            changed = true;
        }
        if !thread_one_merge(func, table, witnesses, cfg, cache) {
            break;
        }
        changed = true;
    }
    changed
}

/// Contracts empty single-predecessor `Goto` trampoline chains from a parameterized merge block
/// into a single-predecessor `[Discriminant(param)] + Switch` block (`BB_merge(p) -> Goto(BB_sw)`
/// -> `BB_sw: [Discriminant(p)] + Switch`), moving the `Discriminant` and `Switch` into
/// `BB_merge` and marking the now-dead trampoline block(s) `Unreachable`.
fn contract_variant_switch_trampolines(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    cfg: &mut CfgCache,
) -> bool {
    let n_blocks = func.blocks.len();
    if n_blocks <= 2 {
        return false;
    }
    let mut total_in_edges: IndexVec<RBlockId, u32> = IndexVec::from_elem(0, n_blocks);
    for block in &func.blocks {
        block.term.for_each_target(|t| {
            total_in_edges[t.block] = total_in_edges[t.block].saturating_add(1);
        });
    }

    let mut plans: Vec<(RBlockId, RBlockId, Vec<RBlockId>)> = Vec::new();
    let mut claimed: IndexVec<RBlockId, bool> = IndexVec::from_elem(false, n_blocks);
    for merge_idx in 1..n_blocks {
        let merge_id = RBlockId(merge_idx as u32);
        if claimed[merge_id] {
            continue;
        }
        let is_noop_drop = |op: &Op| {
            matches!(
                op.kind,
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                }
            )
        };
        let merge = &func.blocks[merge_id];
        if merge.params.is_empty() || !merge.plain_ops.iter().all(is_noop_drop) {
            continue;
        }
        let RTerm::Goto(target) = &merge.term else {
            continue;
        };
        if !target.args.is_empty() || target.block == merge_id || target.block == RBlockId(0) {
            continue;
        }
        let mut cur = target.block;
        let mut chain = Vec::new();
        let mut found_sw: Option<RBlockId> = None;
        for _ in 0..4 {
            if claimed[cur] || total_in_edges[cur] != 1 {
                break;
            }
            let blk = &func.blocks[cur];
            if !blk.params.is_empty() {
                break;
            }
            if blk.plain_ops.iter().all(is_noop_drop) {
                if let RTerm::Goto(next) = &blk.term {
                    if next.args.is_empty()
                        && next.block != merge_id
                        && next.block != RBlockId(0)
                        && !chain.contains(&next.block)
                    {
                        chain.push(cur);
                        cur = next.block;
                        continue;
                    }
                }
                break;
            }
            let mut discr_op: Option<(ValueId, ValueId)> = None;
            let mut only_discr_and_noop_drop = true;
            for op in &blk.plain_ops {
                match &op.kind {
                    OpKind::Discriminant(base) => {
                        if discr_op.is_some() {
                            only_discr_and_noop_drop = false;
                            break;
                        }
                        if let Some(res) = op.result {
                            discr_op = Some((res, *base));
                        } else {
                            only_discr_and_noop_drop = false;
                            break;
                        }
                    }
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    _ => {
                        only_discr_and_noop_drop = false;
                        break;
                    }
                }
            }
            if only_discr_and_noop_drop {
                if let Some((discr, base)) = discr_op {
                    if merge.params.contains(&base) {
                        if let RTerm::Switch { scrut, .. } = &blk.term {
                            if *scrut == discr {
                                let _ = table;
                                found_sw = Some(cur);
                            }
                        }
                    }
                }
            }
            break;
        }
        if let Some(sw_id) = found_sw {
            claimed[merge_id] = true;
            for &b in &chain {
                claimed[b] = true;
            }
            claimed[sw_id] = true;
            plans.push((merge_id, sw_id, chain));
        }
    }
    if plans.is_empty() {
        return false;
    }
    let raw = func.raw_mut();
    for (merge_id, sw_id, chain) in plans {
        let mut ops = std::mem::take(&mut raw.blocks[sw_id].plain_ops);
        ops.retain(|op| {
            !matches!(
                op.kind,
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                }
            )
        });
        let term = std::mem::replace(&mut raw.blocks[sw_id].term, RTerm::Unreachable);
        for mid in chain {
            raw.blocks[mid].plain_ops.clear();
            raw.blocks[mid].term = RTerm::Unreachable;
        }
        raw.blocks[merge_id].plain_ops = ops;
        raw.blocks[merge_id].term = term;
    }
    cfg.record(CfgMutation::CfgChanged)
}

/// Returns the edge argument slice for `edge` in `term` without heap allocation.
#[inline]
fn term_edge_args(term: &RTerm, edge: usize) -> Option<&[ValueId]> {
    match term {
        RTerm::Goto(target) => (edge == 0).then_some(target.args.as_slice()),
        RTerm::Switch { cases, default, .. } => {
            if edge < cases.len() {
                Some(cases[edge].target.args.as_slice())
            } else if edge == cases.len() {
                Some(default.args.as_slice())
            } else {
                None
            }
        }
        RTerm::Invoke { normal, unwind, .. } => match edge {
            0 => Some(normal.args.as_slice()),
            1 => Some(unwind.args.as_slice()),
            _ => None,
        },
        RTerm::Return(_) | RTerm::Unreachable | RTerm::Throw(_) => None,
    }
}

/// One threading step: finds the first merge block with a threadable edge, localizes its values,
/// and retargets every threadable edge. Reports whether it did anything.
pub(super) fn thread_one_merge(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    witnesses: &mut Vec<ClosedWitness>,
    cfg: &mut CfgCache,
    cache: &mut RoundCache,
) -> bool {
    let n_blocks = func.blocks.len();
    let mut candidates: Vec<(RBlockId, usize, IntBytes)> = Vec::new();
    for merge_index in 1..n_blocks {
        let merge_id = RBlockId(merge_index as u32);
        if let Some((position, width)) = merge_candidate(func, table, merge_id) {
            candidates.push((merge_id, position, width));
        }
    }
    if candidates.is_empty() || cache.built(func, table).is_empty() {
        return false;
    }
    let mut is_candidate: IndexVec<RBlockId, bool> = IndexVec::from_elem(false, n_blocks);
    for &(merge_id, _, _) in &candidates {
        is_candidate[merge_id] = true;
    }

    let mut incoming: IndexVec<RBlockId, Vec<(RBlockId, usize)>> =
        IndexVec::from_elem(Vec::new(), n_blocks);
    for (pred_id, pred) in func.blocks.iter_enumerated() {
        // Invoke's normal successor is private and dominates its result uses. Threading
        // either edge requires preserving that boundary as a separate rewrite.
        if matches!(pred.term, RTerm::Invoke { .. }) {
            continue;
        }
        let mut edge = 0usize;
        pred.term.for_each_target(|target| {
            if is_candidate[target.block] {
                incoming[target.block].push((pred_id, edge));
            }
            edge += 1;
        });
    }

    let mut copy_move_src: IndexVec<ValueId, Option<ValueId>> =
        IndexVec::from_elem(None, func.values.len());
    for block in &func.blocks {
        for op in &block.plain_ops {
            let Some(res) = op.result else {
                continue;
            };
            if func.values[res].carrier != Carrier::Baseline {
                continue;
            }
            match op.kind {
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } => copy_move_src[res] = Some(src),
                _ => {}
            }
        }
    }

    for (merge_id, position, width) in candidates {
        // The threadable edges: (predecessor block, edge index, known logical discriminant).
        let mut threadable: Vec<(RBlockId, usize, i128)> = Vec::new();
        {
            let (pinned, built) = cache.pinned_and_built(func, table);
            for &(pred_id, edge) in &incoming[merge_id] {
                let Some(args) = term_edge_args(&func.blocks[pred_id].term, edge) else {
                    continue;
                };
                let Some(&arg) = args.get(position) else {
                    continue;
                };
                let mut cur = arg;
                let mut found = None;
                for _ in 0..4 {
                    if pinned[cur] {
                        break;
                    }
                    if let Some(hit) = built.get(cur) {
                        found = Some(hit);
                        break;
                    }
                    let Some(prev) = copy_move_src[cur] else {
                        break;
                    };
                    cur = prev;
                }
                let Some((ty, variant)) = found else {
                    continue;
                };
                if table.transparent_field(ty).is_some() {
                    threadable.push((pred_id, edge, 0));
                    continue;
                }
                let Some(discr) = table
                    .logical_discriminant(table.peeled(ty), crate::jir::types::VariantIdx(variant))
                else {
                    continue;
                };
                threadable.push((pred_id, edge, discr));
            }
        }
        if threadable.is_empty() {
            continue;
        }
        if !localize_merge_values(func, merge_id, cfg, true) {
            continue;
        }

        // Everything below reads the merge as `localize_merge_values` left it.
        let mut retargets: Vec<(RBlockId, usize, RBlockId, Vec<ValueId>)> = Vec::new();
        for (pred, edge, discr) in threadable {
            let Some(args) = term_edge_args(&func.blocks[pred].term, edge).map(<[ValueId]>::to_vec)
            else {
                continue;
            };
            let merge = &func.blocks[merge_id];
            let RTerm::Switch { cases, default, .. } = &merge.term else {
                break;
            };
            let value = mask(discr as u128, width.as_u8());
            let (taken, taken_args) = cases
                .iter()
                .find(|case| mask(case.value, width.as_u8()) == value)
                .map(|case| (case.target.block, &case.target.args))
                .unwrap_or((default.block, &default.args));
            if taken == merge_id {
                continue;
            }
            let merge_discr = merge.plain_ops.iter().find_map(|op| {
                matches!(op.kind, OpKind::Discriminant(_))
                    .then_some(op.result)
                    .flatten()
            });
            let mapped: Option<Vec<ValueId>> = taken_args
                .iter()
                .map(|v| match merge.params.iter().position(|param| param == v) {
                    Some(at) => args.get(at).copied(),
                    // A value defined above the merge dominates every predecessor of the merge
                    // too, so the retargeted edge can pass it as it is; only the merge's own
                    // discriminant has no source on the new edge.
                    None => (Some(*v) != merge_discr).then_some(*v),
                })
                .collect();
            let Some(mapped) = mapped else {
                continue;
            };
            witnesses.push(ClosedWitness::BranchFold {
                scrut: discr as u128,
                bytes: width,
                cases: cases
                    .iter()
                    .map(|case| (case.value, case.target.block))
                    .collect(),
                default: default.block,
                taken,
            });
            retargets.push((pred, edge, taken, mapped));
        }
        if retargets.is_empty() {
            cache.record_ops(true, OpPresence::NON_ENTRY_PARAMS);
            continue;
        }
        for (pred, edge, target, args) in retargets {
            let mut args = Some(args);
            let mut idx = 0usize;
            func.term_mut(pred).edges_mut(|t, a| {
                if idx == edge {
                    *t = target;
                    if let Some(new_args) = args.take() {
                        *a = new_args;
                    }
                }
                idx += 1;
            });
        }
        cache.record_ops(true, OpPresence::NON_ENTRY_PARAMS);
        return cfg.record(CfgMutation::CfgChanged);
    }
    false
}

/// Contracts empty single-predecessor `Goto` trampoline chains from a merge block into a
/// single-predecessor `[Discriminant(base)] + Switch` block (where `base` is an outer SSA value,
/// not a parameter of `merge`), moving the `Discriminant` and `Switch` into `merge` so
/// [`thread_dominating_discr_switches`] can retarget edges past the merge.
fn contract_outer_discr_switch_trampolines(func: &mut FuncMut<'_>, cfg: &mut CfgCache) -> bool {
    let n_blocks = func.blocks.len();
    if n_blocks <= 2 {
        return false;
    }
    let mut total_in_edges: IndexVec<RBlockId, u32> = IndexVec::from_elem(0, n_blocks);
    for block in &func.blocks {
        block.term.for_each_target(|t| {
            total_in_edges[t.block] = total_in_edges[t.block].saturating_add(1);
        });
    }
    let is_noop_drop = |op: &Op| {
        matches!(
            op.kind,
            OpKind::Drop {
                glue: DropGlue::None,
                ..
            }
        )
    };
    let mut plans: Vec<(RBlockId, RBlockId, Vec<RBlockId>)> = Vec::new();
    let mut claimed: IndexVec<RBlockId, bool> = IndexVec::from_elem(false, n_blocks);
    for merge_idx in 1..n_blocks {
        let merge_id = RBlockId(merge_idx as u32);
        if claimed[merge_id] || total_in_edges[merge_id] < 2 {
            continue;
        }
        let merge = &func.blocks[merge_id];
        if !merge.plain_ops.iter().all(is_noop_drop) {
            continue;
        }
        let RTerm::Goto(target) = &merge.term else {
            continue;
        };
        if !target.args.is_empty() || target.block == merge_id || target.block == RBlockId(0) {
            continue;
        }
        let mut cur = target.block;
        let mut chain = Vec::new();
        let mut found_sw = None;
        for _ in 0..4 {
            if claimed[cur] || total_in_edges[cur] != 1 {
                break;
            }
            let blk = &func.blocks[cur];
            if !blk.params.is_empty() {
                break;
            }
            if blk.plain_ops.iter().all(is_noop_drop) {
                if let RTerm::Goto(next) = &blk.term {
                    if next.args.is_empty()
                        && next.block != merge_id
                        && next.block != RBlockId(0)
                        && !chain.contains(&next.block)
                    {
                        chain.push(cur);
                        cur = next.block;
                        continue;
                    }
                }
                break;
            }
            let mut discr_op: Option<(ValueId, ValueId)> = None;
            let mut ok = true;
            for op in &blk.plain_ops {
                match &op.kind {
                    OpKind::Discriminant(base) => {
                        if discr_op.is_some() {
                            ok = false;
                            break;
                        }
                        if let Some(res) = op.result {
                            discr_op = Some((res, *base));
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                if let Some((discr, base)) = discr_op {
                    if !merge.params.contains(&base) {
                        if let RTerm::Switch { scrut, .. } = &blk.term {
                            if *scrut == discr {
                                found_sw = Some(cur);
                            }
                        }
                    }
                }
            }
            break;
        }
        if let Some(sw_id) = found_sw {
            claimed[merge_id] = true;
            for &b in &chain {
                claimed[b] = true;
            }
            claimed[sw_id] = true;
            plans.push((merge_id, sw_id, chain));
        }
    }
    if plans.is_empty() {
        return false;
    }
    let raw = func.raw_mut();
    for (merge_id, sw_id, chain) in plans {
        let mut ops = std::mem::take(&mut raw.blocks[sw_id].plain_ops);
        ops.retain(|op| !is_noop_drop(op));
        let term = std::mem::replace(&mut raw.blocks[sw_id].term, RTerm::Unreachable);
        for mid in chain {
            raw.blocks[mid].plain_ops.clear();
            raw.blocks[mid].term = RTerm::Unreachable;
        }
        raw.blocks[merge_id].plain_ops = ops;
        raw.blocks[merge_id].term = term;
    }
    cfg.record(CfgMutation::CfgChanged)
}

/// Dominating-discriminant jump-threading: when a merge block immediately executes
/// `d = Discriminant(base); Switch(d)` on an outer (non-parameter) enum place and a reachable
/// non-`Invoke` incoming predecessor is dominated by a single-entry switch arm of an earlier
/// `Switch(Discriminant(outer_base))` over the exact same unmutated place, retargets that incoming
/// edge straight to its taken arm with a [`ClosedWitness::BranchFold`].
///
/// This eliminates post-match drop-flag merges such as:
/// `match e { None => f = None, Some(Hook::Memo(rc)) => f = Some(rc), _ => panic!() }; drop(e);`
/// where `bb_merge` re-tests `Discriminant(e)` (known `None` on one incoming edge and `Some` on
/// the other), exposing `Some`'s inner drop guard to `fold_dominating_discriminants`.
pub(super) fn thread_dominating_discr_switches(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    interns: Option<&Interns>,
    witnesses: &mut Vec<ClosedWitness>,
    cfg: &mut CfgCache,
    cache: &mut RoundCache,
) -> bool {
    if func.blocks.len() < 3 {
        return false;
    }
    let mut changed = false;
    for _ in 0..8 {
        if contract_outer_discr_switch_trampolines(func, cfg) {
            cache.record_ops(true, OpPresence::NON_ENTRY_PARAMS | OpPresence::DISCR);
            changed = true;
        }
        if !thread_one_dominating_discr_merge(func, table, interns, witnesses, cfg, cache) {
            break;
        }
        changed = true;
    }
    changed
}

fn outer_discr_merge_candidate(
    func: &Func,
    table: &TypeTable,
    block: RBlockId,
) -> Option<(ValueId, ValueId, IntBytes)> {
    let merge = &func.blocks[block];
    let mut discr_op: Option<(ValueId, ValueId)> = None;
    for op in &merge.plain_ops {
        match &op.kind {
            OpKind::Discriminant(base) => {
                if discr_op.is_some() {
                    return None;
                }
                discr_op = Some((op.result?, *base));
            }
            OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => {}
            _ => return None,
        }
    }
    let (discr, base) = discr_op?;
    if merge.params.contains(&base) {
        return None;
    }
    let RTerm::Switch {
        scrut, scrut_ty, ..
    } = &merge.term
    else {
        return None;
    };
    if *scrut != discr {
        return None;
    }
    let width = table
        .int_info(*scrut_ty)
        .and_then(|(_, bits)| IntBytes::from_bits(bits))?;
    Some((discr, base, width))
}

#[expect(
    clippy::too_many_lines,
    reason = "matches dominating switch arms against outer discriminant merges with exact alias/clobber verification and BranchFold witness emission"
)]
fn thread_one_dominating_discr_merge(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    interns: Option<&Interns>,
    witnesses: &mut Vec<ClosedWitness>,
    cfg: &mut CfgCache,
    cache: &mut RoundCache,
) -> bool {
    let n_blocks = func.blocks.len();
    let mut candidates: Vec<(RBlockId, ValueId, ValueId, IntBytes)> = Vec::new();
    for merge_idx in 1..n_blocks {
        let merge_id = RBlockId(merge_idx as u32);
        if let Some((discr, base, width)) = outer_discr_merge_candidate(func, table, merge_id) {
            candidates.push((merge_id, discr, base, width));
        }
    }
    if candidates.is_empty() {
        return false;
    }

    let mut def_op: IndexVec<ValueId, Option<(RBlockId, usize)>> =
        IndexVec::from_elem(None, func.values.len());
    let mut copy_src: IndexVec<ValueId, Option<ValueId>> =
        IndexVec::from_elem(None, func.values.len());
    for (bid, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.plain_ops.iter().enumerate() {
            if let Some(res) = op.result {
                def_op[res] = Some((bid, oi));
                match &op.kind {
                    OpKind::Copy(src)
                    | OpKind::Move(src)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: src,
                        ..
                    } => copy_src[res] = Some(*src),
                    _ => {}
                }
            }
        }
    }
    let peel_copy = |mut v: ValueId| -> ValueId {
        for _ in 0..8 {
            if let Some(src) = copy_src[v] {
                v = src;
            } else {
                break;
            }
        }
        v
    };
    let entry_params: BTreeSet<ValueId> = func.blocks[RBlockId(0)].params.iter().copied().collect();

    // Index every reachable single-entry switch arm `arm_bb -> (sw_bb, outer_base, outer_load_oi,
    // place, target_discr, scrut_bytes)`.
    struct ArmFact {
        sw_bb: RBlockId,
        outer_base: ValueId,
        outer_load_oi: usize,
        place: DiscrPlace,
        peeled_enum: crate::jir::semantic::TypeId,
        known_discr: u128,
        scrut_bytes: u8,
    }

    let mut arm_facts: BTreeMap<RBlockId, ArmFact> = BTreeMap::new();
    let mut incoming: IndexVec<RBlockId, Vec<(RBlockId, usize)>> =
        IndexVec::from_elem(Vec::new(), n_blocks);
    {
        let cfg_ref = cfg.get(func.as_func());
        let doms = &cfg_ref.doms;
        let mut is_cand: IndexVec<RBlockId, bool> = IndexVec::from_elem(false, n_blocks);
        for &(mid, _, _, _) in &candidates {
            if doms.is_reachable(mid) {
                is_cand[mid] = true;
            }
        }
        for (pred_id, pred) in func.blocks.iter_enumerated() {
            if !doms.is_reachable(pred_id) || matches!(pred.term, RTerm::Invoke { .. }) {
                continue;
            }
            let mut edge = 0usize;
            pred.term.for_each_target(|target| {
                if is_cand[target.block] {
                    incoming[target.block].push((pred_id, edge));
                }
                edge += 1;
            });
        }
        for (sw_bb, sw_block) in func.blocks.iter_enumerated() {
            if !doms.is_reachable(sw_bb) {
                continue;
            }
            let RTerm::Switch {
                scrut,
                scrut_ty,
                cases,
                default,
            } = &sw_block.term
            else {
                continue;
            };
            let Some((_, scrut_bits)) = table.int_info(*scrut_ty) else {
                continue;
            };
            let Some(scrut_bytes) = IntBytes::from_bits(scrut_bits).map(IntBytes::as_u8) else {
                continue;
            };
            let discr_val = peel_copy(*scrut);
            let Some((discr_bb, discr_oi)) = def_op[discr_val] else {
                continue;
            };
            if discr_bb != sw_bb {
                continue;
            }
            let OpKind::Discriminant(outer_base) = sw_block.plain_ops[discr_oi].kind else {
                continue;
            };
            let Some(place) = resolve_discr_place(
                func.as_func(),
                table,
                interns,
                &def_op,
                &entry_params,
                outer_base,
            ) else {
                continue;
            };
            let outer_load_oi = match place.root {
                DiscrRoot::DerefParam(_) | DiscrRoot::Cell(_) => {
                    let Some((load_bb, load_oi)) =
                        find_discr_load_loc(func.as_func(), &def_op, outer_base)
                    else {
                        continue;
                    };
                    if load_bb != sw_bb || load_oi >= discr_oi {
                        continue;
                    }
                    load_oi
                }
                DiscrRoot::Value(_) => discr_oi,
            };
            let peeled_enum = table.peeled(func.values[outer_base].ty);
            let mut target_arm_count: BTreeMap<RBlockId, usize> = BTreeMap::new();
            for c in cases {
                *target_arm_count.entry(c.target.block).or_insert(0) += 1;
            }
            *target_arm_count.entry(default.block).or_insert(0) += 1;

            let mut arms: Vec<(RBlockId, u128)> = cases
                .iter()
                .map(|c| (c.target.block, mask(c.value, scrut_bytes)))
                .collect();
            let enum_repr = table.enum_repr(peeled_enum);
            if !matches!(enum_repr, Some(EnumRepr::Wire(WireEnumRepr::State))) {
                if let Some(TypeKind::Adt {
                    kind: AdtKind::Enum { variants, .. },
                    ..
                }) = table.get(peeled_enum).map(|d| &d.kind)
                {
                    if table
                        .transparent_field(func.values[outer_base].ty)
                        .is_none()
                    {
                        let case_discrs: BTreeSet<u128> =
                            cases.iter().map(|c| mask(c.value, scrut_bytes)).collect();
                        let mut remaining: Vec<u128> = Vec::new();
                        for v in variants {
                            if v.fields.iter().any(|f| uninhabited(table, f.ty)) {
                                continue;
                            }
                            let d = mask(v.logical_discr as u128, scrut_bytes);
                            if !case_discrs.contains(&d) {
                                remaining.push(d);
                            }
                        }
                        if remaining.len() == 1 {
                            arms.push((default.block, remaining[0]));
                        }
                    }
                }
            }
            for (arm_bb, known_discr) in arms {
                if arm_bb == sw_bb
                    || arm_bb == RBlockId(0)
                    || target_arm_count.get(&arm_bb).copied().unwrap_or(0) != 1
                    || !doms.is_reachable(arm_bb)
                    || !cfg_ref
                        .reachable_preds(arm_bb)
                        .all(|p| p == sw_bb || doms.dominates(arm_bb, p))
                {
                    continue;
                }
                arm_facts.insert(
                    arm_bb,
                    ArmFact {
                        sw_bb,
                        outer_base,
                        outer_load_oi,
                        place: place.clone(),
                        peeled_enum,
                        known_discr,
                        scrut_bytes,
                    },
                );
            }
        }
    }
    if arm_facts.is_empty() {
        return false;
    }

    for (merge_id, _discr, base, width) in candidates {
        if incoming[merge_id].is_empty() {
            continue;
        }
        let Some(merge_place) =
            resolve_discr_place(func.as_func(), table, interns, &def_op, &entry_params, base)
        else {
            continue;
        };
        let peeled_enum = table.peeled(func.values[base].ty);
        let tag_enum_repr = is_tag_enum_repr(table, peeled_enum);
        let safe_payload_read_repr = is_safe_payload_read_enum_repr(table, peeled_enum);
        let Some(alias) = compute_discr_aliases(
            func.as_func(),
            table,
            &merge_place,
            tag_enum_repr,
            safe_payload_read_repr,
        ) else {
            continue;
        };
        let any_clobber_anywhere = func.blocks.iter().any(|b| {
            b.all_ops().any(|op| {
                op_may_clobber_discr(
                    op,
                    func.as_func(),
                    table,
                    &merge_place,
                    &alias,
                    tag_enum_repr,
                )
            })
        });

        let mut threadable: Vec<(RBlockId, usize, u128)> = Vec::new();
        {
            let cfg_ref = cfg.get(func.as_func());
            let doms = &cfg_ref.doms;
            let mut clean_arm_cache: BTreeMap<RBlockId, bool> = BTreeMap::new();
            for &(pred_id, edge) in &incoming[merge_id] {
                let mut cur = pred_id;
                let mut found = None;
                for _ in 0..64 {
                    if let Some(fact) = arm_facts.get(&cur) {
                        if fact.sw_bb != merge_id
                            && fact.peeled_enum == peeled_enum
                            && fact.scrut_bytes == width.as_u8()
                            && fact.place == merge_place
                            && (!any_clobber_anywhere || fact.outer_base == base)
                        {
                            let arm_bb = cur;
                            let is_clean = *clean_arm_cache.entry(arm_bb).or_insert_with(|| {
                                let sw_block = &func.blocks[fact.sw_bb];
                                if sw_block.plain_ops[fact.outer_load_oi + 1..]
                                    .iter()
                                    .any(|op| {
                                        op_may_clobber_discr(
                                            op,
                                            func.as_func(),
                                            table,
                                            &merge_place,
                                            &alias,
                                            tag_enum_repr,
                                        )
                                    })
                                {
                                    return false;
                                }
                                let mut visited = BTreeSet::new();
                                let mut wl = vec![arm_bb];
                                while let Some(bb) = wl.pop() {
                                    if !visited.insert(bb) {
                                        continue;
                                    }
                                    if func.blocks[bb].all_ops().any(|op| {
                                        op_may_clobber_discr(
                                            op,
                                            func.as_func(),
                                            table,
                                            &merge_place,
                                            &alias,
                                            tag_enum_repr,
                                        )
                                    }) {
                                        return false;
                                    }
                                    for (nb, _) in func.blocks[bb].term.edges() {
                                        if nb != merge_id
                                            && doms.dominates(arm_bb, nb)
                                            && !visited.contains(&nb)
                                        {
                                            wl.push(nb);
                                        }
                                    }
                                }
                                true
                            });
                            if is_clean {
                                found = Some(fact.known_discr);
                                break;
                            }
                        }
                    }
                    match doms.idom.get(cur).copied().flatten() {
                        Some(up) if up != cur => cur = up,
                        _ => break,
                    }
                }
                if let Some(known_discr) = found {
                    threadable.push((pred_id, edge, known_discr));
                }
            }
        }
        if threadable.is_empty() {
            continue;
        }
        if !localize_merge_values(func, merge_id, cfg, true) {
            continue;
        }

        let mut retargets: Vec<(RBlockId, usize, RBlockId, Vec<ValueId>)> = Vec::new();
        for (pred, edge, known_discr) in threadable {
            let Some(args) = term_edge_args(&func.blocks[pred].term, edge).map(<[ValueId]>::to_vec)
            else {
                continue;
            };
            let merge = &func.blocks[merge_id];
            let RTerm::Switch { cases, default, .. } = &merge.term else {
                break;
            };
            let value = mask(known_discr, width.as_u8());
            let (taken, taken_args) = cases
                .iter()
                .find(|case| mask(case.value, width.as_u8()) == value)
                .map(|case| (case.target.block, &case.target.args))
                .unwrap_or((default.block, &default.args));
            if taken == merge_id {
                continue;
            }
            let merge_discr = merge.plain_ops.iter().find_map(|op| {
                matches!(op.kind, OpKind::Discriminant(_))
                    .then_some(op.result)
                    .flatten()
            });
            let mapped: Option<Vec<ValueId>> = taken_args
                .iter()
                .map(|v| match merge.params.iter().position(|param| param == v) {
                    Some(at) => args.get(at).copied(),
                    None => (Some(*v) != merge_discr).then_some(*v),
                })
                .collect();
            let Some(mapped) = mapped else {
                continue;
            };
            witnesses.push(ClosedWitness::BranchFold {
                scrut: value,
                bytes: width,
                cases: cases
                    .iter()
                    .map(|case| (case.value, case.target.block))
                    .collect(),
                default: default.block,
                taken,
            });
            retargets.push((pred, edge, taken, mapped));
        }
        if retargets.is_empty() {
            cache.record_ops(true, OpPresence::NON_ENTRY_PARAMS);
            continue;
        }
        for (pred, edge, target, args) in retargets {
            let mut args = Some(args);
            let mut idx = 0usize;
            func.term_mut(pred).edges_mut(|t, a| {
                if idx == edge {
                    *t = target;
                    if let Some(new_args) = args.take() {
                        *a = new_args;
                    }
                }
                idx += 1;
            });
        }
        cache.record_ops(true, OpPresence::NON_ENTRY_PARAMS);
        return cfg.record(CfgMutation::CfgChanged);
    }
    false
}

/// Whether `block` is a merge-then-switch candidate: a `Discriminant` of one of the block's own
/// parameters (ignoring pure no-op `Drop { glue: DropGlue::None }` ops), switched on. Returns the
/// parameter position and the switch's mask width.
fn merge_candidate(func: &Func, table: &TypeTable, block: RBlockId) -> Option<(usize, IntBytes)> {
    let merge = &func.blocks[block];
    let mut discr_op: Option<(ValueId, ValueId)> = None;
    for op in &merge.plain_ops {
        match &op.kind {
            OpKind::Discriminant(base) => {
                if discr_op.is_some() {
                    return None;
                }
                discr_op = Some((op.result?, *base));
            }
            OpKind::Drop {
                glue: DropGlue::None,
                ..
            } => {}
            _ => return None,
        }
    }
    let (discr, base) = discr_op?;
    let position = merge.params.iter().position(|param| *param == base)?;
    let RTerm::Switch {
        scrut, scrut_ty, ..
    } = &merge.term
    else {
        return None;
    };
    if *scrut != discr {
        return None;
    }
    let width = table
        .int_info(*scrut_ty)
        .and_then(|(_, bits)| IntBytes::from_bits(bits))
        .unwrap_or(IntBytes::B16);
    Some((position, width))
}

/// Contracts empty single-predecessor `Goto` trampoline chains from a parameterized merge block
/// into a single-predecessor empty `Switch` block on one of `merge`'s own scalar parameters
/// (`BB7(v66, v67, v68): Goto(BB3)` -> `BB3: Switch(v66)`).
///
/// Fails closed if any block along the chain has side effects, non-empty `plain_ops`, non-empty
/// `params`, or more than one incoming edge across the entire function.
fn contract_const_param_switch_trampolines(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    cfg: &mut CfgCache,
) -> bool {
    let n_blocks = func.blocks.len();
    if n_blocks <= 2 {
        return false;
    }
    let mut total_in_edges: IndexVec<RBlockId, u32> = IndexVec::from_elem(0, n_blocks);
    for block in &func.blocks {
        block.term.for_each_target(|t| {
            total_in_edges[t.block] = total_in_edges[t.block].saturating_add(1);
        });
    }

    let mut plans: Vec<(RBlockId, RBlockId, Vec<RBlockId>)> = Vec::new();
    let mut claimed: IndexVec<RBlockId, bool> = IndexVec::from_elem(false, n_blocks);
    for merge_idx in 1..n_blocks {
        let merge_id = RBlockId(merge_idx as u32);
        if claimed[merge_id] {
            continue;
        }
        let merge = &func.blocks[merge_id];
        if merge.params.is_empty() || !merge.plain_ops.is_empty() {
            continue;
        }
        let RTerm::Goto(target) = &merge.term else {
            continue;
        };
        if !target.args.is_empty() || target.block == merge_id || target.block == RBlockId(0) {
            continue;
        }
        let mut cur = target.block;
        let mut chain = Vec::new();
        let mut found_sw: Option<RBlockId> = None;
        for _ in 0..4 {
            if claimed[cur] || total_in_edges[cur] != 1 {
                break;
            }
            let blk = &func.blocks[cur];
            if !blk.params.is_empty() || !blk.plain_ops.is_empty() {
                break;
            }
            match &blk.term {
                RTerm::Goto(next)
                    if next.args.is_empty()
                        && next.block != merge_id
                        && next.block != RBlockId(0)
                        && !chain.contains(&next.block) =>
                {
                    chain.push(cur);
                    cur = next.block;
                }
                RTerm::Switch {
                    scrut, scrut_ty, ..
                } if merge.params.contains(scrut)
                    && func.values[*scrut].carrier == Carrier::Baseline
                    && const_switch_width(table, *scrut_ty).is_some() =>
                {
                    found_sw = Some(cur);
                    break;
                }
                _ => break,
            }
        }
        if let Some(sw_id) = found_sw {
            claimed[merge_id] = true;
            for &b in &chain {
                claimed[b] = true;
            }
            claimed[sw_id] = true;
            plans.push((merge_id, sw_id, chain));
        }
    }
    if plans.is_empty() {
        return false;
    }
    let raw = func.raw_mut();
    for (merge_id, sw_id, chain) in plans {
        let term = std::mem::replace(&mut raw.blocks[sw_id].term, RTerm::Unreachable);
        for mid in chain {
            raw.blocks[mid].term = RTerm::Unreachable;
        }
        raw.blocks[merge_id].term = term;
    }
    cfg.record(CfgMutation::CfgChanged)
}

/// Constant-parameter switch jump-threading: an empty merge block that immediately switches on
/// one of its own scalar parameters has each reachable non-`Invoke` incoming edge passing a
/// statically known `ConstTree::Scalar` retargeted straight to its taken arm.
///
/// This collapses 2-level scalarized tag switches left behind after PEA scalarizes nested
/// `Option`/`Result` merges (such as `if (k === 0) { m = 0; n = undef } else { m = 1; n = p };
/// if (m === 0) break; goto hdr(n)` -> direct edges to exit and `hdr(p)`), exposing loop-invariant
/// parameters to `remove_trivial_params` while emitting a [`ClosedWitness::BranchFold`] per
/// retargeted edge.
pub(super) fn thread_constant_param_switches(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    witnesses: &mut Vec<ClosedWitness>,
    cfg: &mut CfgCache,
    cache: &mut RoundCache,
) -> bool {
    let mut changed = false;
    for _ in 0..8 {
        if contract_const_param_switch_trampolines(func, table, cfg) {
            cache.record_ops(true, OpPresence::NON_ENTRY_PARAMS);
            changed = true;
        }
        if !thread_one_constant_param_merge(func, table, witnesses, cfg, cache) {
            break;
        }
        changed = true;
    }
    changed
}

fn const_switch_width(
    table: &TypeTable,
    scrut_ty: crate::jir::semantic::TypeId,
) -> Option<IntBytes> {
    if let Some((_, bits)) = table.int_info(scrut_ty) {
        return IntBytes::from_bits(bits);
    }
    match table.get(table.peeled(scrut_ty)).map(|d| &d.kind) {
        Some(TypeKind::Bool) => Some(IntBytes::B1),
        Some(TypeKind::Char) => Some(IntBytes::B4),
        _ => None,
    }
}

fn const_param_merge_candidate(
    func: &Func,
    table: &TypeTable,
    block: RBlockId,
) -> Option<(usize, IntBytes, crate::jir::semantic::TypeId)> {
    let merge = &func.blocks[block];
    if !merge.plain_ops.is_empty() || merge.params.is_empty() {
        return None;
    }
    let RTerm::Switch {
        scrut, scrut_ty, ..
    } = &merge.term
    else {
        return None;
    };
    let position = merge.params.iter().position(|param| param == scrut)?;
    if func.values[*scrut].carrier != Carrier::Baseline {
        return None;
    }
    let width = const_switch_width(table, *scrut_ty)?;
    Some((position, width, *scrut_ty))
}

fn thread_one_constant_param_merge(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    witnesses: &mut Vec<ClosedWitness>,
    cfg: &mut CfgCache,
    cache: &mut RoundCache,
) -> bool {
    let n_blocks = func.blocks.len();
    let mut candidates: Vec<(RBlockId, usize, IntBytes, crate::jir::semantic::TypeId)> = Vec::new();
    for merge_index in 1..n_blocks {
        let merge_id = RBlockId(merge_index as u32);
        if let Some((position, width, scrut_ty)) =
            const_param_merge_candidate(func, table, merge_id)
        {
            candidates.push((merge_id, position, width, scrut_ty));
        }
    }
    if candidates.is_empty() {
        return false;
    }

    let n_values = func.values.len();
    let mut const_scalar: IndexVec<ValueId, Option<(u128, IntBytes)>> =
        IndexVec::from_elem(None, n_values);
    let mut copy_move_src: IndexVec<ValueId, Option<ValueId>> = IndexVec::from_elem(None, n_values);
    let mut any_const = false;
    for block in &func.blocks {
        for op in &block.plain_ops {
            let Some(res) = op.result else {
                continue;
            };
            if func.values[res].carrier != Carrier::Baseline {
                continue;
            }
            match op.kind {
                OpKind::Const(ConstTree::Scalar { bits, width }) => {
                    if let Some(ib) = IntBytes::from_bytes(width.bytes()) {
                        const_scalar[res] = Some((bits, ib));
                        any_const = true;
                    }
                }
                OpKind::Copy(src) | OpKind::Move(src) => {
                    copy_move_src[res] = Some(src);
                }
                _ => {}
            }
        }
    }
    if !any_const {
        return false;
    }

    let resolve_const = |mut v: ValueId| -> Option<(u128, IntBytes)> {
        for _ in 0..4 {
            if let Some(found) = const_scalar[v] {
                return Some(found);
            }
            v = copy_move_src[v]?;
        }
        None
    };

    let mut is_candidate: IndexVec<RBlockId, bool> = IndexVec::from_elem(false, n_blocks);
    for &(merge_id, ..) in &candidates {
        is_candidate[merge_id] = true;
    }

    let mut incoming: IndexVec<RBlockId, Vec<(RBlockId, usize)>> =
        IndexVec::from_elem(Vec::new(), n_blocks);
    {
        let doms = cfg.doms(func);
        for (pred_id, pred) in func.blocks.iter_enumerated() {
            if !doms.is_reachable(pred_id) || matches!(pred.term, RTerm::Invoke { .. }) {
                continue;
            }
            let mut edge = 0usize;
            pred.term.for_each_target(|target| {
                if target.block != pred_id && is_candidate[target.block] {
                    incoming[target.block].push((pred_id, edge));
                }
                edge += 1;
            });
        }
    }

    for (merge_id, position, width, scrut_ty) in candidates {
        // Require a genuine merge of >= 2 non-self incoming edges; single-entry loop headers are
        // handled cleanly by `remove_trivial_params` without altering block structure.
        if incoming[merge_id].len() < 2 {
            continue;
        }
        let mut threadable: Vec<(RBlockId, usize, u128, IntBytes)> = Vec::new();
        for &(pred_id, edge) in &incoming[merge_id] {
            let Some(args) = term_edge_args(&func.blocks[pred_id].term, edge) else {
                continue;
            };
            let Some(&arg) = args.get(position) else {
                continue;
            };
            if table.peeled(func.values[arg].ty) != table.peeled(scrut_ty) {
                continue;
            }
            let Some((bits, bytes)) = resolve_const(arg) else {
                continue;
            };
            if bytes != width {
                continue;
            }
            let RTerm::Switch { cases, default, .. } = &func.blocks[merge_id].term else {
                break;
            };
            let value = mask(bits, bytes.as_u8());
            let taken = cases
                .iter()
                .find(|case| mask(case.value, bytes.as_u8()) == value)
                .map_or(default.block, |case| case.target.block);
            if taken == merge_id {
                continue;
            }
            threadable.push((pred_id, edge, bits, bytes));
        }
        if threadable.is_empty() {
            continue;
        }
        if !localize_merge_values(func, merge_id, cfg, false) {
            continue;
        }

        let mut retargets: Vec<(RBlockId, usize, RBlockId, Vec<ValueId>)> = Vec::new();
        for (pred, edge, bits, bytes) in threadable {
            let Some(args) = term_edge_args(&func.blocks[pred].term, edge).map(<[ValueId]>::to_vec)
            else {
                continue;
            };
            let merge = &func.blocks[merge_id];
            let RTerm::Switch { cases, default, .. } = &merge.term else {
                break;
            };
            let value = mask(bits, bytes.as_u8());
            let (taken, taken_args) = cases
                .iter()
                .find(|case| mask(case.value, bytes.as_u8()) == value)
                .map(|case| (case.target.block, &case.target.args))
                .unwrap_or((default.block, &default.args));
            if taken == merge_id {
                continue;
            }
            let mapped: Option<Vec<ValueId>> = taken_args
                .iter()
                .map(|v| match merge.params.iter().position(|param| param == v) {
                    Some(at) => args.get(at).copied(),
                    None => Some(*v),
                })
                .collect();
            let Some(mapped) = mapped else {
                continue;
            };
            witnesses.push(ClosedWitness::BranchFold {
                scrut: bits,
                bytes,
                cases: cases
                    .iter()
                    .map(|case| (case.value, case.target.block))
                    .collect(),
                default: default.block,
                taken,
            });
            retargets.push((pred, edge, taken, mapped));
        }
        if retargets.is_empty() {
            cache.record_ops(true, OpPresence::NON_ENTRY_PARAMS);
            continue;
        }
        for (pred, edge, target, args) in retargets {
            let mut args = Some(args);
            let mut idx = 0usize;
            func.term_mut(pred).edges_mut(|t, a| {
                if idx == edge {
                    *t = target;
                    if let Some(new_args) = args.take() {
                        *a = new_args;
                    }
                }
                idx += 1;
            });
        }
        cache.record_ops(true, OpPresence::NON_ENTRY_PARAMS);
        return cfg.record(CfgMutation::CfgChanged);
    }
    false
}

/// Rewrites every use of a merge-defined value outside the merge to flow through an arm
/// parameter, so an edge retargeted past the merge leaves no use the merge no longer dominates.
///
/// A use is coverable when its block sits under a switch arm whose only predecessor is the merge:
/// the arm gains a parameter, every edge from the merge into it passes the value, and the uses it
/// dominates read the parameter. A use of the merge's own discriminant op, or one no arm covers,
/// refuses the merge (the caller skips it). Reports whether the merge is threadable afterwards.
fn localize_merge_values(
    func: &mut FuncMut<'_>,
    merge_id: RBlockId,
    cfg: &mut CfgCache,
    has_discr_op: bool,
) -> bool {
    let discr = if has_discr_op {
        Some(
            func.blocks[merge_id]
                .plain_ops
                .iter()
                .find_map(|op| {
                    matches!(op.kind, OpKind::Discriminant(_))
                        .then_some(op.result)
                        .flatten()
                })
                .expect("a discriminant merge candidate has the discriminant op"),
        )
    } else {
        None
    };
    let n_values = func.values.len();
    let n_blocks = func.blocks.len();
    let mut is_defined: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_values);
    for &p in &func.blocks[merge_id].params {
        is_defined[p] = true;
    }
    if let Some(d) = discr {
        is_defined[d] = true;
    }

    // Every outside use, by using block (in ascending RBlockId order).
    let mut use_blocks: Vec<(RBlockId, Vec<ValueId>)> = Vec::new();
    for (block_id, block) in func.blocks.iter_enumerated() {
        if block_id == merge_id {
            continue;
        }
        let mut used: Vec<ValueId> = Vec::new();
        block.for_each_use(|v| {
            if is_defined[v] && !used.contains(&v) {
                used.push(v);
            }
        });
        if !used.is_empty() {
            used.sort_unstable();
            use_blocks.push((block_id, used));
        }
    }
    if use_blocks.is_empty() {
        return true;
    }
    if let Some(d) = discr {
        if use_blocks.iter().any(|(_, used)| used.contains(&d)) {
            // Threading an edge cannot supply the discriminant the arm reads.
            return false;
        }
    }

    // Reuse the cached dominators and predecessor/successor adjacency lists to hold arms to
    // "only the merge" and locate each use block's nearest covering arm. Also allow a direct
    // post-guard join arm `join_arm` (such as `bb_merge -> bb_after` alongside `bb_merge ->
    // bb_drop -> bb_after`) whenever every other reachable predecessor of `join_arm` is dominated
    // by a single-predecessor arm of `merge_id`.
    let (covering, join_rewrites) = {
        let mut all_preds: IndexVec<RBlockId, Vec<RBlockId>> =
            IndexVec::from_elem(Vec::new(), n_blocks);
        for (pid, blk) in func.blocks.iter_enumerated() {
            blk.term.for_each_target(|t| {
                if !all_preds[t.block].contains(&pid) {
                    all_preds[t.block].push(pid);
                }
            });
        }
        let cfg_ref = cfg.get(func.as_func());
        let doms = &cfg_ref.doms;
        let mut is_arm_target: IndexVec<RBlockId, bool> = IndexVec::from_elem(false, n_blocks);
        let mut direct_join_targets: BTreeMap<RBlockId, Vec<(RBlockId, RBlockId)>> =
            BTreeMap::new();
        for &target in &doms.succs[merge_id] {
            if target == merge_id {
                continue;
            }
            if doms.preds[target].as_slice() == [merge_id]
                && all_preds[target].as_slice() == [merge_id]
            {
                is_arm_target[target] = true;
            }
        }
        for &target in &doms.succs[merge_id] {
            if target == merge_id || is_arm_target[target] || !doms.dominates(merge_id, target) {
                continue;
            }
            let mut other_pred_arms: BTreeMap<RBlockId, RBlockId> = BTreeMap::new();
            let mut all_covered = true;
            for &pred in &all_preds[target] {
                if pred == merge_id {
                    continue;
                }
                if !doms.is_reachable(pred) {
                    all_covered = false;
                    break;
                }
                let mut at = pred;
                let arm = loop {
                    if is_arm_target[at] {
                        break Some(at);
                    }
                    match doms.idom.get(at).copied().flatten() {
                        Some(up) if up != at => at = up,
                        _ => break None,
                    }
                };
                if let Some(a) = arm {
                    other_pred_arms.insert(pred, a);
                } else {
                    all_covered = false;
                    break;
                }
            }
            if all_covered && !other_pred_arms.is_empty() {
                direct_join_targets.insert(target, other_pred_arms.into_iter().collect());
            }
        }

        let mut covering: Vec<RBlockId> = Vec::with_capacity(use_blocks.len());
        let mut used_joins: BTreeSet<RBlockId> = BTreeSet::new();
        for &(use_block, _) in &use_blocks {
            let mut at = use_block;
            let arm = loop {
                if is_arm_target[at] || direct_join_targets.contains_key(&at) {
                    break Some(at);
                }
                match doms.idom.get(at).copied().flatten() {
                    Some(up) if up != at => at = up,
                    _ => break None,
                }
            };
            let Some(arm) = arm else {
                return false;
            };
            if direct_join_targets.contains_key(&arm) {
                used_joins.insert(arm);
            }
            covering.push(arm);
        }
        let join_rewrites: BTreeMap<RBlockId, Vec<(RBlockId, RBlockId)>> = direct_join_targets
            .into_iter()
            .filter(|(k, _)| used_joins.contains(k))
            .collect();
        (covering, join_rewrites)
    };

    // One fresh parameter per (arm, value) pair, in deterministic order. For a direct join arm
    // `J` fed by both `merge_id` and single-pred arm(s) `A`, also allocate a forwarding parameter
    // on each `A` so every edge `pred -> J` (under `A`) passes `A`'s parameter.
    let func = func.raw_mut();
    let mut needed: BTreeMap<(RBlockId, ValueId), ValueId> = BTreeMap::new();
    for ((_, used), &arm) in use_blocks.iter().zip(&covering) {
        for &v in used {
            needed.entry((arm, v)).or_insert_with(|| {
                let def = func.values[v];
                func.push_value(def.ty, def.carrier, def.origin)
            });
            if let Some(pred_arms) = join_rewrites.get(&arm) {
                for &(_, pred_arm) in pred_arms {
                    needed.entry((pred_arm, v)).or_insert_with(|| {
                        let def = func.values[v];
                        func.push_value(def.ty, def.carrier, def.origin)
                    });
                }
            }
        }
    }
    for (&(arm, v), &fresh) in &needed {
        func.blocks[arm].params.push(fresh);
        func.blocks[merge_id].term.edges_mut(|target, args| {
            if *target == arm {
                args.push(v);
            }
        });
        if let Some(pred_arms) = join_rewrites.get(&arm) {
            for &(pred, pred_arm) in pred_arms {
                let fwd = needed[&(pred_arm, v)];
                func.blocks[pred].term.edges_mut(|target, args| {
                    if *target == arm {
                        args.push(fwd);
                    }
                });
            }
        }
    }
    for ((use_block, used), arm) in use_blocks.into_iter().zip(covering) {
        let pairs: Vec<(ValueId, ValueId)> =
            used.into_iter().map(|v| (v, needed[&(arm, v)])).collect();
        func.blocks[use_block].visit_values_mut(|v| {
            for &(old, new) in &pairs {
                if *v == old {
                    *v = new;
                    break;
                }
            }
        });
    }
    true
}

/// Payload merge splitting: an enum merge parameter used only as one variant's fields is
/// replaced by a parameter per field, each incoming edge passing the field values instead of
/// the whole object.
///
/// This is the residue the discriminant jump-threading leaves when one source of an `Option` is
/// opaque — a call kept by rustc's inline policy, `Skip::next`'s first-iteration `nth` in the
/// Murmur kernel: the threaded creation edges and the call's own `Some` arm merge into a
/// parameter, the merged parameter is not a node the escape analysis can virtualize (the call
/// result is real), and the virtual `Some` built in the loop would be materialized on its edge.
/// Splitting the parameter into its payload dissolves the merge instead: no object crosses it,
/// and the creation site dies with its last use.
///
/// The variant is proven per edge, or the parameter is refused whole:
///
/// * an argument built by an unpinned enum `Aggregate` of the projected variant passes its field
///   values straight from the creation site;
/// * an edge that is a `Switch` case over the argument's own `Discriminant`, naming the projected
///   variant, reads the fields in a new block on that edge alone — after the switch has proven them
///   readable, before anything else runs.
///
/// The rule fires only where at least one edge is a creation site (the shape whose edge
/// materialization it exists to remove), and only on a parameter every use of which is a
/// `Field` naming the same downcast variant.
pub(super) fn split_payload_merges(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    cfg: &mut CfgCache,
    cache: &mut RoundCache,
) -> bool {
    let mut changed = false;
    for _ in 0..8 {
        if !split_one_payload_merge(func, table, cfg, cache) {
            break;
        }
        changed = true;
    }
    changed
}

#[derive(Clone, Copy)]
struct PayloadProj {
    block: RBlockId,
    op: usize,
    field: u32,
    result: ValueId,
    origin: crate::jir::origin::OriginId,
}

struct PayloadMergeIndex<'a> {
    pinned: &'a IndexVec<ValueId, bool>,
    agg_def: IndexVec<ValueId, Option<(RBlockId, usize)>>,
    discr_base: IndexVec<ValueId, Option<ValueId>>,
    is_merge_param: IndexVec<ValueId, bool>,
    invalid: IndexVec<ValueId, bool>,
    param_variant: IndexVec<ValueId, Option<u32>>,
    param_proj_slot: IndexVec<ValueId, Option<u32>>,
    proj_pool: Vec<Vec<PayloadProj>>,
    incoming: IndexVec<RBlockId, Vec<(RBlockId, usize)>>,
}

enum PayloadEdgePlan {
    Direct(Vec<ValueId>),
    Split { arg: ValueId },
}

struct PayloadSplitPlan {
    merge_id: RBlockId,
    position: usize,
    variant: u32,
    projections: Vec<PayloadProj>,
    edges: Vec<(RBlockId, usize, PayloadEdgePlan)>,
}

fn index_payload_merges<'a>(
    func: &Func,
    table: &TypeTable,
    cache: &'a mut RoundCache,
) -> Option<PayloadMergeIndex<'a>> {
    let n_values = func.values.len();
    let mut is_merge_param: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_values);
    let mut any_merge_param = false;
    for block in func.blocks.iter().skip(1) {
        for &param in &block.params {
            if func.values[param].carrier == Carrier::Baseline {
                is_merge_param[param] = true;
                any_merge_param = true;
            }
        }
    }
    if !any_merge_param {
        return None;
    }

    // Fast pre-check before computing `pinned`/`built`: a candidate merge parameter must be the
    // base of at least one downcast `Field` projection.
    let mut any_param_field = false;
    'scan: for block in &func.blocks {
        for op in &block.plain_ops {
            if let OpKind::Field {
                base,
                variant: Some(_),
                ..
            } = op.kind
            {
                if is_merge_param[base] {
                    any_param_field = true;
                    break 'scan;
                }
            }
        }
    }
    if !any_param_field {
        return None;
    }

    // The unpinned enum aggregates, with their defining site: the direct-pass edges.
    let (pinned, built) = cache.pinned_and_built(func, table);
    if built.is_empty() {
        return None;
    }
    let mut agg_def: IndexVec<ValueId, Option<(RBlockId, usize)>> =
        IndexVec::from_elem(None, n_values);
    let mut any_agg = false;
    // Every `Discriminant`, by its result: the switch-proven edges.
    let mut discr_base: IndexVec<ValueId, Option<ValueId>> = IndexVec::from_elem(None, n_values);
    let mut invalid: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_values);
    let mut param_variant: IndexVec<ValueId, Option<u32>> = IndexVec::from_elem(None, n_values);
    let mut param_proj_slot: IndexVec<ValueId, Option<u32>> = IndexVec::from_elem(None, n_values);
    let mut proj_pool: Vec<Vec<PayloadProj>> = Vec::new();
    let mut incoming: IndexVec<RBlockId, Vec<(RBlockId, usize)>> =
        IndexVec::from_elem(Vec::new(), func.blocks.len());

    for (block_id, block) in func.blocks.iter_enumerated() {
        for (op_index, op) in block.all_ops().enumerate() {
            if let Some(result) = op.result {
                match &op.kind {
                    OpKind::Aggregate {
                        active_field: None, ..
                    } if built.contains(result) => {
                        agg_def[result] = Some((block_id, op_index));
                        any_agg = true;
                    }
                    OpKind::Discriminant(base) => {
                        discr_base[result] = Some(*base);
                    }
                    _ => {}
                }
            }
            if let OpKind::Field {
                base,
                variant: Some(k),
                field,
            } = &op.kind
            {
                if is_merge_param[*base] {
                    if !invalid[*base] {
                        if *param_variant[*base].get_or_insert(*k) != *k {
                            invalid[*base] = true;
                        } else if let Some(result) = op.result {
                            if func.values[result].carrier != Carrier::Baseline {
                                invalid[*base] = true;
                            } else {
                                let slot = match param_proj_slot[*base] {
                                    Some(idx) => idx as usize,
                                    None => {
                                        let idx = proj_pool.len();
                                        proj_pool.push(Vec::new());
                                        param_proj_slot[*base] = Some(idx as u32);
                                        idx
                                    }
                                };
                                proj_pool[slot].push(PayloadProj {
                                    block: block_id,
                                    op: op_index,
                                    field: *field,
                                    result,
                                    origin: op.origin,
                                });
                            }
                        } else {
                            invalid[*base] = true;
                        }
                    }
                    continue;
                }
            }
            op.kind.for_each_use(|used| {
                if is_merge_param[used] {
                    invalid[used] = true;
                }
            });
        }
        let mut edge = 0usize;
        block.term.for_each_target(|target| {
            incoming[target.block].push((block_id, edge));
            for &arg in &target.args {
                if is_merge_param[arg] {
                    invalid[arg] = true;
                }
            }
            edge += 1;
        });
        match &block.term {
            RTerm::Switch { scrut, .. } if is_merge_param[*scrut] => {
                invalid[*scrut] = true;
            }
            RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) if is_merge_param[*v] => {
                invalid[*v] = true;
            }
            _ => {}
        }
    }

    if !any_agg {
        return None;
    }

    Some(PayloadMergeIndex {
        pinned,
        agg_def,
        discr_base,
        is_merge_param,
        invalid,
        param_variant,
        param_proj_slot,
        proj_pool,
        incoming,
    })
}

/// Validates and builds the per-edge rewrite plan for one candidate merge parameter.
fn plan_payload_merge_edges(
    func: &Func,
    table: &TypeTable,
    index: &PayloadMergeIndex<'_>,
    merge_incoming: &[(RBlockId, usize)],
    position: usize,
    variant: u32,
    projections: &[PayloadProj],
) -> Option<Vec<(RBlockId, usize, PayloadEdgePlan)>> {
    if projections.is_empty() {
        return None;
    }
    let mut plans: Vec<(RBlockId, usize, PayloadEdgePlan)> = Vec::new();
    let mut direct = false;
    for &(pred_id, edge) in merge_incoming {
        let pred = &func.blocks[pred_id];
        let args = term_edge_args(&pred.term, edge)?;
        let &arg = args.get(position)?;
        if let Some((ab, aoi)) = index.agg_def[arg] {
            let OpKind::Aggregate {
                variant: built_variant,
                fields,
                ..
            } = &func.blocks[ab].plain_ops[aoi].kind
            else {
                return None;
            };
            if *built_variant != variant {
                return None;
            }
            let values = projections
                .iter()
                .map(|proj| fields.get(proj.field as usize).copied())
                .collect::<Option<Vec<ValueId>>>()?;
            plans.push((pred_id, edge, PayloadEdgePlan::Direct(values)));
            direct = true;
            continue;
        }
        // A switch proves only the discriminant. It does not prove that storage
        // reachable through the opaque value stayed unchanged before this edge.
        if index.pinned[arg] {
            return None;
        }
        // A `Switch` case over the argument's own discriminant proves the variant on
        // that edge; the default edge names no variant and refuses.
        let RTerm::Switch {
            scrut,
            scrut_ty,
            cases,
            ..
        } = &pred.term
        else {
            return None;
        };
        if index.discr_base.get(*scrut).copied().flatten() != Some(arg) || edge >= cases.len() {
            return None;
        }
        let arg_ty = func.values[arg].ty;
        if table.transparent_field(arg_ty).is_some() {
            return None;
        }
        let discr = table
            .logical_discriminant(table.peeled(arg_ty), crate::jir::types::VariantIdx(variant))?;
        let width = table
            .int_info(*scrut_ty)
            .map_or(16, |(_, bits)| (bits / 8) as u8);
        if mask(cases[edge].value, width) != mask(discr as u128, width) {
            return None;
        }
        plans.push((pred_id, edge, PayloadEdgePlan::Split { arg }));
    }
    direct.then_some(plans)
}

fn find_splittable_payload_merge(
    func: &Func,
    table: &TypeTable,
    index: &PayloadMergeIndex<'_>,
) -> Option<PayloadSplitPlan> {
    for (merge_id, merge_incoming) in index.incoming.iter_enumerated().skip(1) {
        for position in 0..func.blocks[merge_id].params.len() {
            let param = func.blocks[merge_id].params[position];
            if !index.is_merge_param[param] || index.invalid[param] {
                continue;
            }
            // Every use must be a `Field` of one same downcast variant; anything else — another
            // op, an edge argument, a scrutinee, a return — keeps the object whole.
            let Some(variant) = index.param_variant[param] else {
                continue;
            };
            let Some(slot) = index.param_proj_slot[param] else {
                continue;
            };
            let projections = &index.proj_pool[slot as usize];
            // Every projection's result becomes a parameter of its own — two reads of one field
            // simply bind the same passed value twice, which spares the rewrite any use
            // tracking (and a `Move` it must not duplicate).
            let Some(edges) = plan_payload_merge_edges(
                func,
                table,
                index,
                merge_incoming,
                position,
                variant,
                projections,
            ) else {
                continue;
            };
            return Some(PayloadSplitPlan {
                merge_id,
                position,
                variant,
                projections: projections.clone(),
                edges,
            });
        }
    }
    None
}

fn apply_payload_merge_split(func: &mut Func, plan: PayloadSplitPlan) -> CfgMutation {
    let PayloadSplitPlan {
        merge_id,
        position,
        variant,
        projections,
        edges,
    } = plan;

    // Params first: every projection result becomes a parameter, in projection order, and the
    // projection ops are deleted (descending op order keeps the indices valid within a block).
    let new_params: Vec<ValueId> = projections.iter().map(|proj| proj.result).collect();
    func.blocks[merge_id]
        .params
        .splice(position..=position, new_params);
    let mut by_block: BTreeMap<RBlockId, Vec<usize>> = BTreeMap::new();
    for proj in &projections {
        by_block.entry(proj.block).or_default().push(proj.op);
    }
    for (block_id, mut ops) in by_block {
        ops.sort_unstable_by(|a, b| b.cmp(a));
        for op_index in ops {
            func.blocks[block_id].plain_ops.remove(op_index);
        }
    }

    // Rewrite each incoming edge according to its plan.
    let origin = projections[0].origin;
    let mut mutation = CfgMutation::OpsOnly;
    for (pred_id, edge, edge_plan) in edges {
        match edge_plan {
            PayloadEdgePlan::Direct(values) => {
                let mut values = Some(values);
                let mut idx = 0usize;
                func.blocks[pred_id].term.edges_mut(|_, args| {
                    if idx == edge {
                        if let Some(vals) = values.take() {
                            args.splice(position..=position, vals);
                        }
                    }
                    idx += 1;
                });
            }
            PayloadEdgePlan::Split { arg } => {
                // A new block on the edge alone: the field reads the switch proved,
                // then the jump the edge was making, with the fields in the object's
                // place. One read per distinct field; a repeated projection binds the
                // same read twice.
                let mut args: Vec<ValueId> = term_edge_args(&func.blocks[pred_id].term, edge)
                    .expect("planned payload split edge exists")
                    .to_vec();
                let mut values = Vec::with_capacity(projections.len());
                let mut ops = Vec::with_capacity(projections.len());
                for proj in &projections {
                    let value =
                        func.push_value(func.values[proj.result].ty, Carrier::Baseline, origin);
                    ops.push(Op {
                        result: Some(value),
                        origin,
                        kind: OpKind::Field {
                            base: arg,
                            variant: Some(variant),
                            field: proj.field,
                        },
                    });
                    values.push(value);
                }
                args.splice(position..=position, values);
                let split_id = func.blocks.push(RBlock {
                    params: Vec::new(),
                    plain_ops: ops,
                    term: RTerm::Goto(BlockTarget::new(merge_id, args)),
                });
                let mut idx = 0usize;
                func.blocks[pred_id].term.edges_mut(|target, edge_args| {
                    if idx == edge {
                        edge_args.clear();
                        *target = split_id;
                    }
                    idx += 1;
                });
                mutation = CfgMutation::CfgChanged;
            }
        }
    }
    mutation
}

/// One splitting step: finds the first splittable merge parameter and rewrites it. Reports
/// whether it did anything.
fn split_one_payload_merge(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    cfg: &mut CfgCache,
    cache: &mut RoundCache,
) -> bool {
    let plan = {
        let Some(index) = index_payload_merges(func, table, cache) else {
            return false;
        };
        let Some(plan) = find_splittable_payload_merge(func, table, &index) else {
            return false;
        };
        plan
    };
    let changed = cfg.record(apply_payload_merge_split(func.raw_mut(), plan));
    if changed {
        cache.record_ops(
            true,
            OpPresence::NON_ENTRY_PARAMS | OpPresence::VARIANT_FIELD | OpPresence::PLAIN_OPS,
        );
    }
    changed
}

/// Deletes the blocks the entry does not reach and renumbers the rest densely.
///
/// Dense, index-equal block ids are a verifier rule, so the renumber is not optional. Values
/// defined only in a deleted block keep their slot in `Func::values`: an SSA value with no
/// definition site is only an error where it is used, and nothing uses these.
pub(crate) fn remove_unreachable_blocks(func: &mut Func, cfg: &CfgCache) -> CfgMutation {
    let (mutation, _) = FuncMut::track(func, |fm| remove_unreachable_blocks_tracked(fm, cfg));
    mutation
}

/// Dirty-tracking [`FuncMut`] entry point for unreachable-block pruning.
pub(super) fn remove_unreachable_blocks_tracked(
    func: &mut FuncMut<'_>,
    cfg: &CfgCache,
) -> CfgMutation {
    let n_blocks = func.blocks.len();
    if n_blocks <= 1 {
        return CfgMutation::Unchanged;
    }
    let seen: IndexVec<RBlockId, bool> = if let Some(cached) = cfg.get_cached() {
        if cached.doms.rpo.len() == n_blocks {
            return CfgMutation::Unchanged;
        }
        IndexVec::from_fn(n_blocks, |b| cached.doms.is_reachable(b))
    } else {
        let mut seen: IndexVec<RBlockId, bool> = IndexVec::from_elem(false, n_blocks);
        seen[RBlockId(0)] = true;
        let mut seen_count = 1usize;
        let mut stack = vec![RBlockId(0)];
        while let Some(block) = stack.pop() {
            func.blocks[block].term.for_each_succ(|successor| {
                if let Some(slot) = seen.get_mut(successor) {
                    if !*slot {
                        *slot = true;
                        seen_count += 1;
                        stack.push(successor);
                    }
                }
            });
        }
        if seen_count == n_blocks {
            return CfgMutation::Unchanged;
        }
        seen
    };
    let mut remap: IndexVec<RBlockId, Option<RBlockId>> = IndexVec::from_elem(None, n_blocks);
    let mut next = 0u32;
    for (block_id, &reached) in seen.iter_enumerated() {
        if reached {
            remap[block_id] = Some(RBlockId(next));
            next += 1;
        }
    }
    let blocks = func.blocks_mut();
    let mut kept = Vec::with_capacity(next as usize);
    for (index, mut block) in std::mem::take(blocks).into_iter().enumerate() {
        let block_id = RBlockId(index as u32);
        if !seen[block_id] {
            continue;
        }
        block.term.targets_mut(|target| {
            // A successor of a reachable block is reachable, so the remap always has it.
            *target = remap[*target].expect("a successor of a reachable block is kept");
        });
        kept.push(block);
    }
    *blocks = kept.into();
    CfgMutation::CfgChanged
}
