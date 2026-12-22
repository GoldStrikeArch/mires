//! Branch-guarded tagged-pointer `PtrToInt` sinking (Pass 4b) and odd-tag-only lowering
//! (Pass 4a) over [`PtrToIntCx`].

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use mires_jir_ssa::repr::{Dominators, Op, OpKind, RBlockId, RTerm, ValueId};
use mires_object::index_vec::IndexVec;
use mires_object::jir::semantic::{BinaryOp, CastKind, DropGlue, UnaryOp};
use mires_object::jir::types::IntRepr;

use super::super::super::value;
use super::analysis::{
    has_intervening_effect, is_32_num_int, is_non_mutating_between, PtrToIntCx, PtrToIntSource,
};

pub(super) struct BranchSinkPlan {
    pub(super) root_signed: bool,
    pub(super) aliases: Vec<(ValueId, bool)>,
}

struct BranchSinkCheck<'a> {
    root_blk: RBlockId,
    root_idx: usize,
    ptr_val: ValueId,
    ptr_name: &'a str,
    arm_used: RBlockId,
    non_mask_op_uses: &'a [(RBlockId, usize)],
    non_mask_term_uses: &'a [(RBlockId, ValueId)],
    doms: &'a Dominators,
    preds: &'a IndexVec<RBlockId, Vec<RBlockId>>,
}

impl PtrToIntCx<'_> {
    fn match_align_mask_op(&self, op: &Op, cur: ValueId) -> Option<ValueId> {
        let res = op.result?;
        let res_ty = self.func.values[res].ty;
        if self.table.int_repr(res_ty) != IntRepr::Number {
            return None;
        }
        let (res_signed, res_bits) = self.table.int_info(res_ty)?;
        if res_bits > 32 {
            return None;
        }
        match &op.kind {
            OpKind::Binary {
                op: BinaryOp::BitAnd,
                l,
                r,
                ..
            } if (*l == cur) ^ (*r == cur) => {
                let other = if *l == cur { *r } else { *l };
                let m = self.const_u32(other)?;
                matches!(m, 1 | 3 | 7 | 15).then_some(res)
            }
            OpKind::Binary {
                op: BinaryOp::Rem,
                l,
                r,
                ..
            } if !res_signed && *l == cur && *r != cur => {
                let c = self.const_u32(*r)?;
                matches!(c, 2 | 4 | 8 | 16).then_some(res)
            }
            _ => None,
        }
    }

    fn match_parity_op(&self, op: &Op, cur: ValueId) -> Option<ValueId> {
        let res = op.result?;
        let res_ty = self.func.values[res].ty;
        if self.table.int_repr(res_ty) != IntRepr::Number {
            return None;
        }
        let (res_signed, res_bits) = self.table.int_info(res_ty)?;
        if res_bits > 32 {
            return None;
        }
        match &op.kind {
            OpKind::Binary {
                op: BinaryOp::BitAnd,
                l,
                r,
                ..
            } if (*l == cur) ^ (*r == cur) => {
                let other = if *l == cur { *r } else { *l };
                (self.const_u32(other) == Some(1)).then_some(res)
            }
            OpKind::Binary {
                op: BinaryOp::Rem,
                l,
                r,
                ..
            } if !res_signed && *l == cur && *r != cur => {
                (self.const_u32(*r) == Some(2)).then_some(res)
            }
            _ => None,
        }
    }

    fn mask_reaches_switch_scrut(
        &self,
        root_blk: RBlockId,
        scrut: ValueId,
        mask_vals: &BTreeSet<ValueId>,
    ) -> bool {
        let mut m_seen: BTreeSet<ValueId> = mask_vals.clone();
        let mut m_q: VecDeque<ValueId> = mask_vals.iter().copied().collect();
        while let Some(mv) = m_q.pop_front() {
            if mv == scrut {
                return true;
            }
            for &(ub, ui) in &self.op_uses[mv] {
                if ub != root_blk {
                    continue;
                }
                let Some(op) = self.func.blocks[ub].op(ui) else {
                    continue;
                };
                let Some(res) = op.result else {
                    continue;
                };
                let feeds = match &op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) if *s == mv => true,
                    OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v: s,
                        ..
                    } if *s == mv => true,
                    OpKind::Binary {
                        op: BinaryOp::Eq | BinaryOp::Ne,
                        l,
                        r,
                        ..
                    } if (*l == mv) ^ (*r == mv) => {
                        let other = if *l == mv { *r } else { *l };
                        self.const_u32(other).is_some()
                    }
                    _ => false,
                };
                if feeds && m_seen.insert(res) {
                    m_q.push_back(res);
                }
            }
        }
        false
    }

    /// Pass 4: Branch-guarded tagged-pointer `PtrToInt` sinking.
    ///
    /// Matches a `PtrToInt(ptr, stride)` root `v` in `root_blk` that feeds `(v & mask)` (`mask` in
    /// `{1, 3, 7, 15}`) or unsigned `(v % (mask + 1))` into `root_blk`'s `Switch` terminator, with
    /// ALL non-mask uses of `v` strictly dominated by a single private successor arm `arm_used`
    /// (dead in every other arm), no intervening mutating effects, and `ptr`'s JS variable name
    /// live and unmodified along every path to those uses.
    pub(super) fn classify_branch_guarded_sink(
        &self,
        root_v: ValueId,
        root_blk: RBlockId,
        root_idx: usize,
        source: PtrToIntSource,
        doms: &Dominators,
        preds: &IndexVec<RBlockId, Vec<RBlockId>>,
    ) -> Option<BranchSinkPlan> {
        // `source.ptr` is read both at the mask test and inside `arm_used`, so it must be a named
        // variable (never an inline expression evaluated twice).
        if self.plan.inline.contains(&source.ptr) {
            return None;
        }
        let ptr_name = self.plan.names.get(&source.ptr)?;
        let root_signed = is_32_num_int(self.table, self.func.values[root_v].ty)?;

        let RTerm::Switch {
            scrut,
            cases,
            default,
            ..
        } = &self.func.blocks[root_blk].term
        else {
            return None;
        };
        let mut distinct_targets: Vec<RBlockId> = Vec::new();
        for c in cases {
            if !distinct_targets.contains(&c.target.block) {
                distinct_targets.push(c.target.block);
            }
        }
        if !distinct_targets.contains(&default.block) {
            distinct_targets.push(default.block);
        }
        if distinct_targets.len() < 2 {
            return None;
        }

        let root_op_count = self.func.blocks[root_blk].plain_ops.len()
            + usize::from(matches!(
                self.func.blocks[root_blk].term,
                RTerm::Invoke { .. }
            ));
        if has_intervening_effect(self.func, self.interns, root_blk, root_idx, root_op_count) {
            return None;
        }

        let mut visited: BTreeSet<ValueId> = BTreeSet::from([root_v]);
        let mut queue: VecDeque<ValueId> = VecDeque::from([root_v]);
        let mut aliases: Vec<(ValueId, bool)> = Vec::new();
        let mut mask_vals: BTreeSet<ValueId> = BTreeSet::new();
        let mut non_mask_op_uses: Vec<(RBlockId, usize)> = Vec::new();
        let mut non_mask_term_uses: Vec<(RBlockId, ValueId)> = Vec::new();

        while let Some(cur) = queue.pop_front() {
            for &(ub, ui) in &self.op_uses[cur] {
                let op = self.func.blocks[ub].op(ui)?;
                if matches!(
                    op.kind,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                ) {
                    continue;
                }
                if ub == root_blk {
                    if ui <= root_idx {
                        return None;
                    }
                    if let Ok(Some(res)) =
                        self.try_same_block_32_alias(op, cur, root_blk, root_idx, ub, ui)
                    {
                        if visited.insert(res) {
                            let a_signed = is_32_num_int(self.table, self.func.values[res].ty)?;
                            aliases.push((res, a_signed));
                            queue.push_back(res);
                        }
                        continue;
                    }
                    if let Some(m_res) = self.match_align_mask_op(op, cur) {
                        mask_vals.insert(m_res);
                        continue;
                    }
                    // Inline narrowing cast `(v as u8/u16)` whose only uses are align masks in `root_blk`.
                    if let OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v: src,
                        to,
                        ..
                    } = &op.kind
                    {
                        if *src == cur
                            && self.table.int_repr(*to) == IntRepr::Number
                            && matches!(self.table.int_info(*to), Some((false, 8 | 16)))
                        {
                            let res = op.result?;
                            if self.plan.inline.contains(&res)
                                && self.term_uses[res].is_empty()
                                && !self.op_uses[res].is_empty()
                            {
                                let mut sub_masks = Vec::new();
                                let all_masks = self.op_uses[res].iter().all(|&(mb, mi)| {
                                    mb == root_blk
                                        && mi > ui
                                        && self.func.blocks[mb]
                                            .op(mi)
                                            .and_then(|mop| self.match_align_mask_op(mop, res))
                                            .is_some_and(|mr| {
                                                sub_masks.push(mr);
                                                true
                                            })
                                });
                                if all_masks {
                                    mask_vals.extend(sub_masks);
                                    continue;
                                }
                            }
                        }
                    }
                    // Any non-mask op use in `root_blk` would run before the branch.
                    return None;
                }
                non_mask_op_uses.push((ub, ui));
            }
            for &tb in &self.term_uses[cur] {
                if tb == root_blk && *scrut == cur {
                    return None;
                }
                non_mask_term_uses.push((tb, cur));
            }
        }

        if mask_vals.is_empty() {
            return None;
        }
        let total_non_mask = non_mask_op_uses.len() + non_mask_term_uses.len();
        if total_non_mask == 0 || total_non_mask > 2 {
            return None;
        }

        // Verify at least one mask result feeds `root_blk`'s `Switch` scrutinee (`(v & mask) ==/!= C`
        // or direct `Switch(v & mask)`).
        if !self.mask_reaches_switch_scrut(root_blk, *scrut, &mask_vals) {
            return None;
        }

        // Find the unique private immediate successor arm `arm_used` of `root_blk` that dominates
        // every non-mask use (so every other arm of the `Switch` never touches `v`).
        let arm_used = distinct_targets.iter().copied().find(|&arm| {
            if arm == root_blk || !doms.is_reachable(arm) {
                return false;
            }
            // Private successor: `arm` is only entered from `root_blk` (no jump from another arm
            // or loop back-edge into `arm`).
            if preds[arm].is_empty() || preds[arm].iter().any(|&p| p != root_blk) {
                return false;
            }
            let ops_ok = non_mask_op_uses
                .iter()
                .all(|&(ub, _)| doms.dominates(arm, ub));
            if !ops_ok {
                return false;
            }
            non_mask_term_uses.iter().all(|&(tb, val)| {
                if tb == root_blk {
                    self.func.blocks[root_blk]
                        .term
                        .edges()
                        .into_iter()
                        .all(|(t, args)| !args.contains(&val) || t == arm)
                } else {
                    doms.dominates(arm, tb)
                }
            })
        })?;

        // Ensure no non-mask use lies inside a natural loop strictly dominated by `arm_used`,
        // `ptr_name` is never overwritten before any non-mask use, and no mutating effect intervenes.
        let check = BranchSinkCheck {
            root_blk,
            root_idx,
            ptr_val: source.ptr,
            ptr_name,
            arm_used,
            non_mask_op_uses: &non_mask_op_uses,
            non_mask_term_uses: &non_mask_term_uses,
            doms,
            preds,
        };
        if !self.verify_branch_sink_path(&check) {
            return None;
        }

        Some(BranchSinkPlan {
            root_signed,
            aliases,
        })
    }

    fn verify_branch_sink_path(&self, check: &BranchSinkCheck<'_>) -> bool {
        let BranchSinkCheck {
            root_blk,
            root_idx,
            ptr_val,
            ptr_name,
            arm_used,
            non_mask_op_uses,
            non_mask_term_uses,
            doms,
            preds,
        } = *check;

        let use_blocks: BTreeSet<RBlockId> = non_mask_op_uses
            .iter()
            .map(|&(ub, _)| ub)
            .chain(
                non_mask_term_uses
                    .iter()
                    .filter_map(|&(tb, _)| (tb != root_blk).then_some(tb)),
            )
            .collect();
        for (bi, block) in self.func.blocks.iter_enumerated() {
            if !doms.is_reachable(bi) || !doms.dominates(arm_used, bi) {
                continue;
            }
            for (target, _) in block.term.edges() {
                if doms.dominates(arm_used, target)
                    && doms.dominates(target, bi)
                    && use_blocks.iter().any(|&ub| doms.dominates(target, ub))
                {
                    return false;
                }
            }
        }

        let overwrites_ptr_name = |op: &Op| {
            op.result.is_some_and(|r| {
                r != ptr_val && self.plan.names.get(&r).is_some_and(|n| n == ptr_name)
            })
        };
        if self.func.blocks[root_blk]
            .all_ops()
            .skip(root_idx + 1)
            .any(|op| !is_non_mutating_between(op, self.interns) || overwrites_ptr_name(op))
        {
            return false;
        }
        if self.func.blocks[arm_used]
            .params
            .iter()
            .any(|p| *p != ptr_val && self.plan.names.get(p).is_some_and(|n| n == ptr_name))
        {
            return false;
        }

        let mut on_path: BTreeSet<RBlockId> = BTreeSet::new();
        let mut rev_q: VecDeque<RBlockId> = use_blocks.iter().copied().collect();
        while let Some(b) = rev_q.pop_front() {
            if !on_path.insert(b) || b == arm_used {
                continue;
            }
            for &p in &preds[b] {
                if doms.dominates(arm_used, p) && !on_path.contains(&p) {
                    rev_q.push_back(p);
                }
            }
        }

        for &b in &on_path {
            let blk = &self.func.blocks[b];
            if b != arm_used
                && blk
                    .params
                    .iter()
                    .any(|p| *p != ptr_val && self.plan.names.get(p).is_some_and(|n| n == ptr_name))
            {
                return false;
            }
            let max_op_idx = if non_mask_term_uses.iter().any(|&(tb, _)| tb == b)
                || blk
                    .term
                    .edges()
                    .into_iter()
                    .any(|(t, _)| on_path.contains(&t))
            {
                blk.plain_ops.len() + usize::from(matches!(blk.term, RTerm::Invoke { .. }))
            } else {
                non_mask_op_uses
                    .iter()
                    .filter(|&&(ub, _)| ub == b)
                    .map(|&(_, ui)| ui)
                    .max()
                    .unwrap_or(0)
            };
            for oi in 0..max_op_idx {
                let Some(op) = blk.op(oi) else { continue };
                if !is_non_mutating_between(op, self.interns) || overwrites_ptr_name(op) {
                    return false;
                }
            }
        }
        true
    }

    /// Pass 4a: Odd-tagged even-aligned pointer `PtrToInt` lowering.
    ///
    /// When `!byte_views_plan.raw_byte_derefs()`, `source.stride >= 2 && source.stride % 2 == 0`,
    /// and `source.align >= 2 && source.align % 2 == 0`, every live non-integer pointer object
    /// (`{ $b, $o }`, `null`, `undefined`, or aligned `_dangling`) has an EVEN address, so ONLY a
    /// bare JS number (`typeof p === "number"`) can satisfy `(addr(p, stride) & 1) === 1`.
    ///
    /// When every use of `root_v` (and its same-block 32-bit aliases) is either a parity mask
    /// (`v & 1` or unsigned `v % 2`) feeding `root_blk`'s `Switch` terminator OR strictly
    /// dominated by the unique private `odd_arm` where `(v & 1) === 1` holds, we emit
    /// `typeof p === "number" ? (p >>> 0) : 0` (or `| 0` when signed) IN PLACE at `root_v`,
    /// eliminating `__rt.addr` and `__rt.ptr_align_mask` completely.
    pub(super) fn classify_odd_tag_only(
        &self,
        root_v: ValueId,
        root_blk: RBlockId,
        root_idx: usize,
        source: PtrToIntSource,
        doms: &Dominators,
        preds: &IndexVec<RBlockId, Vec<RBlockId>>,
    ) -> Option<bool> {
        if source.stride < 2
            || (source.stride & 1) != 0
            || source.align < 2
            || (source.align & 1) != 0
        {
            return None;
        }
        let root_signed = is_32_num_int(self.table, self.func.values[root_v].ty)?;

        let RTerm::Switch { scrut, .. } = &self.func.blocks[root_blk].term else {
            return None;
        };

        let mut visited: BTreeSet<ValueId> = BTreeSet::from([root_v]);
        let mut queue: VecDeque<ValueId> = VecDeque::from([root_v]);
        let mut parity_vals: BTreeSet<ValueId> = BTreeSet::new();
        let mut other_op_uses: Vec<(RBlockId, usize)> = Vec::new();
        let mut other_term_uses: Vec<(RBlockId, ValueId)> = Vec::new();

        while let Some(cur) = queue.pop_front() {
            for &(ub, ui) in &self.op_uses[cur] {
                let op = self.func.blocks[ub].op(ui)?;
                if matches!(
                    op.kind,
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    }
                ) {
                    continue;
                }
                if ub == root_blk {
                    if ui <= root_idx {
                        return None;
                    }
                    let same_block_32_alias = match &op.kind {
                        OpKind::Copy(src) | OpKind::Move(src) if *src == cur => {
                            op.result.filter(|&r| {
                                is_32_num_int(self.table, self.func.values[r].ty).is_some()
                            })
                        }
                        OpKind::Cast {
                            kind: CastKind::IntToInt,
                            v: src,
                            to,
                            ..
                        } if *src == cur && is_32_num_int(self.table, *to).is_some() => {
                            op.result.filter(|&r| {
                                is_32_num_int(self.table, self.func.values[r].ty).is_some()
                            })
                        }
                        _ => None,
                    };
                    if let Some(res) = same_block_32_alias {
                        if visited.insert(res) {
                            queue.push_back(res);
                        }
                        continue;
                    }
                    if let Some(p_res) = self.match_parity_op(op, cur) {
                        parity_vals.insert(p_res);
                        continue;
                    }
                    // Narrowing unsigned cast `(v as u8/u16)` whose only uses are parity ops in `root_blk`.
                    if let OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v: src,
                        to,
                        ..
                    } = &op.kind
                    {
                        if *src == cur
                            && self.table.int_repr(*to) == IntRepr::Number
                            && matches!(self.table.int_info(*to), Some((false, 8 | 16)))
                        {
                            let res = op.result?;
                            if self.term_uses[res].is_empty() && !self.op_uses[res].is_empty() {
                                let mut sub_parity = Vec::new();
                                let all_parity = self.op_uses[res].iter().all(|&(mb, mi)| {
                                    mb == root_blk
                                        && mi > ui
                                        && self.func.blocks[mb]
                                            .op(mi)
                                            .and_then(|mop| self.match_parity_op(mop, res))
                                            .is_some_and(|pr| {
                                                sub_parity.push(pr);
                                                true
                                            })
                                });
                                if all_parity {
                                    parity_vals.extend(sub_parity);
                                    continue;
                                }
                            }
                        }
                    }
                    // Any non-parity op use in `root_blk` executes before the branch.
                    return None;
                }
                other_op_uses.push((ub, ui));
            }
            for &tb in &self.term_uses[cur] {
                if tb == root_blk && *scrut == cur {
                    return None;
                }
                other_term_uses.push((tb, cur));
            }
        }

        if parity_vals.is_empty() || (other_op_uses.is_empty() && other_term_uses.is_empty()) {
            return None;
        }

        let odd_arm = self.resolve_private_odd_arm(root_blk, parity_vals, doms, preds)?;
        let ops_ok = other_op_uses
            .iter()
            .all(|&(ub, _)| doms.dominates(odd_arm, ub));
        if !ops_ok {
            return None;
        }
        let terms_ok = other_term_uses.iter().all(|&(tb, val)| {
            if tb == root_blk {
                self.func.blocks[root_blk]
                    .term
                    .edges()
                    .into_iter()
                    .all(|(t, args)| !args.contains(&val) || t == odd_arm)
            } else {
                doms.dominates(odd_arm, tb)
            }
        });
        terms_ok.then_some(root_signed)
    }

    /// Propagates `{0, 1}` parity polarity from `parity_vals` inside `root_blk` to its `Switch`
    /// scrutinee and returns the unique private `odd_arm` entered exclusively when `(root_v & 1) == 1`.
    fn resolve_private_odd_arm(
        &self,
        root_blk: RBlockId,
        parity_vals: BTreeSet<ValueId>,
        doms: &Dominators,
        preds: &IndexVec<RBlockId, Vec<RBlockId>>,
    ) -> Option<RBlockId> {
        let RTerm::Switch {
            scrut,
            cases,
            default,
            ..
        } = &self.func.blocks[root_blk].term
        else {
            return None;
        };

        let mut signal: BTreeMap<ValueId, bool> = BTreeMap::new();
        let mut sig_q: VecDeque<(ValueId, bool)> = VecDeque::new();
        for pv in parity_vals {
            if signal.insert(pv, true).is_none() {
                sig_q.push_back((pv, true));
            }
        }
        while let Some((sv, odd_is_one)) = sig_q.pop_front() {
            if sv == *scrut {
                break;
            }
            for &(ub, ui) in &self.op_uses[sv] {
                if ub != root_blk {
                    continue;
                }
                let Some(op) = self.func.blocks[ub].op(ui) else {
                    continue;
                };
                let Some(res) = op.result else {
                    continue;
                };
                let next_odd = match &op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) if *s == sv => Some(odd_is_one),
                    OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v: s,
                        to,
                        ..
                    } if *s == sv
                        && self.table.int_repr(*to) == IntRepr::Number
                        && self.table.int_info(*to).is_some_and(|(_, b)| b <= 32) =>
                    {
                        Some(odd_is_one)
                    }
                    OpKind::Unary {
                        op: UnaryOp::Not,
                        v: s,
                        ty,
                    } if *s == sv && value::is_bool(self.table, *ty) => Some(!odd_is_one),
                    OpKind::Binary {
                        op: bin @ (BinaryOp::Eq | BinaryOp::Ne),
                        l,
                        r,
                        ty,
                    } if (*l == sv) ^ (*r == sv) => {
                        let other = if *l == sv { *r } else { *l };
                        let cmp_bit = if value::is_bool(self.table, *ty) {
                            self.const_bool(other).map(u32::from)
                        } else {
                            self.const_u32(other).filter(|&c| c <= 1)
                        };
                        cmp_bit.map(|c| {
                            let eq_one = c == 1;
                            let matches_one = if *bin == BinaryOp::Eq {
                                eq_one
                            } else {
                                !eq_one
                            };
                            if matches_one {
                                odd_is_one
                            } else {
                                !odd_is_one
                            }
                        })
                    }
                    _ => None,
                };
                if let Some(pol) = next_odd {
                    if signal.insert(res, pol).is_none() {
                        sig_q.push_back((res, pol));
                    }
                }
            }
        }

        let &odd_is_one = signal.get(scrut)?;
        let odd_val = u128::from(odd_is_one);
        let even_val = 1u128 - odd_val;
        let target_for = |wanted: u128| {
            cases
                .iter()
                .find(|c| c.value == wanted)
                .map_or(default.block, |c| c.target.block)
        };
        let odd_arm = target_for(odd_val);
        let even_arm = target_for(even_val);
        if odd_arm == even_arm || odd_arm == root_blk || !doms.is_reachable(odd_arm) {
            return None;
        }
        // Private successor: `odd_arm` is entered solely from `root_blk` (and only via `odd_val`,
        // since `scrut` is proven in `{0, 1}` and `even_val` routes to `even_arm != odd_arm`).
        if preds[odd_arm].is_empty() || preds[odd_arm].iter().any(|&p| p != root_blk) {
            return None;
        }
        Some(odd_arm)
    }
}
