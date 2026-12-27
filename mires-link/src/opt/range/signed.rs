//! Signed interval and comparison-fact analysis ([`SignedAnalysis`]) for folding signed branches.

use std::borrow::Cow;
use std::collections::BTreeSet;

use mires_object::index_vec::IndexVec;

use crate::jir::repr::{Func, OpKind, RBlockId, RTerm, ValueId};
use crate::jir::semantic::{BinaryOp, CastKind, ConstTree, TypeId};
use crate::jir::TypeTable;

use super::super::cfg::{mask, mask_bits, sign_extend, Cfg};
use super::super::witness::{ClosedWitness, CmpOp};
use super::domain::{
    active_fact_indices, build_term_fact_table, collect_param_edges, const_shift_amount,
    eval_domain_comparison, exclude_ne_endpoints, interval_at_dom, normalize_cmp_binary,
    peel_affine_under, scope_fact_list, single_switch_edge, term_fact_indices, ActiveFacts, Bound,
    CmpIntervals, CmpQuery, DomainEnv, HasSite, IntDomain, NeFactEntry, NormalizedCmp,
    OrderFactView, SignedDomain,
};
use super::intervals::{BinTransfer, Phase2Ctx};
use super::iv::{flip_cmp, signed_bounds, width_max, SIv};
use super::{is_bool_ty, Analysis, OpSite, Rel, Site};

type SBound = Bound<i128>;
type SNeFact = NeFactEntry<i128>;

/// One known-true signed comparison `x rel y`.
#[derive(Clone, Copy, Debug)]
struct SFact {
    x: SBound,
    rel: Rel,
    y: SBound,
    site: Site,
}

impl HasSite for SFact {
    #[inline]
    fn site(&self) -> Site {
        self.site
    }
}

impl OrderFactView<i128> for SFact {
    #[inline]
    fn x(&self) -> Bound<i128> {
        self.x
    }

    #[inline]
    fn rel(&self) -> Rel {
        self.rel
    }

    #[inline]
    fn y(&self) -> Bound<i128> {
        self.y
    }
}

/// Lightweight signed integer interval analysis computed lazily only when a function contains
/// signed integer comparisons or signed integer switches.
pub(super) struct SignedAnalysis {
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
    #[inline]
    pub(super) fn width(&self, v: ValueId) -> Option<u32> {
        self.widths[v]
    }

    pub(super) fn of(
        func: &Func,
        table: &TypeTable,
        unsigned: &Analysis,
        excluded_asserts: &BTreeSet<OpSite>,
    ) -> Self {
        let n = func.values.len();
        let n_blocks = func.blocks.len();
        let mut has_signed = false;
        let mut widths: IndexVec<ValueId, Option<u32>> = IndexVec::with_capacity(n);
        let mut last_ty: Option<(TypeId, Option<u32>)> = None;
        for (v, def) in func.values.iter_enumerated() {
            let bits = if unsigned.widths[v].is_some() {
                None
            } else {
                match last_ty {
                    Some((prev_ty, prev_bits)) if prev_ty == def.ty => prev_bits,
                    _ => {
                        let res = match table.int_info(def.ty) {
                            Some((true, b)) => Some(b),
                            _ => None,
                        };
                        last_ty = Some((def.ty, res));
                        res
                    }
                }
            };
            has_signed |= bits.is_some();
            widths.push(bits);
        }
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
        if has_signed {
            sa.collect_facts(func, table, unsigned, excluded_asserts);
            sa.scope_facts(unsigned);
            sa.compute_intervals(func, table, unsigned);
            if sa.collect_loop_facts(func, table, unsigned) {
                sa.scope_facts(unsigned);
                sa.intervals.as_mut_slice().fill(None);
                sa.compute_intervals(func, table, unsigned);
            }
        }
        sa
    }

    pub(super) fn collect_facts(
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
                Some(OpKind::Const(ConstTree::Scalar { bits: raw, width })) => {
                    Some(SignedDomain::decode_scalar(*raw, width.bytes(), bits))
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
            if self.widths[*l] != Some(bits) || self.widths[*r] != Some(bits) {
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
            match normalize_cmp_binary(*op, positive) {
                Some(NormalizedCmp::Order { rel, swap: false }) => push(*l, rel, *r),
                Some(NormalizedCmp::Order { rel, swap: true }) => push(*r, rel, *l),
                Some(NormalizedCmp::Eq) => {
                    push(*l, Rel::Le, *r);
                    push(*r, Rel::Le, *l);
                }
                Some(NormalizedCmp::Ne) => {
                    if let Some(c) = const_val(*r) {
                        ne_facts.push(SNeFact { v: *l, c, site });
                    } else if let Some(c) = const_val(*l) {
                        ne_facts.push(SNeFact { v: *r, c, site });
                    }
                }
                None => {}
            }
        };

        for (block_id, block) in func.blocks.iter_enumerated() {
            for (index, op) in block.all_ops().enumerate() {
                if !excluded_asserts.is_empty()
                    && excluded_asserts.contains(&OpSite {
                        block: block_id,
                        index,
                    })
                {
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
            if !unsigned.doms.is_reachable(block_id) {
                continue;
            }
            // Admit both single-predecessor blocks and loop headers entered via a unique
            // non-backedge predecessor: every path from entry to `block_id` must traverse
            // `pred -> block_id`, and SSA operands of `scrut` are immutable across backedges.
            let mut non_back_pred: Option<RBlockId> = None;
            let mut multiple_entries = false;
            for &p in &unsigned.doms.preds[block_id] {
                if unsigned.doms.dominates(block_id, p) {
                    continue;
                }
                if non_back_pred.is_some() {
                    multiple_entries = true;
                    break;
                }
                non_back_pred = Some(p);
            }
            let (Some(pred), false) = (non_back_pred, multiple_entries) else {
                continue;
            };
            if !unsigned.doms.dominates(pred, block_id) {
                continue;
            }
            let RTerm::Switch {
                scrut,
                scrut_ty,
                cases,
                default,
            } = &func.blocks[pred].term
            else {
                continue;
            };
            let Some(only_edge) = single_switch_edge(cases, default, block_id) else {
                continue;
            };
            let site = Site::Edge {
                target: block_id,
                cond: *scrut,
            };
            if let Some(bits) = self.widths[*scrut] {
                if table.int_info(*scrut_ty) == Some((true, bits)) {
                    match only_edge {
                        Some(c) => {
                            let sval = sign_extend(mask_bits(c, bits), bits);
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
                        None => {
                            for case in cases {
                                let sval = sign_extend(mask_bits(case.value, bits), bits);
                                ne_facts.push(SNeFact {
                                    v: *scrut,
                                    c: sval,
                                    site,
                                });
                            }
                        }
                    }
                }
            }
            if !is_bool_ty(table, *scrut_ty) {
                continue;
            }
            let positive = match only_edge {
                Some(0) => false,
                Some(1) => true,
                None if cases.iter().all(|case| case.value == 0) => true,
                _ => continue,
            };
            normalize(*scrut, positive, site, &mut facts, &mut ne_facts);
        }

        self.facts = facts;
        self.ne_facts = ne_facts;
    }

    pub(super) fn scope_facts(&mut self, unsigned: &Analysis) {
        scope_fact_list(
            &unsigned.doms,
            &self.facts,
            &mut self.entry_facts,
            &mut self.block_assert_facts,
        );
        scope_fact_list(
            &unsigned.doms,
            &self.ne_facts,
            &mut self.entry_ne_facts,
            &mut self.block_assert_ne_facts,
        );
    }

    pub(super) fn active_facts_at<'a>(
        &'a self,
        block: RBlockId,
        op_index: usize,
        deleted: &BTreeSet<OpSite>,
    ) -> (Cow<'a, [usize]>, Cow<'a, [usize]>) {
        (
            active_fact_indices(
                &self.facts,
                &self.entry_facts[block],
                &self.block_assert_facts[block],
                op_index,
                deleted,
            ),
            active_fact_indices(
                &self.ne_facts,
                &self.entry_ne_facts[block],
                &self.block_assert_ne_facts[block],
                op_index,
                deleted,
            ),
        )
    }

    pub(super) fn interval_at(
        &self,
        unsigned: &Analysis,
        v: ValueId,
        block: RBlockId,
    ) -> Option<SIv> {
        interval_at_dom::<SignedDomain>(&self.intervals, unsigned, v, block)
    }

    pub(super) fn interval_under_in(
        &self,
        unsigned: &Analysis,
        v: ValueId,
        block: RBlockId,
        active: ActiveFacts<'_>,
    ) -> Option<SIv> {
        self.interval_under_in_depth(unsigned, v, block, active, 4)
    }

    fn interval_under_in_depth(
        &self,
        unsigned: &Analysis,
        v: ValueId,
        block: RBlockId,
        active: ActiveFacts<'_>,
        depth: u8,
    ) -> Option<SIv> {
        let mut iv = self.interval_at(unsigned, v, block)?;
        let canon = unsigned.canon(v);
        for &index in active.facts {
            let fact = &self.facts[index];
            if matches!(fact.x, SBound::Value(x) if unsigned.canon(x) == canon) {
                let bound_hi = match fact.y {
                    SBound::Value(y) => {
                        if depth >= 2 && unsigned.canon(y) != canon {
                            self.interval_under_in_depth(unsigned, y, block, active, depth - 2)
                                .map(SIv::hi)
                        } else {
                            self.interval_at(unsigned, y, block).map(SIv::hi)
                        }
                    }
                    SBound::Const(c) => Some(c),
                };
                if let Some(bound_hi) = bound_hi {
                    iv = SignedDomain::clamp_hi_rel(iv, fact.rel, bound_hi);
                }
            }
            if matches!(fact.y, SBound::Value(y) if unsigned.canon(y) == canon) {
                let bound_lo = match fact.x {
                    SBound::Value(x) => {
                        if depth >= 2 && unsigned.canon(x) != canon {
                            self.interval_under_in_depth(unsigned, x, block, active, depth - 2)
                                .map(SIv::lo)
                        } else {
                            self.interval_at(unsigned, x, block).map(SIv::lo)
                        }
                    }
                    SBound::Const(c) => Some(c),
                };
                if let Some(bound_lo) = bound_lo {
                    iv = SignedDomain::raise_lo_rel(iv, fact.rel, bound_lo);
                }
            }
        }
        Some(exclude_ne_endpoints::<SignedDomain>(
            iv,
            canon,
            &self.ne_facts,
            active.ne_facts,
            unsigned,
        ))
    }

    pub(super) fn interval_in(
        &self,
        unsigned: &Analysis,
        v: ValueId,
        block: RBlockId,
    ) -> Option<SIv> {
        self.interval_under_in(
            unsigned,
            v,
            block,
            ActiveFacts {
                facts: &self.entry_facts[block],
                ne_facts: &self.entry_ne_facts[block],
            },
        )
    }

    pub(super) fn interval_at_term(
        &self,
        unsigned: &Analysis,
        block: RBlockId,
        deleted: &BTreeSet<OpSite>,
        v: ValueId,
    ) -> Option<SIv> {
        let (facts, ne_facts) = self.active_facts_at(block, usize::MAX, deleted);
        self.interval_under_in(
            unsigned,
            v,
            block,
            ActiveFacts {
                facts: &facts,
                ne_facts: &ne_facts,
            },
        )
    }

    pub(super) fn compute_intervals(
        &mut self,
        func: &Func,
        table: &TypeTable,
        unsigned: &Analysis,
    ) {
        const WIDEN: usize = 3;
        const CAP: usize = 24;

        for &param in &func.blocks[RBlockId(0)].params {
            if let Some(bits) = self.widths[param] {
                let (smin, smax) = signed_bounds(bits);
                self.intervals[param] = Some(SIv::full(smin, smax));
            }
        }

        let (param_edges, _) = collect_param_edges(func, &unsigned.doms, &self.widths);
        if param_edges.is_empty() {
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
            return;
        }

        let mut src_needed: IndexVec<RBlockId, bool> =
            IndexVec::from_elem(false, func.blocks.len());
        for &(src, _, _) in &param_edges {
            src_needed[src] = true;
        }
        let term_facts =
            build_term_fact_table(&self.entry_facts, &self.block_assert_facts, &src_needed);
        let term_ne_facts = build_term_fact_table(
            &self.entry_ne_facts,
            &self.block_assert_ne_facts,
            &src_needed,
        );

        // Pre-transfer ops that depend only on entry params and constants so Round 0 parameter
        // joins immediately see constant/cast initializers.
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

        let mut pending_slots: Vec<Option<(SIv, i128, i128)>> = vec![None; func.values.len()];
        let mut pending_keys: Vec<ValueId> = Vec::new();
        let mut param_growths: Vec<u8> = vec![0; func.values.len()];
        let mut stable = false;
        for _round in 0..CAP {
            let mut changed = false;

            for &(block, param, arg) in &param_edges {
                let active = ActiveFacts {
                    facts: &term_facts[block],
                    ne_facts: &term_ne_facts[block],
                };
                let Some(contribution) = self.interval_under_in(unsigned, arg, block, active)
                else {
                    continue;
                };
                let bits = self.widths[param].expect("joined params are signed");
                let (smin, smax) = signed_bounds(bits);
                let is_backedge = unsigned.doms.dominates(unsigned.def_blocks[param], block);
                let mut edge_floor = if is_backedge { smin } else { contribution.lo() };
                let mut edge_cap = if is_backedge { smax } else { contribution.hi() };
                if is_backedge {
                    if let Some((base, k)) =
                        self.extract_signed_const_sub(func, table, unsigned, arg, bits)
                    {
                        if let Some(base_iv) = self.interval_under_in(unsigned, base, block, active)
                        {
                            if let Some(fl) = base_iv.lo().checked_sub(k).filter(|&v| v >= smin) {
                                edge_floor = edge_floor.max(fl);
                            }
                        }
                    }
                    if let Some((base, k)) =
                        self.extract_signed_const_add(func, table, unsigned, arg, bits)
                    {
                        if let Some(base_iv) = self.interval_under_in(unsigned, base, block, active)
                        {
                            if let Some(cp) = base_iv.hi().checked_add(k).filter(|&v| v <= smax) {
                                edge_cap = edge_cap.min(cp);
                            }
                        }
                    }
                }
                let slot = &mut pending_slots[param.0 as usize];
                match slot {
                    Some((iv, cap, floor)) => {
                        *iv = iv.join(contribution);
                        *cap = (*cap).max(edge_cap);
                        *floor = (*floor).min(edge_floor);
                    }
                    None => {
                        *slot = Some((contribution, edge_cap, edge_floor));
                        pending_keys.push(param);
                    }
                }
            }
            for param in pending_keys.drain(..) {
                let (joined, cap, floor) = pending_slots[param.0 as usize]
                    .take()
                    .expect("invariant: pending_keys tracks populated pending_slots");
                let slot = &mut self.intervals[param];
                let mut next = match *slot {
                    Some(old) => old.join(joined),
                    None => joined,
                };
                let grew_hi = slot.is_some_and(|old| old.hi() < next.hi());
                let grew_lo = slot.is_some_and(|old| next.lo() < old.lo());
                if grew_hi || grew_lo {
                    let count = &mut param_growths[param.0 as usize];
                    *count = count.saturating_add(1);
                    if usize::from(*count) >= WIDEN {
                        let bits = self.widths[param].expect("joined params are signed");
                        let (smin, smax) = signed_bounds(bits);
                        if grew_hi {
                            let target_hi = if usize::from(*count) == WIDEN && cap < smax {
                                cap.max(next.hi())
                            } else {
                                smax
                            };
                            next = next.widen_hi(target_hi);
                        }
                        if grew_lo {
                            let target_lo = if usize::from(*count) == WIDEN && floor > smin {
                                floor.min(next.lo())
                            } else {
                                smin
                            };
                            next = next.widen_lo(target_lo);
                        }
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

    pub(super) fn transfer(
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
            OpKind::Const(ConstTree::Scalar { bits: raw, width }) => Some(SIv::point(sign_extend(
                mask_bits(mask(*raw, width.bytes()), bits),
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
                    func,
                    table,
                    unsigned,
                    block,
                    BinTransfer {
                        op: *op,
                        l: *l,
                        r: *r,
                        bits,
                    },
                )
            }
            OpKind::Field {
                base,
                variant: None,
                field: 0,
            } => {
                if let Some(OpKind::Binary {
                    op: bin_op,
                    l,
                    r,
                    ty,
                }) = unsigned.def_kind(func, unsigned.canon(*base))
                {
                    if table.int_info(*ty) == Some((true, bits)) {
                        let mapped = match bin_op {
                            BinaryOp::AddWithOverflow => Some(BinaryOp::Add),
                            BinaryOp::SubWithOverflow => Some(BinaryOp::Sub),
                            BinaryOp::MulWithOverflow => Some(BinaryOp::Mul),
                            _ => None,
                        };
                        if let Some(mapped) = mapped {
                            return self.transfer_signed_binary(
                                func,
                                table,
                                unsigned,
                                block,
                                BinTransfer {
                                    op: mapped,
                                    l: *l,
                                    r: *r,
                                    bits,
                                },
                            );
                        }
                    }
                }
                top
            }
            _ => top,
        }
    }

    pub(super) fn transfer_signed_binary(
        &self,
        func: &Func,
        table: &TypeTable,
        unsigned: &Analysis,
        block: RBlockId,
        bin: BinTransfer,
    ) -> Option<SIv> {
        let (smin, smax) = signed_bounds(bin.bits);
        let top = Some(SIv::full(smin, smax));
        if bin.op == BinaryOp::BitAnd {
            return Some(bitand_signed_transfer(
                self.interval_in(unsigned, bin.l, block),
                self.interval_in(unsigned, bin.r, block),
                smin,
                smax,
            ));
        }
        if matches!(bin.op, BinaryOp::Shr | BinaryOp::ShrUnchecked) {
            if let Some(shift) = const_shift_amount(func, unsigned, bin.r, bin.bits) {
                let l_iv = self
                    .interval_in(unsigned, bin.l, block)
                    .unwrap_or_else(|| SIv::full(smin, smax));
                return SIv::try_new(l_iv.lo() >> shift, l_iv.hi() >> shift).or(top);
            }
            return top;
        }
        if matches!(bin.op, BinaryOp::Shl | BinaryOp::ShlUnchecked) {
            if let Some(shift) = const_shift_amount(func, unsigned, bin.r, bin.bits) {
                let l_iv = self.interval_in(unsigned, bin.l, block)?;
                if shift == 0 {
                    return Some(l_iv);
                }
                if l_iv.lo() >= 0 && l_iv.hi() <= (smax >> shift) {
                    return SIv::try_new(l_iv.lo() << shift, l_iv.hi() << shift).or(top);
                }
            }
            return top;
        }
        if self.width(bin.l).is_none() || self.width(bin.r).is_none() {
            return top;
        }
        let l_iv = self.interval_in(unsigned, bin.l, block)?;
        let r_iv = self.interval_in(unsigned, bin.r, block)?;
        if matches!(bin.op, BinaryOp::Sub | BinaryOp::SubUnchecked) {
            let entry = ActiveFacts {
                facts: &self.entry_facts[block],
                ne_facts: &self.entry_ne_facts[block],
            };
            let (l_base, l_off) =
                self.peel_signed_under(func, table, unsigned, block, bin.l, entry);
            let (r_base, r_off) =
                self.peel_signed_under(func, table, unsigned, block, bin.r, entry);
            if l_base == r_base {
                if let Some(pt) = l_off
                    .checked_sub(r_off)
                    .and_then(|d| SignedDomain::point_from_diff(d, bin.bits))
                {
                    return Some(pt);
                }
            }
            // Two's-complement wrapping cancellation: `((r + x) mod 2^W - r) mod 2^W == x`.
            let l_add = match unsigned.def_kind(func, unsigned.canon(bin.l)) {
                Some(OpKind::Binary {
                    op: BinaryOp::Add | BinaryOp::AddUnchecked,
                    l: al,
                    r: ar,
                    ty: aty,
                }) if table.int_info(*aty) == Some((true, bin.bits)) => Some((*al, *ar)),
                Some(OpKind::Field {
                    base,
                    variant: None,
                    field: 0,
                }) => match unsigned.def_kind(func, unsigned.canon(*base)) {
                    Some(OpKind::Binary {
                        op: BinaryOp::AddWithOverflow,
                        l: al,
                        r: ar,
                        ty: aty,
                    }) if table.int_info(*aty) == Some((true, bin.bits)) => Some((*al, *ar)),
                    _ => None,
                },
                _ => None,
            };
            if let Some((al, ar)) = l_add {
                let rc = unsigned.canon(bin.r);
                if unsigned.canon(al) == rc && self.width(ar) == Some(bin.bits) {
                    if let Some(ar_iv) = self.interval_in(unsigned, ar, block) {
                        return Some(ar_iv);
                    }
                }
                if unsigned.canon(ar) == rc && self.width(al) == Some(bin.bits) {
                    if let Some(al_iv) = self.interval_in(unsigned, al, block) {
                        return Some(al_iv);
                    }
                }
            }
        }
        Some(signed_binary_transfer(bin.op, l_iv, r_iv, smin, smax))
    }

    pub(super) fn peel_signed_under(
        &self,
        func: &Func,
        table: &TypeTable,
        unsigned: &Analysis,
        block: RBlockId,
        v: ValueId,
        active: ActiveFacts<'_>,
    ) -> (ValueId, i128) {
        peel_affine_under::<SignedDomain>(func, table, unsigned, block, v, |val| {
            self.interval_under_in(unsigned, val, block, active)
        })
    }

    pub(super) fn interval_comparison(
        &self,
        eval: Phase2Ctx<'_>,
        unsigned: &Analysis,
        site: OpSite,
        cmp: CmpQuery,
    ) -> Option<(bool, Option<ClosedWitness>)> {
        let (active_facts, active_ne) = self.active_facts_at(site.block, site.index, eval.deleted);
        let active = ActiveFacts {
            facts: &active_facts,
            ne_facts: &active_ne,
        };
        let l_iv = self.interval_under_in(unsigned, cmp.l, site.block, active)?;
        let r_iv = self.interval_under_in(unsigned, cmp.r, site.block, active)?;
        let env = DomainEnv::<SignedDomain, SFact> {
            unsigned,
            facts: &self.facts,
            ne_facts: &self.ne_facts,
            widths: &self.widths,
            active,
        };
        eval_domain_comparison(
            &env,
            cmp,
            CmpIntervals {
                orig_l: l_iv,
                orig_r: r_iv,
                l: l_iv,
                r: r_iv,
            },
            |v| self.peel_signed_under(eval.func, eval.table, unsigned, site.block, v, active),
            || None,
        )
    }

    fn signed_const_val(
        &self,
        func: &Func,
        unsigned: &Analysis,
        v: ValueId,
        bits: u32,
    ) -> Option<i128> {
        let cv = unsigned.canon(v);
        if self.widths[cv] != Some(bits) {
            return None;
        }
        match unsigned.def_kind(func, cv) {
            Some(OpKind::Const(ConstTree::Scalar { bits: raw, width })) => {
                Some(SignedDomain::decode_scalar(*raw, width.bytes(), bits))
            }
            _ => None,
        }
    }

    /// Extracts `(base, k)` with `k >= 1` when `v` is a signed `base - k` (`Sub`, `SubUnchecked`,
    /// or `SubWithOverflow.0`) of width `bits`.
    fn extract_signed_const_sub(
        &self,
        func: &Func,
        table: &TypeTable,
        unsigned: &Analysis,
        v: ValueId,
        bits: u32,
    ) -> Option<(ValueId, i128)> {
        let cv = unsigned.canon(v);
        let (l, r) = match unsigned.def_kind(func, cv)? {
            OpKind::Binary {
                op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                l,
                r,
                ty,
            } if table.int_info(*ty) == Some((true, bits)) => (*l, *r),
            OpKind::Field {
                base,
                variant: None,
                field: 0,
            } => match unsigned.def_kind(func, unsigned.canon(*base))? {
                OpKind::Binary {
                    op: BinaryOp::SubWithOverflow,
                    l,
                    r,
                    ty,
                } if table.int_info(*ty) == Some((true, bits)) => (*l, *r),
                _ => return None,
            },
            _ => return None,
        };
        let k = self.signed_const_val(func, unsigned, r, bits)?;
        (k >= 1).then_some((l, k))
    }

    /// Extracts `(base, k)` with `k >= 1` when `v` is a signed `base + k` (`Add`, `AddUnchecked`,
    /// or `AddWithOverflow.0`) of width `bits`.
    fn extract_signed_const_add(
        &self,
        func: &Func,
        table: &TypeTable,
        unsigned: &Analysis,
        v: ValueId,
        bits: u32,
    ) -> Option<(ValueId, i128)> {
        let cv = unsigned.canon(v);
        let (l, r) = match unsigned.def_kind(func, cv)? {
            OpKind::Binary {
                op: BinaryOp::Add | BinaryOp::AddUnchecked,
                l,
                r,
                ty,
            } if table.int_info(*ty) == Some((true, bits)) => (*l, *r),
            OpKind::Field {
                base,
                variant: None,
                field: 0,
            } => match unsigned.def_kind(func, unsigned.canon(*base))? {
                OpKind::Binary {
                    op: BinaryOp::AddWithOverflow,
                    l,
                    r,
                    ty,
                } if table.int_info(*ty) == Some((true, bits)) => (*l, *r),
                _ => return None,
            },
            _ => return None,
        };
        if let Some(k) = self.signed_const_val(func, unsigned, r, bits) {
            return (k >= 1).then_some((l, k));
        }
        if let Some(k) = self.signed_const_val(func, unsigned, l, bits) {
            return (k >= 1).then_some((r, k));
        }
        None
    }

    /// Derives inductive relational bounds for signed monotone loop parameters:
    /// - Downward non-underflowing loops (`p' = p - k` with `k >= 1` and `p >= smin + k` at each
    ///   backedge): `p <= init` and any dominating entry upper bound `init </<= cap` persist at
    ///   `header` (and when `floor <= init` and `k == 1` with `floor < p` at each backedge,
    ///   `floor <= p` persists at `header`).
    /// - Upward non-overflowing loops (`p' = p + k` with `k >= 1` and `p <= smax - k` at each
    ///   backedge): `init <= p` and any dominating entry lower bound `floor </<= init` persist at
    ///   `header` (and when `init <= cap` and `k == 1` with `p < cap` at each backedge,
    ///   `p <= cap` persists at `header`).
    #[expect(
        clippy::too_many_lines,
        reason = "symmetric downward and upward monotone signed loop relational fact collector"
    )]
    fn collect_loop_facts(&mut self, func: &Func, table: &TypeTable, unsigned: &Analysis) -> bool {
        if func.blocks.len() <= 1 {
            return false;
        }
        let mut pred_needed: Option<IndexVec<RBlockId, bool>> = None;
        for &header in &unsigned.doms.rpo {
            if header.0 == 0 || unsigned.doms.preds[header].len() < 2 {
                continue;
            }
            if func.blocks[header]
                .params
                .iter()
                .any(|&p| self.widths[p].is_some())
                && unsigned.doms.preds[header]
                    .iter()
                    .any(|&p| unsigned.doms.dominates(header, p))
            {
                let needed = pred_needed
                    .get_or_insert_with(|| IndexVec::from_elem(false, func.blocks.len()));
                for &p in &unsigned.doms.preds[header] {
                    needed[p] = true;
                }
            }
        }
        let Some(pred_needed) = pred_needed else {
            return false;
        };
        let incoming = Cfg::incoming_edges(func);
        let term_facts: IndexVec<RBlockId, Vec<usize>> =
            IndexVec::from_fn(func.blocks.len(), |b| {
                if pred_needed[b] {
                    term_fact_indices(&self.entry_facts[b], &self.block_assert_facts[b])
                } else {
                    Vec::new()
                }
            });
        let term_ne_facts: IndexVec<RBlockId, Vec<usize>> =
            IndexVec::from_fn(func.blocks.len(), |b| {
                if pred_needed[b] {
                    term_fact_indices(&self.entry_ne_facts[b], &self.block_assert_ne_facts[b])
                } else {
                    Vec::new()
                }
            });

        let mut added: Vec<SFact> = Vec::new();
        for &header in &unsigned.doms.rpo {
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
                let (smin, smax) = signed_bounds(bits);
                let param_c = unsigned.canon(param);
                let mut entry_args: Vec<(RBlockId, ValueId)> = Vec::new();
                let mut back_edges: Vec<(RBlockId, ValueId)> = Vec::new();
                let mut valid = true;
                for (pred, args) in &incoming[h] {
                    let Some(&arg) = args.get(pos) else {
                        valid = false;
                        break;
                    };
                    if unsigned.doms.dominates(header, *pred) {
                        back_edges.push((*pred, arg));
                    } else {
                        entry_args.push((*pred, arg));
                    }
                }
                if !valid || entry_args.is_empty() || back_edges.is_empty() {
                    continue;
                }
                let site = Site::Edge {
                    target: header,
                    cond: param,
                };
                let (first_pred, first_arg) = entry_args[0];
                let first_c = unsigned.canon(first_arg);
                let same_entry = entry_args
                    .iter()
                    .all(|&(_, ea)| unsigned.canon(ea) == first_c);

                let bound_doms_header = |b: SBound| match b {
                    SBound::Const(_) => true,
                    SBound::Value(v) => {
                        self.widths[v] == Some(bits)
                            && unsigned.doms.dominates(unsigned.def_blocks[v], header)
                    }
                };
                let bound_eq = |a: SBound, b: SBound| match (a, b) {
                    (SBound::Const(x), SBound::Const(y)) => x == y,
                    (SBound::Value(x), SBound::Value(y)) => unsigned.canon(x) == unsigned.canon(y),
                    _ => false,
                };

                // Check downward monotonicity across all backedges: `arg == param` or
                // `arg == param - k` (`k >= 1`) with `param >= smin + k` at the backedge.
                let mut all_down = true;
                let mut all_down_unit = true;
                for &(pred, arg) in &back_edges {
                    if unsigned.canon(arg) == param_c {
                        continue;
                    }
                    let Some((base, k)) =
                        self.extract_signed_const_sub(func, table, unsigned, arg, bits)
                    else {
                        all_down = false;
                        break;
                    };
                    if unsigned.canon(base) != param_c {
                        all_down = false;
                        break;
                    }
                    let active = ActiveFacts {
                        facts: &term_facts[pred],
                        ne_facts: &term_ne_facts[pred],
                    };
                    let no_underflow = self
                        .interval_under_in(unsigned, base, pred, active)
                        .is_some_and(|iv| smin.checked_add(k).is_some_and(|need| iv.lo() >= need));
                    if !no_underflow {
                        all_down = false;
                        break;
                    }
                    if k != 1 {
                        all_down_unit = false;
                    }
                }
                if all_down {
                    if same_entry
                        && unsigned
                            .doms
                            .dominates(unsigned.def_blocks[first_arg], header)
                    {
                        added.push(SFact {
                            x: SBound::Value(param),
                            rel: Rel::Le,
                            y: SBound::Value(first_arg),
                            site,
                        });
                    }
                    // Inherit dominating upper bounds `entry_arg </<= cap` holding on all entry edges.
                    for &fi in &term_facts[first_pred] {
                        let f = &self.facts[fi];
                        if !matches!(f.x, SBound::Value(x) if unsigned.canon(x) == first_c)
                            || !bound_doms_header(f.y)
                        {
                            continue;
                        }
                        let strict = f.rel == Rel::Lt;
                        let all_match = entry_args.iter().skip(1).all(|&(ep, ea)| {
                            let eac = unsigned.canon(ea);
                            eac == first_c
                                || term_facts[ep].iter().any(|&efi| {
                                    let ef = &self.facts[efi];
                                    matches!(ef.x, SBound::Value(x) if unsigned.canon(x) == eac)
                                        && bound_eq(ef.y, f.y)
                                        && (!strict || ef.rel == Rel::Lt)
                                })
                        });
                        if all_match {
                            added.push(SFact {
                                x: SBound::Value(param),
                                rel: f.rel,
                                y: f.y,
                                site,
                            });
                        }
                    }
                    // Preserve dominating lower bound `floor <= param` when `floor <= entry_arg`
                    // on all entry edges and every decrement backedge has `k == 1` & `floor < param`.
                    if all_down_unit {
                        for &fi in &term_facts[first_pred] {
                            let f = &self.facts[fi];
                            if !matches!(f.y, SBound::Value(y) if unsigned.canon(y) == first_c)
                                || !bound_doms_header(f.x)
                            {
                                continue;
                            }
                            let entries_ok = entry_args.iter().skip(1).all(|&(ep, ea)| {
                                let eac = unsigned.canon(ea);
                                eac == first_c
                                    || term_facts[ep].iter().any(|&efi| {
                                        let ef = &self.facts[efi];
                                        bound_eq(ef.x, f.x)
                                            && matches!(ef.y, SBound::Value(y) if unsigned.canon(y) == eac)
                                    })
                            });
                            if !entries_ok {
                                continue;
                            }
                            let backs_ok = back_edges.iter().all(|&(bp, ba)| {
                                unsigned.canon(ba) == param_c
                                    || term_facts[bp].iter().any(|&bfi| {
                                        let bf = &self.facts[bfi];
                                        bf.rel == Rel::Lt
                                            && bound_eq(bf.x, f.x)
                                            && matches!(bf.y, SBound::Value(y) if unsigned.canon(y) == param_c)
                                    })
                            });
                            if backs_ok {
                                added.push(SFact {
                                    x: f.x,
                                    rel: Rel::Le,
                                    y: SBound::Value(param),
                                    site,
                                });
                            }
                        }
                    }
                }

                // Check upward monotonicity across all backedges: `arg == param` or
                // `arg == param + k` (`k >= 1`) with `param <= smax - k` at the backedge.
                let mut all_up = true;
                let mut all_up_unit = true;
                for &(pred, arg) in &back_edges {
                    if unsigned.canon(arg) == param_c {
                        continue;
                    }
                    let Some((base, k)) =
                        self.extract_signed_const_add(func, table, unsigned, arg, bits)
                    else {
                        all_up = false;
                        break;
                    };
                    if unsigned.canon(base) != param_c {
                        all_up = false;
                        break;
                    }
                    let active = ActiveFacts {
                        facts: &term_facts[pred],
                        ne_facts: &term_ne_facts[pred],
                    };
                    let no_overflow = self
                        .interval_under_in(unsigned, base, pred, active)
                        .is_some_and(|iv| smax.checked_sub(k).is_some_and(|lim| iv.hi() <= lim));
                    if !no_overflow {
                        all_up = false;
                        break;
                    }
                    if k != 1 {
                        all_up_unit = false;
                    }
                }
                if all_up {
                    if same_entry
                        && unsigned
                            .doms
                            .dominates(unsigned.def_blocks[first_arg], header)
                    {
                        added.push(SFact {
                            x: SBound::Value(first_arg),
                            rel: Rel::Le,
                            y: SBound::Value(param),
                            site,
                        });
                    }
                    // Inherit dominating lower bounds `floor </<= entry_arg` holding on all entry edges.
                    for &fi in &term_facts[first_pred] {
                        let f = &self.facts[fi];
                        if !matches!(f.y, SBound::Value(y) if unsigned.canon(y) == first_c)
                            || !bound_doms_header(f.x)
                        {
                            continue;
                        }
                        let strict = f.rel == Rel::Lt;
                        let all_match = entry_args.iter().skip(1).all(|&(ep, ea)| {
                            let eac = unsigned.canon(ea);
                            eac == first_c || term_facts[ep].iter().any(|&efi| {
                                let ef = &self.facts[efi];
                                bound_eq(ef.x, f.x)
                                    && matches!(ef.y, SBound::Value(y) if unsigned.canon(y) == eac)
                                    && (!strict || ef.rel == Rel::Lt)
                            })
                        });
                        if all_match {
                            added.push(SFact {
                                x: f.x,
                                rel: f.rel,
                                y: SBound::Value(param),
                                site,
                            });
                        }
                    }
                    // Preserve dominating upper bound `param <= cap` when `entry_arg <= cap` on
                    // all entry edges and every increment backedge has `k == 1` & `param < cap`.
                    if all_up_unit {
                        for &fi in &term_facts[first_pred] {
                            let f = &self.facts[fi];
                            if !matches!(f.x, SBound::Value(x) if unsigned.canon(x) == first_c)
                                || !bound_doms_header(f.y)
                            {
                                continue;
                            }
                            let entries_ok = entry_args.iter().skip(1).all(|&(ep, ea)| {
                                let eac = unsigned.canon(ea);
                                eac == first_c
                                    || term_facts[ep].iter().any(|&efi| {
                                        let ef = &self.facts[efi];
                                        matches!(ef.x, SBound::Value(x) if unsigned.canon(x) == eac)
                                            && bound_eq(ef.y, f.y)
                                    })
                            });
                            if !entries_ok {
                                continue;
                            }
                            let backs_ok = back_edges.iter().all(|&(bp, ba)| {
                                unsigned.canon(ba) == param_c
                                    || term_facts[bp].iter().any(|&bfi| {
                                        let bf = &self.facts[bfi];
                                        bf.rel == Rel::Lt
                                            && matches!(bf.x, SBound::Value(x) if unsigned.canon(x) == param_c)
                                            && bound_eq(bf.y, f.y)
                                    })
                            });
                            if backs_ok {
                                added.push(SFact {
                                    x: SBound::Value(param),
                                    rel: Rel::Le,
                                    y: f.y,
                                    site,
                                });
                            }
                        }
                    }
                }
            }
        }
        if added.is_empty() {
            return false;
        }
        self.facts.extend(added);
        true
    }

    /// Returns `true` when a signed `AddWithOverflow` / `SubWithOverflow` / `MulWithOverflow`
    /// cannot overflow or underflow under the proven signed intervals and active facts at `site`
    /// (for example, `a < b` guarantees `b - 1` cannot underflow and `a + 1` cannot overflow).
    #[expect(
        clippy::too_many_arguments,
        reason = "signed overflow checker receiving analysis context, site, op, operands, and bit width"
    )]
    pub(super) fn overflow_flag_is_false(
        &self,
        eval: Phase2Ctx<'_>,
        unsigned: &Analysis,
        site: OpSite,
        op: BinaryOp,
        l: ValueId,
        r: ValueId,
        bits: u32,
    ) -> bool {
        if self.widths[l] != Some(bits) || self.widths[r] != Some(bits) {
            return false;
        }
        let (active_facts, active_ne) = self.active_facts_at(site.block, site.index, eval.deleted);
        let active = ActiveFacts {
            facts: &active_facts,
            ne_facts: &active_ne,
        };
        let Some(l_iv) = self.interval_under_in(unsigned, l, site.block, active) else {
            return false;
        };
        let Some(r_iv) = self.interval_under_in(unsigned, r, site.block, active) else {
            return false;
        };
        let (smin, smax) = signed_bounds(bits);
        let fits = |lo: i128, hi: i128| lo >= smin && hi <= smax;
        match op {
            BinaryOp::AddWithOverflow => {
                matches!(
                    (l_iv.lo().checked_add(r_iv.lo()), l_iv.hi().checked_add(r_iv.hi())),
                    (Some(lo), Some(hi)) if fits(lo, hi)
                )
            }
            BinaryOp::SubWithOverflow => {
                matches!(
                    (l_iv.lo().checked_sub(r_iv.hi()), l_iv.hi().checked_sub(r_iv.lo())),
                    (Some(lo), Some(hi)) if fits(lo, hi)
                )
            }
            BinaryOp::MulWithOverflow => {
                let (Some(p0), Some(p1), Some(p2), Some(p3)) = (
                    l_iv.lo().checked_mul(r_iv.lo()),
                    l_iv.lo().checked_mul(r_iv.hi()),
                    l_iv.hi().checked_mul(r_iv.lo()),
                    l_iv.hi().checked_mul(r_iv.hi()),
                ) else {
                    return false;
                };
                let lo = p0.min(p1).min(p2).min(p3);
                let hi = p0.max(p1).max(p2).max(p3);
                fits(lo, hi)
            }
            _ => false,
        }
    }

    fn peel_signed_to_unsigned(
        &self,
        func: &Func,
        table: &TypeTable,
        unsigned: &Analysis,
        block: RBlockId,
        v: ValueId,
        u_bits: u32,
    ) -> Option<(ValueId, u32)> {
        let mut cur = v;
        for _ in 0..8 {
            if unsigned.defs[cur].is_none() {
                let c = unsigned.canon(cur);
                if c != cur && unsigned.doms.dominates(unsigned.def_blocks[c], block) {
                    cur = c;
                }
            }
            match unsigned.def_kind(func, cur)? {
                OpKind::Copy(src) | OpKind::Move(src) => cur = *src,
                OpKind::Cast {
                    kind: CastKind::IntToInt | CastKind::Transmute | CastKind::Subtype,
                    v: src,
                    from,
                    to,
                } if table.int_info(*from) == Some((false, u_bits))
                    && table.int_info(*to) == Some((false, u_bits)) =>
                {
                    cur = *src;
                }
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v: src,
                    from,
                    to,
                } => {
                    let (Some((true, s_bits)), Some((false, to_bits))) =
                        (table.int_info(*from), table.int_info(*to))
                    else {
                        return None;
                    };
                    if to_bits == u_bits && self.widths[*src] == Some(s_bits) {
                        return Some((*src, s_bits));
                    }
                    return None;
                }
                _ => return None,
            }
        }
        None
    }

    fn is_unsigned_to_signed_cast_of(
        &self,
        eval: Phase2Ctx<'_>,
        unsigned: &Analysis,
        block: RBlockId,
        sv: ValueId,
        target_u: ValueId,
        widths: (u32, u32),
    ) -> bool {
        let (u_bits, s_bits) = widths;
        if self.widths[sv] != Some(s_bits) {
            return false;
        }
        let target_c = unsigned.canon(target_u);
        let mut cur = sv;
        for _ in 0..8 {
            if unsigned.defs[cur].is_none() {
                let c = unsigned.canon(cur);
                if c != cur && unsigned.doms.dominates(unsigned.def_blocks[c], block) {
                    cur = c;
                }
            }
            match unsigned.def_kind(eval.func, cur) {
                Some(OpKind::Copy(src) | OpKind::Move(src)) => cur = *src,
                Some(OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v: src,
                    from,
                    to,
                }) => {
                    return eval.table.int_info(*from) == Some((false, u_bits))
                        && eval.table.int_info(*to) == Some((true, s_bits))
                        && unsigned.canon(*src) == target_c;
                }
                _ => return false,
            }
        }
        false
    }

    /// Evaluates an unsigned comparison `cmp.l cmp.op cmp.r` via proven non-negative signed
    /// source casts (e.g. `(j as usize) < slice.len()` where signed loop facts prove
    /// `0 <= j < (slice.len() as isize)`).
    pub(super) fn unsigned_cast_comparison(
        &self,
        eval: Phase2Ctx<'_>,
        unsigned: &Analysis,
        site: OpSite,
        u_active: ActiveFacts<'_>,
        cmp: CmpQuery,
    ) -> Option<bool> {
        self.unsigned_cast_comparison_dir(eval, unsigned, site, u_active, cmp)
            .or_else(|| {
                self.unsigned_cast_comparison_dir(
                    eval,
                    unsigned,
                    site,
                    u_active,
                    CmpQuery {
                        op: flip_cmp(cmp.op),
                        l: cmp.r,
                        r: cmp.l,
                        ..cmp
                    },
                )
            })
    }

    fn unsigned_cast_comparison_dir(
        &self,
        eval: Phase2Ctx<'_>,
        unsigned: &Analysis,
        site: OpSite,
        u_active: ActiveFacts<'_>,
        cmp: CmpQuery,
    ) -> Option<bool> {
        let (l_s, s_bits) = self.peel_signed_to_unsigned(
            eval.func, eval.table, unsigned, site.block, cmp.l, cmp.bits,
        )?;
        let (s_facts, s_ne) = self.active_facts_at(site.block, site.index, eval.deleted);
        let s_active = ActiveFacts {
            facts: &s_facts,
            ne_facts: &s_ne,
        };
        let l_s_iv = self.interval_under_in(unsigned, l_s, site.block, s_active)?;
        let u_max = width_max(cmp.bits);
        // Require `0 <= l_s <= u_max` so `cmp.l == l_s` as exact mathematical integers.
        if l_s_iv.lo() < 0 || (l_s_iv.hi() as u128) > u_max {
            return None;
        }
        let s_ty = eval.func.values[l_s].ty;

        // Case A: both sides cast from non-negative signed values of the same width.
        if let Some((r_s, r_s_bits)) = self
            .peel_signed_to_unsigned(eval.func, eval.table, unsigned, site.block, cmp.r, cmp.bits)
        {
            if r_s_bits == s_bits {
                if let Some(r_s_iv) = self.interval_under_in(unsigned, r_s, site.block, s_active) {
                    if r_s_iv.lo() >= 0 && (r_s_iv.hi() as u128) <= u_max {
                        if let Some((res, _)) = self.interval_comparison(
                            eval,
                            unsigned,
                            site,
                            CmpQuery {
                                op: cmp.op,
                                l: l_s,
                                r: r_s,
                                ty: s_ty,
                                bits: s_bits,
                            },
                        ) {
                            return Some(res);
                        }
                    }
                }
            }
        }

        // Case B: `cmp.r` has a non-truncating unsigned->signed cast `r_s = cmp.r as iS`
        // referenced in active signed facts, and `cmp.r == r_s` holds on every reachable path.
        if s_bits < cmp.bits {
            return None;
        }
        let (_, smax) = signed_bounds(s_bits);
        let r_u_fits_signed = s_bits > cmp.bits
            || unsigned
                .interval_under_in(cmp.r, site.block, u_active.facts, u_active.ne_facts)
                .is_some_and(|uiv| uiv.hi() <= smax as u128);
        for &fi in s_active.facts {
            let fact = &self.facts[fi];
            for bound in [fact.x, fact.y] {
                let SBound::Value(r_s) = bound else {
                    continue;
                };
                if !self.is_unsigned_to_signed_cast_of(
                    eval,
                    unsigned,
                    site.block,
                    r_s,
                    cmp.r,
                    (cmp.bits, s_bits),
                ) {
                    continue;
                }
                let Some(r_s_iv) = self.interval_under_in(unsigned, r_s, site.block, s_active)
                else {
                    continue;
                };
                // `r_s == cmp.r` holds whenever `cmp.r <= smax`, `r_s >= 0`, or `0 <= l_s <= r_s`
                // (since `l_s >= 0` and `l_s <= r_s` force `r_s >= 0` on every reachable path).
                let r_exact = r_u_fits_signed
                    || r_s_iv.lo() >= 0
                    || self
                        .interval_comparison(
                            eval,
                            unsigned,
                            site,
                            CmpQuery {
                                op: CmpOp::Le,
                                l: l_s,
                                r: r_s,
                                ty: s_ty,
                                bits: s_bits,
                            },
                        )
                        .is_some_and(|(ok, _)| ok);
                if !r_exact {
                    continue;
                }
                if let Some((res, _)) = self.interval_comparison(
                    eval,
                    unsigned,
                    site,
                    CmpQuery {
                        op: cmp.op,
                        l: l_s,
                        r: r_s,
                        ty: s_ty,
                        bits: s_bits,
                    },
                ) {
                    return Some(res);
                }
            }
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
