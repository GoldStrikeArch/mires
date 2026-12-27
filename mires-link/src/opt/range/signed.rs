//! Signed interval and comparison-fact analysis ([`SignedAnalysis`]) for folding signed branches.

use std::borrow::Cow;
use std::collections::BTreeSet;

use mires_object::index_vec::IndexVec;

use crate::jir::repr::{Func, OpKind, RBlockId, RTerm, ValueId};
use crate::jir::semantic::{BinaryOp, CastKind, ConstTree, TypeId};
use crate::jir::TypeTable;

use super::super::cfg::{mask, mask_bits, sign_extend};
use super::super::witness::ClosedWitness;
use super::domain::{
    active_fact_indices, build_term_fact_table, collect_param_edges, const_shift_amount,
    eval_domain_comparison, exclude_ne_endpoints, interval_at_dom, normalize_cmp_binary,
    peel_affine_under, scope_fact_list, single_switch_edge, ActiveFacts, Bound, CmpIntervals,
    CmpQuery, DomainEnv, HasSite, IntDomain, NeFactEntry, NormalizedCmp, OrderFactView,
    SignedDomain,
};
use super::intervals::{BinTransfer, Phase2Ctx};
use super::iv::{signed_bounds, SIv};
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
            let [pred] = unsigned.doms.preds[block_id].as_slice() else {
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
        let mut iv = self.interval_at(unsigned, v, block)?;
        let canon = unsigned.canon(v);
        for &index in active.facts {
            let fact = &self.facts[index];
            if matches!(fact.x, SBound::Value(x) if unsigned.canon(x) == canon) {
                let bound_hi = match fact.y {
                    SBound::Value(y) => self.interval_at(unsigned, y, block).map(SIv::hi),
                    SBound::Const(c) => Some(c),
                };
                if let Some(bound_hi) = bound_hi {
                    iv = SignedDomain::clamp_hi_rel(iv, fact.rel, bound_hi);
                }
            }
            if matches!(fact.y, SBound::Value(y) if unsigned.canon(y) == canon) {
                let bound_lo = match fact.x {
                    SBound::Value(x) => self.interval_at(unsigned, x, block).map(SIv::lo),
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

        let mut pending_slots: Vec<Option<SIv>> = vec![None; func.values.len()];
        let mut pending_keys: Vec<ValueId> = Vec::new();
        let mut stable = false;
        for round in 0..CAP {
            let mut changed = false;

            for &(block, param, arg) in &param_edges {
                let Some(contribution) = self.interval_under_in(
                    unsigned,
                    arg,
                    block,
                    ActiveFacts {
                        facts: &term_facts[block],
                        ne_facts: &term_ne_facts[block],
                    },
                ) else {
                    continue;
                };
                let slot = &mut pending_slots[param.0 as usize];
                match slot {
                    Some(iv) => *iv = iv.join(contribution),
                    None => {
                        *slot = Some(contribution);
                        pending_keys.push(param);
                    }
                }
            }
            for param in pending_keys.drain(..) {
                let joined = pending_slots[param.0 as usize]
                    .take()
                    .expect("invariant: pending_keys tracks populated pending_slots");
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
