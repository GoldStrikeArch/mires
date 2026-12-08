//! Signed interval and comparison-fact analysis ([`SignedAnalysis`]) for folding signed branches.

use std::collections::{BTreeMap, BTreeSet};

use rcgjs_object::index_vec::IndexVec;

use crate::jir::repr::{Func, OpKind, RBlockId, RTerm, ValueId};
use crate::jir::semantic::{BinaryOp, CastKind, ConstTree, TypeId};
use crate::jir::TypeTable;

use super::super::cfg::{mask, mask_bits, sign_extend};
use super::super::witness::{CmpOp, IntBytes, ScalarBits, Witness};
use super::iv::{eval_cmp_ord, eval_interval_cmp, signed_bounds, SIv};
use super::{is_bool_ty, Analysis, OpSite, Rel, Site};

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
    pub(super) fn of(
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

    pub(super) fn scope_facts(&mut self, unsigned: &Analysis) {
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

    pub(super) fn active_facts_at(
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

    pub(super) fn interval_at(
        &self,
        unsigned: &Analysis,
        v: ValueId,
        block: RBlockId,
    ) -> Option<SIv> {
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

    pub(super) fn interval_under_in(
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
            &self.entry_facts[block],
            &self.entry_ne_facts[block],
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
        self.interval_under_in(unsigned, v, block, &facts, &ne_facts)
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
    pub(super) fn transfer_signed_binary(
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
    pub(super) fn peel_signed_under(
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
    pub(super) fn interval_comparison(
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
