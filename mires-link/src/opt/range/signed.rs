//! Signed interval and comparison-fact analysis ([`SignedAnalysis`]) for folding signed branches.

use std::borrow::Cow;
use std::collections::BTreeSet;

use mires_object::index_vec::IndexVec;

use crate::jir::repr::{Func, OpKind, RBlockId, RTerm, ValueId};
use crate::jir::semantic::{BinaryOp, CastKind, ConstTree, TypeId};
use crate::jir::TypeTable;

use super::super::cfg::{mask, mask_bits, sign_extend};
use super::super::witness::{ClosedWitness, CmpOp, IntBytes, ScalarBits};
use super::intervals::{eval_relational_delta, PairRelations};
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
            let mut single: Option<Option<u128>> = None;
            let mut many = false;
            for case in cases {
                if case.target.block == block_id {
                    if single.is_some() {
                        many = true;
                        break;
                    }
                    single = Some(Some(case.value));
                }
            }
            if !many && default.block == block_id {
                if single.is_some() {
                    many = true;
                } else {
                    single = Some(None);
                }
            }
            let Some(only_edge) = (!many).then_some(single).flatten() else {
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
        let has_facts = !self.facts.is_empty();
        let has_ne_facts = !self.ne_facts.is_empty();
        if !has_facts && !has_ne_facts {
            return;
        }
        let n_blocks = self.entry_facts.len();
        let by_edge = if has_facts {
            let mut map: IndexVec<RBlockId, Vec<usize>> = IndexVec::from_elem(Vec::new(), n_blocks);
            for (i, fact) in self.facts.iter().enumerate() {
                match fact.site {
                    Site::Edge { target, .. } => map[target].push(i),
                    Site::Assert { block, .. } => self.block_assert_facts[block].push(i),
                }
            }
            Some(map)
        } else {
            None
        };
        let ne_by_edge = if has_ne_facts {
            let mut map: IndexVec<RBlockId, Vec<usize>> = IndexVec::from_elem(Vec::new(), n_blocks);
            for (i, fact) in self.ne_facts.iter().enumerate() {
                match fact.site {
                    Site::Edge { target, .. } => map[target].push(i),
                    Site::Assert { block, .. } => self.block_assert_ne_facts[block].push(i),
                }
            }
            Some(map)
        } else {
            None
        };
        for &block in &unsigned.doms.rpo {
            let idom = unsigned.doms.idom[block].filter(|&i| i != block);
            if let Some(ref by_edge) = by_edge {
                let edges = &by_edge[block];
                let mut list = match idom {
                    Some(idom) => {
                        let mut inherited = Vec::with_capacity(
                            self.entry_facts[idom].len()
                                + self.block_assert_facts[idom].len()
                                + edges.len(),
                        );
                        inherited.extend_from_slice(&self.entry_facts[idom]);
                        inherited.extend_from_slice(&self.block_assert_facts[idom]);
                        inherited
                    }
                    None => Vec::with_capacity(edges.len()),
                };
                list.extend_from_slice(edges);
                self.entry_facts[block] = list;
            }
            if let Some(ref ne_by_edge) = ne_by_edge {
                let edges = &ne_by_edge[block];
                let mut ne_list = match idom {
                    Some(idom) => {
                        let mut inherited = Vec::with_capacity(
                            self.entry_ne_facts[idom].len()
                                + self.block_assert_ne_facts[idom].len()
                                + edges.len(),
                        );
                        inherited.extend_from_slice(&self.entry_ne_facts[idom]);
                        inherited.extend_from_slice(&self.block_assert_ne_facts[idom]);
                        inherited
                    }
                    None => Vec::with_capacity(edges.len()),
                };
                ne_list.extend_from_slice(edges);
                self.entry_ne_facts[block] = ne_list;
            }
        }
    }

    pub(super) fn active_facts_at<'a>(
        &'a self,
        block: RBlockId,
        op_index: usize,
        deleted: &BTreeSet<OpSite>,
    ) -> (Cow<'a, [usize]>, Cow<'a, [usize]>) {
        let no_deleted = deleted.is_empty();
        let entry = &self.entry_facts[block];
        let local = &self.block_assert_facts[block];
        let has_local = local.iter().any(|&i| {
            matches!(
                self.facts[i].site,
                Site::Assert { block: fb, index: fi, .. }
                    if fi < op_index && (no_deleted || !deleted.contains(&OpSite { block: fb, index: fi }))
            )
        });
        let active_facts = if no_deleted && !has_local {
            Cow::Borrowed(entry.as_slice())
        } else {
            let mut out = Vec::with_capacity(entry.len() + usize::from(has_local) * local.len());
            if no_deleted {
                out.extend_from_slice(entry);
            } else {
                for &i in entry {
                    let keep = match self.facts[i].site {
                        Site::Assert {
                            block: fb,
                            index: fi,
                            ..
                        } => !deleted.contains(&OpSite {
                            block: fb,
                            index: fi,
                        }),
                        Site::Edge { .. } => true,
                    };
                    if keep {
                        out.push(i);
                    }
                }
            }
            if has_local {
                for &i in local {
                    if matches!(
                        self.facts[i].site,
                        Site::Assert { block: fb, index: fi, .. }
                            if fi < op_index && (no_deleted || !deleted.contains(&OpSite { block: fb, index: fi }))
                    ) {
                        out.push(i);
                    }
                }
            }
            Cow::Owned(out)
        };

        let entry_ne = &self.entry_ne_facts[block];
        let local_ne = &self.block_assert_ne_facts[block];
        let has_local_ne = local_ne.iter().any(|&i| {
            matches!(
                self.ne_facts[i].site,
                Site::Assert { block: fb, index: fi, .. }
                    if fi < op_index && (no_deleted || !deleted.contains(&OpSite { block: fb, index: fi }))
            )
        });
        let active_ne = if no_deleted && !has_local_ne {
            Cow::Borrowed(entry_ne.as_slice())
        } else {
            let mut out =
                Vec::with_capacity(entry_ne.len() + usize::from(has_local_ne) * local_ne.len());
            if no_deleted {
                out.extend_from_slice(entry_ne);
            } else {
                for &i in entry_ne {
                    let keep = match self.ne_facts[i].site {
                        Site::Assert {
                            block: fb,
                            index: fi,
                            ..
                        } => !deleted.contains(&OpSite {
                            block: fb,
                            index: fi,
                        }),
                        Site::Edge { .. } => true,
                    };
                    if keep {
                        out.push(i);
                    }
                }
            }
            if has_local_ne {
                for &i in local_ne {
                    if matches!(
                        self.ne_facts[i].site,
                        Site::Assert { block: fb, index: fi, .. }
                            if fi < op_index && (no_deleted || !deleted.contains(&OpSite { block: fb, index: fi }))
                    ) {
                        out.push(i);
                    }
                }
            }
            Cow::Owned(out)
        };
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

        let mut param_edges: Vec<(RBlockId, ValueId, ValueId)> = Vec::new();
        if func.blocks.len() > 1 {
            for &block in &unsigned.doms.rpo {
                for (target, args) in func.blocks[block].term.edges() {
                    if target.0 == 0 {
                        continue;
                    }
                    let params = &func.blocks[target].params;
                    for (&arg, &param) in args.iter().zip(params.iter()) {
                        if self.widths[param].is_some() {
                            param_edges.push((block, param, arg));
                        }
                    }
                }
            }
        }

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
        let term_facts: IndexVec<RBlockId, Vec<usize>> =
            IndexVec::from_fn(func.blocks.len(), |b| {
                if !src_needed[b] {
                    return Vec::new();
                }
                let entry = &self.entry_facts[b];
                let local = &self.block_assert_facts[b];
                let mut list = Vec::with_capacity(entry.len() + local.len());
                list.extend_from_slice(entry);
                list.extend_from_slice(local);
                list
            });
        let term_ne_facts: IndexVec<RBlockId, Vec<usize>> =
            IndexVec::from_fn(func.blocks.len(), |b| {
                if !src_needed[b] {
                    return Vec::new();
                }
                let entry = &self.entry_ne_facts[b];
                let local = &self.block_assert_ne_facts[b];
                let mut list = Vec::with_capacity(entry.len() + local.len());
                list.extend_from_slice(entry);
                list.extend_from_slice(local);
                list
            });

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
                    &term_facts[block],
                    &term_ne_facts[block],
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
    ) -> Option<(bool, Option<ClosedWitness>)> {
        let (active_facts, active_ne) = self.active_facts_at(block, op_index, deleted);
        let l_iv = self.interval_under_in(unsigned, l, block, &active_facts, &active_ne)?;
        let r_iv = self.interval_under_in(unsigned, r, block, &active_facts, &active_ne)?;
        if let Some(result) =
            eval_interval_cmp(cmp_op, (l_iv.lo(), l_iv.hi()), (r_iv.lo(), r_iv.hi()))
        {
            let witness = if l_iv.lo() == l_iv.hi() && r_iv.lo() == r_iv.hi() {
                IntBytes::from_bits(bits).map(|bytes| ClosedWitness::ConstFold {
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
        let lc = unsigned.canon(l);
        let rc = unsigned.canon(r);
        if lc != rc {
            if let Some(res) =
                self.relational_fact_cmp(unsigned, &active_facts, cmp_op, bits, lc, 0, rc, 0)
            {
                return Some((res, None));
            }
        }
        if l_base != r_base && ((l_base, l_off) != (lc, 0) || (r_base, r_off) != (rc, 0)) {
            if let Some(res) = self.relational_fact_cmp(
                unsigned,
                &active_facts,
                cmp_op,
                bits,
                l_base,
                l_off,
                r_base,
                r_off,
            ) {
                return Some((res, None));
            }
        }
        None
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "evaluates signed peeled affine pair against active dominating relational facts"
    )]
    fn relational_fact_cmp(
        &self,
        unsigned: &Analysis,
        active_facts: &[usize],
        cmp_op: CmpOp,
        bits: u32,
        a: ValueId,
        a_off: i128,
        b: ValueId,
        b_off: i128,
    ) -> Option<bool> {
        let mut rels = PairRelations::default();
        for &fi in active_facts {
            let fact = &self.facts[fi];
            let (SBound::Value(vx), SBound::Value(vy)) = (fact.x, fact.y) else {
                continue;
            };
            if self.widths[vx] != Some(bits) || self.widths[vy] != Some(bits) {
                continue;
            }
            let cx = unsigned.canon(vx);
            let cy = unsigned.canon(vy);
            if cx == a && cy == b {
                rels.ab.record(fact.rel);
            } else if cx == b && cy == a {
                rels.ba.record(fact.rel);
            }
        }
        eval_relational_delta(cmp_op, a_off, b_off, rels)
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
