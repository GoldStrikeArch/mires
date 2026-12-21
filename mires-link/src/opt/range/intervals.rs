//! Unsigned interval fixpoint, transfer functions, comparison folding, and downward-bound proofs.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use mires_object::index_vec::IndexVec;

use crate::analysis::heap::{global_vec_elem_ty, is_direct_global_vec_ty, is_vec_len_field};
use crate::jir::interns::Interns;
use crate::jir::repr::{BlockTarget, Func, OpKind, Proj, RBlockId, Root, SwitchCase, ValueId};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, StandardOperation, TypeId, UnaryOp,
};
use crate::jir::types::TypeKind;
use crate::jir::TypeTable;

use super::super::cfg::{mask, Cfg};
use super::super::witness::{ClosedWitness, CmpOp, IntBytes, ScalarBits};
use super::gvn::LenOrigin;
use super::iv::{
    binary_transfer, bitand_transfer, eval_cmp_ord, eval_interval_cmp, flip_cmp,
    unique_signed_switch_target, unique_unsigned_switch_target, width_max, Iv,
};
use super::signed::SignedAnalysis;
use super::{
    is_bool_ty, peeled_desc, resolve_folded_bool, scrut_byte_width, AffineDef, Analysis, Bound,
    DownwardBound, DownwardOrigin, OpSite, RangeInputs, Rel, Site,
};

impl Analysis {
    /// The interval fixpoint: block parameters join their edge contributions, refined by the
    /// facts at each edge; ops transfer in reverse postorder. A widening round keeps counted
    /// loops from crawling one trip at a time, and a failure to stabilize falls back to full
    /// ranges for every parameter, which one more transfer pass makes consistent.
    pub(super) fn compute_intervals(
        &mut self,
        ctx: RangeInputs<'_>,
        signed: Option<&SignedAnalysis>,
    ) {
        const WIDEN: usize = 3;
        const CAP: usize = 48;
        const AGGRESSIVE_ROUNDS: usize = 16;
        let func = ctx.func;

        for &param in &func.blocks[RBlockId(0)].params {
            if let Some(bits) = self.widths[param] {
                self.intervals[param] = Some(Iv::full(width_max(bits)));
            }
        }

        let mut param_edges: Vec<(RBlockId, ValueId, ValueId)> = Vec::new();
        let mut has_non_entry_param = false;
        if func.blocks.len() > 1 {
            for &block in &self.doms.rpo {
                if block.0 != 0 && !func.blocks[block].params.is_empty() {
                    has_non_entry_param = true;
                }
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
            let max_rounds = if has_non_entry_param { CAP } else { 1 };
            for _round in 0..max_rounds {
                let mut changed = false;
                for rpo_idx in 0..self.doms.rpo.len() {
                    let block = self.doms.rpo[rpo_idx];
                    for op in func.blocks[block].all_ops() {
                        let Some(result) = op.result else {
                            continue;
                        };
                        let Some(bits) = self.widths[result] else {
                            continue;
                        };
                        let next = self.transfer(ctx, signed, block, result, &op.kind, bits);
                        let slot = &mut self.intervals[result];
                        if *slot != next {
                            *slot = next;
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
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
                if src_needed[b] {
                    self.term_facts(b)
                } else {
                    Vec::new()
                }
            });
        let term_ne_facts: IndexVec<RBlockId, Vec<usize>> =
            IndexVec::from_fn(func.blocks.len(), |b| {
                if src_needed[b] {
                    self.term_ne_facts(b)
                } else {
                    Vec::new()
                }
            });

        // Pre-transfer ops that depend only on entry parameters and constants (leaving ops that
        // depend on non-entry block parameters at bottom `None`) so Round 0 parameter joins see
        // exact constant and slice-length guard bounds instead of permanently poisoning phis with
        // `[0, width_max]`.
        for rpo_idx in 0..self.doms.rpo.len() {
            let block = self.doms.rpo[rpo_idx];
            for op in func.blocks[block].all_ops() {
                let Some(result) = op.result else {
                    continue;
                };
                let Some(bits) = self.widths[result] else {
                    continue;
                };
                self.intervals[result] = self.transfer(ctx, signed, block, result, &op.kind, bits);
            }
        }

        let mut pending_slots: Vec<Option<(Iv, Option<u128>, u128)>> =
            vec![None; func.values.len()];
        let mut pending_keys: Vec<ValueId> = Vec::new();
        let mut param_growths: Vec<u8> = vec![0; func.values.len()];
        let mut stable = false;
        for round in 0..(CAP + AGGRESSIVE_ROUNDS) {
            let mut changed = false;

            // Parameters first: join every edge's refined contribution.
            for &(block, param, arg) in &param_edges {
                let is_backedge = self.doms.dominates(self.def_blocks[param], block);
                let Some((contribution, cap, floor)) = self.refine(
                    ctx,
                    block,
                    arg,
                    &term_facts[block],
                    &term_ne_facts[block],
                    is_backedge,
                ) else {
                    continue;
                };
                let slot = &mut pending_slots[param.0 as usize];
                match slot {
                    Some((iv, caps, floors)) => {
                        *iv = iv.join(contribution);
                        *caps = (*caps).max(cap);
                        *floors = (*floors).min(floor);
                    }
                    None => {
                        *slot = Some((contribution, cap, floor));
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
                // Per-parameter widening: once a single parameter has grown `WIDEN` times, jump
                // its growing endpoint to the tightest edge fact cap/floor (or full type range) so
                // counted loops converge without prematurely widening outer-loop phis fed by an
                // inner loop. After `CAP` rounds, aggressively jump only still-growing endpoints
                // to full bounds so already-converged loops keep their exact intervals.
                let grew_hi = slot.is_some_and(|old| old.hi() < next.hi());
                let grew_lo = slot.is_some_and(|old| next.lo() < old.lo());
                if grew_hi || grew_lo {
                    let count = &mut param_growths[param.0 as usize];
                    *count = count.saturating_add(1);
                    if round >= CAP {
                        let bits = self.widths[param].expect("joined params are unsigned");
                        if grew_hi {
                            next = next.widen_hi(width_max(bits));
                        }
                        if grew_lo {
                            next = next.widen_lo_to_zero();
                        }
                    } else if usize::from(*count) >= WIDEN {
                        let bits = self.widths[param].expect("joined params are unsigned");
                        if grew_hi {
                            let target_hi = if usize::from(*count) == WIDEN {
                                cap.unwrap_or(width_max(bits))
                            } else {
                                width_max(bits)
                            };
                            next = next.widen_hi(target_hi);
                        }
                        if grew_lo {
                            if usize::from(*count) == WIDEN && floor > 0 {
                                next = next.widen_lo(floor);
                            } else {
                                next = next.widen_lo_to_zero();
                            }
                        }
                    }
                }
                if *slot != Some(next) {
                    *slot = Some(next);
                    changed = true;
                }
            }

            // Then every op, in a dominance order, so operands are already current.
            for rpo_idx in 0..self.doms.rpo.len() {
                let block = self.doms.rpo[rpo_idx];
                for op in func.blocks[block].all_ops() {
                    let Some(result) = op.result else {
                        continue;
                    };
                    let Some(bits) = self.widths[result] else {
                        continue;
                    };
                    let next = self.transfer(ctx, signed, block, result, &op.kind, bits);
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
            // Not converged: give every parameter its full range and make the ops consistent
            // with one more pass, which is a fixpoint because parameters are the only cycles.
            for block in func.blocks.iter().skip(1) {
                for &param in &block.params {
                    if let Some(bits) = self.widths[param] {
                        self.intervals[param] = Some(Iv::full(width_max(bits)));
                    }
                }
            }
            for rpo_idx in 0..self.doms.rpo.len() {
                let block = self.doms.rpo[rpo_idx];
                for op in func.blocks[block].all_ops() {
                    let Some(result) = op.result else {
                        continue;
                    };
                    let Some(bits) = self.widths[result] else {
                        continue;
                    };
                    self.intervals[result] =
                        self.transfer(ctx, signed, block, result, &op.kind, bits);
                }
            }
        }
    }

    /// Refines `v`'s interval against `facts` and `ne_facts` (both upper and lower bounds),
    /// propagating non-overflowing affine `const * x`, `x << const`, and `x + const` bounds from
    /// facts on `x`.
    pub(super) fn interval_under(
        &self,
        v: ValueId,
        facts: &[usize],
        ne_facts: &[usize],
    ) -> Option<Iv> {
        self.interval_under_depth(v, facts, ne_facts, 4)
    }

    pub(super) fn interval_under_depth(
        &self,
        v: ValueId,
        facts: &[usize],
        ne_facts: &[usize],
        depth: u8,
    ) -> Option<Iv> {
        let mut iv = self.interval(v)?;
        let canon = self.canon(v);
        for &index in facts {
            let fact = &self.facts[index];
            if matches!(fact.x, Bound::Value(x) if self.canon(x) == canon) {
                let bound_hi = match fact.y {
                    Bound::Value(y) => {
                        if depth >= 2 && self.canon(y) != canon {
                            self.interval_under_depth(y, facts, ne_facts, depth - 2)
                                .map(Iv::hi)
                        } else {
                            self.interval(y).map(Iv::hi)
                        }
                    }
                    Bound::Const(c) => Some(c),
                };
                if let Some(bound_hi) = bound_hi {
                    if fact.rel == Rel::Lt && bound_hi == 0 {
                        continue;
                    }
                    let cap = match fact.rel {
                        Rel::Le => bound_hi,
                        Rel::Lt => bound_hi - 1,
                    };
                    iv = iv.clamp_hi(cap);
                }
            }
            if matches!(fact.y, Bound::Value(y) if self.canon(y) == canon) {
                let bound_lo = match fact.x {
                    Bound::Value(x) => {
                        if depth >= 2 && self.canon(x) != canon {
                            self.interval_under_depth(x, facts, ne_facts, depth - 2)
                                .map(Iv::lo)
                        } else {
                            self.interval(x).map(Iv::lo)
                        }
                    }
                    Bound::Const(c) => Some(c),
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
        // Short fixpoint over `v != c` disequalities: e.g. `s != 0 && s != 1 => s >= 2` and
        // `n != 0 && n != 1 && n != 2 => n >= 3`.
        for _ in 0..4 {
            let mut tightened = false;
            for &ni in ne_facts {
                let nf = &self.ne_facts[ni];
                if self.canon(nf.v) != canon {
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
        if depth > 0 {
            if let Some(def) = self.affine_def(v).or_else(|| self.affine_def(canon)) {
                iv = self.tighten_affine(iv, def, |base| {
                    self.interval_under_depth(base, facts, ne_facts, depth - 1)
                });
            }
        }
        Some(iv)
    }

    /// Dominance-safe counterpart of [`Self::interval_under`] at `block`.
    pub(super) fn interval_under_in(
        &self,
        v: ValueId,
        block: RBlockId,
        facts: &[usize],
        ne_facts: &[usize],
    ) -> Option<Iv> {
        self.interval_under_in_depth(v, block, facts, ne_facts, 4)
    }

    pub(super) fn interval_under_in_depth(
        &self,
        v: ValueId,
        block: RBlockId,
        facts: &[usize],
        ne_facts: &[usize],
        depth: u8,
    ) -> Option<Iv> {
        let base_iv = self.interval_at(v, block)?;
        Some(self.refine_iv_under_in(v, base_iv, block, facts, ne_facts, depth))
    }

    /// Upper-bound lookup for a dominating fact RHS `y` at `block`: falls back to the full
    /// unsigned width interval when `y` is a dominating non-entry block parameter not yet
    /// populated during Round 0 of `compute_intervals`, so chained preconditions like
    /// `iv_init <= lim && lim <= MAX` still tighten `iv_init` before `iv` joins on Round 0.
    fn fact_bound_hi_in_depth(
        &self,
        y: ValueId,
        block: RBlockId,
        facts: &[usize],
        ne_facts: &[usize],
        depth: u8,
    ) -> Option<u128> {
        let base_iv = self.interval_at(y, block).or_else(|| {
            self.doms
                .dominates(self.def_blocks[y], block)
                .then(|| self.widths[y].map(|bits| Iv::full(width_max(bits))))
                .flatten()
        })?;
        Some(
            self.refine_iv_under_in(y, base_iv, block, facts, ne_facts, depth)
                .hi(),
        )
    }

    fn refine_iv_under_in(
        &self,
        v: ValueId,
        mut iv: Iv,
        block: RBlockId,
        facts: &[usize],
        ne_facts: &[usize],
        depth: u8,
    ) -> Iv {
        let canon = self.canon(v);
        for &index in facts {
            let fact = &self.facts[index];
            if matches!(fact.x, Bound::Value(x) if self.canon(x) == canon) {
                let bound_hi = match fact.y {
                    Bound::Value(y) => {
                        if depth >= 2 && self.canon(y) != canon {
                            self.fact_bound_hi_in_depth(y, block, facts, ne_facts, depth - 2)
                        } else {
                            self.interval_at(y, block).map(Iv::hi)
                        }
                    }
                    Bound::Const(c) => Some(c),
                };
                if let Some(bound_hi) = bound_hi {
                    if fact.rel == Rel::Lt && bound_hi == 0 {
                        continue;
                    }
                    let cap = match fact.rel {
                        Rel::Le => bound_hi,
                        Rel::Lt => bound_hi - 1,
                    };
                    iv = iv.clamp_hi(cap);
                }
            }
            if matches!(fact.y, Bound::Value(y) if self.canon(y) == canon) {
                let bound_lo = match fact.x {
                    Bound::Value(x) => {
                        if depth >= 2 && self.canon(x) != canon {
                            self.interval_under_in_depth(x, block, facts, ne_facts, depth - 2)
                                .map(Iv::lo)
                        } else {
                            self.interval_at(x, block).map(Iv::lo)
                        }
                    }
                    Bound::Const(c) => Some(c),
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
                if self.canon(nf.v) != canon {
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
        if depth > 0 {
            let def = self.affine_def(v).or_else(|| {
                (canon != v && self.doms.dominates(self.def_blocks[canon], block))
                    .then(|| self.affine_def(canon))
                    .flatten()
            });
            if let Some(def) = def {
                let base = match def {
                    AffineDef::Scale { base, .. } | AffineDef::AddConst { base, .. } => base,
                };
                if self.doms.dominates(self.def_blocks[base], block) {
                    iv = self.tighten_affine(iv, def, |b| {
                        self.interval_under_in_depth(b, block, facts, ne_facts, depth - 1)
                    });
                }
            }
        }
        iv
    }

    pub(super) fn tighten_affine(
        &self,
        iv: Iv,
        def: AffineDef,
        base_iv_fn: impl FnOnce(ValueId) -> Option<Iv>,
    ) -> Iv {
        let derived = match def {
            AffineDef::Scale { base, scale, bits } => {
                let max = width_max(bits);
                if scale == 0 {
                    Some(Iv::point(0))
                } else {
                    base_iv_fn(base).and_then(|b_iv| {
                        let hi = b_iv.hi().checked_mul(scale)?;
                        if hi <= max {
                            Iv::try_new(b_iv.lo().saturating_mul(scale), hi)
                        } else {
                            None
                        }
                    })
                }
            }
            AffineDef::AddConst { base, offset, bits } => {
                let max = width_max(bits);
                base_iv_fn(base).and_then(|b_iv| {
                    let hi = b_iv.hi().checked_add(offset)?;
                    if hi <= max {
                        Iv::try_new(b_iv.lo() + offset, hi)
                    } else {
                        None
                    }
                })
            }
        };
        match derived {
            Some(d) => Iv::try_new(iv.lo().max(d.lo()), iv.hi().min(d.hi())).unwrap_or(iv),
            None => iv,
        }
    }

    /// Interval of `v` refined by the facts that hold on entry to `block`.
    pub(super) fn interval_in(&self, v: ValueId, block: RBlockId) -> Option<Iv> {
        self.interval_under_in(
            v,
            block,
            &self.entry_facts[block],
            &self.entry_ne_facts[block],
        )
    }

    /// The contribution of `arg` over an edge whose source block's terminator sees `facts`:
    /// the argument's interval, clamped by any fact bounding it from above (including stepped
    /// induction back-edges `base + step` and doubling back-edges `base << 1` where a fact bounds
    /// `base`). Returns `(interval, upper_widening_cap, lower_widening_floor)`.
    #[expect(
        clippy::too_many_lines,
        reason = "edge infeasibility check, fact clamping, stepped add/sub, and scale widening"
    )]
    pub(super) fn refine(
        &self,
        ctx: RangeInputs<'_>,
        block: RBlockId,
        arg: ValueId,
        facts: &[usize],
        ne_facts: &[usize],
        is_backedge: bool,
    ) -> Option<(Iv, Option<u128>, u128)> {
        let func = ctx.func;
        let table = ctx.table;
        // Bottom check: if any active path fact at `block` is contradicted by current intervals
        // (e.g. `if i > q { q = i }` on Round 0 when `i = [0, 0]` and `q = [2, 2]`), this edge is
        // currently infeasible and contributes bottom until intervals grow enough to satisfy it.
        for &index in facts {
            let fact = &self.facts[index];
            let x_iv = match fact.x {
                Bound::Value(x) => self.interval_at(x, block),
                Bound::Const(c) => Some(Iv::point(c)),
            };
            let y_iv = match fact.y {
                Bound::Value(y) => self.interval_at(y, block),
                Bound::Const(c) => Some(Iv::point(c)),
            };
            if let (Some(ix), Some(iy)) = (x_iv, y_iv) {
                let infeasible = match fact.rel {
                    Rel::Lt => ix.lo() >= iy.hi(),
                    Rel::Le => ix.lo() > iy.hi(),
                };
                if infeasible {
                    return None;
                }
            }
        }
        for &ni in ne_facts {
            let nf = &self.ne_facts[ni];
            if self
                .interval_at(nf.v, block)
                .is_some_and(|v_iv| v_iv.lo() == nf.c && v_iv.hi() == nf.c)
            {
                return None;
            }
        }
        let mut iv = self.interval_under_in(arg, block, facts, ne_facts)?;
        let arg_canon = self.canon(arg);
        let mut cap: Option<u128> = None;
        let mut fact_floor: u128 = if is_backedge { 0 } else { iv.lo() };
        for &index in facts {
            let fact = &self.facts[index];
            if matches!(fact.x, Bound::Value(x) if self.canon(x) == arg_canon) {
                let bound_hi = match fact.y {
                    Bound::Value(y) => self.fact_bound_hi_in_depth(y, block, facts, ne_facts, 2),
                    Bound::Const(c) => Some(c),
                };
                if let Some(bound_hi) = bound_hi {
                    if !(fact.rel == Rel::Lt && bound_hi == 0) {
                        let bound = match fact.rel {
                            Rel::Le => bound_hi,
                            Rel::Lt => bound_hi - 1,
                        };
                        cap = Some(cap.map_or(bound, |current| current.min(bound)));
                    }
                }
            }
            if is_backedge && matches!(fact.y, Bound::Value(y) if self.canon(y) == arg_canon) {
                let bound_lo = match fact.x {
                    Bound::Value(x) => self.interval_at(x, block).map(Iv::lo),
                    Bound::Const(c) => Some(c),
                };
                if let Some(bound_lo) = bound_lo {
                    let fl = match fact.rel {
                        Rel::Le => Some(bound_lo),
                        Rel::Lt => bound_lo.checked_add(1),
                    };
                    if let Some(fl) = fl {
                        fact_floor = fact_floor.max(fl);
                    }
                }
            }
        }
        if is_backedge {
            for _ in 0..4 {
                let mut bumped = false;
                for &ni in ne_facts {
                    let nf = &self.ne_facts[ni];
                    if self.canon(nf.v) == arg_canon && nf.c == fact_floor {
                        fact_floor = fact_floor.saturating_add(1);
                        bumped = true;
                    }
                }
                if !bumped {
                    break;
                }
            }
            fact_floor = fact_floor.min(iv.lo());
        }
        // Stepped loop back-edge: `arg = base + step` (constant or bounded variable `step`) where
        // `facts` caps `base` (directly or via non-wrapping `peel_dom`, e.g. `base + 2 < lim`),
        // so `arg <= base_cap + step.hi`.
        let stepped_add = match self.def_kind(func, arg_canon) {
            Some(OpKind::Binary {
                op: BinaryOp::Add | BinaryOp::AddUnchecked,
                l,
                r,
                ty,
            }) => Some((*l, *r, *ty)),
            Some(OpKind::Field {
                base,
                variant: None,
                field: 0,
            }) => match self.def_kind(func, self.canon(*base)) {
                Some(OpKind::Binary {
                    op: BinaryOp::AddWithOverflow,
                    l,
                    r,
                    ty,
                }) => Some((*l, *r, *ty)),
                _ => None,
            },
            Some(OpKind::Intrinsic { name, args, .. })
                if args.len() == 2
                    && ctx
                        .interns
                        .and_then(|i| i.str(*name))
                        .is_some_and(|n| matches!(n, "wrapping_add" | "unchecked_add")) =>
            {
                Some((args[0], args[1], func.values[arg].ty))
            }
            _ => None,
        };
        if let Some((l, r, ty)) = stepped_add {
            if let Some((false, bits)) = table.int_info(ty) {
                let max = width_max(bits);
                let is_const = |side: ValueId| {
                    matches!(
                        self.def_kind(func, self.canon(side)),
                        Some(OpKind::Const(ConstTree::Scalar { .. }))
                    )
                };
                for (base, step) in [(l, r), (r, l)] {
                    if is_const(base) {
                        continue;
                    }
                    let Some(step_iv) = self.interval_under_in(step, block, facts, ne_facts) else {
                        continue;
                    };
                    let base_canon = self.canon(base);
                    let mut base_cap: Option<u128> = None;
                    for &index in facts {
                        let fact = &self.facts[index];
                        let Bound::Value(x) = fact.x else { continue };
                        let x_off = if self.canon(x) == base_canon {
                            Some(0u128)
                        } else {
                            let (p_base, p_off) =
                                self.peel_dom_under(func, table, block, x, facts, ne_facts);
                            (p_base == base_canon && p_off > 0)
                                .then(|| u128::try_from(p_off).ok())
                                .flatten()
                        };
                        let Some(x_off) = x_off else { continue };
                        let bound_hi = match fact.y {
                            Bound::Value(y) => self
                                .interval_under_in_depth(y, block, facts, ne_facts, 2)
                                .map(Iv::hi),
                            Bound::Const(c) => Some(c),
                        };
                        let Some(bound_hi) = bound_hi else { continue };
                        if fact.rel == Rel::Lt && bound_hi == 0 {
                            continue;
                        }
                        let raw_b = match fact.rel {
                            Rel::Le => bound_hi,
                            Rel::Lt => bound_hi - 1,
                        };
                        let Some(b) = raw_b.checked_sub(x_off) else {
                            continue;
                        };
                        base_cap = Some(base_cap.map_or(b, |c| c.min(b)));
                    }
                    if let Some(b_hi) = base_cap {
                        if let Some(stepped_cap) =
                            b_hi.checked_add(step_iv.hi()).filter(|&s| s <= max)
                        {
                            cap = Some(cap.map_or(stepped_cap, |c| c.min(stepped_cap)));
                            iv = iv.clamp_hi(stepped_cap);
                        }
                    }
                    if let Some(base_iv) = self.interval_under_in(base, block, facts, ne_facts) {
                        if let Some(sum_hi) =
                            base_iv.hi().checked_add(step_iv.hi()).filter(|&s| s <= max)
                        {
                            let sum_lo = base_iv.lo().saturating_add(step_iv.lo()).min(sum_hi);
                            iv = iv.intersect_upper_with_floor(sum_lo, sum_hi);
                        }
                    }
                }
            }
        }
        // Downward stepped loop back-edge: `arg = base - step` where `facts`/`ne_facts` establish
        // `base >= b_lo >= step.hi`, preserving widening floor `b_lo - step.hi` (e.g. `while nl > 2 { nl -= 1 }`).
        if is_backedge {
            let stepped_sub = match self.def_kind(func, arg_canon) {
                Some(OpKind::Binary {
                    op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                    l,
                    r,
                    ty,
                }) => Some((*l, *r, *ty)),
                Some(OpKind::Field {
                    base,
                    variant: None,
                    field: 0,
                }) => match self.def_kind(func, self.canon(*base)) {
                    Some(OpKind::Binary {
                        op: BinaryOp::SubWithOverflow,
                        l,
                        r,
                        ty,
                    }) => Some((*l, *r, *ty)),
                    _ => None,
                },
                Some(OpKind::Intrinsic { name, args, .. })
                    if args.len() == 2
                        && ctx
                            .interns
                            .and_then(|i| i.str(*name))
                            .is_some_and(|n| matches!(n, "wrapping_sub" | "unchecked_sub")) =>
                {
                    Some((args[0], args[1], func.values[arg].ty))
                }
                _ => None,
            };
            if let Some((base, step, ty)) = stepped_sub {
                if matches!(table.int_info(ty), Some((false, _))) {
                    if let Some(step_iv) = self.interval_under_in(step, block, facts, ne_facts) {
                        let base_canon = self.canon(base);
                        let mut base_floor: u128 = 0;
                        for &index in facts {
                            let fact = &self.facts[index];
                            if !matches!(fact.y, Bound::Value(y) if self.canon(y) == base_canon) {
                                continue;
                            }
                            let bound_lo = match fact.x {
                                Bound::Value(x) => self
                                    .interval_under_in_depth(x, block, facts, ne_facts, 2)
                                    .map(Iv::lo),
                                Bound::Const(c) => Some(c),
                            };
                            if let Some(bound_lo) = bound_lo {
                                let fl = match fact.rel {
                                    Rel::Le => Some(bound_lo),
                                    Rel::Lt => bound_lo.checked_add(1),
                                };
                                if let Some(fl) = fl {
                                    base_floor = base_floor.max(fl);
                                }
                            }
                        }
                        for _ in 0..4 {
                            let mut bumped = false;
                            for &ni in ne_facts {
                                let nf = &self.ne_facts[ni];
                                if self.canon(nf.v) == base_canon && nf.c == base_floor {
                                    base_floor = base_floor.saturating_add(1);
                                    bumped = true;
                                }
                            }
                            if !bumped {
                                break;
                            }
                        }
                        if base_floor >= step_iv.hi() {
                            fact_floor = fact_floor.max(base_floor - step_iv.hi());
                        }
                    }
                }
            }
        }
        // Scaling loop back-edge: `arg = base << const_s` or `const_c * base` where `facts` caps
        // `base * scale <= max`.
        if let Some(AffineDef::Scale { base, scale, bits }) =
            self.affine_def(arg).or_else(|| self.affine_def(arg_canon))
        {
            if scale >= 1 {
                let max = width_max(bits);
                if let Some(base_iv) = self.interval_under_in(base, block, facts, ne_facts) {
                    if let Some(scaled_hi) = base_iv.hi().checked_mul(scale).filter(|&h| h <= max) {
                        let scaled_lo = base_iv.lo().saturating_mul(scale);
                        iv = iv.intersect_upper_with_floor(scaled_lo, scaled_hi);
                        cap = Some(cap.map_or(scaled_hi, |c| c.min(scaled_hi)));
                    }
                }
            }
        }
        if let Some(cap) = cap {
            iv = iv.clamp_hi(cap);
        }
        Some((iv, cap, fact_floor.min(iv.lo())))
    }

    /// The interval an op's result takes from its operands; `None` when an operand is still
    /// unknown (bottom), so optimism survives until the fixpoint fills it in.
    #[expect(
        clippy::too_many_lines,
        reason = "exhaustive unsigned interval transfer across JIR op kinds"
    )]
    pub(super) fn transfer(
        &self,
        ctx: RangeInputs<'_>,
        signed: Option<&SignedAnalysis>,
        block: RBlockId,
        result: ValueId,
        kind: &OpKind,
        bits: u32,
    ) -> Option<Iv> {
        let func = ctx.func;
        let table = ctx.table;
        let max = width_max(bits);
        let top = Some(Iv::full(max));
        let apply_nonempty = |iv: Option<Iv>| -> Option<Iv> {
            if self.mode.is_smi() && self.nonempty_vec_lens.contains(&result) {
                iv.map(|x| Iv::try_new(x.lo().max(1), x.hi()).unwrap_or(x))
            } else {
                iv
            }
        };
        // Exact constant or `1 << k` length attached during value numbering.
        match self.exact_len_origin(result) {
            Some(LenOrigin::Const(c)) => return Some(Iv::point(c.min(max))),
            Some(LenOrigin::OneShl { bits: shl_bits, .. }) => {
                let hi = if shl_bits >= 2 && shl_bits <= bits {
                    1u128 << (shl_bits - 1)
                } else {
                    max
                };
                return Iv::try_new(1, hi).or(top);
            }
            Some(LenOrigin::Dynamic(_)) | None => {}
        }
        match kind {
            OpKind::Const(ConstTree::Scalar { bits: value, bytes }) => {
                Some(Iv::point(mask(*value, *bytes).min(max)))
            }
            OpKind::Copy(v) | OpKind::Move(v) => match self.widths[*v] {
                Some(w) if w == bits => self.interval_in(*v, block),
                _ => top,
            },
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v,
                ..
            } => apply_nonempty(Some(self.metadata_interval(ctx, block, *v, bits))),
            OpKind::Binary { op, l, r, ty } => {
                if !matches!(table.int_info(*ty), Some((false, w)) if w == bits) {
                    return top;
                }
                self.transfer_unsigned_binary(ctx, block, *op, *l, *r, bits, max)
            }
            OpKind::Intrinsic { name, args, .. } => {
                let Some(iname) = ctx.interns.and_then(|i| i.str(*name)) else {
                    return top;
                };
                if args.len() == 2
                    && self.widths[args[0]] == Some(bits)
                    && self.widths[args[1]] == Some(bits)
                {
                    let bin_op = match iname {
                        "wrapping_mul" | "unchecked_mul" => Some(BinaryOp::Mul),
                        "wrapping_add" | "unchecked_add" => Some(BinaryOp::Add),
                        "wrapping_sub" | "unchecked_sub" => Some(BinaryOp::Sub),
                        "disjoint_bitor" => Some(BinaryOp::BitOr),
                        _ => None,
                    };
                    if let Some(op) = bin_op {
                        return self
                            .transfer_unsigned_binary(ctx, block, op, args[0], args[1], bits, max);
                    }
                    match iname {
                        "saturating_add" => {
                            let (l_iv, r_iv) = (
                                self.interval_in(args[0], block)?,
                                self.interval_in(args[1], block)?,
                            );
                            return Iv::try_new(
                                l_iv.lo().saturating_add(r_iv.lo()).min(max),
                                l_iv.hi().saturating_add(r_iv.hi()).min(max),
                            );
                        }
                        "saturating_sub" => {
                            let (l_iv, r_iv) = (
                                self.interval_in(args[0], block)?,
                                self.interval_in(args[1], block)?,
                            );
                            return Iv::try_new(
                                l_iv.lo().saturating_sub(r_iv.hi()),
                                l_iv.hi().saturating_sub(r_iv.lo()),
                            );
                        }
                        "integer_min" => {
                            let (l_iv, r_iv) = (
                                self.interval_in(args[0], block)?,
                                self.interval_in(args[1], block)?,
                            );
                            return Iv::try_new(l_iv.lo().min(r_iv.lo()), l_iv.hi().min(r_iv.hi()));
                        }
                        "integer_max" => {
                            let (l_iv, r_iv) = (
                                self.interval_in(args[0], block)?,
                                self.interval_in(args[1], block)?,
                            );
                            return Iv::try_new(l_iv.lo().max(r_iv.lo()), l_iv.hi().max(r_iv.hi()));
                        }
                        _ => {}
                    }
                }
                if args.len() == 2 && self.widths[args[0]] == Some(bits) && iname == "unchecked_shr"
                {
                    return self.transfer_unsigned_binary(
                        ctx,
                        block,
                        BinaryOp::Shr,
                        args[0],
                        args[1],
                        bits,
                        max,
                    );
                }
                if matches!(
                    iname,
                    "ctlz" | "ctlz_nonzero" | "cttz" | "cttz_nonzero" | "ctpop"
                ) {
                    return Some(Iv::full(128u128.min(max)));
                }
                if !self.mode.is_smi() {
                    return top;
                }
                match iname {
                    _ if args.len() == 2 => {
                        let mapped = match iname {
                            "unchecked_div" | "exact_div" => Some(BinaryOp::Div),
                            "unchecked_rem" => Some(BinaryOp::Rem),
                            "unchecked_shl" => Some(BinaryOp::Shl),
                            _ => None,
                        };
                        match mapped {
                            Some(bin) if self.widths[args[0]] == Some(bits) => self
                                .transfer_unsigned_binary(
                                    ctx, block, bin, args[0], args[1], bits, max,
                                ),
                            _ => top,
                        }
                    }
                    _ => top,
                }
            }
            OpKind::Call { semantic, args, .. } => {
                let iv = if self.mode.is_smi() && bits >= 2 {
                    match semantic {
                        CallSemantic::Standard(
                            StandardOperation::StrLen
                            | StandardOperation::StringLen
                            | StandardOperation::NativeStrLen,
                        ) => Some(Iv::full(width_max(bits - 1))),
                        CallSemantic::Standard(StandardOperation::VecLen) if !args.is_empty() => {
                            let vec_ty = table
                                .pointee(func.values[args[0]].ty)
                                .unwrap_or(func.values[args[0]].ty);
                            self.vec_len_bound(table, vec_ty, bits).or(top)
                        }
                        CallSemantic::Host(_)
                            if bits >= 32
                                && ctx.interns.is_some_and(|interns| {
                                    crate::analysis::effects::classify_pure_js_string_op(
                                        func,
                                        table,
                                        interns,
                                        semantic,
                                        args,
                                        Some(result),
                                    ) == Some(crate::analysis::effects::PureJsStringOp::Len)
                                }) =>
                        {
                            Some(Iv::full(width_max(bits - 1)))
                        }
                        _ => top,
                    }
                } else {
                    top
                };
                apply_nonempty(iv)
            }
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                let base_canon = self.canon(*base);
                if variant.is_none() && *field == 0 {
                    match self.def_kind(func, base_canon) {
                        Some(OpKind::Binary {
                            op: BinaryOp::AddWithOverflow,
                            l,
                            r,
                            ty,
                        }) if table.int_info(*ty) == Some((false, bits)) => {
                            return self.transfer_unsigned_binary(
                                ctx,
                                block,
                                BinaryOp::Add,
                                *l,
                                *r,
                                bits,
                                max,
                            );
                        }
                        Some(OpKind::Binary {
                            op: BinaryOp::SubWithOverflow,
                            l,
                            r,
                            ty,
                        }) if table.int_info(*ty) == Some((false, bits)) => {
                            return self.transfer_unsigned_binary(
                                ctx,
                                block,
                                BinaryOp::Sub,
                                *l,
                                *r,
                                bits,
                                max,
                            );
                        }
                        Some(OpKind::Binary {
                            op: BinaryOp::MulWithOverflow,
                            l,
                            r,
                            ty,
                        }) if table.int_info(*ty) == Some((false, bits)) => {
                            return self.transfer_unsigned_binary(
                                ctx,
                                block,
                                BinaryOp::Mul,
                                *l,
                                *r,
                                bits,
                                max,
                            );
                        }
                        _ => {}
                    }
                }
                match self.def_kind(func, base_canon) {
                    Some(OpKind::Aggregate {
                        variant: agg_v,
                        fields,
                        ..
                    }) if variant.unwrap_or(0) == *agg_v
                        && !self.aggregate_field_is_mutated(
                            func,
                            table,
                            ctx.interns,
                            base_canon,
                            *field,
                        ) =>
                    {
                        if let Some(&fv) = fields.get(*field as usize) {
                            if self.widths[fv] == Some(bits) {
                                return self.interval_in(fv, block);
                            }
                        }
                    }
                    Some(OpKind::Const(tree))
                        if !self.aggregate_field_is_mutated(
                            func,
                            table,
                            ctx.interns,
                            base_canon,
                            *field,
                        ) =>
                    {
                        let items = match (tree, *variant) {
                            (ConstTree::Aggregate(items), None) => Some(items.as_slice()),
                            (
                                ConstTree::Variant {
                                    variant: cv,
                                    fields,
                                },
                                Some(v),
                            ) if *cv == v => Some(fields.as_slice()),
                            (ConstTree::Variant { variant: 0, fields }, None) => {
                                Some(fields.as_slice())
                            }
                            _ => None,
                        };
                        if let Some(ConstTree::Scalar { bits: raw, bytes }) =
                            items.and_then(|it| it.get(*field as usize))
                        {
                            return Some(Iv::point(mask(*raw, *bytes).min(max)));
                        }
                    }
                    _ => {}
                }
                let base_ty = func.values[*base].ty;
                let iv = if self.mode.is_smi()
                    && bits >= 2
                    && variant.is_none()
                    && ctx
                        .interns
                        .is_some_and(|i| is_vec_len_field(table, i, base_ty, *field))
                {
                    self.vec_len_bound(table, base_ty, bits).or(top)
                } else {
                    top
                };
                apply_nonempty(iv)
            }
            OpKind::Deref(ptr) => {
                let mut iv =
                    self.const_array_element_interval(func, table, ctx.arena_facts, *ptr, max);
                if iv.is_none() && self.mode.is_smi() && bits >= 2 {
                    if let Some(i) = ctx.interns {
                        if let Some(OpKind::BorrowView { root, path, .. }) =
                            self.def_kind(func, self.canon(*ptr))
                        {
                            let vec_ty = match (root, path.as_slice()) {
                                (Root::Cell(c), [Proj::Field { field, .. }])
                                    if is_direct_global_vec_ty(table, func.cells[*c].ty)
                                        && is_vec_len_field(
                                            table,
                                            i,
                                            func.cells[*c].ty,
                                            *field,
                                        ) =>
                                {
                                    Some(func.cells[*c].ty)
                                }
                                (Root::Value(v), [Proj::Deref, Proj::Field { field, .. }]) => {
                                    table.pointee(func.values[*v].ty).filter(|&pt| {
                                        is_direct_global_vec_ty(table, pt)
                                            && is_vec_len_field(table, i, pt, *field)
                                    })
                                }
                                _ => None,
                            };
                            if let Some(vty) = vec_ty {
                                iv = self.vec_len_bound(table, vty, bits);
                            }
                        }
                    }
                }
                apply_nonempty(iv.or(top))
            }
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v,
                from,
                ..
            } => {
                if self.mode.is_smi()
                    && matches!(
                        peeled_desc(table, *from).map(|d| &d.kind),
                        Some(TypeKind::Bool)
                    )
                {
                    return Some(Iv::full(1u128.min(max)));
                }
                match table.int_info(*from) {
                    Some((false, _)) => {
                        let iv = self.interval_in(*v, block)?;
                        if iv.hi() <= max {
                            Some(iv)
                        } else {
                            top
                        }
                    }
                    Some((true, _)) => {
                        if let Some(sa) = signed {
                            if let Some(siv) = sa.interval_in(self, *v, block) {
                                if siv.lo() >= 0 {
                                    let lo = siv.lo() as u128;
                                    let hi = siv.hi() as u128;
                                    if hi <= max {
                                        return Iv::try_new(lo, hi);
                                    }
                                }
                            }
                        }
                        top
                    }
                    _ => top,
                }
            }
            _ => top,
        }
    }

    pub(super) fn vec_len_bound(&self, table: &TypeTable, vec_ty: TypeId, bits: u32) -> Option<Iv> {
        let elem = global_vec_elem_ty(table, vec_ty)?;
        let desc = peeled_desc(table, elem)?;
        if desc.layout.is_zst() {
            return None;
        }
        let es = desc.layout.size().unwrap_or(1).max(1);
        Some(Iv::full(width_max(bits - 1) / u128::from(es)))
    }

    /// Sound Rust allocation upper bound (`isize::MAX / elem_size`) for a `Vec<T, Global>` length
    /// or slice `&[T]`/`*const [T]` metadata value, safe to use in `BoundsProof` for eliding
    /// `NativeMapAction::WithCapacity` overflow checks (`cap <= 0x2fff_ffff`).
    pub(super) fn container_len_upper_bound(
        &self,
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
        val: ValueId,
    ) -> Option<u128> {
        let single_pred_arg = |v: ValueId| -> Option<ValueId> {
            for (bi, block) in func.blocks.iter().enumerate() {
                if bi == 0 {
                    continue;
                }
                if let Some(pos) = block.params.iter().position(|&p| p == v) {
                    let bid = RBlockId(bi as u32);
                    let mut incoming: Option<ValueId> = None;
                    for src_block in &func.blocks {
                        for (target, args) in src_block.term.edges() {
                            if target == bid {
                                let arg = *args.get(pos)?;
                                if incoming.is_some() {
                                    return None;
                                }
                                incoming = Some(arg);
                            }
                        }
                    }
                    return incoming;
                }
            }
            None
        };
        let peel_read_only_value = |mut v: ValueId| -> ValueId {
            for _ in 0..16 {
                v = self.canon(v);
                if let Some(arg) = single_pred_arg(v) {
                    v = arg;
                    continue;
                }
                match self.def_kind(func, v) {
                    Some(OpKind::Copy(src) | OpKind::Move(src)) => v = *src,
                    Some(OpKind::Deref(ptr)) => {
                        let p = self.canon(*ptr);
                        if let Some(OpKind::BorrowView {
                            root: Root::Value(inner),
                            path,
                            mutable: false,
                        }) = self.def_kind(func, p)
                        {
                            if path.is_empty() {
                                v = *inner;
                                continue;
                            }
                            if let [Proj::Deref, Proj::Field { field, .. }] = path.as_slice() {
                                let mut holder = self.canon(*inner);
                                if let Some(OpKind::BorrowView {
                                    root: Root::Value(h),
                                    path: hp,
                                    mutable: false,
                                }) = self.def_kind(func, holder)
                                {
                                    if hp.is_empty() {
                                        holder = self.canon(*h);
                                    }
                                }
                                for _ in 0..16 {
                                    holder = self.canon(holder);
                                    if let Some(arg) = single_pred_arg(holder) {
                                        holder = arg;
                                    } else if let Some(OpKind::Copy(s) | OpKind::Move(s)) =
                                        self.def_kind(func, holder)
                                    {
                                        holder = *s;
                                    } else {
                                        break;
                                    }
                                }
                                if let Some(OpKind::Aggregate { fields, .. }) =
                                    self.def_kind(func, holder)
                                {
                                    if !self.aggregate_field_is_mutated(
                                        func, table, interns, holder, *field,
                                    ) {
                                        if let Some(&fv) = fields.get(*field as usize) {
                                            v = fv;
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                        break;
                    }
                    _ => break,
                }
            }
            self.canon(v)
        };
        let mut cur = self.canon(val);
        for _ in 0..16 {
            cur = self.canon(cur);
            if let Some(arg) = single_pred_arg(cur) {
                cur = arg;
                continue;
            }
            match self.def_kind(func, cur)? {
                OpKind::Copy(src) | OpKind::Move(src) => cur = *src,
                OpKind::Binary {
                    op: BinaryOp::SubUnchecked,
                    l,
                    ty,
                    ..
                } if matches!(table.int_info(*ty), Some((false, _))) => {
                    cur = *l;
                }
                OpKind::Intrinsic { name, args, .. }
                    if args.len() == 2
                        && interns
                            .and_then(|i| i.str(*name))
                            .is_some_and(|n| n == "unchecked_sub") =>
                {
                    cur = args[0];
                }
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v,
                    from,
                    to,
                } if matches!(
                    (table.int_info(*from), table.int_info(*to)),
                    (Some((false, fb)), Some((false, tb))) if fb <= tb
                ) =>
                {
                    cur = *v;
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } => {
                    let peeled_base = peel_read_only_value(*base);
                    if let Some(OpKind::Aggregate { fields, .. }) = self.def_kind(func, peeled_base)
                    {
                        if !self.aggregate_field_is_mutated(
                            func,
                            table,
                            interns,
                            peeled_base,
                            *field,
                        ) {
                            if let Some(&fv) = fields.get(*field as usize) {
                                cur = fv;
                                continue;
                            }
                        }
                    }
                    break;
                }
                _ => break,
            }
        }
        let bits = self.widths[cur]?;
        if bits < 2 {
            return None;
        }
        match self.def_kind(func, cur)? {
            OpKind::Call {
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
                args,
                ..
            } if !args.is_empty() => {
                let vec_ty = table
                    .pointee(func.values[args[0]].ty)
                    .unwrap_or(func.values[args[0]].ty);
                self.vec_len_bound(table, vec_ty, bits).map(Iv::hi)
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } => {
                let base_ty = func.values[*base].ty;
                let i = interns?;
                if is_vec_len_field(table, i, base_ty, *field) {
                    self.vec_len_bound(table, base_ty, bits).map(Iv::hi)
                } else {
                    None
                }
            }
            OpKind::Deref(ptr) => {
                let i = interns?;
                let Some(OpKind::BorrowView { root, path, .. }) =
                    self.def_kind(func, self.canon(*ptr))
                else {
                    return None;
                };
                let vec_ty = match (root, path.as_slice()) {
                    (Root::Cell(c), [Proj::Field { field, .. }])
                        if is_direct_global_vec_ty(table, func.cells[*c].ty)
                            && is_vec_len_field(table, i, func.cells[*c].ty, *field) =>
                    {
                        Some(func.cells[*c].ty)
                    }
                    (Root::Value(v), [Proj::Deref, Proj::Field { field, .. }]) => {
                        table.pointee(func.values[*v].ty).filter(|&pt| {
                            is_direct_global_vec_ty(table, pt)
                                && is_vec_len_field(table, i, pt, *field)
                        })
                    }
                    _ => None,
                };
                vec_ty.and_then(|vty| self.vec_len_bound(table, vty, bits).map(Iv::hi))
            }
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v,
                ..
            } => {
                let slice_ty = table.pointee(func.values[*v].ty)?;
                let TypeKind::Slice(elem_ty) = peeled_desc(table, slice_ty).map(|d| &d.kind)?
                else {
                    return None;
                };
                let elem_desc = peeled_desc(table, *elem_ty)?;
                if elem_desc.layout.is_zst() {
                    return None;
                }
                let es = elem_desc.layout.size().unwrap_or(1).max(1);
                Some(width_max(bits - 1) / u128::from(es))
            }
            _ => None,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared unsigned binary interval transfer for Binary ops and wrapping/unchecked intrinsics"
    )]
    pub(super) fn transfer_unsigned_binary(
        &self,
        ctx: RangeInputs<'_>,
        block: RBlockId,
        op: BinaryOp,
        l: ValueId,
        r: ValueId,
        bits: u32,
        max: u128,
    ) -> Option<Iv> {
        let func = ctx.func;
        let table = ctx.table;
        let top = Some(Iv::full(max));
        // A mask bounds the result even while the other operand is still bottom: for
        // unsigned integers `x & m <= m`. This matters for shifts whose dynamic amount
        // the interval domain cannot model, followed by a constant array-index mask.
        if op == BinaryOp::BitAnd {
            let base = bitand_transfer(self.interval_in(l, block), self.interval_in(r, block), max);
            let const_val = |v: ValueId| match self.def_kind(func, self.canon(v)) {
                Some(OpKind::Const(ConstTree::Scalar { bits: raw, bytes })) => {
                    Some(mask(*raw, *bytes).min(max))
                }
                _ => None,
            };
            let lut_iv = match (const_val(l), const_val(r)) {
                (Some(m), None) => {
                    self.const_array_masked_interval(func, table, ctx.arena_facts, r, m, max)
                }
                (None, Some(m)) => {
                    self.const_array_masked_interval(func, table, ctx.arena_facts, l, m, max)
                }
                _ => None,
            };
            return Some(match lut_iv {
                Some(iv) => {
                    Iv::try_new(base.lo().max(iv.lo()), base.hi().min(iv.hi())).unwrap_or(iv)
                }
                None => base,
            });
        }
        // Zero multiplier produces `0` even if the other operand is still bottom.
        if matches!(op, BinaryOp::Mul | BinaryOp::MulUnchecked) {
            let is_zero = |side: ValueId| {
                matches!(
                    self.def_kind(func, self.canon(side)),
                    Some(OpKind::Const(ConstTree::Scalar { bits: 0, .. }))
                )
            };
            if is_zero(l) || is_zero(r) {
                return Some(Iv::point(0));
            }
        }
        // Unsigned left shift:
        // - `1 << k` in Rust masks `k` modulo `bits`, so it is ALWAYS in `[1, 1 << (bits - 1)]`!
        // - `x << const_s` with `x.hi <= max >> s` is `[x.lo << s, x.hi << s]`.
        if matches!(op, BinaryOp::Shl | BinaryOp::ShlUnchecked) {
            let l_is_one = matches!(
                self.def_kind(func, self.canon(l)),
                Some(OpKind::Const(ConstTree::Scalar { bits: 1, .. }))
            );
            if let Some(OpKind::Const(ConstTree::Scalar {
                bits: shift_raw,
                bytes,
            })) = self.def_kind(func, self.canon(r))
            {
                let shift = (mask(*shift_raw, *bytes) as u32) & (bits - 1);
                let l_iv = self.interval_in(l, block)?;
                if l_iv.hi() <= (max >> shift) {
                    return Iv::try_new(l_iv.lo() << shift, l_iv.hi() << shift);
                }
            }
            if l_is_one && bits >= 2 {
                return Iv::try_new(1, 1u128 << (bits - 1));
            }
            return top;
        }
        // Unsigned right shift by a constant (even when the shift-amount operand is a
        // signed `i32` or narrower integer type that `widths` does not track).
        if matches!(op, BinaryOp::Shr | BinaryOp::ShrUnchecked) {
            if let Some(OpKind::Const(ConstTree::Scalar {
                bits: shift_raw,
                bytes,
            })) = self.def_kind(func, self.canon(r))
            {
                let shift = (mask(*shift_raw, *bytes) as u32) & (bits - 1);
                let l_iv = self.interval_in(l, block).unwrap_or_else(|| Iv::full(max));
                return Some(l_iv.shr(shift));
            }
            if self.mode.is_smi() && self.widths[r].is_none() {
                let l_iv = self.interval_in(l, block)?;
                return Some(Iv::full(l_iv.hi()));
            }
        }
        let (l_iv, r_iv) = (self.interval_in(l, block)?, self.interval_in(r, block)?);
        let mut out = binary_transfer(op, l_iv, r_iv, max);
        // Same-base non-wrapping cancellation for subtraction:
        // - `(base + c1) - (base + c2)` -> point `c1 - c2` when `c1 >= c2` and no step wraps.
        // - `(r + x) - r` -> `interval_in(x, block)` when `r + x` provably cannot wrap.
        if matches!(op, BinaryOp::Sub | BinaryOp::SubUnchecked) {
            let (l_base, l_off) = self.peel_dom(func, table, block, l);
            let (r_base, r_off) = self.peel_dom(func, table, block, r);
            if l_base == r_base {
                if let Some(diff) = l_off.checked_sub(r_off) {
                    if let Ok(u) = u128::try_from(diff) {
                        if u <= max {
                            return Some(Iv::point(u));
                        }
                    }
                }
            }
            if let Some(OpKind::Binary {
                op: BinaryOp::Add | BinaryOp::AddUnchecked,
                l: al,
                r: ar,
                ty: aty,
            }) = self.def_kind(func, l)
            {
                if table.int_info(*aty) == Some((false, bits)) {
                    if let (Some(al_iv), Some(ar_iv)) =
                        (self.interval_in(*al, block), self.interval_in(*ar, block))
                    {
                        if al_iv.hi().checked_add(ar_iv.hi()).is_some_and(|s| s <= max) {
                            let rc = self.canon(r);
                            if self.canon(*al) == rc {
                                return Some(ar_iv);
                            }
                            if self.canon(*ar) == rc {
                                return Some(al_iv);
                            }
                        }
                    }
                }
            }
        }
        // Relational non-underflowing subtraction under dominating `r <=* l` (up to 3 transitive
        // hops through `entry_facts`, including `MinParam` bounds and non-wrapping `Add`
        // monotonicity `l = a + b` with `r <=* a`).
        if self.mode.is_smi()
            && matches!(op, BinaryOp::Sub | BinaryOp::SubUnchecked)
            && l_iv.lo() < r_iv.hi()
            && l_iv.hi() >= r_iv.lo()
        {
            if let Some(strict) = self.proves_le_in_block(func, table, block, r, l, bits, max) {
                let lo = if strict && l_iv.hi() > r_iv.lo() {
                    1
                } else {
                    0
                };
                let hi = l_iv.hi() - r_iv.lo();
                if let Some(refined) = Iv::try_new(lo, hi) {
                    out = refined;
                }
            }
        }
        // Relational sum cancellation: `base + x` where `x < (or <=) hi - base` (directly or
        // through a 2-step `entry_facts` chain such as `o < z <= D - r`) and `base <=* hi`
        // proves `base + x <= hi - 1` (or `<= hi`) without unsigned wrap.
        if self.mode.is_smi() && matches!(op, BinaryOp::Add | BinaryOp::AddUnchecked) {
            for (base, x) in [(l, r), (r, l)] {
                if let Some(bound) =
                    self.sum_cancel_upper_bound(func, table, block, base, x, bits, max)
                {
                    let lo = l_iv.lo().saturating_add(r_iv.lo()).min(bound);
                    if let Some(refined) = Iv::try_new(lo, bound) {
                        if refined.hi() < out.hi() {
                            out = refined;
                        }
                    }
                }
            }
        }
        // Even dividend modulo even constant `m >= 2` is always even, so `<= m - 2`.
        // Wrapping arithmetic modulo `2^bits` preserves parity (since `2^bits` is even).
        if op == BinaryOp::Rem
            && r_iv.lo() == r_iv.hi()
            && r_iv.lo() >= 2
            && (r_iv.lo() & 1) == 0
            && self.is_even_unsigned(func, table, l, 0)
        {
            out = out.clamp_hi(r_iv.lo() - 2);
        }
        Some(out)
    }

    /// Bounded 3-step relational check proving `lo <= hi` (`Some(false)`) or `lo < hi`
    /// (`Some(true)`) from `entry_facts[block]`, non-wrapping positive affine peeling (`u + k <= v
    /// => u < v`), and non-wrapping addition monotonicity (`hi = a + b` with `lo <=* a`).
    #[expect(
        clippy::too_many_arguments,
        reason = "bounded transitive <= reachability helper for SmiEstimate Sub/Add transfers"
    )]
    fn proves_le_in_block(
        &self,
        func: &Func,
        table: &TypeTable,
        block: RBlockId,
        lo: ValueId,
        hi: ValueId,
        bits: u32,
        max: u128,
    ) -> Option<bool> {
        let lo_c = self.canon(lo);
        let hi_c = self.canon(hi);
        if lo_c == hi_c {
            return Some(false);
        }
        let mut targets: Vec<ValueId> = vec![hi_c];
        if let Some(OpKind::Binary {
            op: BinaryOp::Add | BinaryOp::AddUnchecked,
            l: al,
            r: ar,
            ty: aty,
        }) = self.def_kind(func, hi_c)
        {
            if table.int_info(*aty) == Some((false, bits)) {
                if let (Some(al_iv), Some(ar_iv)) =
                    (self.interval_in(*al, block), self.interval_in(*ar, block))
                {
                    if al_iv.hi().checked_add(ar_iv.hi()).is_some_and(|s| s <= max) {
                        let alc = self.canon(*al);
                        let arc = self.canon(*ar);
                        if !targets.contains(&alc) {
                            targets.push(alc);
                        }
                        if !targets.contains(&arc) {
                            targets.push(arc);
                        }
                    }
                }
            }
        }
        if targets.contains(&lo_c) {
            return Some(false);
        }
        let facts = &self.entry_facts[block];
        let mut frontier: Vec<(ValueId, bool)> = vec![(lo_c, false)];
        let mut visited: Vec<ValueId> = vec![lo_c];
        for _depth in 0..3 {
            let mut next_frontier: Vec<(ValueId, bool)> = Vec::new();
            for &(cur, cur_strict) in &frontier {
                for &fi in facts {
                    let fact = &self.facts[fi];
                    let (Bound::Value(fx), Bound::Value(fy)) = (fact.x, fact.y) else {
                        continue;
                    };
                    if self.widths[fx] != Some(bits) || self.widths[fy] != Some(bits) {
                        continue;
                    }
                    let fxc = self.canon(fx);
                    let fyc = self.canon(fy);
                    let step_strict = if fxc == cur {
                        Some(fact.rel == Rel::Lt)
                    } else {
                        let (base, off) = self.peel_dom(func, table, block, fx);
                        (base == cur && off > 0).then_some(true)
                    };
                    let Some(step_strict) = step_strict else {
                        continue;
                    };
                    let combined_strict = cur_strict || step_strict;
                    if targets.contains(&fyc) {
                        return Some(combined_strict && fyc == hi_c);
                    }
                    if visited.len() < 16 && !visited.contains(&fyc) {
                        visited.push(fyc);
                        next_frontier.push((fyc, combined_strict));
                    }
                }
            }
            if next_frontier.is_empty() {
                break;
            }
            frontier = next_frontier;
        }
        None
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "bounded 2-step sum-cancellation upper bound helper for SmiEstimate Add transfers"
    )]
    fn sum_cancel_upper_bound(
        &self,
        func: &Func,
        table: &TypeTable,
        block: RBlockId,
        base: ValueId,
        x: ValueId,
        bits: u32,
        max: u128,
    ) -> Option<u128> {
        let base_c = self.canon(base);
        let x_c = self.canon(x);
        let facts = &self.entry_facts[block];
        let mut frontier: Vec<(ValueId, bool)> = vec![(x_c, false)];
        let mut visited: Vec<ValueId> = vec![x_c];
        let mut best: Option<u128> = None;
        for _depth in 0..2 {
            let mut next_frontier: Vec<(ValueId, bool)> = Vec::new();
            for &(cur, cur_strict) in &frontier {
                for &fi in facts {
                    let fact = &self.facts[fi];
                    let (Bound::Value(fx), Bound::Value(fy)) = (fact.x, fact.y) else {
                        continue;
                    };
                    if self.widths[fx] != Some(bits) || self.widths[fy] != Some(bits) {
                        continue;
                    }
                    if self.canon(fx) != cur {
                        continue;
                    }
                    let fyc = self.canon(fy);
                    let strict = cur_strict || fact.rel == Rel::Lt;
                    let sub_pair = match self.def_kind(func, fyc) {
                        Some(OpKind::Binary {
                            op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                            l: hi,
                            r: sub_base,
                            ty: sty,
                        }) => Some((*hi, *sub_base, *sty)),
                        Some(OpKind::Field {
                            base: fb,
                            variant: None,
                            field: 0,
                        }) => match self.def_kind(func, self.canon(*fb)) {
                            Some(OpKind::Binary {
                                op: BinaryOp::SubWithOverflow,
                                l: hi,
                                r: sub_base,
                                ty: sty,
                            }) => Some((*hi, *sub_base, *sty)),
                            _ => None,
                        },
                        _ => None,
                    };
                    if let Some((hi, sub_base, sty)) = sub_pair {
                        if table.int_info(sty) == Some((false, bits))
                            && self.canon(sub_base) == base_c
                            && self
                                .proves_le_in_block(func, table, block, base_c, hi, bits, max)
                                .is_some()
                        {
                            if let Some(hi_iv) = self.interval_in(hi, block) {
                                let bound = if strict {
                                    hi_iv.hi().checked_sub(1)
                                } else {
                                    Some(hi_iv.hi())
                                };
                                if let Some(b) = bound {
                                    best = Some(best.map_or(b, |prev| prev.min(b)));
                                }
                            }
                        }
                    }
                    if visited.len() < 16 && !visited.contains(&fyc) {
                        visited.push(fyc);
                        next_frontier.push((fyc, strict));
                    }
                }
            }
            if next_frontier.is_empty() {
                break;
            }
            frontier = next_frontier;
        }
        best
    }

    /// Whether an unsigned integer value is provably even (low bit 0). Wrapping arithmetic modulo
    /// `2^bits` (`bits >= 1`) preserves parity, so no overflow precondition is required.
    pub(super) fn is_even_unsigned(
        &self,
        func: &Func,
        table: &TypeTable,
        v: ValueId,
        depth: u8,
    ) -> bool {
        if depth >= 6 {
            return false;
        }
        let canon = self.canon(v);
        match self.def_kind(func, canon) {
            Some(OpKind::Const(ConstTree::Scalar { bits: val, bytes })) => {
                (mask(*val, *bytes) & 1) == 0
            }
            Some(OpKind::Copy(src) | OpKind::Move(src)) => {
                self.is_even_unsigned(func, table, *src, depth + 1)
            }
            Some(OpKind::Binary { op, l, r, ty }) if matches!(table.int_info(*ty), Some((false, bits)) if bits >= 1) =>
            {
                let bits = table.int_info(*ty).map_or(32, |(_, b)| b);
                match op {
                    BinaryOp::Add
                    | BinaryOp::AddUnchecked
                    | BinaryOp::Sub
                    | BinaryOp::SubUnchecked => {
                        self.is_even_unsigned(func, table, *l, depth + 1)
                            && self.is_even_unsigned(func, table, *r, depth + 1)
                    }
                    BinaryOp::Mul | BinaryOp::MulUnchecked => {
                        self.is_even_unsigned(func, table, *l, depth + 1)
                            || self.is_even_unsigned(func, table, *r, depth + 1)
                    }
                    BinaryOp::Shl | BinaryOp::ShlUnchecked => {
                        matches!(
                            self.def_kind(func, self.canon(*r)),
                            Some(OpKind::Const(ConstTree::Scalar { bits: s, bytes }))
                                if ((mask(*s, *bytes) as u32) & (bits - 1)) >= 1
                        )
                    }
                    BinaryOp::Rem => {
                        self.is_even_unsigned(func, table, *l, depth + 1)
                            && self.is_even_unsigned(func, table, *r, depth + 1)
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Collects surviving fact and disequality indices holding just before `op_index` in `block`
    /// (`op_index == usize::MAX` collects all surviving facts holding at `block`'s terminator).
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

    /// Evaluates an integer comparison `OpKind::Binary { op: Lt | Le | Gt | Ge | Eq | Ne, l, r, ty }`
    /// when proven operand intervals or non-wrapping same-base relations decide the outcome for
    /// every reachable runtime value.
    #[expect(
        clippy::too_many_arguments,
        reason = "evaluates one comparison op against both unsigned and optional signed interval analyses"
    )]
    pub(super) fn interval_comparison(
        &self,
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
        signed: Option<&SignedAnalysis>,
        block: RBlockId,
        op_index: usize,
        deleted: &BTreeSet<OpSite>,
        kind: &OpKind,
    ) -> Option<(bool, Option<ClosedWitness>)> {
        let &OpKind::Binary { op, l, r, ty } = kind else {
            return None;
        };
        let cmp_op = CmpOp::from_binary(op)?;
        let (is_signed, bits) = table.int_info(ty)?;
        // Operand signedness and bit-width must match the comparison type exactly.
        if is_signed {
            let sa = signed?;
            if sa.width(l) != Some(bits) || sa.width(r) != Some(bits) {
                return None;
            }
            return sa.interval_comparison(
                func, table, self, block, op_index, deleted, cmp_op, l, r, ty, bits,
            );
        }
        if self.widths[l] != Some(bits) || self.widths[r] != Some(bits) {
            return None;
        }

        let (active_facts, active_ne) = self.active_facts_at(block, op_index, deleted);
        let orig_l_iv = self.interval_under_in(l, block, &active_facts, &active_ne)?;
        let orig_r_iv = self.interval_under_in(r, block, &active_facts, &active_ne)?;
        let l_iv = self.refine_sub_interval_under(
            func,
            table,
            interns,
            block,
            l,
            bits,
            orig_l_iv,
            &active_facts,
            &active_ne,
        );
        let r_iv = self.refine_sub_interval_under(
            func,
            table,
            interns,
            block,
            r,
            bits,
            orig_r_iv,
            &active_facts,
            &active_ne,
        );

        // 1. Direct interval comparison (all pairs `(x, y) in Iv(l) x Iv(r)` agree).
        if let Some(result) =
            eval_interval_cmp(cmp_op, (l_iv.lo(), l_iv.hi()), (r_iv.lo(), r_iv.hi()))
        {
            let witness = if orig_l_iv.lo() == orig_l_iv.hi() && orig_r_iv.lo() == orig_r_iv.hi() {
                IntBytes::from_bits(bits).map(|bytes| ClosedWitness::ConstFold {
                    op: cmp_op,
                    ty,
                    l: ScalarBits {
                        bits: orig_l_iv.lo(),
                        bytes,
                    },
                    r: ScalarBits {
                        bits: orig_r_iv.lo(),
                        bytes,
                    },
                    result,
                })
            } else {
                None
            };
            return Some((result, witness));
        }

        // 2. Disequality fact `v != c` against a singleton interval.
        if matches!(cmp_op, CmpOp::Eq | CmpOp::Ne) {
            let check_ne = |var: ValueId, pt: u128| {
                let vc = self.canon(var);
                active_ne
                    .iter()
                    .any(|&ni| self.canon(self.ne_facts[ni].v) == vc && self.ne_facts[ni].c == pt)
            };
            let proven_ne = (r_iv.lo() == r_iv.hi() && check_ne(l, r_iv.lo()))
                || (l_iv.lo() == l_iv.hi() && check_ne(r, l_iv.lo()));
            if proven_ne {
                return Some((cmp_op == CmpOp::Ne, None));
            }
        }

        // 3. Same-base non-wrapping offset peeling (e.g. `g = d + 8; g < d` -> `false`).
        let (l_base, l_off) = self.peel_dom_under(func, table, block, l, &active_facts, &active_ne);
        let (r_base, r_off) = self.peel_dom_under(func, table, block, r, &active_facts, &active_ne);
        if l_base == r_base {
            return Some((eval_cmp_ord(cmp_op, l_off.cmp(&r_off)), None));
        }

        // 4. Non-wrapping `(base + delta) op base` or `(base - delta) op base` (and symmetric).
        let max = width_max(bits);
        if let Some(res) = self.nonwrapping_rel_cmp(
            func,
            table,
            block,
            &active_facts,
            &active_ne,
            cmp_op,
            l,
            r,
            bits,
            max,
        ) {
            return Some((res, None));
        }
        let flipped = flip_cmp(cmp_op);
        if let Some(res) = self.nonwrapping_rel_cmp(
            func,
            table,
            block,
            &active_facts,
            &active_ne,
            flipped,
            r,
            l,
            bits,
            max,
        ) {
            return Some((res, None));
        }

        // 5. Dominating relational fact implication (`x < y` => `x <= y`, `x != y`, `x + 1 <= y`).
        let lc = self.canon(l);
        let rc = self.canon(r);
        if lc != rc {
            if let Some(res) = self.relational_fact_cmp(&active_facts, cmp_op, bits, lc, 0, rc, 0) {
                return Some((res, None));
            }
        }
        if l_base != r_base && ((l_base, l_off) != (lc, 0) || (r_base, r_off) != (rc, 0)) {
            if let Some(res) =
                self.relational_fact_cmp(&active_facts, cmp_op, bits, l_base, l_off, r_base, r_off)
            {
                return Some((res, None));
            }
        }

        None
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "refines unsigned subtraction intervals under active relational guards in Phase 2"
    )]
    fn refine_sub_interval_under(
        &self,
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
        block: RBlockId,
        v: ValueId,
        bits: u32,
        orig: Iv,
        active_facts: &[usize],
        active_ne: &[usize],
    ) -> Iv {
        let vc = self.canon(v);
        let Some((a, b)) = (match self.def_kind(func, vc) {
            Some(OpKind::Binary {
                op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                l,
                r,
                ty,
            }) if table.int_info(*ty) == Some((false, bits)) => Some((*l, *r)),
            Some(OpKind::Intrinsic { name, args, .. })
                if args.len() == 2
                    && interns.is_some_and(|i| {
                        matches!(i.str(*name), Some("unchecked_sub" | "wrapping_sub"))
                    }) =>
            {
                Some((args[0], args[1]))
            }
            _ => None,
        }) else {
            return orig;
        };
        if self.widths[a] != Some(bits) || self.widths[b] != Some(bits) {
            return orig;
        }
        let Some(a_iv) = self.interval_under_in(a, block, active_facts, active_ne) else {
            return orig;
        };
        let Some(b_iv) = self.interval_under_in(b, block, active_facts, active_ne) else {
            return orig;
        };
        if a_iv.hi() < b_iv.lo() {
            return orig;
        }
        let ac = self.canon(a);
        let bc = self.canon(b);
        let (mut lt_ba, mut le_ba) = (false, false);
        for &fi in active_facts {
            let fact = &self.facts[fi];
            let (Bound::Value(vx), Bound::Value(vy)) = (fact.x, fact.y) else {
                continue;
            };
            if self.widths[vx] != Some(bits) || self.widths[vy] != Some(bits) {
                continue;
            }
            if self.canon(vx) == bc && self.canon(vy) == ac {
                match fact.rel {
                    Rel::Lt => lt_ba = true,
                    Rel::Le => le_ba = true,
                }
            }
        }
        if !lt_ba && !le_ba {
            return orig;
        }
        let hi = a_iv.hi() - b_iv.lo();
        let lo = if lt_ba && hi >= 1 { 1 } else { 0 };
        Iv::try_new(orig.lo().max(lo), orig.hi().min(hi)).unwrap_or(orig)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "evaluates peeled affine pair against active dominating relational facts"
    )]
    fn relational_fact_cmp(
        &self,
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
            let (Bound::Value(vx), Bound::Value(vy)) = (fact.x, fact.y) else {
                continue;
            };
            if self.widths[vx] != Some(bits) || self.widths[vy] != Some(bits) {
                continue;
            }
            let cx = self.canon(vx);
            let cy = self.canon(vy);
            if cx == a && cy == b {
                rels.ab.record(fact.rel);
            } else if cx == b && cy == a {
                rels.ba.record(fact.rel);
            }
        }
        eval_relational_delta(cmp_op, a_off, b_off, rels)
    }

    /// Checks whether `lhs` is a non-wrapping `rhs + delta` or non-underflowing `rhs - delta`
    /// whose `delta` interval decides `lhs cmp_op rhs`.
    #[expect(
        clippy::too_many_arguments,
        reason = "relational comparison helper sharing active facts and operand bounds"
    )]
    pub(super) fn nonwrapping_rel_cmp(
        &self,
        func: &Func,
        table: &TypeTable,
        block: RBlockId,
        facts: &[usize],
        ne_facts: &[usize],
        cmp_op: CmpOp,
        lhs: ValueId,
        rhs: ValueId,
        bits: u32,
        max: u128,
    ) -> Option<bool> {
        let OpKind::Binary { op, l, r, ty } = self.def_kind(func, lhs)? else {
            return None;
        };
        if table.int_info(*ty) != Some((false, bits)) {
            return None;
        }
        let rc = self.canon(rhs);
        match op {
            BinaryOp::Add | BinaryOp::AddUnchecked => {
                let (a_iv, b_iv) = (
                    self.interval_under_in(*l, block, facts, ne_facts)?,
                    self.interval_under_in(*r, block, facts, ne_facts)?,
                );
                if a_iv.hi().checked_add(b_iv.hi()).is_none_or(|s| s > max) {
                    return None;
                }
                let delta = if self.canon(*l) == rc {
                    b_iv
                } else if self.canon(*r) == rc {
                    a_iv
                } else {
                    return None;
                };
                // `(rhs + delta) op rhs` <=> `delta op 0`.
                eval_interval_cmp(cmp_op, (delta.lo(), delta.hi()), (0, 0))
            }
            BinaryOp::Sub | BinaryOp::SubUnchecked => {
                if self.canon(*l) != rc {
                    return None;
                }
                let (a_iv, b_iv) = (
                    self.interval_under_in(*l, block, facts, ne_facts)?,
                    self.interval_under_in(*r, block, facts, ne_facts)?,
                );
                if a_iv.lo() < b_iv.hi() {
                    return None;
                }
                // `(rhs - delta) op rhs` <=> `0 op delta`.
                eval_interval_cmp(cmp_op, (0, 0), (b_iv.lo(), b_iv.hi()))
            }
            _ => None,
        }
    }

    /// Tries to fold an `RTerm::Switch` whose scrutinee is a folded boolean comparison or has a
    /// proven interval selecting a unique target arm (including proving all cases out of range).
    #[expect(
        clippy::too_many_arguments,
        reason = "evaluates one Switch terminator against folded bools and unsigned/signed intervals"
    )]
    pub(super) fn try_fold_switch(
        &self,
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
        signed: Option<&SignedAnalysis>,
        block: RBlockId,
        deleted: &BTreeSet<OpSite>,
        folded_bools: &BTreeMap<ValueId, bool>,
        scrut: ValueId,
        scrut_ty: TypeId,
        cases: &[SwitchCase],
        default: &BlockTarget,
    ) -> Option<(BlockTarget, ClosedWitness, bool)> {
        let bytes = scrut_byte_width(table, scrut_ty)?;
        let raw_bytes = bytes.as_u8();
        let make_witness = |sample_bits: u128, taken: &BlockTarget| ClosedWitness::BranchFold {
            scrut: sample_bits,
            bytes,
            cases: cases
                .iter()
                .map(|case| (case.value, case.target.block))
                .collect(),
            default: default.block,
            taken: taken.block,
        };

        // 1. Folded boolean comparison (or `Not` thereof).
        if is_bool_ty(table, scrut_ty) {
            if let Some(b) = resolve_folded_bool(func, self, folded_bools, scrut) {
                let bits = u128::from(b);
                let masked = mask(bits, raw_bytes);
                let taken = cases
                    .iter()
                    .find(|case| mask(case.value, raw_bytes) == masked)
                    .map(|case| case.target.clone())
                    .unwrap_or_else(|| default.clone());
                let witness = make_witness(bits, &taken);
                return Some((taken, witness, true));
            }
        }

        // 2. Integer interval unique-target / out-of-range switch folding.
        let (is_signed, bits) = table.int_info(scrut_ty)?;
        if !is_signed {
            if self.widths[scrut] != Some(bits) {
                return None;
            }
            let (term_facts, term_ne_facts) = self.active_facts_at(block, usize::MAX, deleted);
            let orig_iv = self.interval_under_in(scrut, block, &term_facts, &term_ne_facts)?;
            let iv = self.refine_sub_interval_under(
                func,
                table,
                interns,
                block,
                scrut,
                bits,
                orig_iv,
                &term_facts,
                &term_ne_facts,
            );
            let (taken, sample_bits) =
                unique_unsigned_switch_target(iv, bits, raw_bytes, cases, default)?;
            let witness = make_witness(sample_bits, &taken);
            Some((taken, witness, false))
        } else {
            let sa = signed?;
            if sa.width(scrut) != Some(bits) {
                return None;
            }
            let siv = sa.interval_at_term(self, block, deleted, scrut)?;
            let (taken, sample_bits) =
                unique_signed_switch_target(siv, bits, raw_bytes, cases, default)?;
            let witness = make_witness(sample_bits, &taken);
            Some((taken, witness, false))
        }
    }

    /// Infers downward-monotone loop parameters: a loop header param `p` whose non-backedge
    /// incoming arguments all satisfy a dominating fact `arg < L` (or `arg <= L`) and whose
    /// backedge incoming arguments decrement `p` by a non-underflowing constant (`p - k` with
    /// `p >= k` at the backedge) maintains `p < L` (or `p <= L`) inside the loop!
    pub(super) fn compute_downward_bounds(&mut self, func: &Func, table: &TypeTable) {
        if func.blocks.len() <= 1 {
            return;
        }
        let mut pred_needed: Option<IndexVec<RBlockId, bool>> = None;
        for &header in &self.doms.rpo {
            if header.0 == 0 || self.doms.preds[header].len() < 2 {
                continue;
            }
            if func.blocks[header]
                .params
                .iter()
                .any(|&p| self.widths[p].is_some())
                && self.doms.preds[header]
                    .iter()
                    .any(|&p| self.doms.dominates(header, p))
            {
                let needed = pred_needed
                    .get_or_insert_with(|| IndexVec::from_elem(false, func.blocks.len()));
                for &p in &self.doms.preds[header] {
                    needed[p] = true;
                }
            }
        }
        let Some(pred_needed) = pred_needed else {
            return;
        };
        let incoming = Cfg::incoming_edges(func);
        let term_facts: IndexVec<RBlockId, Vec<usize>> =
            IndexVec::from_fn(func.blocks.len(), |b| {
                if pred_needed[b] {
                    self.term_facts(b)
                } else {
                    Vec::new()
                }
            });
        let term_ne_facts: IndexVec<RBlockId, Vec<usize>> =
            IndexVec::from_fn(func.blocks.len(), |b| {
                if pred_needed[b] {
                    self.term_ne_facts(b)
                } else {
                    Vec::new()
                }
            });

        for &header in &self.doms.rpo {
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
                let max = width_max(bits);
                let param_c = self.canon(param);
                let mut entry_args: Vec<(RBlockId, ValueId)> = Vec::new();
                let mut has_back = false;
                let mut back_ok = true;

                for (pred, args) in &incoming[h] {
                    let Some(&arg) = args.get(pos) else {
                        back_ok = false;
                        break;
                    };
                    let is_back = self.doms.dominates(header, *pred);
                    if !is_back {
                        entry_args.push((*pred, arg));
                        continue;
                    }
                    has_back = true;
                    let arg_c = self.canon(arg);
                    if arg_c == param_c {
                        continue;
                    }
                    // Backedge must be `param - k` with `param >= k` proven at `pred`!
                    let dec_ok = match self.def_kind(func, arg_c) {
                        Some(OpKind::Binary {
                            op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                            l,
                            r,
                            ty,
                        }) if matches!(table.int_info(*ty), Some((false, _)))
                            && self.canon(*l) == param_c =>
                        {
                            match self.def_kind(func, self.canon(*r)) {
                                Some(OpKind::Const(ConstTree::Scalar { bits: kb, bytes })) => {
                                    let k = mask(*kb, *bytes).min(max);
                                    k >= 1
                                        && self
                                            .interval_under(
                                                param,
                                                &term_facts[*pred],
                                                &term_ne_facts[*pred],
                                            )
                                            .is_some_and(|iv| iv.lo() >= k)
                                }
                                _ => false,
                            }
                        }
                        _ => false,
                    };
                    if !dec_ok {
                        back_ok = false;
                        break;
                    }
                }

                if !has_back || !back_ok || entry_args.is_empty() {
                    continue;
                }

                // Check if every entry edge shares a dominating upper bound `(len_canon, rel)`
                // (either via a dominating `Fact` on `entry_arg`, or `entry_arg == len_canon`!).
                let Some((first_pred, first_arg)) = entry_args.first().copied() else {
                    continue;
                };
                let first_c = self.canon(first_arg);
                // Candidate 1: `first_arg` is bounded by a dominating `Fact` at `first_pred`.
                for &fi in &term_facts[first_pred] {
                    let fact = &self.facts[fi];
                    if fact.synthetic_interval_only {
                        continue;
                    }
                    let (Bound::Value(fx), Bound::Value(fy)) = (fact.x, fact.y) else {
                        continue;
                    };
                    if self.canon(fx) != first_c {
                        continue;
                    }
                    let fact_block = match fact.site {
                        Site::Edge { target, .. } => target,
                        Site::Assert { block, .. } => block,
                    };
                    if !self.doms.dominates(fact_block, header) {
                        continue;
                    }
                    let len_c = self.canon(fy);
                    let strict = fact.rel == Rel::Lt;
                    let all_match = entry_args.iter().skip(1).all(|&(ep, ea)| {
                        let eac = self.canon(ea);
                        eac == first_c
                            || term_facts[ep].iter().any(|&efi| {
                                let ef = &self.facts[efi];
                                !ef.synthetic_interval_only
                                    && matches!((ef.x, ef.y), (Bound::Value(x), Bound::Value(y))
                                        if self.canon(x) == eac
                                            && self.canon(y) == len_c
                                            && (!strict || ef.rel == Rel::Lt))
                            })
                    });
                    if all_match {
                        self.downward_bounds.push(DownwardBound {
                            param: param_c,
                            header,
                            len_canon: len_c,
                            origin: DownwardOrigin::EntryFact {
                                site: fact.site,
                                rel: fact.rel,
                            },
                        });
                    }
                }
                // Candidate 2: every entry edge passes the EXACT same canonical value `L` (e.g.
                // `let mut k = s; while k > 0 { k -= 1; a[k]; }`): then `param <= L` holds in
                // `header`, so in any `param >= 1` branch `param - 1 < L`!
                if entry_args.iter().all(|&(_, ea)| self.canon(ea) == first_c) {
                    self.downward_bounds.push(DownwardBound {
                        param: param_c,
                        header,
                        len_canon: first_c,
                        origin: DownwardOrigin::EntryEqualsLen,
                    });
                }
            }
        }
    }
}

/// Strongest known order bound (`None` < `Le` < `Lt`) in one direction.
#[derive(Clone, Copy, Default, Eq, PartialEq)]
pub(super) enum RelBound {
    #[default]
    None,
    Le,
    Lt,
}

impl RelBound {
    pub(super) fn record(&mut self, rel: Rel) {
        match rel {
            Rel::Lt => *self = Self::Lt,
            Rel::Le if *self == Self::None => *self = Self::Le,
            Rel::Le => {}
        }
    }
}

/// Strongest known dominating order relations in both directions between two values `(a, b)`.
#[derive(Clone, Copy, Default)]
pub(super) struct PairRelations {
    pub(super) ab: RelBound,
    pub(super) ba: RelBound,
}

/// Decides `(a + a_off) cmp_op (b + b_off)` over non-wrapping integers from active relational
/// facts between `a` and `b`. Returns `None` on contradictory (unreachable) fact sets.
pub(super) fn eval_relational_delta(
    cmp_op: CmpOp,
    a_off: i128,
    b_off: i128,
    rels: PairRelations,
) -> Option<bool> {
    if rels.ab == RelBound::None && rels.ba == RelBound::None {
        return None;
    }
    if matches!(
        (rels.ab, rels.ba),
        (RelBound::Lt, RelBound::Lt | RelBound::Le) | (RelBound::Le, RelBound::Lt)
    ) {
        return None;
    }
    let diff = a_off.checked_sub(b_off)?;
    let upper = match rels.ab {
        RelBound::Lt => diff.checked_sub(1),
        RelBound::Le => Some(diff),
        RelBound::None => None,
    };
    let lower = match rels.ba {
        RelBound::Lt => diff.checked_add(1),
        RelBound::Le => Some(diff),
        RelBound::None => None,
    };
    if let (Some(lo), Some(hi)) = (lower, upper) {
        if lo > hi {
            return None;
        }
    }
    if upper.is_some_and(|u| u < 0) {
        return Some(eval_cmp_ord(cmp_op, Ordering::Less));
    }
    if lower.is_some_and(|lo| lo > 0) {
        return Some(eval_cmp_ord(cmp_op, Ordering::Greater));
    }
    if lower == Some(0) && upper == Some(0) {
        return Some(eval_cmp_ord(cmp_op, Ordering::Equal));
    }
    if upper.is_some_and(|u| u <= 0) {
        return match cmp_op {
            CmpOp::Le => Some(true),
            CmpOp::Gt => Some(false),
            _ => None,
        };
    }
    if lower.is_some_and(|lo| lo >= 0) {
        return match cmp_op {
            CmpOp::Ge => Some(true),
            CmpOp::Lt => Some(false),
            _ => None,
        };
    }
    None
}
