//! Unsigned interval fixpoint, transfer functions, comparison folding, and downward-bound proofs.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use mires_object::index_vec::IndexVec;

use crate::analysis::heap::{global_vec_elem_ty, is_vec_len_field};
use crate::jir::interns::Interns;
use crate::jir::repr::{BlockTarget, Func, OpKind, RBlockId, SwitchCase, ValueId};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, StandardOperation, TypeId, UnaryOp,
};
use crate::jir::types::TypeKind;
use crate::jir::TypeTable;

use super::super::cfg::{mask, Cfg};
use super::super::witness::{CmpOp, IntBytes, ScalarBits, Witness};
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
    pub(super) fn compute_intervals(&mut self, ctx: RangeInputs<'_>) {
        const WIDEN: usize = 3;
        const CAP: usize = 24;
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
                        let next = self.transfer(ctx, block, result, &op.kind, bits);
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

        let mut pending_slots: Vec<Option<(Iv, Option<u128>)>> = vec![None; func.values.len()];
        let mut pending_keys: Vec<ValueId> = Vec::new();
        let mut stable = false;
        for round in 0..CAP {
            let mut changed = false;

            // Parameters first: join every edge's refined contribution.
            for &(block, param, arg) in &param_edges {
                let Some((contribution, cap)) =
                    self.refine(ctx, block, arg, &term_facts[block], &term_ne_facts[block])
                else {
                    continue;
                };
                let slot = &mut pending_slots[param.0 as usize];
                match slot {
                    Some((iv, caps)) => {
                        *iv = iv.join(contribution);
                        *caps = (*caps).max(cap);
                    }
                    None => {
                        *slot = Some((contribution, cap));
                        pending_keys.push(param);
                    }
                }
            }
            for param in pending_keys.drain(..) {
                let (joined, cap) = pending_slots[param.0 as usize]
                    .take()
                    .expect("invariant: pending_keys tracks populated pending_slots");
                let slot = &mut self.intervals[param];
                let mut next = match *slot {
                    Some(old) => old.join(joined),
                    None => joined,
                };
                // The widening round: a parameter still growing jumps to the tightest fact cap
                // among its edges, or its full type range when no fact bounds it, so a counted
                // loop converges instead of crawling one trip per round. Preserve `lo` for upward
                // loops (e.g. `16..64` or `size = 1; while size < n * 4 { size <<= 1; }`) so
                // non-wrapping subtractions (`p - 16`, `size - 1`) remain provable.
                if round >= WIDEN {
                    let bits = self.widths[param].expect("joined params are unsigned");
                    if slot.is_some_and(|old| old.hi() < next.hi()) {
                        next = next.widen_hi(cap.unwrap_or(width_max(bits)));
                    }
                    if slot.is_some_and(|old| next.lo() < old.lo()) {
                        next = next.widen_lo_to_zero();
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
                    let next = self.transfer(ctx, block, result, &op.kind, bits);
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
                    self.intervals[result] = self.transfer(ctx, block, result, &op.kind, bits);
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
                    Bound::Value(y) => self.interval(y).map(Iv::hi),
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
                    Bound::Value(x) => self.interval(x).map(Iv::lo),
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
        let mut iv = self.interval_at(v, block)?;
        let canon = self.canon(v);
        for &index in facts {
            let fact = &self.facts[index];
            if matches!(fact.x, Bound::Value(x) if self.canon(x) == canon) {
                let bound_hi = match fact.y {
                    Bound::Value(y) => self.interval_at(y, block).map(Iv::hi),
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
                    Bound::Value(x) => self.interval_at(x, block).map(Iv::lo),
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
        Some(iv)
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
    /// induction back-edges `base + k` and doubling back-edges `base << 1` where a fact bounds
    /// `base`). The clamp is also returned as the widening bound for the parameter it feeds.
    pub(super) fn refine(
        &self,
        ctx: RangeInputs<'_>,
        block: RBlockId,
        arg: ValueId,
        facts: &[usize],
        ne_facts: &[usize],
    ) -> Option<(Iv, Option<u128>)> {
        let func = ctx.func;
        let table = ctx.table;
        let mut iv = self.interval_under_in(arg, block, facts, ne_facts)?;
        let mut cap: Option<u128> = None;
        for &index in facts {
            let fact = &self.facts[index];
            let Bound::Value(x) = fact.x else {
                continue;
            };
            if self.canon(x) != self.canon(arg) {
                continue;
            }
            let bound_hi = match fact.y {
                Bound::Value(y) => {
                    let Some(bound) = self.interval_at(y, block) else {
                        continue;
                    };
                    bound.hi()
                }
                Bound::Const(c) => c,
            };
            if fact.rel == Rel::Lt && bound_hi == 0 {
                continue;
            }
            let bound = match fact.rel {
                Rel::Le => bound_hi,
                Rel::Lt => bound_hi - 1,
            };
            cap = Some(cap.map_or(bound, |current| current.min(bound)));
        }
        // Stepped loop back-edge: `arg = base + k` where `facts` caps `base <= B`, so `arg <= B + k`.
        let stepped_add = match self.def_kind(func, self.canon(arg)) {
            Some(OpKind::Binary {
                op: BinaryOp::Add | BinaryOp::AddUnchecked,
                l,
                r,
                ty,
            }) => Some((*l, *r, *ty)),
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
                let const_of = |side: ValueId| match self.def_kind(func, self.canon(side)) {
                    Some(OpKind::Const(ConstTree::Scalar { bits: v, bytes })) => {
                        Some(mask(*v, *bytes).min(max))
                    }
                    _ => None,
                };
                if let Some((base, k)) = match (const_of(l), const_of(r)) {
                    (None, Some(k)) => Some((l, k)),
                    (Some(k), None) => Some((r, k)),
                    _ => None,
                } {
                    let base_canon = self.canon(base);
                    let mut base_cap: Option<u128> = None;
                    for &index in facts {
                        let fact = &self.facts[index];
                        let Bound::Value(x) = fact.x else { continue };
                        if self.canon(x) != base_canon {
                            continue;
                        }
                        let bound_hi = match fact.y {
                            Bound::Value(y) => self.interval_at(y, block).map(Iv::hi),
                            Bound::Const(c) => Some(c),
                        };
                        let Some(bound_hi) = bound_hi else { continue };
                        if fact.rel == Rel::Lt && bound_hi == 0 {
                            continue;
                        }
                        let b = match fact.rel {
                            Rel::Le => bound_hi,
                            Rel::Lt => bound_hi - 1,
                        };
                        base_cap = Some(base_cap.map_or(b, |c| c.min(b)));
                    }
                    if let Some(b_hi) = base_cap {
                        if let Some(stepped_cap) = b_hi.checked_add(k).filter(|&s| s <= max) {
                            cap = Some(cap.map_or(stepped_cap, |c| c.min(stepped_cap)));
                        }
                    }
                    if let Some(base_iv) = self.interval_under_in(base, block, facts, ne_facts) {
                        if let Some(sum_hi) = base_iv.hi().checked_add(k).filter(|&s| s <= max) {
                            let sum_lo = base_iv.lo() + k;
                            iv = iv.intersect_upper_with_floor(sum_lo, sum_hi);
                        }
                    }
                }
            }
        }
        // Scaling loop back-edge: `arg = base << const_s` or `const_c * base` where `facts` caps
        // `base * scale <= max`.
        if let Some(AffineDef::Scale { base, scale, bits }) = self
            .affine_def(arg)
            .or_else(|| self.affine_def(self.canon(arg)))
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
        Some((iv, cap))
    }

    /// The interval an op's result takes from its operands; `None` when an operand is still
    /// unknown (bottom), so optimism survives until the fixpoint fills it in.
    pub(super) fn transfer(
        &self,
        ctx: RangeInputs<'_>,
        block: RBlockId,
        result: ValueId,
        kind: &OpKind,
        bits: u32,
    ) -> Option<Iv> {
        let func = ctx.func;
        let table = ctx.table;
        let max = width_max(bits);
        let top = Some(Iv::full(max));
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
            } => Some(self.metadata_interval(ctx, block, *v, bits)),
            OpKind::Binary { op, l, r, ty } => {
                if !matches!(table.int_info(*ty), Some((false, w)) if w == bits) {
                    return top;
                }
                self.transfer_unsigned_binary(func, table, block, *op, *l, *r, bits, max)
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
                        _ => None,
                    };
                    if let Some(op) = bin_op {
                        return self.transfer_unsigned_binary(
                            func, table, block, op, args[0], args[1], bits, max,
                        );
                    }
                }
                if !self.mode.is_smi() {
                    return top;
                }
                match iname {
                    "ctlz" | "ctlz_nonzero" | "cttz" | "cttz_nonzero" | "ctpop" => {
                        Some(Iv::full(128u128.min(max)))
                    }
                    "saturating_add" if args.len() == 2 => {
                        let (l_iv, r_iv) = (
                            self.interval_in(args[0], block)?,
                            self.interval_in(args[1], block)?,
                        );
                        Iv::try_new(
                            l_iv.lo().saturating_add(r_iv.lo()).min(max),
                            l_iv.hi().saturating_add(r_iv.hi()).min(max),
                        )
                    }
                    "saturating_sub" if args.len() == 2 => {
                        let (l_iv, r_iv) = (
                            self.interval_in(args[0], block)?,
                            self.interval_in(args[1], block)?,
                        );
                        Iv::try_new(
                            l_iv.lo().saturating_sub(r_iv.hi()),
                            l_iv.hi().saturating_sub(r_iv.lo()),
                        )
                    }
                    "integer_min"
                        if args.len() == 2
                            && self.widths[args[0]] == Some(bits)
                            && self.widths[args[1]] == Some(bits) =>
                    {
                        let (l_iv, r_iv) = (
                            self.interval_in(args[0], block)?,
                            self.interval_in(args[1], block)?,
                        );
                        Iv::try_new(l_iv.lo().min(r_iv.lo()), l_iv.hi().min(r_iv.hi()))
                    }
                    "integer_max"
                        if args.len() == 2
                            && self.widths[args[0]] == Some(bits)
                            && self.widths[args[1]] == Some(bits) =>
                    {
                        let (l_iv, r_iv) = (
                            self.interval_in(args[0], block)?,
                            self.interval_in(args[1], block)?,
                        );
                        Iv::try_new(l_iv.lo().max(r_iv.lo()), l_iv.hi().max(r_iv.hi()))
                    }
                    _ if args.len() == 2 => {
                        let mapped = match iname {
                            "wrapping_add" | "unchecked_add" => Some(BinaryOp::Add),
                            "wrapping_sub" | "unchecked_sub" => Some(BinaryOp::Sub),
                            "unchecked_div" | "exact_div" => Some(BinaryOp::Div),
                            "unchecked_rem" => Some(BinaryOp::Rem),
                            "disjoint_bitor" => Some(BinaryOp::BitOr),
                            "unchecked_shl" => Some(BinaryOp::Shl),
                            "unchecked_shr" => Some(BinaryOp::Shr),
                            _ => None,
                        };
                        match mapped {
                            Some(bin) if self.widths[args[0]] == Some(bits) => self
                                .transfer_unsigned_binary(
                                    func, table, block, bin, args[0], args[1], bits, max,
                                ),
                            _ => top,
                        }
                    }
                    _ => top,
                }
            }
            OpKind::Call { semantic, args, .. } if self.mode.is_smi() && bits >= 2 => {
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
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } if self.mode.is_smi() && bits >= 2 => {
                let base_ty = func.values[*base].ty;
                if ctx
                    .interns
                    .is_some_and(|i| is_vec_len_field(table, i, base_ty, *field))
                {
                    self.vec_len_bound(table, base_ty, bits).or(top)
                } else {
                    top
                }
            }
            OpKind::Deref(ptr) => self
                .const_array_element_interval(func, table, ctx.arena_facts, *ptr, max)
                .or(top),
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

    #[expect(
        clippy::too_many_arguments,
        reason = "shared unsigned binary interval transfer for Binary ops and wrapping/unchecked intrinsics"
    )]
    pub(super) fn transfer_unsigned_binary(
        &self,
        func: &Func,
        table: &TypeTable,
        block: RBlockId,
        op: BinaryOp,
        l: ValueId,
        r: ValueId,
        bits: u32,
        max: u128,
    ) -> Option<Iv> {
        let top = Some(Iv::full(max));
        // A mask bounds the result even while the other operand is still bottom: for
        // unsigned integers `x & m <= m`. This matters for shifts whose dynamic amount
        // the interval domain cannot model, followed by a constant array-index mask.
        if op == BinaryOp::BitAnd {
            return Some(bitand_transfer(
                self.interval_in(l, block),
                self.interval_in(r, block),
                max,
            ));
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
        // Relational non-underflowing subtraction under a dominating `r <= l` / `r < l` guard.
        if self.mode.is_smi()
            && matches!(op, BinaryOp::Sub | BinaryOp::SubUnchecked)
            && l_iv.lo() < r_iv.hi()
            && l_iv.hi() >= r_iv.lo()
        {
            let lc = self.canon(l);
            let rc = self.canon(r);
            for &fi in &self.entry_facts[block] {
                let fact = &self.facts[fi];
                if matches!(
                    (fact.x, fact.y),
                    (Bound::Value(vx), Bound::Value(vy))
                        if self.canon(vx) == rc && self.canon(vy) == lc
                ) {
                    let lo = if fact.rel == Rel::Lt && l_iv.hi() > r_iv.lo() {
                        1
                    } else {
                        0
                    };
                    let hi = l_iv.hi() - r_iv.lo();
                    if let Some(refined) = Iv::try_new(lo, hi) {
                        out = refined;
                    }
                    break;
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
    ) -> Option<(bool, Option<Witness>)> {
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
                IntBytes::from_bits(bits).map(|bytes| Witness::ConstFold {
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
    ) -> Option<(BlockTarget, Witness, bool)> {
        let bytes = scrut_byte_width(table, scrut_ty)?;
        let raw_bytes = bytes.as_u8();
        let make_witness = |sample_bits: u128, taken: &BlockTarget| Witness::BranchFold {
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
                                matches!((ef.x, ef.y), (Bound::Value(x), Bound::Value(y))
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
