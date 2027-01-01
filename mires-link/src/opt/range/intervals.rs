//! Unsigned interval fixpoint, transfer functions, comparison folding, and downward-bound proofs.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use mires_object::index_vec::IndexVec;

use crate::analysis::heap::{global_vec_elem_ty, is_direct_global_vec_ty, is_vec_len_field};
use crate::jir::interns::{Interns, StrId};
use crate::jir::repr::{BlockTarget, Func, OpKind, Proj, RBlockId, Root, SwitchCase, ValueId};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, StandardOperation, TypeId, UnaryOp,
};
use crate::jir::types::{AdtKind, EnumTagLayout, FieldIdx, TypeKind, VariantIdx};
use crate::jir::TypeTable;

use super::super::cfg::{mask, Cfg};
use super::super::witness::{ClosedWitness, CmpOp};
use super::domain::{
    active_fact_indices, build_term_fact_table, collect_param_edges, const_shift_amount,
    eval_domain_comparison, eval_relational_fact_cmp, exclude_ne_endpoints, ActiveFacts,
    CmpIntervals, CmpQuery, DomainEnv, IntDomain, PeeledPair, UnsignedDomain,
};
use super::gvn::LenOrigin;
use super::iv::{
    binary_transfer, bitand_transfer, eval_interval_cmp, flip_cmp, unique_signed_switch_target,
    unique_unsigned_switch_target, width_max, Iv,
};
use super::signed::SignedAnalysis;
use super::{
    is_bool_ty, peeled_desc, resolve_folded_bool, scrut_byte_width, AffineDef, Analysis, Bound,
    DownwardBound, DownwardOrigin, Fact, OpSite, RangeInputs, Rel, Site,
};

/// Shared read-only Phase 2 context for comparison and switch folding.
#[derive(Clone, Copy)]
pub(super) struct Phase2Ctx<'a> {
    pub(super) func: &'a Func,
    pub(super) table: &'a TypeTable,
    pub(super) interns: Option<&'a Interns>,
    pub(super) signed: Option<&'a SignedAnalysis>,
    pub(super) deleted: &'a BTreeSet<OpSite>,
}

/// Binary arithmetic/bitwise op and operands passed to interval transfer helpers.
#[derive(Clone, Copy)]
pub(super) struct BinTransfer {
    pub(super) op: BinaryOp,
    pub(super) l: ValueId,
    pub(super) r: ValueId,
    pub(super) bits: u32,
}

/// Switch terminator shape passed to [`Analysis::try_fold_switch`].
#[derive(Clone, Copy)]
pub(super) struct SwitchSpec<'a> {
    pub(super) scrut: ValueId,
    pub(super) scrut_ty: TypeId,
    pub(super) cases: &'a [SwitchCase],
    pub(super) default: &'a BlockTarget,
}

#[derive(Clone, Copy)]
struct FieldOp {
    base: ValueId,
    variant: Option<u32>,
    field: u32,
}

#[derive(Clone, Copy)]
struct CastTransfer {
    kind: CastKind,
    v: ValueId,
    from: TypeId,
    bits: u32,
}

#[derive(Clone, Copy)]
struct SubRefine {
    v: ValueId,
    bits: u32,
    orig: Iv,
}

/// True when `ty` (or a transparent newtype wrapper around it) is an unsigned
/// `core::num::nonzero::NonZero<T>`, whose Rust validity invariant guarantees `value >= 1`.
pub(super) fn is_unsigned_nonzero_ty(
    table: &TypeTable,
    interns: Option<&Interns>,
    ty: TypeId,
) -> bool {
    if !matches!(table.int_info(ty), Some((false, _))) {
        return false;
    }
    let Some(interns) = interns else {
        return false;
    };
    let mut cur = ty;
    for _ in 0..8 {
        let Some(desc) = table.get(cur) else {
            return false;
        };
        if let Some(name) = desc.name.and_then(|id| interns.str(id)) {
            if name.starts_with("core::num::nonzero::NonZero<")
                || name.starts_with("std::num::nonzero::NonZero<")
            {
                return true;
            }
        }
        if let Some(tf) = table.transparent_field(cur) {
            cur = tf.ty;
            continue;
        }
        if let TypeKind::Pattern(inner) = desc.kind {
            cur = inner;
            continue;
        }
        break;
    }
    false
}

/// Returns the non-wrapping unsigned valid range of an enum niche payload (e.g. `[1, u32::MAX]`
/// for `Option<NonZeroU32>::Some(x)` or `Option<NodeId>::Some(x)`) directly from
/// [`EnumTagLayout::Niche`], independent of `interns`.
fn niche_field_valid_range(
    table: &TypeTable,
    enum_ty: TypeId,
    variant: Option<u32>,
    field: u32,
    bits: u32,
) -> Option<Iv> {
    let variant = variant?;
    let TypeKind::Adt {
        kind:
            AdtKind::Enum {
                variants,
                tag_layout: EnumTagLayout::Niche(niche),
                ..
            },
        ..
    } = &table.get(enum_ty)?.kind
    else {
        return None;
    };
    if niche.untagged_variant.0 != variant {
        return None;
    }
    let first_field = *niche.niche_field.first()?;
    if first_field.0 != field {
        return None;
    }
    let mut cur_ty = variants
        .get(VariantIdx(variant))?
        .fields
        .get(FieldIdx(field))?
        .ty;
    for &step in &niche.niche_field[1..] {
        let tf = table.transparent_field(cur_ty)?;
        if tf.field != step {
            return None;
        }
        cur_ty = tf.ty;
    }
    if table.int_info(cur_ty) != Some((false, bits)) {
        return None;
    }
    let (lo, hi) = niche.valid_range;
    if lo > hi || hi > width_max(bits) {
        return None;
    }
    Iv::try_new(lo, hi)
}

/// Recovers the niche valid range when `Deref(BorrowView(root, path))` reads an unwrapped niche
/// payload (e.g. `if let Some(id) = self.head` -> `[..., Downcast(Some), Field(0), ...]`).
fn niche_deref_valid_range(
    func: &Func,
    table: &TypeTable,
    root: Root,
    path: &[Proj],
    bits: u32,
) -> Option<Iv> {
    let mut cur_ty = match root {
        Root::Cell(c) => func.cells[c].ty,
        Root::Value(v) => func.values[v].ty,
    };
    let mut idx = 0usize;
    while idx < path.len() {
        match path[idx] {
            Proj::Deref => {
                cur_ty = table.pointee(cur_ty)?;
                idx += 1;
            }
            Proj::Field { ty, .. } => {
                cur_ty = ty;
                idx += 1;
            }
            Proj::Downcast { variant } => {
                let Proj::Field { field, ty: mut fty } = *path.get(idx + 1)? else {
                    return None;
                };
                // Any remaining steps after `[Downcast(variant), Field(field)]` must be transparent
                // field unwraps preserving the niche scalar.
                for step in &path[idx + 2..] {
                    let Proj::Field { field: sf, ty: sty } = *step else {
                        return None;
                    };
                    let tf = table.transparent_field(fty)?;
                    if tf.field.0 != sf {
                        return None;
                    }
                    fty = sty;
                }
                return niche_field_valid_range(table, cur_ty, Some(variant), field, bits);
            }
            _ => return None,
        }
    }
    None
}

impl Analysis {
    fn full_iv_for_val(&self, ctx: RangeInputs<'_>, v: ValueId, bits: u32) -> Iv {
        let max = width_max(bits);
        if is_unsigned_nonzero_ty(ctx.table, ctx.interns, ctx.func.values[v].ty) {
            Iv::try_new(1, max).unwrap_or_else(|| Iv::full(max))
        } else {
            Iv::full(max)
        }
    }

    fn apply_nonzero_ty(&self, ctx: RangeInputs<'_>, v: ValueId, iv: Option<Iv>) -> Option<Iv> {
        if is_unsigned_nonzero_ty(ctx.table, ctx.interns, ctx.func.values[v].ty) {
            iv.map(|x| x.raise_lo(1))
        } else {
            iv
        }
    }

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
                self.intervals[param] = Some(self.full_iv_for_val(ctx, param, bits));
            }
        }

        let (param_edges, has_non_entry_param) =
            collect_param_edges(func, &self.doms, &self.widths);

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
        let term_facts =
            build_term_fact_table(&self.entry_facts, &self.block_assert_facts, &src_needed);
        let term_ne_facts = build_term_fact_table(
            &self.entry_ne_facts,
            &self.block_assert_ne_facts,
            &src_needed,
        );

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
                    ActiveFacts {
                        facts: &term_facts[block],
                        ne_facts: &term_ne_facts[block],
                    },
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
                    let type_floor = u128::from(is_unsigned_nonzero_ty(
                        ctx.table,
                        ctx.interns,
                        func.values[param].ty,
                    ));
                    if round >= CAP {
                        let bits = self.widths[param].expect("joined params are unsigned");
                        if grew_hi {
                            next = next.widen_hi(width_max(bits));
                        }
                        if grew_lo {
                            if type_floor > 0 {
                                next = next.widen_lo(type_floor);
                            } else {
                                next = next.widen_lo_to_zero();
                            }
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
                            let target_lo = if usize::from(*count) == WIDEN && floor > type_floor {
                                floor
                            } else {
                                type_floor
                            };
                            if target_lo > 0 {
                                next = next.widen_lo(target_lo);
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
                        self.intervals[param] = Some(self.full_iv_for_val(ctx, param, bits));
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
                    iv = UnsignedDomain::clamp_hi_rel(iv, fact.rel, bound_hi);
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
                    iv = UnsignedDomain::raise_lo_rel(iv, fact.rel, bound_lo);
                }
            }
        }
        // Short fixpoint over `v != c` disequalities: e.g. `s != 0 && s != 1 => s >= 2` and
        // `n != 0 && n != 1 && n != 2 => n >= 3`.
        iv = exclude_ne_endpoints::<UnsignedDomain>(iv, canon, &self.ne_facts, ne_facts, self);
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
                    iv = UnsignedDomain::clamp_hi_rel(iv, fact.rel, bound_hi);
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
                    iv = UnsignedDomain::raise_lo_rel(iv, fact.rel, bound_lo);
                }
            }
        }
        iv = exclude_ne_endpoints::<UnsignedDomain>(iv, canon, &self.ne_facts, ne_facts, self);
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

    /// The contribution of `arg` over an edge whose source block's terminator sees `active`:
    /// the argument's interval, clamped by any fact bounding it from above (including stepped
    /// induction back-edges `base + step` and doubling back-edges `base << 1` where a fact bounds
    /// `base`). Returns `(interval, upper_widening_cap, lower_widening_floor)`.
    pub(super) fn refine(
        &self,
        ctx: RangeInputs<'_>,
        block: RBlockId,
        arg: ValueId,
        active: ActiveFacts<'_>,
        is_backedge: bool,
    ) -> Option<(Iv, Option<u128>, u128)> {
        if self.edge_is_infeasible(block, active) {
            return None;
        }
        let mut iv = self.interval_under_in(arg, block, active.facts, active.ne_facts)?;
        let arg_canon = self.canon(arg);
        let (mut cap, mut fact_floor) =
            self.direct_edge_bounds(block, arg_canon, active, is_backedge, iv.lo());
        self.refine_stepped_add(ctx, block, arg, active, &mut iv, &mut cap);
        if is_backedge {
            self.refine_stepped_sub(ctx, block, arg, active, &mut fact_floor);
        }
        self.refine_scaled_edge(block, arg, active, &mut iv, &mut cap);
        if let Some(cap) = cap {
            iv = iv.clamp_hi(cap);
        }
        Some((iv, cap, fact_floor.min(iv.lo())))
    }

    /// Bottom check: returns true when any active path fact at `block` is contradicted by current
    /// intervals (e.g. `if i > q { q = i }` on Round 0 when `i = [0, 0]` and `q = [2, 2]`).
    pub(super) fn edge_is_infeasible(&self, block: RBlockId, active: ActiveFacts<'_>) -> bool {
        for &index in active.facts {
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
                    return true;
                }
            }
        }
        for &ni in active.ne_facts {
            let nf = &self.ne_facts[ni];
            if self
                .interval_at(nf.v, block)
                .is_some_and(|v_iv| v_iv.lo() == nf.c && v_iv.hi() == nf.c)
            {
                return true;
            }
        }
        false
    }

    fn direct_edge_bounds(
        &self,
        block: RBlockId,
        arg_canon: ValueId,
        active: ActiveFacts<'_>,
        is_backedge: bool,
        init_lo: u128,
    ) -> (Option<u128>, u128) {
        let mut cap: Option<u128> = None;
        let mut fact_floor: u128 = if is_backedge { 0 } else { init_lo };
        for &index in active.facts {
            let fact = &self.facts[index];
            if matches!(fact.x, Bound::Value(x) if self.canon(x) == arg_canon) {
                let bound_hi = match fact.y {
                    Bound::Value(y) => {
                        self.fact_bound_hi_in_depth(y, block, active.facts, active.ne_facts, 2)
                    }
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
            fact_floor = self
                .bump_floor_past_ne(arg_canon, fact_floor, active.ne_facts)
                .min(init_lo);
        }
        (cap, fact_floor)
    }

    fn bump_floor_past_ne(
        &self,
        target_canon: ValueId,
        mut floor: u128,
        ne_facts: &[usize],
    ) -> u128 {
        for _ in 0..4 {
            let mut bumped = false;
            for &ni in ne_facts {
                let nf = &self.ne_facts[ni];
                if self.canon(nf.v) == target_canon && nf.c == floor {
                    floor = floor.saturating_add(1);
                    bumped = true;
                }
            }
            if !bumped {
                break;
            }
        }
        floor
    }

    /// Stepped loop back-edge: `arg = base + step` where `active.facts` caps `base` (directly or
    /// via non-wrapping `peel_dom`, e.g. `base + 2 < lim`), so `arg <= base_cap + step.hi`.
    fn refine_stepped_add(
        &self,
        ctx: RangeInputs<'_>,
        block: RBlockId,
        arg: ValueId,
        active: ActiveFacts<'_>,
        iv: &mut Iv,
        cap: &mut Option<u128>,
    ) {
        let func = ctx.func;
        let table = ctx.table;
        let arg_canon = self.canon(arg);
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
        let Some((l, r, ty)) = stepped_add else {
            return;
        };
        let Some((false, bits)) = table.int_info(ty) else {
            return;
        };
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
            let Some(step_iv) = self.interval_under_in(step, block, active.facts, active.ne_facts)
            else {
                continue;
            };
            let base_canon = self.canon(base);
            let mut base_cap: Option<u128> = None;
            for &index in active.facts {
                let fact = &self.facts[index];
                let Bound::Value(x) = fact.x else { continue };
                let x_off = if self.canon(x) == base_canon {
                    Some(0u128)
                } else {
                    let (p_base, p_off) = self.peel_dom_under(func, table, block, x, active);
                    (p_base == base_canon && p_off > 0)
                        .then(|| u128::try_from(p_off).ok())
                        .flatten()
                };
                let Some(x_off) = x_off else { continue };
                let bound_hi = match fact.y {
                    Bound::Value(y) => self
                        .interval_under_in_depth(y, block, active.facts, active.ne_facts, 2)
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
                if let Some(stepped_cap) = b_hi.checked_add(step_iv.hi()).filter(|&s| s <= max) {
                    *cap = Some(cap.map_or(stepped_cap, |c| c.min(stepped_cap)));
                    *iv = iv.clamp_hi(stepped_cap);
                }
            }
            if let Some(base_iv) =
                self.interval_under_in(base, block, active.facts, active.ne_facts)
            {
                if let Some(sum_hi) = base_iv.hi().checked_add(step_iv.hi()).filter(|&s| s <= max) {
                    let sum_lo = base_iv.lo().saturating_add(step_iv.lo()).min(sum_hi);
                    *iv = iv.intersect_upper_with_floor(sum_lo, sum_hi);
                }
            }
        }
    }

    /// Downward stepped loop back-edge: `arg = base - step` where `active` establishes
    /// `base >= b_lo >= step.hi`, preserving widening floor `b_lo - step.hi`.
    fn refine_stepped_sub(
        &self,
        ctx: RangeInputs<'_>,
        block: RBlockId,
        arg: ValueId,
        active: ActiveFacts<'_>,
        fact_floor: &mut u128,
    ) {
        let func = ctx.func;
        let arg_canon = self.canon(arg);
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
        let Some((base, step, ty)) = stepped_sub else {
            return;
        };
        if !matches!(ctx.table.int_info(ty), Some((false, _))) {
            return;
        }
        let Some(step_iv) = self.interval_under_in(step, block, active.facts, active.ne_facts)
        else {
            return;
        };
        let base_canon = self.canon(base);
        let mut base_floor: u128 = 0;
        for &index in active.facts {
            let fact = &self.facts[index];
            if !matches!(fact.y, Bound::Value(y) if self.canon(y) == base_canon) {
                continue;
            }
            let bound_lo = match fact.x {
                Bound::Value(x) => self
                    .interval_under_in_depth(x, block, active.facts, active.ne_facts, 2)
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
        base_floor = self.bump_floor_past_ne(base_canon, base_floor, active.ne_facts);
        if base_floor >= step_iv.hi() {
            *fact_floor = (*fact_floor).max(base_floor - step_iv.hi());
        }
    }

    /// Scaling loop back-edge: `arg = base << const_s` or `const_c * base` where `active` caps
    /// `base * scale <= max`.
    fn refine_scaled_edge(
        &self,
        block: RBlockId,
        arg: ValueId,
        active: ActiveFacts<'_>,
        iv: &mut Iv,
        cap: &mut Option<u128>,
    ) {
        let arg_canon = self.canon(arg);
        if let Some(AffineDef::Scale { base, scale, bits }) =
            self.affine_def(arg).or_else(|| self.affine_def(arg_canon))
        {
            if scale >= 1 {
                let max = width_max(bits);
                if let Some(base_iv) =
                    self.interval_under_in(base, block, active.facts, active.ne_facts)
                {
                    if let Some(scaled_hi) = base_iv.hi().checked_mul(scale).filter(|&h| h <= max) {
                        let scaled_lo = base_iv.lo().saturating_mul(scale);
                        *iv = iv.intersect_upper_with_floor(scaled_lo, scaled_hi);
                        *cap = Some(cap.map_or(scaled_hi, |c| c.min(scaled_hi)));
                    }
                }
            }
        }
    }

    fn apply_nonempty(&self, result: ValueId, iv: Option<Iv>) -> Option<Iv> {
        if self.mode.is_smi() && self.nonempty_vec_lens.contains(&result) {
            iv.map(|x| Iv::try_new(x.lo().max(1), x.hi()).unwrap_or(x))
        } else {
            iv
        }
    }

    /// The interval an op's result takes from its operands; `None` when an operand is still
    /// unknown (bottom), so optimism survives until the fixpoint fills it in.
    pub(super) fn transfer(
        &self,
        ctx: RangeInputs<'_>,
        signed: Option<&SignedAnalysis>,
        block: RBlockId,
        result: ValueId,
        kind: &OpKind,
        bits: u32,
    ) -> Option<Iv> {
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
        let iv = match kind {
            OpKind::Const(ConstTree::Scalar { bits: value, width }) => {
                Some(Iv::point(mask(*value, width.bytes()).min(max)))
            }
            OpKind::Copy(v) | OpKind::Move(v) => match self.widths[*v] {
                Some(w) if w == bits => self.interval_in(*v, block),
                _ => top,
            },
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v,
                ..
            } => self.apply_nonempty(result, Some(self.metadata_interval(ctx, block, *v, bits))),
            OpKind::Binary { op, l, r, ty } => {
                if !matches!(ctx.table.int_info(*ty), Some((false, w)) if w == bits) {
                    return self.apply_nonzero_ty(ctx, result, top);
                }
                self.transfer_unsigned_binary(
                    ctx,
                    block,
                    BinTransfer {
                        op: *op,
                        l: *l,
                        r: *r,
                        bits,
                    },
                )
            }
            OpKind::Intrinsic { name, args, .. } => {
                self.transfer_intrinsic(ctx, block, *name, args, bits)
            }
            OpKind::NativeVec(nv) => {
                let iv = if self.mode.is_smi() && bits >= 2 {
                    match nv.action {
                        mires_jir_ssa::repr::NativeVecAction::Len { vec } => {
                            let vec_ty = ctx
                                .table
                                .pointee(ctx.func.values[vec].ty)
                                .unwrap_or(ctx.func.values[vec].ty);
                            self.vec_len_bound(ctx.table, vec_ty, bits).or(top)
                        }
                        _ => top,
                    }
                } else {
                    top
                };
                self.apply_nonempty(result, iv)
            }
            OpKind::Call { semantic, args, .. } => {
                self.transfer_call(ctx, result, semantic, args, bits)
            }
            OpKind::Field {
                base,
                variant,
                field,
            } => self.transfer_field(
                ctx,
                block,
                result,
                FieldOp {
                    base: *base,
                    variant: *variant,
                    field: *field,
                },
                bits,
            ),
            OpKind::Deref(ptr) => self.transfer_deref(ctx, result, *ptr, bits),
            OpKind::Cast {
                kind: kind @ (CastKind::IntToInt | CastKind::Transmute | CastKind::Subtype),
                v,
                from,
                ..
            } => self.transfer_cast(
                ctx.table,
                signed,
                block,
                CastTransfer {
                    kind: *kind,
                    v: *v,
                    from: *from,
                    bits,
                },
            ),
            _ => top,
        };
        self.apply_nonzero_ty(ctx, result, iv)
    }

    fn transfer_intrinsic(
        &self,
        ctx: RangeInputs<'_>,
        block: RBlockId,
        name: StrId,
        args: &[ValueId],
        bits: u32,
    ) -> Option<Iv> {
        let max = width_max(bits);
        let top = Some(Iv::full(max));
        let Some(iname) = ctx.interns.and_then(|i| i.str(name)) else {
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
                return self.transfer_unsigned_binary(
                    ctx,
                    block,
                    BinTransfer {
                        op,
                        l: args[0],
                        r: args[1],
                        bits,
                    },
                );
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
        if args.len() == 2 && self.widths[args[0]] == Some(bits) && iname == "unchecked_shr" {
            return self.transfer_unsigned_binary(
                ctx,
                block,
                BinTransfer {
                    op: BinaryOp::Shr,
                    l: args[0],
                    r: args[1],
                    bits,
                },
            );
        }
        if matches!(
            iname,
            "ctlz" | "ctlz_nonzero" | "cttz" | "cttz_nonzero" | "ctpop"
        ) {
            return Some(Iv::full(128u128.min(max)));
        }
        if !self.mode.is_smi() || args.len() != 2 {
            return top;
        }
        let mapped = match iname {
            "unchecked_div" | "exact_div" => Some(BinaryOp::Div),
            "unchecked_rem" => Some(BinaryOp::Rem),
            "unchecked_shl" => Some(BinaryOp::Shl),
            _ => None,
        };
        match mapped {
            Some(op) if self.widths[args[0]] == Some(bits) => self.transfer_unsigned_binary(
                ctx,
                block,
                BinTransfer {
                    op,
                    l: args[0],
                    r: args[1],
                    bits,
                },
            ),
            _ => top,
        }
    }

    fn transfer_call(
        &self,
        ctx: RangeInputs<'_>,
        result: ValueId,
        semantic: &CallSemantic,
        args: &[ValueId],
        bits: u32,
    ) -> Option<Iv> {
        let top = Some(Iv::full(width_max(bits)));
        let iv = if self.mode.is_smi() && bits >= 2 {
            match semantic {
                CallSemantic::Standard(
                    StandardOperation::StrLen
                    | StandardOperation::StringLen
                    | StandardOperation::NativeStrLen,
                ) => Some(Iv::full(width_max(bits - 1))),
                CallSemantic::Standard(StandardOperation::VecLen) if !args.is_empty() => {
                    let vec_ty = ctx
                        .table
                        .pointee(ctx.func.values[args[0]].ty)
                        .unwrap_or(ctx.func.values[args[0]].ty);
                    self.vec_len_bound(ctx.table, vec_ty, bits).or(top)
                }
                CallSemantic::Host(_)
                    if bits >= 32
                        && ctx.interns.is_some_and(|interns| {
                            crate::analysis::effects::classify_pure_js_string_op(
                                ctx.func,
                                ctx.table,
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
        self.apply_nonempty(result, iv)
    }

    fn transfer_field(
        &self,
        ctx: RangeInputs<'_>,
        block: RBlockId,
        result: ValueId,
        op: FieldOp,
        bits: u32,
    ) -> Option<Iv> {
        let func = ctx.func;
        let table = ctx.table;
        let max = width_max(bits);
        let top = Some(Iv::full(max));
        let base_canon = self.canon(op.base);
        if op.variant.is_none() && op.field == 0 {
            if let Some(OpKind::Binary {
                op: bin_op,
                l,
                r,
                ty,
            }) = self.def_kind(func, base_canon)
            {
                if table.int_info(*ty) == Some((false, bits)) {
                    let mapped = match bin_op {
                        BinaryOp::AddWithOverflow => Some(BinaryOp::Add),
                        BinaryOp::SubWithOverflow => Some(BinaryOp::Sub),
                        BinaryOp::MulWithOverflow => Some(BinaryOp::Mul),
                        _ => None,
                    };
                    if let Some(mapped) = mapped {
                        return self.transfer_unsigned_binary(
                            ctx,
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
        }
        let base_ty = func.values[op.base].ty;
        let is_transparent_int_field = op.variant.is_none()
            && table
                .transparent_field(base_ty)
                .is_some_and(|tf| tf.field.0 == op.field)
            && self.widths[op.base] == Some(bits);
        let base_is_nonzero =
            is_transparent_int_field && is_unsigned_nonzero_ty(table, ctx.interns, base_ty);
        let raise_if_nonzero = |iv: Option<Iv>| {
            if base_is_nonzero {
                iv.map(|x| x.raise_lo(1))
            } else {
                iv
            }
        };
        match self.def_kind(func, base_canon) {
            Some(OpKind::Aggregate {
                variant: agg_v,
                fields,
                ..
            }) if op.variant.unwrap_or(0) == *agg_v
                && !self.aggregate_field_is_mutated(
                    func,
                    table,
                    ctx.interns,
                    base_canon,
                    op.field,
                ) =>
            {
                if let Some(&fv) = fields.get(op.field as usize) {
                    if self.widths[fv] == Some(bits) {
                        return raise_if_nonzero(self.interval_in(fv, block));
                    }
                }
            }
            Some(OpKind::Const(tree))
                if !self.aggregate_field_is_mutated(
                    func,
                    table,
                    ctx.interns,
                    base_canon,
                    op.field,
                ) =>
            {
                let items = match (tree, op.variant) {
                    (ConstTree::Aggregate(items), None) => Some(items.as_slice()),
                    (
                        ConstTree::Variant {
                            variant: cv,
                            fields,
                        },
                        Some(v),
                    ) if cv.0 == v => Some(fields.as_slice()),
                    (ConstTree::Variant { variant, fields }, None) if variant.0 == 0 => {
                        Some(fields.as_slice())
                    }
                    _ => None,
                };
                if let Some(ConstTree::Scalar { bits: raw, width }) =
                    items.and_then(|it| it.get(op.field as usize))
                {
                    return raise_if_nonzero(Some(Iv::point(mask(*raw, width.bytes()).min(max))));
                }
            }
            _ => {}
        }
        if is_transparent_int_field {
            return raise_if_nonzero(self.interval_in(op.base, block));
        }
        if let Some(niche_iv) = niche_field_valid_range(table, base_ty, op.variant, op.field, bits)
        {
            return Some(niche_iv);
        }
        let iv = if self.mode.is_smi()
            && bits >= 2
            && op.variant.is_none()
            && ctx
                .interns
                .is_some_and(|i| is_vec_len_field(table, i, base_ty, op.field))
        {
            self.vec_len_bound(table, base_ty, bits).or(top)
        } else {
            top
        };
        self.apply_nonempty(result, iv)
    }

    fn transfer_deref(
        &self,
        ctx: RangeInputs<'_>,
        result: ValueId,
        ptr: ValueId,
        bits: u32,
    ) -> Option<Iv> {
        let func = ctx.func;
        let table = ctx.table;
        let max = width_max(bits);
        let top = Some(Iv::full(max));
        let mut iv = self.const_array_element_interval(func, table, ctx.arena_facts, ptr, max);
        if let Some(OpKind::BorrowView { root, path, .. }) = self.def_kind(func, self.canon(ptr)) {
            if let Some(niche_iv) = niche_deref_valid_range(func, table, *root, path, bits) {
                iv = Some(match iv {
                    Some(prev) => {
                        Iv::try_new(prev.lo().max(niche_iv.lo()), prev.hi().min(niche_iv.hi()))
                            .unwrap_or(niche_iv)
                    }
                    None => niche_iv,
                });
            }
            if iv.is_none() && self.mode.is_smi() && bits >= 2 {
                if let Some(i) = ctx.interns {
                    if let Some((
                        Proj::Field {
                            field: len_field, ..
                        },
                        prefix,
                    )) = path.split_last()
                    {
                        let mut cur_ty = match *root {
                            Root::Cell(c) => Some(func.cells[c].ty),
                            Root::Value(v) => Some(func.values[v].ty),
                        };
                        for step in prefix {
                            cur_ty = match (cur_ty, step) {
                                (Some(t), Proj::Deref) => table.pointee(t),
                                (Some(_), Proj::Field { ty, .. }) => Some(*ty),
                                _ => None,
                            };
                        }
                        if let Some(vty) = cur_ty.filter(|&t| {
                            is_direct_global_vec_ty(table, t)
                                && is_vec_len_field(table, i, t, *len_field)
                        }) {
                            iv = self.vec_len_bound(table, vty, bits);
                        }
                    }
                }
            }
        }
        self.apply_nonempty(result, iv.or(top))
    }

    fn transfer_cast(
        &self,
        table: &TypeTable,
        signed: Option<&SignedAnalysis>,
        block: RBlockId,
        cast: CastTransfer,
    ) -> Option<Iv> {
        let CastTransfer {
            kind,
            v,
            from,
            bits,
        } = cast;
        let max = width_max(bits);
        let top = Some(Iv::full(max));
        if matches!(kind, CastKind::Transmute | CastKind::Subtype) {
            return if table.int_info(from) == Some((false, bits)) {
                self.interval_in(v, block)
            } else {
                top
            };
        }
        if self.mode.is_smi()
            && matches!(
                peeled_desc(table, from).map(|d| &d.kind),
                Some(TypeKind::Bool)
            )
        {
            return Some(Iv::full(1u128.min(max)));
        }
        match table.int_info(from) {
            Some((false, _)) => {
                let iv = self.interval_in(v, block)?;
                if iv.hi() <= max {
                    Some(iv)
                } else {
                    top
                }
            }
            Some((true, _)) => {
                if let Some(sa) = signed {
                    if let Some(siv) = sa.interval_in(self, v, block) {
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
            OpKind::NativeVec(nv) => match nv.action {
                mires_jir_ssa::repr::NativeVecAction::Len { vec } => {
                    let vec_ty = table
                        .pointee(func.values[vec].ty)
                        .unwrap_or(func.values[vec].ty);
                    self.vec_len_bound(table, vec_ty, bits).map(Iv::hi)
                }
                _ => None,
            },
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

    pub(super) fn transfer_unsigned_binary(
        &self,
        ctx: RangeInputs<'_>,
        block: RBlockId,
        bin: BinTransfer,
    ) -> Option<Iv> {
        let func = ctx.func;
        let table = ctx.table;
        let (op, l, r, bits) = (bin.op, bin.l, bin.r, bin.bits);
        let max = width_max(bits);
        let top = Some(Iv::full(max));
        // A mask bounds the result even while the other operand is still bottom: for
        // unsigned integers `x & m <= m`. This matters for shifts whose dynamic amount
        // the interval domain cannot model, followed by a constant array-index mask.
        if op == BinaryOp::BitAnd {
            let base = bitand_transfer(self.interval_in(l, block), self.interval_in(r, block), max);
            let const_val = |v: ValueId| match self.def_kind(func, self.canon(v)) {
                Some(OpKind::Const(ConstTree::Scalar { bits: raw, width })) => {
                    Some(mask(*raw, width.bytes()).min(max))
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
            if let Some(shift) = const_shift_amount(func, self, r, bits) {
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
        // Unsigned right shift: Rust masks dynamic shift amounts mod `bits`, so `0 <= (l >> r) <= l.hi()`
        // always holds even when `r` has a signed or narrower type untracked by `self.widths`.
        // Falling through to `self.interval_in(r, block)?` for an untracked `r` would yield `None`
        // (bottom), poisoning downstream phi merges.
        if matches!(op, BinaryOp::Shr | BinaryOp::ShrUnchecked) {
            if let Some(shift) = const_shift_amount(func, self, r, bits) {
                let l_iv = self.interval_in(l, block).unwrap_or_else(|| Iv::full(max));
                return Some(l_iv.shr(shift));
            }
            let l_iv = self.interval_in(l, block)?;
            if self.widths[r].is_some() {
                if let Some(r_iv) = self.interval_in(r, block) {
                    if r_iv.lo() == r_iv.hi() && r_iv.lo() < u128::from(bits) {
                        return Some(l_iv.shr(r_iv.lo() as u32));
                    }
                }
            }
            return Some(Iv::full(l_iv.hi()));
        }
        if self.widths[l].is_none() || self.widths[r].is_none() {
            return top;
        }
        let (l_iv, r_iv) = (self.interval_in(l, block)?, self.interval_in(r, block)?);
        let mut out = binary_transfer(op, l_iv, r_iv, max);
        // Same-base cancellation for unsigned subtraction modulo `2^bits`:
        // - `(base + c1) - (base + c2)` -> point `(c1 - c2) mod 2^bits` unconditionally in Z/2^W Z
        //   (handles both `peel_dom` non-wrapping offsets and wrapping `Add`/`AddWithOverflow`/
        //   `wrapping_add`/`unchecked_add` offsets like `(i + 3) - i == 3`).
        // - `(r + x) - r` -> `interval_in(x, block)` unconditionally in Z/2^W Z (since
        //   `((r + x) mod 2^W - r) mod 2^W == x` for any unsigned `x` of width `bits`, and
        //   `SubUnchecked` is UB if `r + x` wrapped so returning `x`'s interval is still sound).
        if matches!(op, BinaryOp::Sub | BinaryOp::SubUnchecked) {
            let (l_base, l_off) = self.peel_dom(func, table, block, l);
            let (r_base, r_off) = self.peel_dom(func, table, block, r);
            if l_base == r_base {
                if let Some(pt) = l_off
                    .checked_sub(r_off)
                    .and_then(|d| UnsignedDomain::point_from_diff(d, bits))
                {
                    return Some(pt);
                }
            }
            let (wl_base, wl_off) =
                self.peel_wrapping_unsigned_const(func, table, ctx.interns, block, l, bits);
            let (wr_base, wr_off) =
                self.peel_wrapping_unsigned_const(func, table, ctx.interns, block, r, bits);
            if wl_base == wr_base {
                let diff = wl_off.wrapping_sub(wr_off) & max;
                return Some(Iv::point(diff));
            }
            if let Some((al, ar)) =
                self.extract_unsigned_add_operands(func, table, ctx.interns, block, l, bits)
            {
                let rc = self.canon(r);
                if self.canon(al) == rc {
                    if let Some(ar_iv) = self.interval_in(ar, block) {
                        return Some(ar_iv);
                    }
                }
                if self.canon(ar) == rc {
                    if let Some(al_iv) = self.interval_in(al, block) {
                        return Some(al_iv);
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
            if let Some(strict) = self.proves_le_in_block(ctx, block, r, l, bits) {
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
                if let Some(bound) = self.sum_cancel_upper_bound(ctx, block, base, x, bits) {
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
    fn proves_le_in_block(
        &self,
        ctx: RangeInputs<'_>,
        block: RBlockId,
        lo: ValueId,
        hi: ValueId,
        bits: u32,
    ) -> Option<bool> {
        let func = ctx.func;
        let table = ctx.table;
        let max = width_max(bits);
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

    fn sum_cancel_upper_bound(
        &self,
        ctx: RangeInputs<'_>,
        block: RBlockId,
        base: ValueId,
        x: ValueId,
        bits: u32,
    ) -> Option<u128> {
        let func = ctx.func;
        let table = ctx.table;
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
                                .proves_le_in_block(ctx, block, base_c, hi, bits)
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
            Some(OpKind::Const(ConstTree::Scalar { bits: val, width })) => {
                (mask(*val, width.bytes()) & 1) == 0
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
                            Some(OpKind::Const(ConstTree::Scalar { bits: s, width }))
                                if ((mask(*s, width.bytes()) as u32) & (bits - 1)) >= 1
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

    /// Returns `true` when `base` is an unsigned or signed `AddWithOverflow` / `SubWithOverflow` /
    /// `MulWithOverflow` whose proven operand intervals or dominating relational facts at `site`
    /// guarantee the `.1` overflow flag is unconditionally `false` (e.g. `NonZeroU32::get() - 1`
    /// cannot underflow, and signed `a < b` guarantees `b - 1` cannot underflow and `a + 1`
    /// cannot overflow).
    pub(super) fn overflow_flag_is_false(
        &self,
        eval: Phase2Ctx<'_>,
        site: OpSite,
        base: ValueId,
    ) -> bool {
        let Some(OpKind::Binary { op, l, r, ty }) = self.def_kind(eval.func, self.canon(base))
        else {
            return false;
        };
        if !matches!(
            op,
            BinaryOp::AddWithOverflow | BinaryOp::SubWithOverflow | BinaryOp::MulWithOverflow
        ) {
            return false;
        }
        let Some((is_signed, bits)) = eval.table.int_info(*ty) else {
            return false;
        };
        if is_signed {
            return eval
                .signed
                .is_some_and(|sa| sa.overflow_flag_is_false(eval, self, site, *op, *l, *r, bits));
        }
        if self.widths[*l] != Some(bits) || self.widths[*r] != Some(bits) {
            return false;
        }
        let (active_facts, active_ne) = self.active_facts_at(site.block, site.index, eval.deleted);
        let active = ActiveFacts {
            facts: &active_facts,
            ne_facts: &active_ne,
        };
        let Some(l_iv) = self.interval_under_in(*l, site.block, active.facts, active.ne_facts)
        else {
            return false;
        };
        let Some(r_iv) = self.interval_under_in(*r, site.block, active.facts, active.ne_facts)
        else {
            return false;
        };
        let max = width_max(bits);
        match op {
            BinaryOp::SubWithOverflow => {
                if l_iv.lo() >= r_iv.hi() {
                    return true;
                }
                let env = DomainEnv::<UnsignedDomain, Fact> {
                    unsigned: self,
                    facts: &self.facts,
                    ne_facts: &self.ne_facts,
                    widths: &self.widths,
                    active,
                };
                let lc = self.canon(*l);
                let rc = self.canon(*r);
                if lc == rc {
                    return true;
                }
                if eval_relational_fact_cmp(
                    &env,
                    CmpOp::Ge,
                    bits,
                    PeeledPair {
                        a: lc,
                        a_off: 0,
                        b: rc,
                        b_off: 0,
                    },
                ) == Some(true)
                {
                    return true;
                }
                let (l_base, l_off) =
                    self.peel_dom_under(eval.func, eval.table, site.block, *l, active);
                let (r_base, r_off) =
                    self.peel_dom_under(eval.func, eval.table, site.block, *r, active);
                if l_base == r_base {
                    return l_off >= r_off;
                }
                ((l_base, l_off) != (lc, 0) || (r_base, r_off) != (rc, 0))
                    && eval_relational_fact_cmp(
                        &env,
                        CmpOp::Ge,
                        bits,
                        PeeledPair {
                            a: l_base,
                            a_off: l_off,
                            b: r_base,
                            b_off: r_off,
                        },
                    ) == Some(true)
            }
            BinaryOp::AddWithOverflow => l_iv.hi().checked_add(r_iv.hi()).is_some_and(|s| s <= max),
            BinaryOp::MulWithOverflow => l_iv.hi().checked_mul(r_iv.hi()).is_some_and(|p| p <= max),
            _ => false,
        }
    }

    /// Evaluates an integer comparison `OpKind::Binary { op: Lt | Le | Gt | Ge | Eq | Ne, l, r, ty }`
    /// when proven operand intervals or non-wrapping same-base relations decide the outcome for
    /// every reachable runtime value.
    pub(super) fn interval_comparison(
        &self,
        eval: Phase2Ctx<'_>,
        site: OpSite,
        kind: &OpKind,
    ) -> Option<(bool, Option<ClosedWitness>)> {
        let &OpKind::Binary { op, l, r, ty } = kind else {
            return None;
        };
        let cmp_op = CmpOp::from_binary(op)?;
        let (is_signed, bits) = eval.table.int_info(ty)?;
        let cmp = CmpQuery {
            op: cmp_op,
            l,
            r,
            ty,
            bits,
        };
        // Operand signedness and bit-width must match the comparison type exactly.
        if is_signed {
            let sa = eval.signed?;
            if sa.width(l) != Some(bits) || sa.width(r) != Some(bits) {
                return None;
            }
            return sa.interval_comparison(eval, self, site, cmp);
        }
        if self.widths[l] != Some(bits) || self.widths[r] != Some(bits) {
            return None;
        }

        let (active_facts, active_ne) = self.active_facts_at(site.block, site.index, eval.deleted);
        let active = ActiveFacts {
            facts: &active_facts,
            ne_facts: &active_ne,
        };
        let orig_l = self.interval_under_in(l, site.block, active.facts, active.ne_facts)?;
        let orig_r = self.interval_under_in(r, site.block, active.facts, active.ne_facts)?;
        let l_iv = self.refine_sub_interval_under(
            eval,
            site.block,
            SubRefine {
                v: l,
                bits,
                orig: orig_l,
            },
            active,
        );
        let r_iv = self.refine_sub_interval_under(
            eval,
            site.block,
            SubRefine {
                v: r,
                bits,
                orig: orig_r,
            },
            active,
        );
        let env = DomainEnv::<UnsignedDomain, Fact> {
            unsigned: self,
            facts: &self.facts,
            ne_facts: &self.ne_facts,
            widths: &self.widths,
            active,
        };
        eval_domain_comparison(
            &env,
            cmp,
            CmpIntervals {
                orig_l,
                orig_r,
                l: l_iv,
                r: r_iv,
            },
            |v| self.peel_dom_under(eval.func, eval.table, site.block, v, active),
            || {
                self.nonwrapping_rel_cmp(eval, site.block, active, cmp)
                    .or_else(|| {
                        self.nonwrapping_rel_cmp(
                            eval,
                            site.block,
                            active,
                            CmpQuery {
                                op: flip_cmp(cmp.op),
                                l: cmp.r,
                                r: cmp.l,
                                ..cmp
                            },
                        )
                    })
                    .or_else(|| {
                        eval.signed.and_then(|sa| {
                            sa.unsigned_cast_comparison(eval, self, site, active, cmp)
                        })
                    })
            },
        )
    }

    fn extract_unsigned_add_operands(
        &self,
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
        block: RBlockId,
        v: ValueId,
        bits: u32,
    ) -> Option<(ValueId, ValueId)> {
        let mut cur = v;
        for _ in 0..8 {
            if self.defs[cur].is_none() {
                let c = self.canon(cur);
                if c != cur && self.doms.dominates(self.def_blocks[c], block) {
                    cur = c;
                }
            }
            match self.def_kind(func, cur)? {
                OpKind::Copy(src) | OpKind::Move(src) => cur = *src,
                OpKind::Cast {
                    kind: CastKind::IntToInt | CastKind::Transmute | CastKind::Subtype,
                    v: src,
                    from,
                    to,
                } if table.int_info(*from) == Some((false, bits))
                    && table.int_info(*to) == Some((false, bits)) =>
                {
                    cur = *src;
                }
                OpKind::Binary {
                    op: BinaryOp::Add | BinaryOp::AddUnchecked,
                    l,
                    r,
                    ty,
                } if table.int_info(*ty) == Some((false, bits))
                    && self.widths[*l] == Some(bits)
                    && self.widths[*r] == Some(bits) =>
                {
                    return Some((*l, *r));
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field: 0,
                } => match self.def_kind(func, self.canon(*base))? {
                    OpKind::Binary {
                        op: BinaryOp::AddWithOverflow,
                        l,
                        r,
                        ty,
                    } if table.int_info(*ty) == Some((false, bits))
                        && self.widths[*l] == Some(bits)
                        && self.widths[*r] == Some(bits) =>
                    {
                        return Some((*l, *r));
                    }
                    _ => return None,
                },
                OpKind::Intrinsic { name, args, .. }
                    if args.len() == 2
                        && self.widths[args[0]] == Some(bits)
                        && self.widths[args[1]] == Some(bits)
                        && interns
                            .and_then(|i| i.str(*name))
                            .is_some_and(|n| matches!(n, "wrapping_add" | "unchecked_add")) =>
                {
                    return Some((args[0], args[1]));
                }
                _ => return None,
            }
        }
        None
    }

    /// Peels same-width unsigned wrapping constant additions/subtractions modulo `2^bits`,
    /// returning `(canonical_base, offset_mod_2_pow_bits)`. Sound unconditionally in Z/2^W Z for
    /// cancellation of `(base + c1) - (base + c2)`.
    fn peel_wrapping_unsigned_const(
        &self,
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
        block: RBlockId,
        v: ValueId,
        bits: u32,
    ) -> (ValueId, u128) {
        let max = width_max(bits);
        let const_u = |side: ValueId| -> Option<u128> {
            match self.def_kind(func, self.canon(side)) {
                Some(OpKind::Const(ConstTree::Scalar { bits: raw, width })) => {
                    Some(mask(*raw, width.bytes()) & max)
                }
                _ => None,
            }
        };
        let mut at = v;
        let mut offset = 0u128;
        for _ in 0..8 {
            if self.defs[at].is_none() {
                let c = self.canon(at);
                if c != at && self.doms.dominates(self.def_blocks[c], block) {
                    at = c;
                }
            }
            let Some(kind) = self.def_kind(func, at) else {
                break;
            };
            let step: Option<(bool, ValueId, ValueId)> = match kind {
                OpKind::Copy(src) | OpKind::Move(src) => {
                    at = *src;
                    continue;
                }
                OpKind::Cast {
                    kind: CastKind::IntToInt | CastKind::Transmute | CastKind::Subtype,
                    v: src,
                    from,
                    to,
                } if table.int_info(*from) == Some((false, bits))
                    && table.int_info(*to) == Some((false, bits)) =>
                {
                    at = *src;
                    continue;
                }
                OpKind::Binary {
                    op: BinaryOp::Add | BinaryOp::AddUnchecked,
                    l,
                    r,
                    ty,
                } if table.int_info(*ty) == Some((false, bits)) => Some((true, *l, *r)),
                OpKind::Binary {
                    op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                    l,
                    r,
                    ty,
                } if table.int_info(*ty) == Some((false, bits)) => Some((false, *l, *r)),
                OpKind::Field {
                    base,
                    variant: None,
                    field: 0,
                } => match self.def_kind(func, self.canon(*base)) {
                    Some(OpKind::Binary {
                        op: BinaryOp::AddWithOverflow,
                        l,
                        r,
                        ty,
                    }) if table.int_info(*ty) == Some((false, bits)) => Some((true, *l, *r)),
                    Some(OpKind::Binary {
                        op: BinaryOp::SubWithOverflow,
                        l,
                        r,
                        ty,
                    }) if table.int_info(*ty) == Some((false, bits)) => Some((false, *l, *r)),
                    _ => None,
                },
                OpKind::Intrinsic { name, args, .. }
                    if args.len() == 2
                        && self.widths[args[0]] == Some(bits)
                        && self.widths[args[1]] == Some(bits) =>
                {
                    match interns.and_then(|i| i.str(*name)) {
                        Some("wrapping_add" | "unchecked_add") => Some((true, args[0], args[1])),
                        Some("wrapping_sub" | "unchecked_sub") => Some((false, args[0], args[1])),
                        _ => None,
                    }
                }
                _ => None,
            };
            let Some((is_add, l, r)) = step else {
                break;
            };
            if is_add {
                match (const_u(l), const_u(r)) {
                    (None, Some(k)) => {
                        offset = offset.wrapping_add(k) & max;
                        at = l;
                    }
                    (Some(k), None) => {
                        offset = offset.wrapping_add(k) & max;
                        at = r;
                    }
                    _ => break,
                }
            } else if let (None, Some(k)) = (const_u(l), const_u(r)) {
                offset = offset.wrapping_sub(k) & max;
                at = l;
            } else {
                break;
            }
        }
        (self.canon(at), offset)
    }

    fn refine_sub_interval_under(
        &self,
        eval: Phase2Ctx<'_>,
        block: RBlockId,
        sub: SubRefine,
        active: ActiveFacts<'_>,
    ) -> Iv {
        let vc = self.canon(sub.v);
        let Some((a, b)) = (match self.def_kind(eval.func, vc) {
            Some(OpKind::Binary {
                op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                l,
                r,
                ty,
            }) if eval.table.int_info(*ty) == Some((false, sub.bits)) => Some((*l, *r)),
            Some(OpKind::Field {
                base,
                variant: None,
                field: 0,
            }) => match self.def_kind(eval.func, self.canon(*base)) {
                Some(OpKind::Binary {
                    op: BinaryOp::SubWithOverflow,
                    l,
                    r,
                    ty,
                }) if eval.table.int_info(*ty) == Some((false, sub.bits)) => Some((*l, *r)),
                _ => None,
            },
            Some(OpKind::Intrinsic { name, args, .. })
                if args.len() == 2
                    && eval.interns.is_some_and(|i| {
                        matches!(i.str(*name), Some("unchecked_sub" | "wrapping_sub"))
                    }) =>
            {
                Some((args[0], args[1]))
            }
            _ => None,
        }) else {
            return sub.orig;
        };
        if self.widths[a] != Some(sub.bits) || self.widths[b] != Some(sub.bits) {
            return sub.orig;
        }
        let mut refined = sub.orig;
        let bc = self.canon(b);
        if let Some((al, ar)) = self.extract_unsigned_add_operands(
            eval.func,
            eval.table,
            eval.interns,
            block,
            a,
            sub.bits,
        ) {
            let other = if self.canon(al) == bc {
                Some(ar)
            } else if self.canon(ar) == bc {
                Some(al)
            } else {
                None
            };
            if let Some(other_iv) =
                other.and_then(|o| self.interval_under_in(o, block, active.facts, active.ne_facts))
            {
                if let Some(iv) = Iv::try_new(
                    refined.lo().max(other_iv.lo()),
                    refined.hi().min(other_iv.hi()),
                ) {
                    refined = iv;
                }
            }
        }
        let Some(a_iv) = self.interval_under_in(a, block, active.facts, active.ne_facts) else {
            return refined;
        };
        let Some(b_iv) = self.interval_under_in(b, block, active.facts, active.ne_facts) else {
            return refined;
        };
        if a_iv.hi() < b_iv.lo() {
            return refined;
        }
        let ac = self.canon(a);
        let (mut lt_ba, mut le_ba) = (false, false);
        for &fi in active.facts {
            let fact = &self.facts[fi];
            let (Bound::Value(vx), Bound::Value(vy)) = (fact.x, fact.y) else {
                continue;
            };
            if self.widths[vx] != Some(sub.bits) || self.widths[vy] != Some(sub.bits) {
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
            return refined;
        }
        let hi = a_iv.hi() - b_iv.lo();
        let lo = if lt_ba && hi >= 1 { 1 } else { 0 };
        Iv::try_new(refined.lo().max(lo), refined.hi().min(hi)).unwrap_or(refined)
    }

    /// Checks whether `cmp.l` is a non-wrapping `cmp.r + delta` or non-underflowing
    /// `cmp.r - delta` whose `delta` interval decides `cmp.l op cmp.r`.
    pub(super) fn nonwrapping_rel_cmp(
        &self,
        eval: Phase2Ctx<'_>,
        block: RBlockId,
        active: ActiveFacts<'_>,
        cmp: CmpQuery,
    ) -> Option<bool> {
        let max = width_max(cmp.bits);
        let OpKind::Binary { op, l, r, ty } = self.def_kind(eval.func, cmp.l)? else {
            return None;
        };
        if eval.table.int_info(*ty) != Some((false, cmp.bits)) {
            return None;
        }
        let rc = self.canon(cmp.r);
        match op {
            BinaryOp::Add | BinaryOp::AddUnchecked => {
                let (a_iv, b_iv) = (
                    self.interval_under_in(*l, block, active.facts, active.ne_facts)?,
                    self.interval_under_in(*r, block, active.facts, active.ne_facts)?,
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
                eval_interval_cmp(cmp.op, (delta.lo(), delta.hi()), (0, 0))
            }
            BinaryOp::Sub | BinaryOp::SubUnchecked => {
                if self.canon(*l) != rc {
                    return None;
                }
                let (a_iv, b_iv) = (
                    self.interval_under_in(*l, block, active.facts, active.ne_facts)?,
                    self.interval_under_in(*r, block, active.facts, active.ne_facts)?,
                );
                if a_iv.lo() < b_iv.hi() {
                    return None;
                }
                // `(rhs - delta) op rhs` <=> `0 op delta`.
                eval_interval_cmp(cmp.op, (0, 0), (b_iv.lo(), b_iv.hi()))
            }
            _ => None,
        }
    }

    /// Tries to fold an `RTerm::Switch` whose scrutinee is a folded boolean comparison or has a
    /// proven interval selecting a unique target arm (including proving all cases out of range).
    pub(super) fn try_fold_switch(
        &self,
        eval: Phase2Ctx<'_>,
        block: RBlockId,
        folded_bools: &BTreeMap<ValueId, bool>,
        switch: SwitchSpec<'_>,
    ) -> Option<(BlockTarget, ClosedWitness, bool)> {
        let bytes = scrut_byte_width(eval.table, switch.scrut_ty)?;
        let raw_bytes = bytes.as_u8();
        let make_witness = |sample_bits: u128, taken: &BlockTarget| ClosedWitness::BranchFold {
            scrut: sample_bits,
            bytes,
            cases: switch
                .cases
                .iter()
                .map(|case| (case.value, case.target.block))
                .collect(),
            default: switch.default.block,
            taken: taken.block,
        };

        // 1. Folded boolean comparison (or `Not` thereof).
        if is_bool_ty(eval.table, switch.scrut_ty) {
            if let Some(b) = resolve_folded_bool(eval.func, self, folded_bools, switch.scrut) {
                let bits = u128::from(b);
                let masked = mask(bits, raw_bytes);
                let taken = switch
                    .cases
                    .iter()
                    .find(|case| mask(case.value, raw_bytes) == masked)
                    .map(|case| case.target.clone())
                    .unwrap_or_else(|| switch.default.clone());
                let witness = make_witness(bits, &taken);
                return Some((taken, witness, true));
            }
        }

        // 2. Integer interval unique-target / out-of-range switch folding.
        let (is_signed, bits) = eval.table.int_info(switch.scrut_ty)?;
        if !is_signed {
            if self.widths[switch.scrut] != Some(bits) {
                return None;
            }
            let (term_facts, term_ne_facts) = self.active_facts_at(block, usize::MAX, eval.deleted);
            let active = ActiveFacts {
                facts: &term_facts,
                ne_facts: &term_ne_facts,
            };
            let orig =
                self.interval_under_in(switch.scrut, block, active.facts, active.ne_facts)?;
            let iv = self.refine_sub_interval_under(
                eval,
                block,
                SubRefine {
                    v: switch.scrut,
                    bits,
                    orig,
                },
                active,
            );
            let (taken, sample_bits) =
                unique_unsigned_switch_target(iv, bits, raw_bytes, switch.cases, switch.default)?;
            let witness = make_witness(sample_bits, &taken);
            Some((taken, witness, false))
        } else {
            let sa = eval.signed?;
            if sa.width(switch.scrut) != Some(bits) {
                return None;
            }
            let siv = sa.interval_at_term(self, block, eval.deleted, switch.scrut)?;
            let (taken, sample_bits) =
                unique_signed_switch_target(siv, bits, raw_bytes, switch.cases, switch.default)?;
            let witness = make_witness(sample_bits, &taken);
            Some((taken, witness, false))
        }
    }

    /// Infers downward-monotone and loop-invariant upper-bounded loop parameters:
    ///
    /// A loop header param `p` whose non-backedge incoming arguments all satisfy a dominating upper
    /// bound `arg < L` (or `arg <= L`, including `0 < L` from `L != 0`) and whose backedge incoming
    /// arguments (unwound through inner dominated merge params) each either:
    /// - preserve `p` unchanged (`p`),
    /// - decrement `p` by a non-underflowing constant (`p - k` with `p >= k`), or
    /// - assign another value `v` proven `v < L` (or `v <= L` when non-strict) at the predecessor
    ///
    /// maintains `p < L` (or `p <= L`) everywhere dominated by `header` (both inside and after the
    /// loop).
    #[expect(
        clippy::too_many_lines,
        reason = "inductive downward/loop-invariant upper-bound solver handling entry facts, constant zero/k guards, and inner diamond-merge backedges"
    )]
    pub(super) fn compute_downward_bounds(
        &mut self,
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
    ) {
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
        // Block-parameter index `val -> (block, param_pos)` for unwinding inner dominated merges.
        let mut param_site: BTreeMap<ValueId, (RBlockId, usize)> = BTreeMap::new();
        for (bi, block) in func.blocks.iter().enumerate() {
            if bi == 0 {
                continue;
            }
            let bb = RBlockId(bi as u32);
            for (pos, &p) in block.params.iter().enumerate() {
                param_site.insert(p, (bb, pos));
            }
        }
        let mut extra_facts: BTreeMap<RBlockId, Vec<usize>> = BTreeMap::new();
        let mut extra_ne: BTreeMap<RBlockId, Vec<usize>> = BTreeMap::new();
        let const_u128 = |this: &Self, v: ValueId, max: u128| -> Option<u128> {
            match this.def_kind(func, this.canon(v)) {
                Some(OpKind::Const(ConstTree::Scalar { bits, width })) => {
                    Some(mask(*bits, width.bytes()).min(max))
                }
                _ => None,
            }
        };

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
                let param_p = self.peel_transparent_int(func, table, param);
                let mut entry_args: Vec<(RBlockId, ValueId)> = Vec::new();
                let mut back_edges: Vec<(RBlockId, ValueId)> = Vec::new();
                let mut edges_valid = true;

                for (pred, args) in &incoming[h] {
                    let Some(&arg) = args.get(pos) else {
                        edges_valid = false;
                        break;
                    };
                    if self.doms.dominates(header, *pred) {
                        back_edges.push((*pred, arg));
                    } else {
                        entry_args.push((*pred, arg));
                    }
                }
                if !edges_valid || back_edges.is_empty() || entry_args.is_empty() {
                    continue;
                }

                // Collect candidate `(len_val, len_canon, sub_k, origin)` upper bounds established
                // across every non-backedge entry edge into `header`.
                let mut candidates: Vec<(ValueId, ValueId, u128, DownwardOrigin)> = Vec::new();
                let (first_pred, first_arg) = entry_args[0];
                let first_c = self.canon(first_arg);
                let first_p = self.peel_transparent_int(func, table, first_arg);

                // Candidate 1a: `first_arg` is bounded by a dominating `Fact(Value(first_arg) rel Value(L))`.
                // Candidate 1c: `(first_arg - sub_k) < L` for a 1-based / shifted unsigned index
                // (including transparent newtypes such as `NodeId(NonZeroU32)`).
                for &fi in &term_facts[first_pred] {
                    let fact = &self.facts[fi];
                    if fact.synthetic_interval_only {
                        continue;
                    }
                    let (Bound::Value(fx), Bound::Value(fy)) = (fact.x, fact.y) else {
                        continue;
                    };
                    let fact_block = match fact.site {
                        Site::Edge { target, .. } => target,
                        Site::Assert { block, .. } => block,
                    };
                    if !self.doms.dominates(fact_block, header) {
                        continue;
                    }
                    let len_c = self.canon(fy);
                    if self.peel_transparent_int(func, table, fx) == first_p {
                        let strict = fact.rel == Rel::Lt;
                        let all_match = entry_args.iter().skip(1).all(|&(ep, ea)| {
                            let eap = self.peel_transparent_int(func, table, ea);
                            eap == first_p
                                || term_facts[ep].iter().any(|&efi| {
                                    let ef = &self.facts[efi];
                                    !ef.synthetic_interval_only
                                        && matches!((ef.x, ef.y), (Bound::Value(x), Bound::Value(y))
                                            if self.peel_transparent_int(func, table, x) == eap
                                                && self.canon(y) == len_c
                                                && (!strict || ef.rel == Rel::Lt))
                                })
                        });
                        if all_match {
                            candidates.push((
                                fy,
                                len_c,
                                0,
                                DownwardOrigin::EntryFact {
                                    site: fact.site,
                                    rel: fact.rel,
                                },
                            ));
                        }
                    } else if fact.rel == Rel::Lt {
                        if let Some((sub_base, sub_k, sub_bits)) =
                            self.extract_const_sub_peeled(func, table, interns, fx)
                        {
                            if sub_base == first_p && sub_bits == bits {
                                let all_match = entry_args.iter().skip(1).all(|&(ep, ea)| {
                                    let eap = self.peel_transparent_int(func, table, ea);
                                    eap == first_p
                                        || term_facts[ep].iter().any(|&efi| {
                                            let ef = &self.facts[efi];
                                            !ef.synthetic_interval_only
                                                && ef.rel == Rel::Lt
                                                && matches!(
                                                    (ef.x, ef.y),
                                                    (Bound::Value(x), Bound::Value(y))
                                                        if self.canon(y) == len_c
                                                            && self.extract_const_sub_peeled(
                                                                func, table, interns, x,
                                                            ) == Some((eap, sub_k, bits))
                                                )
                                        })
                                });
                                if all_match {
                                    candidates.push((
                                        fy,
                                        len_c,
                                        sub_k,
                                        DownwardOrigin::EntryFact {
                                            site: fact.site,
                                            rel: Rel::Lt,
                                        },
                                    ));
                                }
                            }
                        }
                    }
                }

                // Candidate 1b: constant entry argument `c` (e.g. `n = 0` in a best-index scan)
                // bounded by a dominating `Const(fc) </<= Value(L)` fact or `Value(L) != 0` guard.
                if let Some(first_k) = const_u128(self, first_arg, max) {
                    let max_entry_k = entry_args
                        .iter()
                        .skip(1)
                        .try_fold(first_k, |acc, &(_, ea)| {
                            const_u128(self, ea, max).map(|k| acc.max(k))
                        });
                    if let Some(entry_k) = max_entry_k {
                        for &fi in &term_facts[first_pred] {
                            let fact = &self.facts[fi];
                            if fact.synthetic_interval_only {
                                continue;
                            }
                            let (Bound::Const(fc), Bound::Value(fy)) = (fact.x, fact.y) else {
                                continue;
                            };
                            let rel = match fact.rel {
                                Rel::Lt if entry_k <= fc => Rel::Lt,
                                Rel::Le if entry_k < fc => Rel::Lt,
                                Rel::Le if entry_k == fc => Rel::Le,
                                _ => continue,
                            };
                            let fact_block = match fact.site {
                                Site::Edge { target, .. } => target,
                                Site::Assert { block, .. } => block,
                            };
                            if !self.doms.dominates(fact_block, header) {
                                continue;
                            }
                            candidates.push((
                                fy,
                                self.canon(fy),
                                0,
                                DownwardOrigin::EntryFact {
                                    site: fact.site,
                                    rel,
                                },
                            ));
                        }
                        if entry_k == 0 {
                            for &ni in &term_ne_facts[first_pred] {
                                let nf = &self.ne_facts[ni];
                                if nf.c != 0 {
                                    continue;
                                }
                                let nf_block = match nf.site {
                                    Site::Edge { target, .. } => target,
                                    Site::Assert { block, .. } => block,
                                };
                                if !self.doms.dominates(nf_block, header) {
                                    continue;
                                }
                                candidates.push((
                                    nf.v,
                                    self.canon(nf.v),
                                    0,
                                    DownwardOrigin::EntryFact {
                                        site: nf.site,
                                        rel: Rel::Lt,
                                    },
                                ));
                            }
                        }
                    }
                }

                // Candidate 1d: masked entry argument `first_arg = x & mask` where either
                // `mask == L - 1` (with a dominating `L != 0` / `0 < L` / `1 <= L` guard) or
                // `mask < L` (by a dominating guard) holds across every non-backedge entry edge.
                let bitand_sides = |v: ValueId| -> Option<[ValueId; 2]> {
                    match self.def_kind(func, self.canon(v)) {
                        Some(OpKind::Binary {
                            op: BinaryOp::BitAnd,
                            l,
                            r,
                            ty,
                        }) if matches!(table.int_info(*ty), Some((false, _))) => Some([*l, *r]),
                        _ => None,
                    }
                };
                let extract_sub_one_base = |v: ValueId| -> Option<ValueId> {
                    self.extract_const_sub_peeled(func, table, interns, v)
                        .and_then(|(base, k, _)| (k == 1).then_some(base))
                };
                let arg_bitand_bounded_by_len = |arg: ValueId,
                                                 len_c: ValueId,
                                                 pf: &[usize],
                                                 pne: &[usize],
                                                 strict: bool|
                 -> bool {
                    let Some(sides) = bitand_sides(arg) else {
                        return false;
                    };
                    sides.into_iter().any(|mask_side| {
                        let mc = self.canon(mask_side);
                        if extract_sub_one_base(mask_side)
                            .is_some_and(|sub_base| self.canon(sub_base) == len_c)
                            && self
                                .interval_under(len_c, pf, pne)
                                .is_some_and(|iv| iv.lo() >= 1)
                        {
                            return true;
                        }
                        pf.iter().any(|&fi| {
                            let ef = &self.facts[fi];
                            !ef.synthetic_interval_only
                                && (!strict || ef.rel == Rel::Lt)
                                && matches!(
                                    (ef.x, ef.y),
                                    (Bound::Value(fx), Bound::Value(fy))
                                        if self.canon(fx) == mc && self.canon(fy) == len_c
                                )
                        })
                    })
                };
                if let Some(sides) = bitand_sides(first_arg) {
                    for mask_side in sides {
                        let mc = self.canon(mask_side);
                        // Case (i): `mask_side == L - 1` with dominating `L >= 1` guard.
                        if let Some(sub_base) = extract_sub_one_base(mask_side) {
                            let len_c = self.canon(sub_base);
                            let dom_pos_site = term_ne_facts[first_pred]
                                .iter()
                                .find_map(|&ni| {
                                    let nf = &self.ne_facts[ni];
                                    let nf_blk = match nf.site {
                                        Site::Edge { target, .. } => target,
                                        Site::Assert { block, .. } => block,
                                    };
                                    (nf.c == 0
                                        && self.canon(nf.v) == len_c
                                        && self.doms.dominates(nf_blk, header))
                                    .then_some(nf.site)
                                })
                                .or_else(|| {
                                    term_facts[first_pred].iter().find_map(|&fi| {
                                        let f = &self.facts[fi];
                                        if f.synthetic_interval_only {
                                            return None;
                                        }
                                        let f_blk = match f.site {
                                            Site::Edge { target, .. } => target,
                                            Site::Assert { block, .. } => block,
                                        };
                                        if !self.doms.dominates(f_blk, header) {
                                            return None;
                                        }
                                        let proves_pos = matches!(f.y, Bound::Value(fy) if self.canon(fy) == len_c)
                                            && match (f.x, f.rel) {
                                                (Bound::Const(_), Rel::Lt) => true,
                                                (Bound::Const(c), Rel::Le) => c >= 1,
                                                (Bound::Value(fx), Rel::Lt) => {
                                                    self.interval(fx).is_some()
                                                }
                                                (Bound::Value(fx), Rel::Le) => {
                                                    self.interval(fx).is_some_and(|iv| iv.lo() >= 1)
                                                }
                                            };
                                        proves_pos.then_some(f.site)
                                    })
                                });
                            if let Some(site) = dom_pos_site {
                                let all_match = entry_args.iter().skip(1).all(|&(ep, ea)| {
                                    self.peel_transparent_int(func, table, ea) == first_p
                                        || const_u128(self, ea, max) == Some(0)
                                        || arg_bitand_bounded_by_len(
                                            ea,
                                            len_c,
                                            &term_facts[ep],
                                            &term_ne_facts[ep],
                                            true,
                                        )
                                });
                                if all_match {
                                    candidates.push((
                                        sub_base,
                                        len_c,
                                        0,
                                        DownwardOrigin::EntryFact { site, rel: Rel::Lt },
                                    ));
                                }
                            }
                        }
                        // Case (ii): dominating `mask_side < L` guard.
                        for &fi in &term_facts[first_pred] {
                            let f = &self.facts[fi];
                            if f.synthetic_interval_only || f.rel != Rel::Lt {
                                continue;
                            }
                            let (Bound::Value(fx), Bound::Value(fy)) = (f.x, f.y) else {
                                continue;
                            };
                            if self.canon(fx) != mc {
                                continue;
                            }
                            let f_blk = match f.site {
                                Site::Edge { target, .. } => target,
                                Site::Assert { block, .. } => block,
                            };
                            if !self.doms.dominates(f_blk, header) {
                                continue;
                            }
                            let len_c = self.canon(fy);
                            let all_match = entry_args.iter().skip(1).all(|&(ep, ea)| {
                                self.peel_transparent_int(func, table, ea) == first_p
                                    || const_u128(self, ea, max) == Some(0)
                                    || arg_bitand_bounded_by_len(
                                        ea,
                                        len_c,
                                        &term_facts[ep],
                                        &term_ne_facts[ep],
                                        true,
                                    )
                            });
                            if all_match {
                                candidates.push((
                                    fy,
                                    len_c,
                                    0,
                                    DownwardOrigin::EntryFact {
                                        site: f.site,
                                        rel: Rel::Lt,
                                    },
                                ));
                            }
                        }
                    }
                }

                // Candidate 2: every entry edge passes the EXACT same canonical value `L` (e.g.
                // `let mut k = s; while k > 0 { k -= 1; a[k]; }`): then `param <= L` holds in
                // `header`, so in any `param >= 1` branch `param - 1 < L`!
                if entry_args.iter().all(|&(_, ea)| self.canon(ea) == first_c) {
                    candidates.push((first_arg, first_c, 0, DownwardOrigin::EntryEqualsLen));
                }

                // Verify each candidate inductively over all backedges (unwinding inner dominated
                // diamond merges such as `if cond { n = q; }`).
                let mut added_bounds: Vec<DownwardBound> = Vec::new();
                for (len_val, len_c, sub_k, origin) in candidates {
                    let strict = matches!(origin, DownwardOrigin::EntryFact { rel: Rel::Lt, .. });
                    let mut visited: BTreeSet<ValueId> = BTreeSet::new();
                    visited.insert(param);
                    visited.insert(param_p);
                    let mut work: Vec<(RBlockId, ValueId)> = back_edges.clone();
                    let mut back_ok = true;

                    while let Some((pred, arg)) = work.pop() {
                        let raw_arg = self.peel_copy(func, arg);
                        let arg_c = self.canon(arg);
                        let arg_p = self.peel_transparent_int(func, table, arg);
                        if visited.contains(&raw_arg) || visited.contains(&arg_p) {
                            continue;
                        }
                        let (pf, pne): (&[usize], &[usize]) = if pred_needed[pred] {
                            (&term_facts[pred], &term_ne_facts[pred])
                        } else {
                            let f = extra_facts
                                .entry(pred)
                                .or_insert_with(|| self.term_facts(pred));
                            let ne = extra_ne
                                .entry(pred)
                                .or_insert_with(|| self.term_ne_facts(pred));
                            (f.as_slice(), ne.as_slice())
                        };

                        // Rule 1: `arg` is `prev - k` with `prev in visited` and no underflow at
                        // `pred` (`prev >= k` for `sub_k == 0`, `prev >= sub_k + k` for `sub_k >= 1`),
                        // covering `Sub`, `SubUnchecked`, `SubWithOverflow.0`, and wrapping/unchecked
                        // sub intrinsics.
                        let dec_ok = self
                            .extract_const_sub_peeled(func, table, interns, arg)
                            .is_some_and(|(prev_p, step_k, step_bits)| {
                                step_bits == bits
                                    && step_k >= 1
                                    && visited.contains(&prev_p)
                                    && sub_k.checked_add(step_k).is_some_and(|need| {
                                        need <= max
                                            && self
                                                .interval_under(prev_p, pf, pne)
                                                .is_some_and(|iv| iv.lo() >= need)
                                    })
                            });
                        if dec_ok {
                            continue;
                        }

                        // Rule 2: `arg` is itself proven `arg < len_c` (or `<=` when non-strict)
                        // for `sub_k == 0`, or `(arg - sub_k) < len_c` for `sub_k >= 1`, at `pred`
                        // (including masked `x & (len - 1)` / `x & mask` with `mask < len_c`, and
                        // 2-hop transitive `arg </<= mid </<= len_c` facts).
                        let bounded_ok = if sub_k == 0 {
                            (!strict && arg_c == len_c)
                                || (strict
                                    && const_u128(self, arg, max) == Some(0)
                                    && self
                                        .interval_under(len_c, pf, pne)
                                        .is_some_and(|iv| iv.lo() >= 1))
                                || arg_bitand_bounded_by_len(arg, len_c, pf, pne, strict)
                                || pf.iter().any(|&fi| {
                                    let ef = &self.facts[fi];
                                    if ef.synthetic_interval_only {
                                        return false;
                                    }
                                    let Bound::Value(fy) = ef.y else {
                                        return false;
                                    };
                                    let fy_c = self.canon(fy);
                                    if fy_c == len_c {
                                        return match ef.x {
                                            Bound::Value(fx) => {
                                                self.peel_transparent_int(func, table, fx) == arg_p
                                                    && (!strict || ef.rel == Rel::Lt)
                                            }
                                            Bound::Const(fc) => const_u128(self, arg, max)
                                                .is_some_and(|k| {
                                                    if strict {
                                                        (ef.rel == Rel::Lt && k <= fc)
                                                            || (ef.rel == Rel::Le && k < fc)
                                                    } else {
                                                        k <= fc
                                                    }
                                                }),
                                        };
                                    }
                                    // 2-hop transitive `arg </<= mid </<= len_c` at `pred`.
                                    let first_matches = match ef.x {
                                        Bound::Value(fx) => {
                                            self.peel_transparent_int(func, table, fx) == arg_p
                                        }
                                        Bound::Const(fc) => {
                                            const_u128(self, arg, max).is_some_and(|k| k <= fc)
                                        }
                                    };
                                    if !first_matches {
                                        return false;
                                    }
                                    let first_strict = match ef.x {
                                        Bound::Value(_) => ef.rel == Rel::Lt,
                                        Bound::Const(fc) => {
                                            const_u128(self, arg, max).is_some_and(|k| {
                                                (ef.rel == Rel::Lt && k <= fc)
                                                    || (ef.rel == Rel::Le && k < fc)
                                            })
                                        }
                                    };
                                    pf.iter().any(|&fi2| {
                                        let ef2 = &self.facts[fi2];
                                        !ef2.synthetic_interval_only
                                            && matches!(
                                                (ef2.x, ef2.y),
                                                (Bound::Value(fx2), Bound::Value(fy2))
                                                    if self.canon(fx2) == fy_c
                                                        && self.canon(fy2) == len_c
                                                        && (!strict
                                                            || first_strict
                                                            || ef2.rel == Rel::Lt)
                                            )
                                    })
                                })
                        } else {
                            pf.iter().any(|&fi| {
                                let ef = &self.facts[fi];
                                if ef.synthetic_interval_only || ef.rel != Rel::Lt {
                                    return false;
                                }
                                let (Bound::Value(fx), Bound::Value(fy)) = (ef.x, ef.y) else {
                                    return false;
                                };
                                self.canon(fy) == len_c
                                    && self.extract_const_sub_peeled(func, table, interns, fx)
                                        == Some((arg_p, sub_k, bits))
                            })
                        };
                        if bounded_ok {
                            continue;
                        }

                        // Rule 3: unwind a block parameter of a merge/inner block strictly
                        // dominated by `header` (whose every predecessor is also dominated by `header`).
                        let mb_info = param_site
                            .get(&raw_arg)
                            .or_else(|| param_site.get(&arg_c))
                            .or_else(|| param_site.get(&arg_p))
                            .copied();
                        if let Some((mb, mpos)) = mb_info {
                            if mb != header
                                && visited.len() < 32
                                && self.doms.dominates(header, mb)
                                && !incoming[mb.0 as usize].is_empty()
                                && incoming[mb.0 as usize]
                                    .iter()
                                    .all(|(mp, _)| self.doms.dominates(header, *mp))
                            {
                                // Mark the exact block parameter (never its GVN canonical value,
                                // which for single-/uniform-predecessor blocks equals the incoming
                                // argument and would skip verifying that argument!).
                                let mb_param = func.blocks[mb].params[mpos];
                                if !visited.insert(mb_param) {
                                    continue;
                                }
                                for (mp, m_args) in &incoming[mb.0 as usize] {
                                    if let Some(&ma) = m_args.get(mpos) {
                                        work.push((*mp, ma));
                                    } else {
                                        back_ok = false;
                                        break;
                                    }
                                }
                                if back_ok {
                                    continue;
                                }
                            }
                        }

                        back_ok = false;
                        break;
                    }

                    if back_ok {
                        added_bounds.push(DownwardBound {
                            param: param_p,
                            witness_param: param,
                            param_bits: bits,
                            header,
                            len_canon: len_c,
                            len_val,
                            sub_k,
                            origin,
                        });
                    }
                }
                self.downward_bounds.extend(added_bounds);
            }
        }
    }
}
