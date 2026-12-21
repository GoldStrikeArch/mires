//! Bounds-check proof obligations and memory-effect reachability checks for [`Analysis`].

use std::collections::{BTreeSet, VecDeque};
use std::num::NonZeroU128;

use crate::analysis::effects::Purity as EffectsPurity;
use crate::analysis::heap::is_global_vec_ty;
use crate::jir::repr::{Func, Op, OpKind, RBlockId, RCallee, ValueId};
use crate::jir::semantic::{BinaryOp, CallSemantic, CastKind, ConstTree, DefinitionId, DropGlue};
use crate::jir::TypeTable;
use crate::lower::fuse::{op_purity, Purity};

use super::super::cfg::mask;
use super::super::witness::{
    ArenaIndexSource, BoundsFact, ChainStep, GuardSite, MinBridge, NumericBound, SentinelGuard,
    SubOffset, SumBaseRel,
};
use super::gvn::LenOrigin;
use super::iv::width_max;
use super::{
    is_vec_len_preserving_call, Analysis, Bound, Direction, DownwardOrigin, LocalElemBound, OpSite,
    RangeInputs, Rel, Site,
};

impl Site {
    fn guard(self) -> GuardSite {
        match self {
            Site::Edge { target, cond } => GuardSite {
                block: target,
                cond,
            },
            Site::Assert { block, cond, .. } => GuardSite { block, cond },
        }
    }
}

impl Analysis {
    /// Tries to prove the assert at `site` with condition `cond`; `deleted` names the
    /// asserts already removed, whose fact sites are no longer usable evidence.
    ///
    /// Returns the proven comparison operands `(cond_idx, cond_len)` alongside the [`BoundsFact`]
    /// so the witness records the exact `Lt(cond_idx, cond_len)` condition eliminated by removing
    /// the assert (even when MIR GVN reused a dominating comparison `cond` while the diagnostic
    /// `BoundsCheck` payload still refers to a separate `CellLoad` of the length).
    pub(super) fn prove(
        &self,
        ctx: RangeInputs<'_>,
        cond: ValueId,
        site: OpSite,
        deleted: &BTreeSet<OpSite>,
    ) -> Option<(ValueId, ValueId, BoundsFact)> {
        let block = site.block;
        let index = site.index;
        let func = ctx.func;
        let table = ctx.table;
        let (idx, len) = match self.def_kind(func, self.canon(cond)) {
            Some(OpKind::Binary {
                op: BinaryOp::Lt,
                l,
                r,
                ty,
            }) if matches!(table.int_info(*ty), Some((false, _))) => (*l, *r),
            Some(OpKind::Binary {
                op: BinaryOp::Gt,
                l,
                r,
                ty,
            }) if matches!(table.int_info(*ty), Some((false, _))) => (*r, *l),
            _ => return None,
        };
        // Resolve the assert condition's raw operands WITHOUT consulting `self.canon`, so two
        // distinct `PtrMetadata`/`VecLen`/`Deref` re-reads unified by GVN are still recognized as
        // distinct SSA definitions requiring `effect_between`.
        let raw_cond_operands = match self.def_kind(func, self.peel_identity(func, table, cond)) {
            Some(OpKind::Binary {
                op: BinaryOp::Lt,
                l,
                r,
                ty,
            }) if matches!(table.int_info(*ty), Some((false, _))) => Some((*l, *r)),
            Some(OpKind::Binary {
                op: BinaryOp::Gt,
                l,
                r,
                ty,
            }) if matches!(table.int_info(*ty), Some((false, _))) => Some((*r, *l)),
            _ => None,
        };
        let raw_len = raw_cond_operands.map(|(_, rl)| rl);

        let (active_facts, active_ne) = self.active_facts_at(block, index, deleted);

        // 1. Numeric: the intervals (refined by dominating entry facts, `!=` disequalities, and
        // earlier non-deleted asserts in this block) alone imply it.
        if let (Some(iv_idx), Some(iv_len)) = (
            self.interval_under(idx, &active_facts, &active_ne),
            self.interval_under(len, &active_facts, &active_ne),
        ) {
            if let Some(bound) = NumericBound::try_new(iv_idx.hi(), iv_len.lo()) {
                return Some((idx, len, BoundsFact::Numeric(bound)));
            }
        }

        // 2. Symbolic: a dominating fact over the same base against the same length term.
        let (base, k_index) = self.peel(func, table, block, idx);
        let length_term = self.canon(len);
        for &fact_index in active_facts.iter() {
            let fact = &self.facts[fact_index];
            if fact.synthetic_interval_only {
                continue;
            }
            let Bound::Value(fact_y) = fact.y else {
                continue;
            };
            if self.canon(fact_y) != length_term {
                continue;
            }
            let mut same_base_vx: Option<ValueId> = None;
            let offsets = match fact.x {
                Bound::Value(vx) => {
                    let (fact_base, k_fact) = self.peel(func, table, block, vx);
                    if fact_base == base {
                        same_base_vx = Some(vx);
                        let implied = match fact.rel {
                            Rel::Lt => k_index <= k_fact,
                            Rel::Le => k_index < k_fact,
                        };
                        if implied {
                            let shift = k_index.min(k_fact);
                            let oi = k_index
                                .checked_sub(shift)
                                .and_then(|v| u128::try_from(v).ok());
                            let of = k_fact
                                .checked_sub(shift)
                                .and_then(|v| u128::try_from(v).ok());
                            oi.zip(of)
                        } else {
                            None
                        }
                    } else if let (Some(iv_idx), Some(iv_fact)) = (
                        self.interval_under(idx, &active_facts, &active_ne),
                        self.interval_under(vx, &active_facts, &active_ne),
                    ) {
                        let implied = match fact.rel {
                            Rel::Lt => iv_idx.hi() <= iv_fact.lo(),
                            Rel::Le => iv_idx.hi() < iv_fact.lo(),
                        };
                        implied.then_some((iv_idx.hi(), iv_fact.lo()))
                    } else {
                        None
                    }
                }
                Bound::Const(c_fact) => self
                    .interval_under(idx, &active_facts, &active_ne)
                    .and_then(|iv_idx| {
                        let implied = match fact.rel {
                            Rel::Lt => iv_idx.hi() <= c_fact,
                            Rel::Le => iv_idx.hi() < c_fact,
                        };
                        implied.then_some((iv_idx.hi(), c_fact))
                    }),
            };
            let Some((offset_index, offset_fact)) = offsets else {
                continue;
            };
            let rhs_reread =
                raw_len.is_none_or(|rl| !self.same_ssa_scalar(func, table, fact_y, rl));
            let lhs_reread = same_base_vx.is_some_and(|vx| {
                raw_cond_operands.is_none_or(|(ri, _)| {
                    !self.same_ssa_scalar(
                        func,
                        table,
                        self.peel_identity_affine(func, table, ri),
                        self.peel_identity_affine(func, table, vx),
                    )
                })
            });
            if (rhs_reread || lhs_reread) && self.effect_between(ctx, fact.site, block, index) {
                continue;
            }
            return Some((
                idx,
                len,
                BoundsFact::Dominating {
                    guard: fact.site.guard(),
                    offset_index,
                    offset_fact,
                    strict: fact.rel == Rel::Lt,
                },
            ));
        }

        // 2b. Downward-monotone loop parameter bound (`base` is a downward-monotone param <= or <
        // `length_term`, e.g. `while j > 0 { a[j - 1]; a[j]; j -= 1; }` or `while k > 0 { k -= 1; a[k]; }`).
        for db in &self.downward_bounds {
            if db.param != base || db.len_canon != length_term {
                continue;
            }
            if !self.doms.dominates(db.header, block) {
                continue;
            }
            let (strict, witness_guard) = match db.origin {
                DownwardOrigin::EntryFact { site, rel } => {
                    let strict = rel == Rel::Lt;
                    let implied = if strict { k_index <= 0 } else { k_index < 0 };
                    if !implied {
                        continue;
                    }
                    let guard = match site {
                        Site::Edge { .. } => Some(site.guard()),
                        Site::Assert {
                            block: fb,
                            index: fi,
                            ..
                        } => (!deleted.contains(&OpSite {
                            block: fb,
                            index: fi,
                        }))
                        .then_some(site.guard()),
                    };
                    (strict, guard)
                }
                DownwardOrigin::EntryEqualsLen => {
                    if k_index >= 0 {
                        continue;
                    }
                    // For `k <= len` with `k_index < 0`, find a dominating guard proving `k >= 1`!
                    let guard = active_facts
                        .iter()
                        .find_map(|&fi| {
                            let f = &self.facts[fi];
                            if f.synthetic_interval_only {
                                return None;
                            }
                            let proves_pos = matches!(f.y, Bound::Value(y) if self.canon(y) == base)
                                && match (f.x, f.rel) {
                                    (Bound::Const(_), Rel::Lt) => true,
                                    (Bound::Const(c), Rel::Le) => c >= 1,
                                    (Bound::Value(x), Rel::Lt) => self.interval(x).is_some(),
                                    (Bound::Value(x), Rel::Le) => {
                                        self.interval(x).is_some_and(|iv| iv.lo() >= 1)
                                    }
                                };
                            proves_pos.then_some(f.site.guard())
                        })
                        .or_else(|| {
                            active_ne.iter().find_map(|&ni| {
                                let nf = &self.ne_facts[ni];
                                (self.canon(nf.v) == base && nf.c == 0).then_some(nf.site.guard())
                            })
                        });
                    (false, guard)
                }
            };
            if let Some(guard) = witness_guard {
                if let Ok(sub_offset) = u128::try_from(-k_index) {
                    return Some((
                        idx,
                        len,
                        BoundsFact::DownwardLoop {
                            header: db.header,
                            param: db.param,
                            guard,
                            sub_offset,
                            strict,
                        },
                    ));
                }
            }
        }

        // 3. Symbolic bitmask bound: `idx = x & mask`, where `mask == len - 1` (and `len >= 1`),
        // or `mask == (1 << k) - 1` and `len` has exact `vec_one_shl_len == (k, _)`.
        if let Some(bm) = self.prove_bitmask(func, table, idx, len, &active_facts, &active_ne) {
            return Some((idx, len, bm));
        }

        // 4. Local non-escaping bounded-element `Vec` (`LocalBoundedVec`, e.g. `earcut::refine`,
        // `fflate::h_tree`, `d3-hierarchy::circles::siblings`, `minisearch::order`).
        if let Some(lbv) =
            self.prove_local_bounded_vec(func, table, idx, length_term, &active_facts, &active_ne)
        {
            return Some((idx, len, lbv));
        }

        // 5. Whole-program monotone-arena & `ReturnVecElemBound` invariant (`MonotoneArena`).
        if ctx.arena_facts.is_some() {
            if let Some(ma) = self.prove_monotone_arena(idx, length_term, &active_ne) {
                return Some((idx, len, ma));
            }
        }

        // 6. Bounded transitive relational chain (`BitAndMask`, `SubMonotone`, `AddSubMonotone`,
        // `SumCancel`, `MinParam`, and 2-step `Guard` transitivity).
        if let Some(steps) = self.prove_chain(
            ctx,
            raw_cond_operands.map_or(idx, |(ri, _)| ri),
            raw_len,
            length_term,
            site,
            &active_facts,
            deleted,
        ) {
            return Some((idx, len, BoundsFact::Chain(steps)));
        }

        None
    }

    fn prove_bitmask(
        &self,
        func: &Func,
        table: &TypeTable,
        idx: ValueId,
        len: ValueId,
        active_facts: &[usize],
        active_ne: &[usize],
    ) -> Option<BoundsFact> {
        let idx_c = self.canon(idx);
        let len_c = self.canon(len);
        let OpKind::Binary {
            op: BinaryOp::BitAnd,
            l,
            r,
            ty,
        } = self.def_kind(func, idx_c)?
        else {
            return None;
        };
        if !matches!(table.int_info(*ty), Some((false, _))) {
            return None;
        }
        let one_shl_shift = |v: ValueId| -> Option<ValueId> {
            let vc = self.canon(v);
            if let Some(LenOrigin::OneShl { shift, .. }) = self.exact_len_origin(v) {
                return Some(shift);
            }
            if let Some(OpKind::Binary {
                op: BinaryOp::Shl | BinaryOp::ShlUnchecked,
                l: sl,
                r: sr,
                ..
            }) = self.def_kind(func, vc)
            {
                if matches!(
                    self.def_kind(func, self.canon(*sl)),
                    Some(OpKind::Const(ConstTree::Scalar { bits: 1, .. }))
                ) {
                    return Some(self.canon(*sr));
                }
            }
            None
        };
        let len_shl = one_shl_shift(len).or_else(|| one_shl_shift(len_c));

        for mask_side in [*l, *r] {
            let mc = self.canon(mask_side);
            let Some(OpKind::Binary {
                op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                l: sub_l,
                r: sub_r,
                ..
            }) = self.def_kind(func, mc)
            else {
                continue;
            };
            let is_one = matches!(
                self.def_kind(func, self.canon(*sub_r)),
                Some(OpKind::Const(ConstTree::Scalar { bits: 1, .. }))
            );
            if !is_one {
                continue;
            }
            let sub_l_c = self.canon(*sub_l);
            let matches_len = sub_l_c == len_c
                || matches!((one_shl_shift(sub_l_c), len_shl), (Some(a), Some(b)) if a == b);
            if !matches_len {
                continue;
            }
            // Verify `sub_l >= 1`!
            let iv_lo = self
                .interval_under(sub_l_c, active_facts, active_ne)
                .map_or(0, |iv| iv.lo());
            if iv_lo < 1 {
                continue;
            }
            // Find an optional dominating nonzero guard site if `sub_l` isn't statically `1 << k`,
            // constant `>= 1`, or a positive doubling loop.
            let nonzero_guard = active_ne
                .iter()
                .find_map(|&ni| {
                    let nf = &self.ne_facts[ni];
                    (self.canon(nf.v) == sub_l_c && nf.c == 0).then_some(nf.site.guard())
                })
                .or_else(|| {
                    active_facts.iter().find_map(|&fi| {
                        let f = &self.facts[fi];
                        if f.synthetic_interval_only {
                            return None;
                        }
                        let proves_pos = matches!(f.y, Bound::Value(y) if self.canon(y) == sub_l_c)
                            && match (f.x, f.rel) {
                                (Bound::Const(_), Rel::Lt) => true,
                                (Bound::Const(c), Rel::Le) => c >= 1,
                                (Bound::Value(x), Rel::Lt) => self.interval(x).is_some(),
                                (Bound::Value(x), Rel::Le) => {
                                    self.interval(x).is_some_and(|iv| iv.lo() >= 1)
                                }
                            };
                        proves_pos.then_some(f.site.guard())
                    })
                });
            return Some(BoundsFact::Bitmask {
                and_val: idx_c,
                mask_val: mc,
                len_val: sub_l_c,
                nonzero_guard,
            });
        }
        None
    }

    fn prove_local_bounded_vec(
        &self,
        func: &Func,
        table: &TypeTable,
        idx: ValueId,
        length_term: ValueId,
        active_facts: &[usize],
        active_ne: &[usize],
    ) -> Option<BoundsFact> {
        if self.load_to_local_vec.is_empty() {
            return None;
        }
        let idx_c = self.canon(idx);
        // Case 0: direct `load` from a `LocalElemBound::Lt` local Vec (`SubOffset::Zero`).
        if let Some(&lvi) = self
            .load_to_local_vec
            .get(&idx)
            .or_else(|| self.load_to_local_vec.get(&idx_c))
        {
            let info = self.local_bounded_vecs[lvi];
            if info.len_canon == length_term && info.bound == LocalElemBound::Lt {
                return Some(BoundsFact::LocalBoundedVec {
                    vec_root: info.vec_root,
                    load_val: idx_c,
                    sub_offset: SubOffset::Zero,
                });
            }
        }
        // Case 1 & 2: `idx = load - k` (`k == 1` for `Le` with `load >= 1`, `k == 2` for `LePlusOne`
        // with `load >= 2`).
        let OpKind::Binary {
            op: BinaryOp::Sub | BinaryOp::SubUnchecked,
            l,
            r,
            ty,
        } = self.def_kind(func, idx_c)?
        else {
            return None;
        };
        if !matches!(table.int_info(*ty), Some((false, _))) {
            return None;
        }
        let OpKind::Const(ConstTree::Scalar { bits: kb, bytes }) =
            self.def_kind(func, self.canon(*r))?
        else {
            return None;
        };
        let k = mask(*kb, *bytes);
        let lc = self.canon(*l);
        let &lvi = self
            .load_to_local_vec
            .get(l)
            .or_else(|| self.load_to_local_vec.get(&lc))?;
        let info = self.local_bounded_vecs[lvi];
        if info.len_canon != length_term {
            return None;
        }
        let ok = (info.bound == LocalElemBound::Le && k == 1)
            || (info.bound == LocalElemBound::LePlusOne && k == 2);
        if !ok {
            return None;
        }
        if !self
            .interval_under(lc, active_facts, active_ne)
            .is_some_and(|iv| iv.lo() >= k)
        {
            return None;
        }
        let offset = NonZeroU128::new(k)?;
        // Locate dominating guard ensuring `lc >= k` (either `!= (k - 1)` or `<`/`<=` fact).
        let guard = active_ne
            .iter()
            .find_map(|&ni| {
                let nf = &self.ne_facts[ni];
                (self.canon(nf.v) == lc && nf.c == k - 1).then_some(nf.site.guard())
            })
            .or_else(|| {
                active_facts.iter().find_map(|&fi| {
                    let f = &self.facts[fi];
                    if f.synthetic_interval_only {
                        return None;
                    }
                    let proves_pos = matches!(f.y, Bound::Value(y) if self.canon(y) == lc)
                        && match (f.x, f.rel) {
                            (Bound::Const(_), Rel::Lt) => true,
                            (Bound::Const(c), Rel::Le) => c >= 1,
                            (Bound::Value(x), Rel::Lt) => self.interval(x).is_some(),
                            (Bound::Value(x), Rel::Le) => {
                                self.interval(x).is_some_and(|iv| iv.lo() >= 1)
                            }
                        };
                    proves_pos.then_some(f.site.guard())
                })
            })?;
        Some(BoundsFact::LocalBoundedVec {
            vec_root: info.vec_root,
            load_val: lc,
            sub_offset: SubOffset::Guarded { offset, guard },
        })
    }

    fn prove_monotone_arena(
        &self,
        idx: ValueId,
        length_term: ValueId,
        active_ne: &[usize],
    ) -> Option<BoundsFact> {
        if self.ret_vec_elem_len.is_empty() && self.arena_val_origin.is_empty() {
            return None;
        }
        let idx_c = self.canon(idx);
        // 1. `ReturnVecElemBound`: `v` loaded from a certified returned `Vec` (e.g. `walk(nodes)`).
        if let Some(&(target_len, callee)) = self
            .ret_vec_elem_len
            .get(&idx)
            .or_else(|| self.ret_vec_elem_len.get(&idx_c))
        {
            if target_len == length_term {
                return Some(BoundsFact::MonotoneArena {
                    elem_def: DefinitionId {
                        crate_id: 0,
                        local_hash: 0,
                    },
                    sentinel: None,
                    source: ArenaIndexSource::ReturnVecElem { callee },
                });
            }
        }
        // 2. Proven `ArenaValOrigin` matching `arena_len_handle[length_term]`!
        let orig = self
            .arena_val_origin
            .get(&idx_c)
            .or_else(|| self.arena_val_origin.get(&idx))?;
        let handles = self.arena_len_handle.get(&length_term)?;
        if !handles.contains(&(orig.elem_def, orig.handle)) {
            return None;
        }
        match orig.sentinel {
            None => Some(BoundsFact::MonotoneArena {
                elem_def: orig.elem_def,
                sentinel: None,
                source: orig.source,
            }),
            Some(value) => {
                let guard = active_ne.iter().find_map(|&ni| {
                    let nf = &self.ne_facts[ni];
                    (self.canon(nf.v) == idx_c && nf.c == value).then_some(nf.site.guard())
                })?;
                Some(BoundsFact::MonotoneArena {
                    elem_def: orig.elem_def,
                    sentinel: Some(SentinelGuard { value, guard }),
                    source: orig.source,
                })
            }
        }
    }

    fn peel_copy(&self, func: &Func, mut v: ValueId) -> ValueId {
        for _ in 0..8 {
            match self.def_kind(func, v) {
                Some(OpKind::Copy(src) | OpKind::Move(src)) => v = *src,
                _ => break,
            }
        }
        v
    }

    fn is_site_deleted(site: Site, deleted: &BTreeSet<OpSite>) -> bool {
        matches!(
            site,
            Site::Assert { block, index, .. } if deleted.contains(&OpSite { block, index })
        )
    }

    /// Peels purely SSA value-preserving wrappers (`Copy`, `Move`, same-width unsigned `IntToInt`)
    /// without consulting `self.canon`, preserving distinct memory/metadata re-read identities.
    fn peel_identity(&self, func: &Func, table: &TypeTable, mut v: ValueId) -> ValueId {
        for _ in 0..8 {
            match self.def_kind(func, v) {
                Some(OpKind::Copy(src) | OpKind::Move(src)) => v = *src,
                Some(OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v: src,
                    from,
                    to,
                }) if matches!(
                    (table.int_info(*from), table.int_info(*to)),
                    (Some((false, fb)), Some((false, tb))) if fb == tb
                ) =>
                {
                    v = *src;
                }
                _ => break,
            }
        }
        v
    }

    /// Peels affine `+ const` / `- const` steps without consulting `self.canon`.
    fn peel_identity_affine(&self, func: &Func, table: &TypeTable, mut v: ValueId) -> ValueId {
        for _ in 0..8 {
            v = self.peel_identity(func, table, v);
            match self.def_kind(func, v) {
                Some(OpKind::Binary {
                    op: BinaryOp::Add | BinaryOp::AddUnchecked,
                    l,
                    r,
                    ty,
                }) if matches!(table.int_info(*ty), Some((false, _))) => {
                    let lc = matches!(
                        self.def_kind(func, self.peel_identity(func, table, *l)),
                        Some(OpKind::Const(ConstTree::Scalar { .. }))
                    );
                    let rc = matches!(
                        self.def_kind(func, self.peel_identity(func, table, *r)),
                        Some(OpKind::Const(ConstTree::Scalar { .. }))
                    );
                    match (lc, rc) {
                        (false, true) => v = *l,
                        (true, false) => v = *r,
                        _ => break,
                    }
                }
                Some(OpKind::Binary {
                    op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                    l,
                    r,
                    ty,
                }) if matches!(table.int_info(*ty), Some((false, _))) => {
                    if matches!(
                        self.def_kind(func, self.peel_identity(func, table, *r)),
                        Some(OpKind::Const(ConstTree::Scalar { .. }))
                    ) {
                        v = *l;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        self.peel_identity(func, table, v)
    }

    /// True when `a` and `b` denote the exact same immutable SSA scalar value (no memory/metadata
    /// re-read bridging via `self.canon`).
    fn same_ssa_scalar(&self, func: &Func, table: &TypeTable, a: ValueId, b: ValueId) -> bool {
        let pa = self.peel_identity(func, table, a);
        let pb = self.peel_identity(func, table, b);
        if pa == pb {
            return true;
        }
        match (self.def_kind(func, pa), self.def_kind(func, pb)) {
            (
                Some(OpKind::Const(ConstTree::Scalar {
                    bits: ba,
                    bytes: wa,
                })),
                Some(OpKind::Const(ConstTree::Scalar {
                    bits: bb,
                    bytes: wb,
                })),
            ) => mask(*ba, *wa) == mask(*bb, *wb),
            _ => false,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "bounded relational chain entry point threading raw target_len for reread checks"
    )]
    fn prove_chain(
        &self,
        ctx: RangeInputs<'_>,
        idx: ValueId,
        target_len: Option<ValueId>,
        length_term: ValueId,
        site: OpSite,
        active_facts: &[usize],
        deleted: &BTreeSet<OpSite>,
    ) -> Option<Vec<ChainStep>> {
        let mut visited: Vec<ValueId> = vec![self.canon(idx)];
        let steps = self.prove_chain_to_len(
            ctx,
            idx,
            0,
            target_len,
            length_term,
            false,
            site,
            active_facts,
            deleted,
            0,
            &mut visited,
        )?;
        (!steps.is_empty() && steps.len() <= 6).then_some(steps)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "bounded depth-3 relational chain solver matching witness::check_bounds_chain"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "exhaustive 7-rule relational chain solver mirroring witness::check_bounds_chain"
    )]
    fn prove_chain_to_len(
        &self,
        ctx: RangeInputs<'_>,
        cur: ValueId,
        cur_add: u128,
        target_len: Option<ValueId>,
        length_term: ValueId,
        any_strict: bool,
        site: OpSite,
        active_facts: &[usize],
        deleted: &BTreeSet<OpSite>,
        depth: u8,
        visited: &mut Vec<ValueId>,
    ) -> Option<Vec<ChainStep>> {
        let func = ctx.func;
        let table = ctx.table;
        let block = site.block;
        let index = site.index;
        let cur_c = self.canon(cur);

        if cur_add == 0 && any_strict && cur_c == length_term {
            return Some(Vec::new());
        }

        // Rule A: Single dominating guard directly reaching `length_term`.
        let (cur_base, cur_k) = self.peel(func, table, block, cur);
        let cur_k_shifted = i128::try_from(cur_add)
            .ok()
            .and_then(|a| cur_k.checked_add(a));
        let shifted_guard_ok = |fx_base: ValueId, fx_k: i128| -> bool {
            if cur_base != fx_base {
                return false;
            }
            let Some(ck) = cur_k_shifted else {
                return false;
            };
            if ck > fx_k {
                return false;
            }
            if cur_add > 0 && fx_k > 0 {
                let Ok(fx_k_u) = u128::try_from(fx_k) else {
                    return false;
                };
                let Some(bits) = self.widths[cur_base] else {
                    return false;
                };
                let Some(iv) = self.interval_in(cur_base, block) else {
                    return false;
                };
                if iv
                    .hi()
                    .checked_add(fx_k_u)
                    .is_none_or(|s| s > width_max(bits))
                {
                    return false;
                }
            }
            true
        };
        for &fi in active_facts {
            let fact = &self.facts[fi];
            if fact.synthetic_interval_only {
                continue;
            }
            if !any_strict && fact.rel != Rel::Lt {
                continue;
            }
            let (Bound::Value(fx), Bound::Value(fy)) = (fact.x, fact.y) else {
                continue;
            };
            if self.canon(fy) != length_term {
                continue;
            }
            let (fx_base, fx_k) = self.peel(func, table, block, fx);
            if !shifted_guard_ok(fx_base, fx_k) {
                continue;
            }
            let rhs_reread = target_len.is_none_or(|tl| !self.same_ssa_scalar(func, table, fy, tl));
            let lhs_reread = !self.same_ssa_scalar(
                func,
                table,
                self.peel_identity_affine(func, table, cur),
                self.peel_identity_affine(func, table, fx),
            );
            if (rhs_reread || lhs_reread) && self.effect_between(ctx, fact.site, block, index) {
                continue;
            }
            return Some(vec![ChainStep::Guard {
                guard: fact.site.guard(),
                lhs: fx,
                rhs: fy,
                strict: fact.rel == Rel::Lt,
            }]);
        }

        if depth >= 3 {
            return None;
        }

        // When carrying a pending `AddSubMonotone` offset, only an intermediate `Guard` step
        // (Rule E) may consume it, mirroring `witness::check_bounds_chain`.
        if cur_add > 0 {
            if depth < 2 {
                for &fi in active_facts {
                    let fact = &self.facts[fi];
                    if fact.synthetic_interval_only {
                        continue;
                    }
                    let (Bound::Value(fx), Bound::Value(fy)) = (fact.x, fact.y) else {
                        continue;
                    };
                    let fyc = self.canon(fy);
                    if fyc == length_term || visited.contains(&fyc) {
                        continue;
                    }
                    let (fx_base, fx_k) = self.peel(func, table, block, fx);
                    if !shifted_guard_ok(fx_base, fx_k) {
                        continue;
                    }
                    let lhs_reread = !self.same_ssa_scalar(
                        func,
                        table,
                        self.peel_identity_affine(func, table, cur),
                        self.peel_identity_affine(func, table, fx),
                    );
                    if lhs_reread && self.effect_between(ctx, fact.site, block, index) {
                        continue;
                    }
                    visited.push(fyc);
                    let tail = self.prove_chain_to_len(
                        ctx,
                        fy,
                        0,
                        target_len,
                        length_term,
                        any_strict || fact.rel == Rel::Lt,
                        site,
                        active_facts,
                        deleted,
                        depth + 1,
                        visited,
                    );
                    visited.pop();
                    if let Some(mut tail) = tail {
                        tail.insert(
                            0,
                            ChainStep::Guard {
                                guard: fact.site.guard(),
                                lhs: fx,
                                rhs: fy,
                                strict: fact.rel == Rel::Lt,
                            },
                        );
                        return Some(tail);
                    }
                }
            }
            return None;
        }

        let cur_p = self.peel_identity(func, table, cur);

        // Rule B: Unsigned `BitAnd`: `(a & m) <= m`.
        if let Some(OpKind::Binary {
            op: BinaryOp::BitAnd,
            l,
            r,
            ty,
        }) = self.def_kind(func, cur_p)
        {
            if matches!(table.int_info(*ty), Some((false, _))) {
                for mask_val in [*l, *r] {
                    let mc = self.canon(mask_val);
                    if visited.contains(&mc) {
                        continue;
                    }
                    visited.push(mc);
                    let tail = self.prove_chain_to_len(
                        ctx,
                        mask_val,
                        0,
                        target_len,
                        length_term,
                        any_strict,
                        site,
                        active_facts,
                        deleted,
                        depth + 1,
                        visited,
                    );
                    visited.pop();
                    if let Some(mut tail) = tail {
                        tail.insert(
                            0,
                            ChainStep::BitAndMask {
                                lhs: cur_p,
                                mask: mask_val,
                            },
                        );
                        return Some(tail);
                    }
                }
            }
        }

        // Rule C: Non-underflowing unsigned `Sub`: `minuend - subtrahend <= minuend`.
        if let Some(OpKind::Binary {
            op: BinaryOp::Sub | BinaryOp::SubUnchecked,
            l: minuend,
            r: subtrahend,
            ty,
        }) = self.def_kind(func, cur_p)
        {
            if let Some((false, bits)) = table.int_info(*ty) {
                let min_p = self.peel_copy(func, *minuend);
                let min_c = self.canon(*minuend);
                if !visited.contains(&min_c) {
                    // Candidate bases: `minuend`, or addends of `minuend = al + ar`.
                    let mut bases: Vec<(ValueId, bool)> = vec![(*minuend, true)];
                    if let Some(OpKind::Binary {
                        op: BinaryOp::Add | BinaryOp::AddUnchecked,
                        l: al,
                        r: ar,
                        ty: aty,
                    }) = self.def_kind(func, min_p)
                    {
                        if table.int_info(*aty) == Some((false, bits)) {
                            let max = width_max(bits);
                            let non_wrapping = self
                                .interval_in(*al, block)
                                .zip(self.interval_in(*ar, block))
                                .is_some_and(|(a, b)| {
                                    a.hi().checked_add(b.hi()).is_some_and(|s| s <= max)
                                });
                            bases.push((*al, non_wrapping));
                            bases.push((*ar, non_wrapping));
                        }
                    }

                    let mut cert: Option<(GuardSite, Option<MinBridge>, bool)> = None;
                    for &(base, already_nonwrap) in &bases {
                        if let Some((sg, bm)) = self.find_le_or_min_cert(
                            ctx,
                            *subtrahend,
                            base,
                            site,
                            active_facts,
                            deleted,
                        ) {
                            cert = Some((sg, bm, already_nonwrap));
                            break;
                        }
                    }

                    if let Some((sub_guard, bridge_min, already_nonwrap)) = cert {
                        visited.push(min_c);
                        let tail = self.prove_chain_to_len(
                            ctx,
                            *minuend,
                            0,
                            target_len,
                            length_term,
                            any_strict,
                            site,
                            active_facts,
                            deleted,
                            depth + 1,
                            visited,
                        );
                        visited.pop();
                        if let Some(mut tail) = tail {
                            // If `base` was an addend of `minuend = al + ar`, require either
                            // interval no-wrap or `SumCancel` on `minuend` (which proves no-wrap).
                            let tail_proves_nowrap = matches!(
                                tail.first(),
                                Some(ChainStep::SumCancel { lhs, .. }) if self.canon(*lhs) == min_c
                            );
                            if already_nonwrap || tail_proves_nowrap {
                                tail.insert(
                                    0,
                                    ChainStep::SubMonotone {
                                        lhs: cur_p,
                                        minuend: *minuend,
                                        sub_guard,
                                        bridge_min,
                                    },
                                );
                                return Some(tail);
                            }
                        }
                    }
                }
            }
        }

        // Rule C2: Non-underflowing subtraction + non-wrapping constant offset:
        // `(base - subtrahend) + offset <= base + offset` when `subtrahend <= base` and
        // `base <= width_max(bits) - offset`.
        let add_operands = match self.def_kind(func, cur_p) {
            Some(OpKind::Binary {
                op: BinaryOp::Add | BinaryOp::AddUnchecked,
                l,
                r,
                ty,
            }) => Some((*l, *r, *ty)),
            Some(OpKind::Field {
                base: fb,
                variant: None,
                field: 0,
            }) => match self.def_kind(func, self.peel_copy(func, *fb)) {
                Some(OpKind::Binary {
                    op: BinaryOp::AddWithOverflow,
                    l,
                    r,
                    ty,
                }) => Some((*l, *r, *ty)),
                _ => None,
            },
            _ => None,
        };
        if let Some((al, ar, ty)) = add_operands {
            if let Some((false, bits)) = table.int_info(ty) {
                let max = width_max(bits);
                let const_u = |v: ValueId| match self.def_kind(func, self.canon(v)) {
                    Some(OpKind::Const(ConstTree::Scalar { bits: raw, bytes })) => {
                        Some(mask(*raw, *bytes).min(max))
                    }
                    _ => None,
                };
                let pair = match (const_u(al), const_u(ar)) {
                    (None, Some(k)) if k > 0 => Some((al, k)),
                    (Some(k), None) if k > 0 => Some((ar, k)),
                    _ => None,
                };
                if let Some((sub_val, offset)) = pair {
                    let sub_p = self.peel_copy(func, sub_val);
                    let sub_operands = match self.def_kind(func, sub_p) {
                        Some(OpKind::Binary {
                            op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                            l,
                            r,
                            ty: sty,
                        }) => Some((*l, *r, *sty)),
                        Some(OpKind::Field {
                            base: fb,
                            variant: None,
                            field: 0,
                        }) => match self.def_kind(func, self.peel_copy(func, *fb)) {
                            Some(OpKind::Binary {
                                op: BinaryOp::SubWithOverflow,
                                l,
                                r,
                                ty: sty,
                            }) => Some((*l, *r, *sty)),
                            _ => None,
                        },
                        _ => None,
                    };
                    if let Some((base, subtrahend, sty)) = sub_operands {
                        let base_c = self.canon(base);
                        let nonwrap = table.int_info(sty) == Some((false, bits))
                            && !visited.contains(&base_c)
                            && max.checked_sub(offset).is_some_and(|lim| {
                                self.interval_in(base, block)
                                    .is_some_and(|iv| iv.hi() <= lim)
                            });
                        if nonwrap {
                            if let Some((sub_guard, bridge_min)) = self.find_le_or_min_cert(
                                ctx,
                                subtrahend,
                                base,
                                site,
                                active_facts,
                                deleted,
                            ) {
                                visited.push(base_c);
                                let tail = self.prove_chain_to_len(
                                    ctx,
                                    base,
                                    offset,
                                    target_len,
                                    length_term,
                                    any_strict,
                                    site,
                                    active_facts,
                                    deleted,
                                    depth + 1,
                                    visited,
                                );
                                visited.pop();
                                if let Some(mut tail) = tail {
                                    tail.insert(
                                        0,
                                        ChainStep::AddSubMonotone {
                                            lhs: cur_p,
                                            base,
                                            offset,
                                            sub_guard,
                                            bridge_min,
                                        },
                                    );
                                    return Some(tail);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Rule D: Sum cancellation `base + x < hi` (or `<= hi`) via `base <= sub_base <= hi` and
        // `x </<= (mid <=) hi - sub_base`, supporting both plain and `*WithOverflow` `Field(0)` ops.
        if let Some((al, ar, ty)) = add_operands {
            if let Some((false, bits)) = table.int_info(ty) {
                for (base, x) in [(al, ar), (ar, al)] {
                    let (x_base, x_k) = self.peel(func, table, block, x);
                    for &fi in active_facts {
                        let fact = &self.facts[fi];
                        if fact.synthetic_interval_only {
                            continue;
                        }
                        let (Bound::Value(fx), Bound::Value(fy)) = (fact.x, fact.y) else {
                            continue;
                        };
                        let (fx_base, fx_k) = self.peel(func, table, block, fx);
                        if x_base != fx_base || x_k > fx_k {
                            continue;
                        }
                        let lhs_reread = !self.same_ssa_scalar(
                            func,
                            table,
                            self.peel_identity_affine(func, table, x),
                            self.peel_identity_affine(func, table, fx),
                        );
                        if lhs_reread && self.effect_between(ctx, fact.site, block, index) {
                            continue;
                        }
                        let mut diffs: Vec<(ValueId, Option<MinBridge>)> = vec![(fy, None)];
                        let fyc = self.canon(fy);
                        for mp in &self.min_param_facts {
                            if self.canon(mp.param) == fyc
                                && self.doms.dominates(mp.block, block)
                                && !Self::is_site_deleted(mp.other_guard, deleted)
                            {
                                diffs.push((
                                    mp.rhs,
                                    Some(MinBridge::Param {
                                        mid: mp.param,
                                        guard: mp.other_guard.guard(),
                                    }),
                                ));
                            }
                        }
                        for mf in &self.min_intrinsic_facts {
                            if self.canon(mf.res) == fyc && self.doms.dominates(mf.block, block) {
                                diffs.push((mf.rhs, Some(MinBridge::Intrinsic { mid: mf.res })));
                            }
                        }
                        for (diff, bridge_min) in diffs {
                            let match_rhs = match bridge_min {
                                None => diff,
                                Some(
                                    MinBridge::Param { mid, .. } | MinBridge::Intrinsic { mid },
                                ) => mid,
                            };
                            let rhs_reread = !self.same_ssa_scalar(func, table, fy, match_rhs);
                            if rhs_reread && self.effect_between(ctx, fact.site, block, index) {
                                continue;
                            }
                            let diff_p = self.peel_identity(func, table, diff);
                            let diff_sub = match self.def_kind(func, diff_p) {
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
                                }) => match self
                                    .def_kind(func, self.peel_identity(func, table, *fb))
                                {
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
                            let Some((hi, sub_base, sty)) = diff_sub else {
                                continue;
                            };
                            if table.int_info(sty) != Some((false, bits)) {
                                continue;
                            }
                            let base_rel = if self.canon(sub_base) == self.canon(base) {
                                SumBaseRel::Same
                            } else if let Some(guard) =
                                self.find_direct_le_guard(ctx, base, sub_base, site, active_facts)
                            {
                                SumBaseRel::LeGuard { sub_base, guard }
                            } else {
                                let base_p = self.peel_identity(func, table, base);
                                let base_sub = match self.def_kind(func, base_p) {
                                    Some(OpKind::Binary {
                                        op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                                        l: bl,
                                        r: br,
                                        ty: bty,
                                    }) => Some((*bl, *br, *bty)),
                                    Some(OpKind::Field {
                                        base: fb,
                                        variant: None,
                                        field: 0,
                                    }) => match self
                                        .def_kind(func, self.peel_identity(func, table, *fb))
                                    {
                                        Some(OpKind::Binary {
                                            op: BinaryOp::SubWithOverflow,
                                            l: bl,
                                            r: br,
                                            ty: bty,
                                        }) => Some((*bl, *br, *bty)),
                                        _ => None,
                                    },
                                    _ => None,
                                };
                                let Some((bl, br, bty)) = base_sub else {
                                    continue;
                                };
                                if table.int_info(bty) != Some((false, bits))
                                    || self.canon(bl) != self.canon(sub_base)
                                {
                                    continue;
                                }
                                let Some(dist_guard) = self.find_direct_le_guard(
                                    ctx,
                                    br,
                                    sub_base,
                                    site,
                                    active_facts,
                                ) else {
                                    continue;
                                };
                                SumBaseRel::SubMonotone {
                                    sub_base,
                                    dist_guard,
                                }
                            };
                            let hic = self.canon(hi);
                            if visited.contains(&hic) {
                                continue;
                            }
                            let Some((base_guard, base_bridge_min)) = self.find_le_or_min_cert(
                                ctx,
                                sub_base,
                                hi,
                                site,
                                active_facts,
                                deleted,
                            ) else {
                                continue;
                            };
                            visited.push(hic);
                            let tail = self.prove_chain_to_len(
                                ctx,
                                hi,
                                0,
                                target_len,
                                length_term,
                                any_strict || fact.rel == Rel::Lt,
                                site,
                                active_facts,
                                deleted,
                                depth + 1,
                                visited,
                            );
                            visited.pop();
                            if let Some(mut tail) = tail {
                                tail.insert(
                                    0,
                                    ChainStep::SumCancel {
                                        lhs: cur_p,
                                        base,
                                        base_rel,
                                        x,
                                        diff: diff_p,
                                        rhs: hi,
                                        x_guard: fact.site.guard(),
                                        x_strict: fact.rel == Rel::Lt,
                                        base_guard,
                                        base_bridge_min,
                                        bridge_min,
                                    },
                                );
                                return Some(tail);
                            }
                        }
                    }
                }
            }
        }

        // Rule E & F: Intermediate `Guard` or `MinParam` hop (capped at depth < 2).
        if depth < 2 {
            for &fi in active_facts {
                let fact = &self.facts[fi];
                if fact.synthetic_interval_only {
                    continue;
                }
                let (Bound::Value(fx), Bound::Value(fy)) = (fact.x, fact.y) else {
                    continue;
                };
                let fyc = self.canon(fy);
                if fyc == length_term || visited.contains(&fyc) {
                    continue;
                }
                let (fx_base, fx_k) = self.peel(func, table, block, fx);
                if cur_base != fx_base || cur_k > fx_k {
                    continue;
                }
                let lhs_reread = !self.same_ssa_scalar(
                    func,
                    table,
                    self.peel_identity_affine(func, table, cur),
                    self.peel_identity_affine(func, table, fx),
                );
                if lhs_reread && self.effect_between(ctx, fact.site, block, index) {
                    continue;
                }
                visited.push(fyc);
                let tail = self.prove_chain_to_len(
                    ctx,
                    fy,
                    0,
                    target_len,
                    length_term,
                    any_strict || fact.rel == Rel::Lt,
                    site,
                    active_facts,
                    deleted,
                    depth + 1,
                    visited,
                );
                visited.pop();
                if let Some(mut tail) = tail {
                    tail.insert(
                        0,
                        ChainStep::Guard {
                            guard: fact.site.guard(),
                            lhs: fx,
                            rhs: fy,
                            strict: fact.rel == Rel::Lt,
                        },
                    );
                    return Some(tail);
                }
            }

            for mp in &self.min_param_facts {
                if self.canon(mp.param) != cur_c
                    || !self.doms.dominates(mp.block, block)
                    || Self::is_site_deleted(mp.other_guard, deleted)
                {
                    continue;
                }
                let rhsc = self.canon(mp.rhs);
                if visited.contains(&rhsc) {
                    continue;
                }
                visited.push(rhsc);
                let tail = self.prove_chain_to_len(
                    ctx,
                    mp.rhs,
                    0,
                    target_len,
                    length_term,
                    any_strict,
                    site,
                    active_facts,
                    deleted,
                    depth + 1,
                    visited,
                );
                visited.pop();
                if let Some(mut tail) = tail {
                    tail.insert(
                        0,
                        ChainStep::MinParam {
                            lhs: mp.param,
                            rhs: mp.rhs,
                            other_guard: mp.other_guard.guard(),
                        },
                    );
                    return Some(tail);
                }
            }

            for mf in &self.min_intrinsic_facts {
                if self.canon(mf.res) != cur_c || !self.doms.dominates(mf.block, block) {
                    continue;
                }
                let rhsc = self.canon(mf.rhs);
                if visited.contains(&rhsc) {
                    continue;
                }
                visited.push(rhsc);
                let tail = self.prove_chain_to_len(
                    ctx,
                    mf.rhs,
                    0,
                    target_len,
                    length_term,
                    any_strict,
                    site,
                    active_facts,
                    deleted,
                    depth + 1,
                    visited,
                );
                visited.pop();
                if let Some(mut tail) = tail {
                    tail.insert(
                        0,
                        ChainStep::MinIntrinsic {
                            lhs: mf.res,
                            rhs: mf.rhs,
                        },
                    );
                    return Some(tail);
                }
            }
        }

        None
    }

    fn find_direct_le_guard(
        &self,
        ctx: RangeInputs<'_>,
        lo: ValueId,
        hi: ValueId,
        site: OpSite,
        active_facts: &[usize],
    ) -> Option<GuardSite> {
        let (lo_base, lo_k) = self.peel(ctx.func, ctx.table, site.block, lo);
        let hic = self.canon(hi);
        for &fi in active_facts {
            let fact = &self.facts[fi];
            if fact.synthetic_interval_only {
                continue;
            }
            let (Bound::Value(fx), Bound::Value(fy)) = (fact.x, fact.y) else {
                continue;
            };
            if self.canon(fy) != hic {
                continue;
            }
            let (fx_base, fx_k) = self.peel(ctx.func, ctx.table, site.block, fx);
            if lo_base != fx_base || lo_k > fx_k {
                continue;
            }
            let rhs_reread = !self.same_ssa_scalar(ctx.func, ctx.table, fy, hi);
            let lhs_reread = !self.same_ssa_scalar(
                ctx.func,
                ctx.table,
                self.peel_identity_affine(ctx.func, ctx.table, lo),
                self.peel_identity_affine(ctx.func, ctx.table, fx),
            );
            if !(rhs_reread || lhs_reread)
                || !self.effect_between(ctx, fact.site, site.block, site.index)
            {
                return Some(fact.site.guard());
            }
        }
        None
    }

    fn find_le_or_min_cert(
        &self,
        ctx: RangeInputs<'_>,
        lo: ValueId,
        hi: ValueId,
        site: OpSite,
        active_facts: &[usize],
        deleted: &BTreeSet<OpSite>,
    ) -> Option<(GuardSite, Option<MinBridge>)> {
        if let Some(guard) = self.find_direct_le_guard(ctx, lo, hi, site, active_facts) {
            return Some((guard, None));
        }
        let hic = self.canon(hi);
        for mp in &self.min_param_facts {
            if self.canon(mp.rhs) == hic
                && self.doms.dominates(mp.block, site.block)
                && !Self::is_site_deleted(mp.other_guard, deleted)
            {
                if let Some(guard) =
                    self.find_direct_le_guard(ctx, lo, mp.param, site, active_facts)
                {
                    return Some((
                        guard,
                        Some(MinBridge::Param {
                            mid: mp.param,
                            guard: mp.other_guard.guard(),
                        }),
                    ));
                }
            }
        }
        for mf in &self.min_intrinsic_facts {
            if self.canon(mf.rhs) == hic && self.doms.dominates(mf.block, site.block) {
                if let Some(guard) = self.find_direct_le_guard(ctx, lo, mf.res, site, active_facts)
                {
                    return Some((guard, Some(MinBridge::Intrinsic { mid: mf.res })));
                }
            }
        }
        None
    }

    /// Whether an op that may observe or write memory sits on a path from the fact's
    /// establishment to the assert that does not re-establish the fact on the way.
    ///
    /// Keeps opaque calls (`Foreign`, `Indirect`, `Virtual`, `Host`, `Runtime`, and
    /// `CallSemantic::Ordinary` calls without a `Const`/`Read` effects summary) blocking, while
    /// allowing operations that provably cannot observe or invalidate SSA scalar/slice-length
    /// facts (`Drop(None)`, `CellAlloc`, non-Vec `CellStore`/`StoreThrough`/`SetField`/
    /// `SetDiscriminant`, `Materialize`, `Convert`, length-preserving standard ops, and direct
    /// ordinary calls/drops proven `Purity::Const | Purity::Read` by `analysis::effects`).
    fn effect_between(
        &self,
        ctx: RangeInputs<'_>,
        site: Site,
        block: RBlockId,
        index: usize,
    ) -> bool {
        let func = ctx.func;
        let table = ctx.table;
        let interns = ctx.interns;
        let effects = ctx.effects;
        let (start, from) = match site {
            Site::Edge { target, .. } => (target, 0usize),
            Site::Assert {
                block, index: at, ..
            } => (block, at + 1),
        };
        let is_pure_intrinsic = |kind: &OpKind| match kind {
            OpKind::Intrinsic { name, .. } => interns.and_then(|i| i.str(*name)).is_some_and(|n| {
                matches!(
                    n,
                    "rotate_left"
                        | "rotate_right"
                        | "wrapping_add"
                        | "wrapping_sub"
                        | "wrapping_mul"
                        | "saturating_add"
                        | "saturating_sub"
                        | "disjoint_bitor"
                        | "add_with_overflow"
                        | "sub_with_overflow"
                        | "mul_with_overflow"
                        | "ctlz"
                        | "cttz"
                        | "ctpop"
                        | "bswap"
                        | "bitreverse"
                        | "aggregate_raw_ptr"
                        | "offset"
                        | "arith_offset"
                        | "slice_get_unchecked"
                        | "transmute"
                        | "transmute_unchecked"
                )
            }),
            _ => false,
        };
        let is_read_only_callee = |link_name| {
            interns
                .zip(effects)
                .and_then(|(i, e)| e.callee(i, link_name))
                .is_some_and(|summary| summary.purity <= EffectsPurity::Read)
        };
        let is_len_safe_op = |op: &Op| match &op.kind {
            OpKind::Assert { .. }
            | OpKind::Drop {
                glue: DropGlue::None,
                ..
            }
            | OpKind::CellAlloc(_)
            | OpKind::SetDiscriminant { .. } => true,
            OpKind::Drop {
                glue: DropGlue::Direct(target),
                ..
            } => is_read_only_callee(target.link_name),
            OpKind::CellStore { cell, .. } => !is_global_vec_ty(table, func.cells[*cell].ty),
            OpKind::SetField { base, .. } => !is_global_vec_ty(table, func.values[*base].ty),
            OpKind::StoreThrough { ptr, .. } => table
                .pointee(func.values[*ptr].ty)
                .is_none_or(|pt| !is_global_vec_ty(table, pt)),
            OpKind::Call {
                callee,
                semantic,
                args,
                ..
            } => {
                is_vec_len_preserving_call(semantic)
                    || interns.is_some_and(|i| {
                        crate::analysis::effects::classify_pure_js_string_op(
                            func, table, i, semantic, args, op.result,
                        )
                        .is_some()
                    })
                    || (matches!(semantic, CallSemantic::Ordinary)
                        && match callee {
                            RCallee::Nop => true,
                            RCallee::Direct { link_name, .. } => is_read_only_callee(*link_name),
                            _ => false,
                        })
            }
            kind => is_pure_intrinsic(kind),
        };
        let effectful = |op: &Op| op_purity(&op.kind) == Purity::Effect && !is_len_safe_op(op);
        let start_block = &func.blocks[start];
        if start == block {
            return start_block
                .all_ops()
                .skip(from)
                .take(index.saturating_sub(from))
                .any(effectful);
        }
        if start_block.all_ops().skip(from).any(effectful) {
            return true;
        }
        let forward = self.flood(func, start, Direction::Forward(start));
        let backward = self.flood(func, start, Direction::Backward(block));
        for &candidate in forward.intersection(&backward) {
            if candidate == block {
                continue;
            }
            if func.blocks[candidate].all_ops().any(effectful) {
                return true;
            }
        }
        let assert_block = &func.blocks[block];
        if assert_block.all_ops().take(index).any(effectful) {
            return true;
        }
        // The assert block may cycle back to itself without re-establishing, and then its later
        // ops run between two executions of the assert.
        if self
            .flood(func, start, Direction::Forward(block))
            .contains(&block)
        {
            return assert_block.all_ops().skip(index).any(effectful);
        }
        false
    }

    /// Flood fill that never traverses `avoid`: forward over successors starting after `from`'s
    /// terminator, or backward over predecessors starting at `from` itself.
    fn flood(&self, func: &Func, avoid: RBlockId, direction: Direction) -> BTreeSet<RBlockId> {
        let mut seen: BTreeSet<RBlockId> = BTreeSet::new();
        let mut queue: VecDeque<RBlockId> = VecDeque::new();
        let push =
            |next: RBlockId, seen: &mut BTreeSet<RBlockId>, queue: &mut VecDeque<RBlockId>| {
                if next != avoid && seen.insert(next) {
                    queue.push_back(next);
                }
            };
        match direction {
            Direction::Forward(from) => {
                for successor in func.blocks[from].term.successors() {
                    push(successor, &mut seen, &mut queue);
                }
                while let Some(at) = queue.pop_front() {
                    for successor in func.blocks[at].term.successors() {
                        push(successor, &mut seen, &mut queue);
                    }
                }
            }
            Direction::Backward(from) => {
                if from != avoid {
                    seen.insert(from);
                    queue.push_back(from);
                }
                while let Some(at) = queue.pop_front() {
                    for &pred in &self.doms.preds[at] {
                        push(pred, &mut seen, &mut queue);
                    }
                }
            }
        }
        seen
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::analysis::{callgraph, effects};
    use crate::item::JsName;
    use crate::jir::decline::Decline;
    use crate::jir::interns::Interns;
    use crate::jir::origin::{CallerLocation, OriginId};
    use crate::jir::repr::{Func, FuncBuilder, OpKind, RAssertMessage, RCallee, RTerm};
    use crate::jir::semantic::{
        AbiSignature, BinaryOp, CallSemantic, DefinitionId, ItemId, Signature, TypeId, UnaryOp,
    };
    use crate::jir::types::{IntFacts, JsFacts, LayoutFacts, TypeDescriptor, TypeKind};
    use crate::opt::range::run_with_interns_facts_and_effects;
    use crate::opt::witness;

    const O: OriginId = OriginId(0);
    const BOOL: TypeId = TypeId(1);
    const USIZE: TypeId = TypeId(2);
    const U8: TypeId = TypeId(3);
    const SLICE_U8: TypeId = TypeId(4);
    const REF_SLICE_U8: TypeId = TypeId(5);
    const MUT_REF_USIZE: TypeId = TypeId(6);

    fn item(n: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: n,
            },
            instantiation: 0,
        }
    }

    fn base_js(peeled: TypeId) -> JsFacts {
        JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        }
    }

    fn make_interns() -> Interns {
        let mut interns = Interns::new();
        interns.intern_type(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: base_js(BOOL),
        });
        interns.intern_type(TypeDescriptor {
            id: USIZE,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::MIN),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: false,
                    width: mires_object::jir::types::IntWidth::W32,
                }),
                ..base_js(USIZE)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: U8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: false,
                    width: mires_object::jir::types::IntWidth::W8,
                }),
                byte_element: true,
                ..base_js(U8)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: SLICE_U8,
            name: None,
            kind: TypeKind::Slice(U8),
            layout: LayoutFacts::default(),
            js: base_js(SLICE_U8),
        });
        interns.intern_type(TypeDescriptor {
            id: REF_SLICE_U8,
            name: None,
            kind: TypeKind::Reference {
                pointee: SLICE_U8,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::MIN),
            js: base_js(REF_SLICE_U8),
        });
        interns.intern_type(TypeDescriptor {
            id: MUT_REF_USIZE,
            name: None,
            kind: TypeKind::Reference {
                pointee: USIZE,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::MIN),
            js: base_js(MUT_REF_USIZE),
        });
        interns
    }

    fn read_only_helper() -> Func {
        let mut b = FuncBuilder::new(
            item(2),
            Signature {
                arguments: vec![USIZE],
                result: USIZE,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let x = b.param(USIZE, O);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(x)));
        b.finish()
    }

    fn effectful_helper() -> Func {
        let mut b = FuncBuilder::new(
            item(3),
            Signature {
                arguments: vec![MUT_REF_USIZE, USIZE],
                result: USIZE,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let ptr = b.param(MUT_REF_USIZE, O);
        let val = b.param(USIZE, O);
        b.effect(FuncBuilder::ENTRY, OpKind::StoreThrough { ptr, v: val }, O);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(val)));
        b.finish()
    }

    fn caller_with_intervening_call(
        callee_item: ItemId,
        callee_link: crate::jir::interns::StrId,
        pass_mut_ptr: bool,
    ) -> Func {
        let mut b = FuncBuilder::new(
            item(1),
            Signature {
                arguments: vec![REF_SLICE_U8, USIZE, MUT_REF_USIZE],
                result: USIZE,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            },
        );
        let entry = FuncBuilder::ENTRY;
        let in_bounds = b.block();
        let exit = b.block();
        let slice = b.param(REF_SLICE_U8, O);
        let idx = b.param(USIZE, O);
        let mut_ptr = b.param(MUT_REF_USIZE, O);

        let len1 = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice,
                ty: REF_SLICE_U8,
            },
            USIZE,
            O,
        );
        let cmp1 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: idx,
                r: len1,
                ty: USIZE,
            },
            BOOL,
            O,
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: cmp1,
                scrut_ty: BOOL,
                cases: vec![crate::jir::repr::SwitchCase::bare(0, exit)],
                default: crate::jir::repr::BlockTarget::bare(in_bounds),
            },
        );
        let call_args = if pass_mut_ptr {
            vec![mut_ptr, idx]
        } else {
            vec![idx]
        };
        let res = b.op(
            in_bounds,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: callee_item,
                    link_name: callee_link,
                },
                args: call_args,
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            USIZE,
            O,
        );
        let len2 = b.op(
            in_bounds,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice,
                ty: REF_SLICE_U8,
            },
            USIZE,
            O,
        );
        let cmp2 = b.op(
            in_bounds,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: idx,
                r: len2,
                ty: USIZE,
            },
            BOOL,
            O,
        );
        b.effect(
            in_bounds,
            OpKind::Assert {
                cond: cmp2,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    length: len2,
                    index: idx,
                },
                track_caller: CallerLocation::None,
            },
            O,
        );
        b.terminate(in_bounds, RTerm::Return(Some(res)));
        b.terminate(exit, RTerm::Return(Some(idx)));
        b.finish()
    }

    #[test]
    fn effects_summary_allows_bounds_elision_across_read_only_call_only() {
        let mut interns = make_interns();
        let read_str = interns.intern_str("read_helper");
        let eff_str = interns.intern_str("effect_helper");

        let caller_read = caller_with_intervening_call(item(2), read_str, false);
        let caller_eff = caller_with_intervening_call(item(3), eff_str, true);

        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(
            JsName::new("read_helper".to_owned()),
            Ok(read_only_helper()),
        );
        funcs.insert(
            JsName::new("effect_helper".to_owned()),
            Ok(effectful_helper()),
        );
        funcs.insert(
            JsName::new("caller_read".to_owned()),
            Ok(caller_read.clone()),
        );
        funcs.insert(JsName::new("caller_eff".to_owned()), Ok(caller_eff.clone()));

        let interns_map: BTreeMap<JsName, &Interns> =
            funcs.keys().map(|k| (k.clone(), &interns)).collect();
        let graph = callgraph::build(&funcs, &interns_map);
        let summaries = effects::compute(&funcs, &interns_map, &graph);

        // Without effects summaries, the read-only direct call still blocks bounds elision.
        let mut without_effects = caller_read.clone();
        let stats_none = run_with_interns_facts_and_effects(
            &mut without_effects,
            &interns.types,
            &interns,
            None,
            None,
            &mut witness::WitnessBatch::new(),
        );
        assert_eq!(stats_none.asserts_removed, 0);

        // With effects summaries, the read-only direct call permits bounds elision and witnesses check.
        let mut with_effects = caller_read;
        let mut witnesses = witness::WitnessBatch::new();
        let stats_read = run_with_interns_facts_and_effects(
            &mut with_effects,
            &interns.types,
            &interns,
            None,
            Some(&summaries),
            &mut witnesses,
        );
        assert_eq!(stats_read.asserts_removed, 1);
        with_effects.verify(&interns.types).expect("func verifies");
        witnesses
            .check_with_effects(
                &with_effects,
                &interns.types,
                Some(&interns),
                None,
                Some(&summaries),
            )
            .expect("bounds witness checks");

        // An effectful direct call still blocks bounds elision even with effects summaries.
        let mut eff_func = caller_eff;
        let stats_eff = run_with_interns_facts_and_effects(
            &mut eff_func,
            &interns.types,
            &interns,
            None,
            Some(&summaries),
            &mut witness::WitnessBatch::new(),
        );
        assert_eq!(stats_eff.asserts_removed, 0);
    }

    fn push_const_bounds_assert(
        b: &mut FuncBuilder,
        blk: crate::jir::repr::RBlockId,
        slice: crate::jir::repr::ValueId,
        slice_ty: TypeId,
        index: u128,
    ) {
        let len = b.op(
            blk,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice,
                ty: slice_ty,
            },
            USIZE,
            O,
        );
        let idx = b.op(
            blk,
            OpKind::Const(crate::jir::semantic::ConstTree::Scalar {
                bits: index,
                bytes: 4,
            }),
            USIZE,
            O,
        );
        let cmp = b.op(
            blk,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: idx,
                r: len,
                ty: USIZE,
            },
            BOOL,
            O,
        );
        b.effect(
            blk,
            OpKind::Assert {
                cond: cmp,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    length: len,
                    index: idx,
                },
                track_caller: CallerLocation::None,
            },
            O,
        );
    }

    #[test]
    fn split_at_mut_aggregate_raw_ptr_tuple_field_and_merge_elide_with_witness() {
        const MUT_PTR_U8: TypeId = TypeId(7);
        const MUT_PTR_SLICE_U8: TypeId = TypeId(8);
        const MUT_REF_SLICE_U8: TypeId = TypeId(9);
        const TUPLE_SLICE_PAIR: TypeId = TypeId(10);

        let mut interns = make_interns();
        for (id, kind, size) in [
            (
                MUT_PTR_U8,
                TypeKind::RawPointer {
                    pointee: U8,
                    mutable: true,
                },
                4,
            ),
            (
                MUT_PTR_SLICE_U8,
                TypeKind::RawPointer {
                    pointee: SLICE_U8,
                    mutable: true,
                },
                8,
            ),
            (
                MUT_REF_SLICE_U8,
                TypeKind::Reference {
                    pointee: SLICE_U8,
                    mutable: true,
                },
                8,
            ),
            (
                TUPLE_SLICE_PAIR,
                TypeKind::Tuple(vec![MUT_REF_SLICE_U8, MUT_REF_SLICE_U8]),
                16,
            ),
        ] {
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind,
                layout: LayoutFacts::sized(size, std::num::NonZeroU64::MIN),
                js: base_js(id),
            });
        }
        let agg_raw_name = interns.intern_str("aggregate_raw_ptr");

        // 1. `aggregate_raw_ptr(ptr, 2)` -> `Cast(&mut [u8])`: `0 < J` & `1 < J` elided, `2 < J` kept.
        let mut b = FuncBuilder::new(
            item(10),
            Signature {
                arguments: vec![MUT_PTR_U8],
                result: USIZE,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let entry = FuncBuilder::ENTRY;
        let ptr = b.param(MUT_PTR_U8, O);
        let two = b.op(
            entry,
            OpKind::Const(crate::jir::semantic::ConstTree::Scalar { bits: 2, bytes: 4 }),
            USIZE,
            O,
        );
        let raw_slice = b.op(
            entry,
            OpKind::Intrinsic {
                name: agg_raw_name,
                types: vec![MUT_PTR_SLICE_U8],
                fallback: None,
                args: vec![ptr, two],
                track_caller: CallerLocation::None,
            },
            MUT_PTR_SLICE_U8,
            O,
        );
        let slice_ref = b.op(
            entry,
            OpKind::Cast {
                kind: crate::jir::semantic::CastKind::Transmute,
                v: raw_slice,
                from: MUT_PTR_SLICE_U8,
                to: MUT_REF_SLICE_U8,
            },
            MUT_REF_SLICE_U8,
            O,
        );
        push_const_bounds_assert(&mut b, entry, slice_ref, MUT_REF_SLICE_U8, 0);
        push_const_bounds_assert(&mut b, entry, slice_ref, MUT_REF_SLICE_U8, 1);
        push_const_bounds_assert(&mut b, entry, slice_ref, MUT_REF_SLICE_U8, 2);
        b.terminate(entry, RTerm::Return(Some(two)));
        let mut func = b.finish();
        let mut witnesses = witness::WitnessBatch::new();
        let stats = run_with_interns_facts_and_effects(
            &mut func,
            &interns.types,
            &interns,
            None,
            None,
            &mut witnesses,
        );
        assert_eq!(
            stats.asserts_removed, 2,
            "0 < 2 and 1 < 2 elide; 2 < 2 stays"
        );
        func.verify(&interns.types).expect("func verifies");
        witnesses
            .check_with_interns(&func, &interns.types, Some(&interns), None)
            .expect("witness checks");

        // 2. `Aggregate` raw slice packed into a tuple, extracted via `Field`, and `Convert`ed.
        let mut b2 = FuncBuilder::new(
            item(11),
            Signature {
                arguments: vec![MUT_PTR_U8],
                result: USIZE,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let e2 = FuncBuilder::ENTRY;
        let ptr2 = b2.param(MUT_PTR_U8, O);
        let two2 = b2.op(
            e2,
            OpKind::Const(crate::jir::semantic::ConstTree::Scalar { bits: 2, bytes: 4 }),
            USIZE,
            O,
        );
        let raw_agg = b2.op(
            e2,
            OpKind::Aggregate {
                ty: MUT_PTR_SLICE_U8,
                variant: 0,
                active_field: None,
                fields: vec![ptr2, two2],
            },
            MUT_PTR_SLICE_U8,
            O,
        );
        let ref_slice = b2.op(
            e2,
            OpKind::Cast {
                kind: crate::jir::semantic::CastKind::Transmute,
                v: raw_agg,
                from: MUT_PTR_SLICE_U8,
                to: MUT_REF_SLICE_U8,
            },
            MUT_REF_SLICE_U8,
            O,
        );
        let tup = b2.op(
            e2,
            OpKind::Aggregate {
                ty: TUPLE_SLICE_PAIR,
                variant: 0,
                active_field: None,
                fields: vec![ref_slice, ref_slice],
            },
            TUPLE_SLICE_PAIR,
            O,
        );
        let left = b2.op(
            e2,
            OpKind::Field {
                base: tup,
                variant: None,
                field: 0,
            },
            MUT_REF_SLICE_U8,
            O,
        );
        push_const_bounds_assert(&mut b2, e2, left, MUT_REF_SLICE_U8, 0);
        push_const_bounds_assert(&mut b2, e2, left, MUT_REF_SLICE_U8, 1);
        push_const_bounds_assert(&mut b2, e2, left, MUT_REF_SLICE_U8, 2);
        b2.terminate(e2, RTerm::Return(Some(two2)));
        let mut func2 = b2.finish();
        let mut w2 = witness::WitnessBatch::new();
        let stats2 = run_with_interns_facts_and_effects(
            &mut func2,
            &interns.types,
            &interns,
            None,
            None,
            &mut w2,
        );
        assert_eq!(stats2.asserts_removed, 2);
        func2.verify(&interns.types).expect("func2 verifies");
        w2.check(&func2, &interns.types).expect("witness2 checks");
    }

    #[test]
    fn merge_param_slice_view_bounds_elide_with_witness() {
        const MUT_PTR_U8: TypeId = TypeId(7);
        const MUT_REF_SLICE_U8: TypeId = TypeId(9);
        let mut interns = make_interns();
        for (id, kind, size) in [
            (
                MUT_PTR_U8,
                TypeKind::RawPointer {
                    pointee: U8,
                    mutable: true,
                },
                4,
            ),
            (
                MUT_REF_SLICE_U8,
                TypeKind::Reference {
                    pointee: SLICE_U8,
                    mutable: true,
                },
                8,
            ),
        ] {
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind,
                layout: LayoutFacts::sized(size, std::num::NonZeroU64::MIN),
                js: base_js(id),
            });
        }
        // Acyclic merge block param joining SliceView(len=2) and SliceView(len=3):
        // 0 < [2,3] and 1 < [2,3] elide; 2 < [2,3] MUST stay.
        let mut b3 = FuncBuilder::new(
            item(12),
            Signature {
                arguments: vec![BOOL, MUT_PTR_U8],
                result: USIZE,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let e3 = FuncBuilder::ENTRY;
        let b_then = b3.block();
        let b_else = b3.block();
        let b_join = b3.block();
        let cond = b3.param(BOOL, O);
        let ptr3 = b3.param(MUT_PTR_U8, O);
        let joined_slice = b3.block_param(b_join, MUT_REF_SLICE_U8, O);
        b3.terminate(
            e3,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![crate::jir::repr::SwitchCase::bare(0, b_else)],
                default: crate::jir::repr::BlockTarget::bare(b_then),
            },
        );
        let c2 = b3.op(
            b_then,
            OpKind::Const(crate::jir::semantic::ConstTree::Scalar { bits: 2, bytes: 4 }),
            USIZE,
            O,
        );
        let sv2 = b3.op(
            b_then,
            OpKind::SliceView { ptr: ptr3, len: c2 },
            MUT_REF_SLICE_U8,
            O,
        );
        b3.terminate(
            b_then,
            RTerm::Goto(crate::jir::repr::BlockTarget::new(b_join, vec![sv2])),
        );
        let c3 = b3.op(
            b_else,
            OpKind::Const(crate::jir::semantic::ConstTree::Scalar { bits: 3, bytes: 4 }),
            USIZE,
            O,
        );
        let sv3 = b3.op(
            b_else,
            OpKind::SliceView { ptr: ptr3, len: c3 },
            MUT_REF_SLICE_U8,
            O,
        );
        b3.terminate(
            b_else,
            RTerm::Goto(crate::jir::repr::BlockTarget::new(b_join, vec![sv3])),
        );
        push_const_bounds_assert(&mut b3, b_join, joined_slice, MUT_REF_SLICE_U8, 0);
        push_const_bounds_assert(&mut b3, b_join, joined_slice, MUT_REF_SLICE_U8, 1);
        push_const_bounds_assert(&mut b3, b_join, joined_slice, MUT_REF_SLICE_U8, 2);
        let zero = b3.op(
            b_join,
            OpKind::Const(crate::jir::semantic::ConstTree::Scalar { bits: 0, bytes: 4 }),
            USIZE,
            O,
        );
        b3.terminate(b_join, RTerm::Return(Some(zero)));
        let mut func3 = b3.finish();
        let mut w3 = witness::WitnessBatch::new();
        let stats3 = run_with_interns_facts_and_effects(
            &mut func3,
            &interns.types,
            &interns,
            None,
            None,
            &mut w3,
        );
        assert_eq!(
            stats3.asserts_removed, 2,
            "merge [2,3] elides 0 and 1, keeps 2"
        );
        func3.verify(&interns.types).expect("func3 verifies");
        w3.check(&func3, &interns.types).expect("witness3 checks");
    }
}
