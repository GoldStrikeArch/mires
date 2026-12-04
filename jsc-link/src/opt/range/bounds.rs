//! Bounds-check proof obligations and memory-effect reachability checks for [`Analysis`].

use std::collections::{BTreeSet, VecDeque};
use std::num::NonZeroU128;

use crate::analysis::effects::Purity as EffectsPurity;
use crate::analysis::heap::is_global_vec_ty;
use crate::jir::repr::{Func, Op, OpKind, RBlockId, ValueId};
use crate::jir::semantic::{BinaryOp, CallSemantic, Callee, ConstTree, DefinitionId, DropGlue};
use crate::jir::TypeTable;
use crate::lower::fuse::{op_purity, Purity};

use super::super::cfg::mask;
use super::super::witness::{ArenaIndexSource, BoundsFact, SentinelGuard, SubOffset};
use super::{
    is_vec_len_preserving_call, Analysis, Bound, Direction, LocalElemBound, RangeInputs, Rel, Site,
};

impl Analysis {
    /// Tries to prove the assert at `(block, index)` with condition `cond`; `deleted` names the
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
        block: RBlockId,
        index: usize,
        deleted: &BTreeSet<(u32, usize)>,
    ) -> Option<(ValueId, ValueId, BoundsFact)> {
        let func = ctx.func;
        let table = ctx.table;
        let Some(OpKind::Binary {
            op: BinaryOp::Lt,
            l: idx,
            r: len,
            ty,
        }) = self.def_kind(func, self.canon(cond))
        else {
            return None;
        };
        if !matches!(table.int_info(*ty), Some((false, _))) {
            return None;
        }

        let b = block.0 as usize;
        let local: Vec<usize> = self
            .facts
            .iter()
            .enumerate()
            .filter_map(|(i, fact)| {
                matches!(
                    fact.site,
                    Site::Assert { block: fb, index: fi, .. }
                        if fb == block && fi < index && !deleted.contains(&(fb.0, fi))
                )
                .then_some(i)
            })
            .collect();
        let active_facts: Vec<usize> = self.entry_facts[b]
            .iter()
            .copied()
            .filter(|&i| match self.facts[i].site {
                Site::Assert {
                    block: fb,
                    index: fi,
                    ..
                } => !deleted.contains(&(fb.0, fi)),
                Site::Edge { .. } => true,
            })
            .chain(local.iter().copied())
            .collect();
        let active_ne: Vec<usize> = self.entry_ne_facts[b]
            .iter()
            .copied()
            .filter(|&i| match self.ne_facts[i].site {
                Site::Assert {
                    block: fb,
                    index: fi,
                    ..
                } => !deleted.contains(&(fb.0, fi)),
                Site::Edge { .. } => true,
            })
            .chain(self.ne_facts.iter().enumerate().filter_map(|(i, nf)| {
                matches!(
                    nf.site,
                    Site::Assert { block: fb, index: fi, .. }
                        if fb == block && fi < index && !deleted.contains(&(fb.0, fi))
                )
                .then_some(i)
            }))
            .collect();

        // 1. Numeric: the intervals (refined by dominating entry facts, `!=` disequalities, and
        // earlier non-deleted asserts in this block) alone imply it.
        if let (Some(iv_idx), Some(iv_len)) = (
            self.interval_under(*idx, &active_facts, &active_ne),
            self.interval_under(*len, &active_facts, &active_ne),
        ) {
            if iv_idx.hi < iv_len.lo {
                return Some((
                    *idx,
                    *len,
                    BoundsFact::Numeric {
                        index_hi: iv_idx.hi,
                        length_lo: iv_len.lo,
                    },
                ));
            }
        }

        // 2. Symbolic: a dominating fact over the same base against the same length term.
        let (base, k_index) = self.peel(func, table, block, *idx);
        let length_term = self.canon(*len);
        for &fact_index in &active_facts {
            let fact = &self.facts[fact_index];
            if let Site::Assert {
                block: fb,
                index: fi,
                ..
            } = fact.site
            {
                if deleted.contains(&(fb.0, fi)) {
                    continue;
                }
            }
            let Bound::Value(fact_y) = fact.y else {
                continue;
            };
            if self.canon(fact_y) != length_term {
                continue;
            }
            let offsets = match fact.x {
                Bound::Value(vx) => {
                    let (fact_base, k_fact) = self.peel(func, table, block, vx);
                    if fact_base == base {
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
                        self.interval_under(*idx, &active_facts, &active_ne),
                        self.interval_under(vx, &active_facts, &active_ne),
                    ) {
                        let implied = match fact.rel {
                            Rel::Lt => iv_idx.hi <= iv_fact.lo,
                            Rel::Le => iv_idx.hi < iv_fact.lo,
                        };
                        implied.then_some((iv_idx.hi, iv_fact.lo))
                    } else {
                        None
                    }
                }
                Bound::Const(c_fact) => self
                    .interval_under(*idx, &active_facts, &active_ne)
                    .and_then(|iv_idx| {
                        let implied = match fact.rel {
                            Rel::Lt => iv_idx.hi <= c_fact,
                            Rel::Le => iv_idx.hi < c_fact,
                        };
                        implied.then_some((iv_idx.hi, c_fact))
                    }),
            };
            let Some((offset_index, offset_fact)) = offsets else {
                continue;
            };
            if self.effect_between(ctx, fact.site, block, index) {
                continue;
            }
            let (fact_block, fact_cond) = match fact.site {
                Site::Edge { target, cond } => (target, cond),
                Site::Assert { block, cond, .. } => (block, cond),
            };
            return Some((
                *idx,
                *len,
                BoundsFact::Dominating {
                    block: fact_block,
                    cond: fact_cond,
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
            let implied = if db.strict { k_index <= 0 } else { k_index < 0 };
            if !implied {
                continue;
            }
            // Pick a live dominating `(fact_block, fact_cond)` witness site, skipping any
            // `Site::Assert` that `range` already deleted earlier in RPO order.
            let witness_site = match db.fact_site {
                Some(Site::Edge { target, cond }) => Some((target, cond)),
                Some(Site::Assert {
                    block: fb,
                    index: fi,
                    cond,
                }) => (!deleted.contains(&(fb.0, fi))).then_some((fb, cond)),
                None => {
                    // For `k <= len` with `k_index < 0`, find a dominating guard proving `k >= 1`!
                    active_facts
                        .iter()
                        .find_map(|&fi| {
                            let f = &self.facts[fi];
                            let proves_pos = matches!(f.y, Bound::Value(y) if self.canon(y) == base)
                                && match (f.x, f.rel) {
                                    (Bound::Const(_), Rel::Lt) => true,
                                    (Bound::Const(c), Rel::Le) => c >= 1,
                                    (Bound::Value(x), Rel::Lt) => self.interval(x).is_some(),
                                    (Bound::Value(x), Rel::Le) => {
                                        self.interval(x).is_some_and(|iv| iv.lo >= 1)
                                    }
                                };
                            proves_pos.then_some(match f.site {
                                Site::Edge { target, cond } => (target, cond),
                                Site::Assert { block: b, cond, .. } => (b, cond),
                            })
                        })
                        .or_else(|| {
                            active_ne.iter().find_map(|&ni| {
                                let nf = &self.ne_facts[ni];
                                (self.canon(nf.v) == base && nf.c == 0).then_some(match nf.site {
                                    Site::Edge { target, cond } => (target, cond),
                                    Site::Assert { block: b, cond, .. } => (b, cond),
                                })
                            })
                        })
                }
            };
            if let Some((fb, fc)) = witness_site {
                if let Ok(sub_offset) = u128::try_from(-k_index) {
                    return Some((
                        *idx,
                        *len,
                        BoundsFact::DownwardLoop {
                            header: db.header,
                            param: db.param,
                            guard_block: fb,
                            guard_cond: fc,
                            sub_offset,
                            strict: db.strict,
                        },
                    ));
                }
            }
        }

        // 3. Symbolic bitmask bound: `idx = x & mask`, where `mask == len - 1` (and `len >= 1`),
        // or `mask == (1 << k) - 1` and `len` has exact `vec_one_shl_len == (k, _)`.
        if let Some(bm) = self.prove_bitmask(func, table, *idx, *len, &active_facts, &active_ne) {
            return Some((*idx, *len, bm));
        }

        // 4. Local non-escaping bounded-element `Vec` (`LocalBoundedVec`, e.g. `earcut::refine`,
        // `fflate::h_tree`, `d3-hierarchy::circles::siblings`, `minisearch::order`).
        if let Some(lbv) =
            self.prove_local_bounded_vec(func, table, *idx, length_term, &active_facts, &active_ne)
        {
            return Some((*idx, *len, lbv));
        }

        // 5. Whole-program monotone-arena & `ReturnVecElemBound` invariant (`MonotoneArena`).
        if ctx.arena_facts.is_some() {
            if let Some(ma) = self.prove_monotone_arena(*idx, length_term, &active_ne) {
                return Some((*idx, *len, ma));
            }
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
            if let Some(&(sh, _)) = self
                .vec_one_shl_len
                .get(&vc)
                .or_else(|| self.vec_one_shl_len.get(&v))
            {
                return Some(sh);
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
                .map_or(0, |iv| iv.lo);
            if iv_lo < 1 {
                continue;
            }
            // Find an optional dominating nonzero guard site if `sub_l` isn't statically `1 << k`,
            // constant `>= 1`, or a positive doubling loop.
            let nonzero_site = active_ne
                .iter()
                .find_map(|&ni| {
                    let nf = &self.ne_facts[ni];
                    (self.canon(nf.v) == sub_l_c && nf.c == 0).then_some(match nf.site {
                        Site::Edge { target, cond } => (target, cond),
                        Site::Assert { block: b, cond, .. } => (b, cond),
                    })
                })
                .or_else(|| {
                    active_facts.iter().find_map(|&fi| {
                        let f = &self.facts[fi];
                        let proves_pos = matches!(f.y, Bound::Value(y) if self.canon(y) == sub_l_c)
                            && match (f.x, f.rel) {
                                (Bound::Const(_), Rel::Lt) => true,
                                (Bound::Const(c), Rel::Le) => c >= 1,
                                (Bound::Value(x), Rel::Lt) => self.interval(x).is_some(),
                                (Bound::Value(x), Rel::Le) => {
                                    self.interval(x).is_some_and(|iv| iv.lo >= 1)
                                }
                            };
                        proves_pos.then_some(match f.site {
                            Site::Edge { target, cond } => (target, cond),
                            Site::Assert { block: b, cond, .. } => (b, cond),
                        })
                    })
                });
            return Some(BoundsFact::Bitmask {
                and_val: idx_c,
                mask_val: mc,
                len_val: sub_l_c,
                nonzero_site,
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
            .is_some_and(|iv| iv.lo >= k)
        {
            return None;
        }
        let offset = NonZeroU128::new(k)?;
        // Locate dominating guard ensuring `lc >= k` (either `!= (k - 1)` or `<`/`<=` fact).
        let (guard_block, guard_cond) = active_ne
            .iter()
            .find_map(|&ni| {
                let nf = &self.ne_facts[ni];
                (self.canon(nf.v) == lc && nf.c == k - 1).then_some(match nf.site {
                    Site::Edge { target, cond } => (target, cond),
                    Site::Assert { block: b, cond, .. } => (b, cond),
                })
            })
            .or_else(|| {
                active_facts.iter().find_map(|&fi| {
                    let f = &self.facts[fi];
                    let proves_pos = matches!(f.y, Bound::Value(y) if self.canon(y) == lc)
                        && match (f.x, f.rel) {
                            (Bound::Const(_), Rel::Lt) => true,
                            (Bound::Const(c), Rel::Le) => c >= 1,
                            (Bound::Value(x), Rel::Lt) => self.interval(x).is_some(),
                            (Bound::Value(x), Rel::Le) => {
                                self.interval(x).is_some_and(|iv| iv.lo >= 1)
                            }
                        };
                    proves_pos.then_some(match f.site {
                        Site::Edge { target, cond } => (target, cond),
                        Site::Assert { block: b, cond, .. } => (b, cond),
                    })
                })
            })?;
        Some(BoundsFact::LocalBoundedVec {
            vec_root: info.vec_root,
            load_val: lc,
            sub_offset: SubOffset::Guarded {
                offset,
                block: guard_block,
                cond: guard_cond,
            },
        })
    }

    fn prove_monotone_arena(
        &self,
        idx: ValueId,
        length_term: ValueId,
        active_ne: &[usize],
    ) -> Option<BoundsFact> {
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
                let (block, cond) = active_ne.iter().find_map(|&ni| {
                    let nf = &self.ne_facts[ni];
                    (self.canon(nf.v) == idx_c && nf.c == value).then_some(match nf.site {
                        Site::Edge { target, cond } => (target, cond),
                        Site::Assert { block: b, cond, .. } => (b, cond),
                    })
                })?;
                Some(BoundsFact::MonotoneArena {
                    elem_def: orig.elem_def,
                    sentinel: Some(SentinelGuard { value, block, cond }),
                    source: orig.source,
                })
            }
        }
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
        let is_len_safe_op = |kind: &OpKind| match kind {
            OpKind::Assert { .. }
            | OpKind::Drop {
                glue: DropGlue::None,
                ..
            }
            | OpKind::CellAlloc(_)
            | OpKind::SetDiscriminant { .. }
            | OpKind::Materialize(_)
            | OpKind::Convert { .. } => true,
            OpKind::Drop {
                glue: DropGlue::Direct { link_name, .. },
                ..
            } => is_read_only_callee(*link_name),
            OpKind::CellStore { cell, .. } => !is_global_vec_ty(table, func.cells[*cell].ty),
            OpKind::SetField { base, .. } => !is_global_vec_ty(table, func.values[*base].ty),
            OpKind::StoreThrough { ptr, .. } => table
                .pointee(func.values[*ptr].ty)
                .is_none_or(|pt| !is_global_vec_ty(table, pt)),
            OpKind::Call {
                callee,
                semantic,
                host,
                ..
            } => {
                is_vec_len_preserving_call(*semantic)
                    || (host.is_none()
                        && matches!(semantic, CallSemantic::Ordinary)
                        && match callee {
                            Callee::Nop => true,
                            Callee::Direct { link_name, .. } => is_read_only_callee(*link_name),
                            _ => false,
                        })
            }
            _ => is_pure_intrinsic(kind),
        };
        let effectful =
            |op: &Op| op_purity(&op.kind) == Purity::Effect && !is_len_safe_op(&op.kind);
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
        for candidate in forward.intersection(&backward) {
            if *candidate == block.0 {
                continue;
            }
            if func.blocks[RBlockId(*candidate)].all_ops().any(effectful) {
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
            .contains(&block.0)
        {
            return assert_block.all_ops().skip(index).any(effectful);
        }
        false
    }

    /// Flood fill that never traverses `avoid`: forward over successors starting after `from`'s
    /// terminator, or backward over predecessors starting at `from` itself.
    fn flood(&self, func: &Func, avoid: RBlockId, direction: Direction) -> BTreeSet<u32> {
        let mut seen: BTreeSet<u32> = BTreeSet::new();
        let mut queue: VecDeque<u32> = VecDeque::new();
        let push = |next: u32, seen: &mut BTreeSet<u32>, queue: &mut VecDeque<u32>| {
            if next != avoid.0 && seen.insert(next) {
                queue.push_back(next);
            }
        };
        match direction {
            Direction::Forward(from) => {
                for successor in func.blocks[from].term.successors() {
                    push(successor.0, &mut seen, &mut queue);
                }
                while let Some(at) = queue.pop_front() {
                    for successor in func.blocks[RBlockId(at)].term.successors() {
                        push(successor.0, &mut seen, &mut queue);
                    }
                }
            }
            Direction::Backward(from) => {
                if from != avoid {
                    seen.insert(from.0);
                    queue.push_back(from.0);
                }
                while let Some(at) = queue.pop_front() {
                    for &pred in &self.preds[at as usize] {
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
    use crate::jir::repr::{Func, FuncBuilder, OpKind, RAssertMessage, RTerm};
    use crate::jir::semantic::{
        AbiSignature, BinaryOp, CallSemantic, Callee, DefinitionId, ItemId, Signature, TypeId,
        UnaryOp,
    };
    use crate::jir::types::{
        IntFacts, IntRepr, JsFacts, LayoutFacts, TypeDescriptor, TypeKind, TypeMeta,
    };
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
            is_primitive_enum: false,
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
            layout: LayoutFacts {
                size: Some(1),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: base_js(BOOL),
        });
        interns.intern_type(TypeDescriptor {
            id: USIZE,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            layout: LayoutFacts {
                size: Some(4),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: false,
                    bits: 32,
                    repr: IntRepr::Number,
                }),
                ..base_js(USIZE)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: U8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                bits: 8,
            },
            layout: LayoutFacts {
                size: Some(1),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: false,
                    bits: 8,
                    repr: IntRepr::Number,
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
            meta: TypeMeta::default(),
            js: base_js(SLICE_U8),
        });
        interns.intern_type(TypeDescriptor {
            id: REF_SLICE_U8,
            name: None,
            kind: TypeKind::Reference {
                pointee: SLICE_U8,
                mutable: false,
            },
            layout: LayoutFacts {
                size: Some(8),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: base_js(REF_SLICE_U8),
        });
        interns.intern_type(TypeDescriptor {
            id: MUT_REF_USIZE,
            name: None,
            kind: TypeKind::Reference {
                pointee: USIZE,
                mutable: true,
            },
            layout: LayoutFacts {
                size: Some(4),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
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
                cases: vec![(0, exit, Vec::new())],
                default: (in_bounds, Vec::new()),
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
                callee: Callee::Direct {
                    item: callee_item,
                    link_name: callee_link,
                },
                function: None,
                args: call_args,
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
                host: None,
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
            &mut Vec::new(),
        );
        assert_eq!(stats_none.asserts_removed, 0);

        // With effects summaries, the read-only direct call permits bounds elision and witnesses check.
        let mut with_effects = caller_read;
        let mut witnesses = Vec::new();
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
        witness::check_all_with_effects(
            &witnesses,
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
            &mut Vec::new(),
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
                layout: LayoutFacts {
                    size: Some(size),
                    sized: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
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
        let mut witnesses = Vec::new();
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
        witness::check_all_with_interns(&witnesses, &func, &interns.types, Some(&interns), None)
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
        let mut w2 = Vec::new();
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
        witness::check_all(&w2, &func2, &interns.types).expect("witness2 checks");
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
                layout: LayoutFacts {
                    size: Some(size),
                    sized: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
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
                cases: vec![(0, b_else, Vec::new())],
                default: (b_then, Vec::new()),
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
        b3.terminate(b_then, RTerm::Goto(b_join, vec![sv2]));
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
        b3.terminate(b_else, RTerm::Goto(b_join, vec![sv3]));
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
        let mut w3 = Vec::new();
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
        witness::check_all(&w3, &func3, &interns.types).expect("witness3 checks");
    }
}
