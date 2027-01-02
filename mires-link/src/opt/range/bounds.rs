//! Bounds-check proof obligations and memory-effect reachability checks for [`Analysis`].

use std::collections::{BTreeSet, VecDeque};
use std::num::NonZeroU128;

use crate::analysis::heap::is_global_vec_ty;
use crate::jir::interns::Interns;
use crate::jir::repr::{CellId, Func, Op, OpKind, Proj, RBlockId, RCallee, Root, ValueId};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, DefinitionId, DropGlue, StandardOperation, TypeId,
    UnaryOp,
};
use crate::jir::types::{FieldIdx, TypeKind};
use crate::jir::TypeTable;
use crate::lower::fuse::{op_purity, Purity};

use super::super::cfg::mask;
use super::super::witness::{
    ArenaIndexSource, BoundsFact, ChainStep, GuardSite, MinBridge, NumericBound, SentinelGuard,
    SubOffset, SumBaseRel,
};
use super::domain::ActiveFacts;
use super::gvn::{
    is_native_vec_non_dropping_len_mut, is_native_vec_push, is_soa_vec_non_dropping_len_mut,
    is_soa_vec_push, is_vec_non_dropping_len_mut_call, is_vec_push_call, type_may_contain_vec,
    LenOrigin,
};
use super::iv::width_max;
use super::metadata::{
    is_read_only_native_vec, is_read_only_soa_vec, is_read_only_std_call,
    is_vec_len_preserving_native_vec, is_vec_len_preserving_soa_vec, same_slice_or_str_pointer,
};
use super::{
    is_slice_pointer, is_vec_len_preserving_call, peeled_desc, Analysis, Bound, Direction,
    DownwardOrigin, LocalElemBound, OpSite, PlaceBase, PlaceInfo, PlaceStep, RangeInputs, Rel,
    Site, VecRootKey,
};

/// Precision mode for [`Analysis::effect_between`].
#[derive(Clone, Copy, Debug)]
enum EffectCheck {
    /// Fail-closed fallback for an unclassified memory/scalar re-read: only provably
    /// memory-read-only ops are safe.
    AnyWrite,
    /// Re-read of a local cell (`CellLoad(cell)`) that has zero `BorrowView`/`RawView` in `func`:
    /// only `CellStore { cell: c }` or non-noop `Drop { root: Root::Cell(c) }` with `c == cell`
    /// can mutate it; all disjoint cell writes, `SetField`, `StoreThrough`, and calls preserve it.
    NonEscapedCell(CellId),
    /// Re-read of a tracked non-indexed place (`Deref(ptr)` with `PlaceInfo::Place { key }`):
    /// preserved across provably disjoint `Place` / `ElemPtr { vec_key: Some(vk) }` / non-escaped
    /// `CellStore` / `SetField` writes; fails closed on raw views, untracked stores, and calls.
    DisjointPlace { key: VecRootKey },
    /// Re-read of a non-`Vec` slice fat pointer's `PtrMetadata(s)`: safe across non-`Vec`/non-ref
    /// typed memory stores, fails closed on opaque calls and pointer-bearing writes.
    SliceMetadata,
    /// Re-read of a `Vec`/slice length: preserves length across provably non-resizing / disjoint
    /// writes, non-`Vec`-containing slice/Vec element writes (`arr[i] = val` through `ElemPtr`),
    /// non-`Vec` non-escaped cell stores, non-`Vec` `SetField` writes (when `is_length_read`),
    /// and monotone `Vec::push` (when `allow_monotone_push` is true).
    VecLen {
        target_rk: Option<VecRootKey>,
        allow_monotone_push: bool,
        is_length_read: bool,
    },
}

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

/// Strictly non-mutating, non-resizing compiler intrinsics whose execution cannot alter any
/// `Vec`/slice length or container header (shared across `opt/range/bounds.rs` and `opt/range/gvn.rs`).
pub(super) fn is_len_preserving_intrinsic(name: &str) -> bool {
    matches!(
        name,
        "rotate_left"
            | "rotate_right"
            | "wrapping_add"
            | "wrapping_sub"
            | "wrapping_mul"
            | "saturating_add"
            | "saturating_sub"
            | "unchecked_add"
            | "unchecked_sub"
            | "unchecked_mul"
            | "unchecked_div"
            | "unchecked_rem"
            | "unchecked_shl"
            | "unchecked_shr"
            | "exact_div"
            | "disjoint_bitor"
            | "add_with_overflow"
            | "sub_with_overflow"
            | "mul_with_overflow"
            | "integer_min"
            | "integer_max"
            | "ctlz"
            | "ctlz_nonzero"
            | "cttz"
            | "cttz_nonzero"
            | "ctpop"
            | "bswap"
            | "bitreverse"
            | "aggregate_raw_ptr"
            | "offset"
            | "arith_offset"
            | "ptr_offset_from"
            | "ptr_offset_from_unsigned"
            | "ptr_metadata"
            | "ptr_mask"
            | "ptr_guaranteed_cmp"
            | "slice_get_unchecked"
            | "read_via_copy"
            | "transmute"
            | "transmute_unchecked"
            | "likely"
            | "unlikely"
            | "assume"
            | "black_box"
            | "cold_path"
            | "select_unpredictable"
            | "caller_location"
            | "size_of"
            | "min_align_of"
            | "align_of"
            | "size_of_val"
            | "min_align_of_val"
            | "align_of_val"
            | "assert_inhabited"
            | "assert_zero_valid"
            | "assert_mem_uninitialized_valid"
    )
}

impl Analysis {
    fn prove_nonempty_adt_slice_field(
        &self,
        ctx: RangeInputs<'_>,
        idx: ValueId,
        len: ValueId,
        raw_idx: Option<ValueId>,
        raw_len: Option<ValueId>,
    ) -> Option<(ValueId, ValueId, BoundsFact)> {
        let af = ctx.arena_facts?;
        if af.nonempty_adt_slice_fields.is_empty() {
            return None;
        }
        let RangeInputs { func, table, .. } = ctx;
        let witness_idx = [raw_idx, Some(idx)]
            .into_iter()
            .flatten()
            .find(|&cand_idx| {
                matches!(
                    self.def_kind(func, self.peel_identity(func, table, cand_idx)),
                    Some(OpKind::Const(ConstTree::Scalar { bits: 0, .. }))
                )
            })?;
        let (witness_len, (adt_def, variant, field)) = [raw_len, Some(len)]
            .into_iter()
            .flatten()
            .find_map(|cand_len| {
            crate::analysis::arena::adt_slice_field_of_len(
                func,
                table,
                ctx.interns,
                &|v| self.def_kind(func, v),
                cand_len,
            )
            .filter(|key| af.nonempty_adt_slice_fields.contains(key))
            .map(|key| (cand_len, key))
        })?;
        Some((
            witness_idx,
            witness_len,
            BoundsFact::MonotoneArena {
                elem_def: adt_def,
                sentinel: None,
                source: ArenaIndexSource::NonEmptySliceField { variant, field },
            },
        ))
    }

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
        // Resolve the assert condition's raw operands WITHOUT consulting `self.canon`, so two
        // distinct `PtrMetadata`/`VecLen`/`Deref` re-reads unified by GVN are still recognized as
        // distinct SSA definitions requiring `effect_between`, AND so recorded witnesses name the
        // actual dominating operands of `cond` rather than a non-dominating GVN sibling branch.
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
        let (idx, len) = if let Some(pair) = raw_cond_operands {
            pair
        } else {
            match self.def_kind(func, self.canon(cond)) {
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
            }
        };
        let raw_len = raw_cond_operands.map(|(_, rl)| rl);

        let (active_facts, active_ne) = self.active_facts_at(block, index, deleted);

        // Fail closed on blocks already proven unreachable by contradictory dominating facts:
        // loop-header parameters inside an infeasible subgraph can retain partial Round-0
        // intervals whose backedges were skipped as infeasible, and anchoring a `BoundsRemoved`
        // witness in a dead block also blocks Phase 2 from folding the dominating dead branch.
        if self.edge_is_infeasible(
            block,
            ActiveFacts {
                facts: &active_facts,
                ne_facts: &active_ne,
            },
        ) {
            return None;
        }

        // 0. Whole-program closed-world non-empty ADT slice / `Box<[T]>` / `Rc<[T]>` / `Vec<T>`
        //    field fact: proves `0 < field.len()` with an independently verified witness.
        if let Some(found) = self.prove_nonempty_adt_slice_field(
            ctx,
            idx,
            len,
            raw_cond_operands.map(|(ri, _)| ri),
            raw_len,
        ) {
            return Some(found);
        }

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

        // 2. Symbolic: a dominating fact over the same base against the same length term (or same
        // `VecRootKey` when `vec` is mutated elsewhere in the function but untouched or
        // monotonically pushed along every path from `fact.site` to `site`).
        let (base, k_index) = self.peel(func, table, block, idx);
        let idx_sub = self.extract_const_sub(func, table, idx);
        let length_term = self.canon(len);
        let len_rk = self
            .vec_len_root
            .get(&len)
            .copied()
            .or_else(|| raw_len.and_then(|rl| self.vec_len_root.get(&rl).copied()));
        for &fact_index in active_facts.iter() {
            let fact = &self.facts[fact_index];
            if fact.synthetic_interval_only {
                continue;
            }
            let Bound::Value(fact_y) = fact.y else {
                continue;
            };
            let same_canon_len = self.canon(fact_y) == length_term;
            let matched_root = len_rk.filter(|&rk| self.vec_len_root.get(&fact_y) == Some(&rk));
            if !same_canon_len && matched_root.is_none() {
                continue;
            }
            let rhs_reread =
                raw_len.is_none_or(|rl| !self.same_ssa_scalar(func, table, fact_y, rl));
            if rhs_reread
                && (!same_canon_len || matched_root.is_some_and(|rk| rk.field_count() >= 2))
                && !self.witness_same_vec_container_root(ctx, fact_y, raw_len.unwrap_or(len))
            {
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
                    } else if fact.rel == Rel::Lt
                        && idx_sub.is_some()
                        && idx_sub == self.extract_const_sub(func, table, vx)
                    {
                        same_base_vx = Some(vx);
                        Some((0, 0))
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
            if lhs_reread {
                let Some(vx) = same_base_vx else {
                    continue;
                };
                let lhs_check = self.scalar_reread_effect_check(func, table, ctx.interns, vx);
                if self.reread_value_invalidated(ctx, fact.site, vx, block, index, lhs_check) {
                    continue;
                }
            }
            if rhs_reread {
                let target_rk = matched_root.or(len_rk);
                let check =
                    self.rhs_len_effect_check(func, table, ctx.interns, fact_y, raw_len, target_rk);
                if self.reread_value_invalidated(ctx, fact.site, fact_y, block, index, check) {
                    continue;
                }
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

        // 2b. Downward-monotone / loop-invariant upper-bounded loop parameter (`base` is bounded
        // <= or < `length_term`, or `(param - sub_k) < length_term`, or the same `VecRootKey` with
        // no length-shrinking effect between).
        if let Some(dl) = self.prove_downward_loop(
            ctx,
            site,
            idx,
            (base, k_index),
            len,
            raw_len,
            length_term,
            len_rk,
            ActiveFacts {
                facts: &active_facts,
                ne_facts: &active_ne,
            },
            deleted,
        ) {
            return Some((idx, len, dl));
        }

        // 3. Symbolic bitmask bound: `idx = x & mask`, where `mask == len - 1` (and `len >= 1`),
        // `mask == (1 << k) - 1` with `len == 1 << k`, or `mask == sub_l - 1` with statically
        // nonzero `sub_l <= len`.
        if let Some(bm) = self.prove_bitmask(
            ctx,
            site,
            idx,
            len,
            raw_len,
            length_term,
            len_rk,
            &active_facts,
            &active_ne,
        ) {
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
        let chain_idx = raw_cond_operands.map_or(idx, |(ri, _)| ri);
        let mut prover = LenChainProver {
            analysis: self,
            ctx,
            target_len: raw_len,
            length_term,
            site,
            active_facts: &active_facts,
            deleted,
            visited: vec![self.canon(chain_idx)],
        };
        if let Some(steps) = prover.prove(chain_idx) {
            return Some((idx, len, BoundsFact::Chain(steps)));
        }

        None
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "internal downward/invariant loop-bound prover threading site, length root, and active facts"
    )]
    fn prove_downward_loop(
        &self,
        ctx: RangeInputs<'_>,
        site: OpSite,
        idx: ValueId,
        (base, k_index): (ValueId, i128),
        len: ValueId,
        raw_len: Option<ValueId>,
        length_term: ValueId,
        len_rk: Option<VecRootKey>,
        active: ActiveFacts<'_>,
        deleted: &BTreeSet<OpSite>,
    ) -> Option<BoundsFact> {
        if self.downward_bounds.is_empty() {
            return None;
        }
        let block = site.block;
        let index = site.index;
        let func = ctx.func;
        let table = ctx.table;
        let idx_peeled = self.peel_transparent_int(func, table, idx);
        let idx_sub_peeled = self
            .downward_bounds
            .iter()
            .any(|db| db.sub_k > 0)
            .then(|| self.extract_const_sub_peeled(func, table, ctx.interns, idx))
            .flatten();
        for db in &self.downward_bounds {
            if db.sub_k > 0 {
                if idx_sub_peeled != Some((db.param, db.sub_k, db.param_bits)) {
                    continue;
                }
            } else if db.param != base && !(k_index == 0 && idx_peeled == db.param) {
                continue;
            }
            if !self.doms.dominates(db.header, block) {
                continue;
            }
            let same_canon_len = db.len_canon == length_term;
            let matched_root = len_rk.filter(|&rk| self.vec_len_root.get(&db.len_val) == Some(&rk));
            // Optional 1-hop transitive upper bound `db.len_canon <= length_term` (or `<`) via an
            // active dominating fact or dominating `min(_, length_term)`, enabling loop-carried
            // `i < n` with `n <= arr.len()`.
            let mut bridge_fact_site: Option<(Site, bool)> = None;
            let mut bridge_min_ok = false;
            if !same_canon_len && matched_root.is_none() {
                for &fi in active.facts {
                    let f = &self.facts[fi];
                    if f.synthetic_interval_only {
                        continue;
                    }
                    let (Bound::Value(fx), Bound::Value(fy)) = (f.x, f.y) else {
                        continue;
                    };
                    if self.canon(fx) != db.len_canon {
                        continue;
                    }
                    let f_same_len = self.canon(fy) == length_term;
                    let f_matched_root =
                        len_rk.filter(|&rk| self.vec_len_root.get(&fy) == Some(&rk));
                    if !f_same_len && f_matched_root.is_none() {
                        continue;
                    }
                    let f_rhs_reread =
                        raw_len.is_none_or(|rl| !self.same_ssa_scalar(func, table, fy, rl));
                    if f_rhs_reread {
                        if (!f_same_len || f_matched_root.is_some_and(|rk| rk.field_count() >= 2))
                            && !self.witness_same_vec_container_root(
                                ctx,
                                fy,
                                raw_len.unwrap_or(len),
                            )
                        {
                            continue;
                        }
                        let check = self.rhs_len_effect_check(
                            func,
                            table,
                            ctx.interns,
                            fy,
                            raw_len,
                            f_matched_root.or(len_rk),
                        );
                        if self.reread_value_invalidated(ctx, f.site, fy, block, index, check) {
                            continue;
                        }
                    }
                    bridge_fact_site = Some((f.site, f.rel == Rel::Lt));
                    break;
                }
                if bridge_fact_site.is_none() {
                    let min_site = self
                        .min_param_facts
                        .iter()
                        .find_map(|mp| {
                            (self.canon(mp.param) == db.len_canon
                                && self.canon(mp.rhs) == length_term
                                && self.doms.dominates(mp.block, block)
                                && !Self::is_site_deleted(mp.other_guard, deleted))
                            .then_some((mp.rhs, mp.block))
                        })
                        .or_else(|| {
                            self.min_intrinsic_facts.iter().find_map(|mf| {
                                (self.canon(mf.res) == db.len_canon
                                    && self.canon(mf.rhs) == length_term
                                    && self.doms.dominates(mf.block, block))
                                .then_some((mf.rhs, mf.block))
                            })
                        });
                    if let Some((min_rhs, min_blk)) = min_site {
                        let rhs_reread = raw_len
                            .is_none_or(|rl| !self.same_ssa_scalar(func, table, min_rhs, rl));
                        let ok = if rhs_reread {
                            let ms = Site::Edge {
                                target: min_blk,
                                cond: min_rhs,
                            };
                            let check = self.rhs_len_effect_check(
                                func,
                                table,
                                ctx.interns,
                                min_rhs,
                                raw_len,
                                len_rk,
                            );
                            !self.reread_value_invalidated(ctx, ms, min_rhs, block, index, check)
                        } else {
                            true
                        };
                        bridge_min_ok = ok;
                    }
                }
                if bridge_fact_site.is_none() && !bridge_min_ok {
                    continue;
                }
            }
            if same_canon_len || matched_root.is_some() {
                let rhs_reread =
                    raw_len.is_none_or(|rl| !self.same_ssa_scalar(func, table, db.len_val, rl));
                if rhs_reread {
                    if (!same_canon_len || matched_root.is_some_and(|rk| rk.field_count() >= 2))
                        && !self.witness_same_vec_container_root(
                            ctx,
                            db.len_val,
                            raw_len.unwrap_or(len),
                        )
                    {
                        continue;
                    }
                    let len_fallback = Site::Edge {
                        target: self.def_blocks[db.len_val],
                        cond: db.len_val,
                    };
                    let check = self.rhs_len_effect_check(
                        func,
                        table,
                        ctx.interns,
                        db.len_val,
                        raw_len,
                        matched_root.or(len_rk),
                    );
                    if self.reread_value_invalidated(
                        ctx,
                        len_fallback,
                        db.len_val,
                        block,
                        index,
                        check,
                    ) {
                        continue;
                    }
                }
            }
            let bridge_strict = bridge_fact_site.is_some_and(|(_, s)| s);
            if db.sub_k > 0 {
                let DownwardOrigin::EntryFact { site, rel: Rel::Lt } = db.origin else {
                    continue;
                };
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
                if let Some(guard) = guard {
                    return Some(BoundsFact::DownwardLoop {
                        header: db.header,
                        param: db.witness_param,
                        guard,
                        sub_offset: db.sub_k,
                        strict: true,
                    });
                }
                continue;
            }
            let (strict, witness_guard) = match db.origin {
                DownwardOrigin::EntryFact { site, rel } => {
                    let strict = rel == Rel::Lt || bridge_strict;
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
                    if bridge_strict && k_index <= 0 {
                        (true, bridge_fact_site.map(|(s, _)| s.guard()))
                    } else {
                        if k_index >= 0 {
                            continue;
                        }
                        // For `k <= len` with `k_index < 0`, find a dominating guard proving `k >= 1`!
                        let guard = active
                            .facts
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
                                active.ne_facts.iter().find_map(|&ni| {
                                    let nf = &self.ne_facts[ni];
                                    (self.canon(nf.v) == base && nf.c == 0)
                                        .then_some(nf.site.guard())
                                })
                            });
                        (false, guard)
                    }
                }
            };
            if let Some(guard) = witness_guard {
                if let Ok(sub_offset) = u128::try_from(-k_index) {
                    return Some(BoundsFact::DownwardLoop {
                        header: db.header,
                        param: db.witness_param,
                        guard,
                        sub_offset,
                        strict,
                    });
                }
            }
        }
        None
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal bitmask bounds prover threading site, length term, and active facts"
    )]
    fn prove_bitmask(
        &self,
        ctx: RangeInputs<'_>,
        site: OpSite,
        idx: ValueId,
        len: ValueId,
        raw_len: Option<ValueId>,
        length_term: ValueId,
        len_rk: Option<VecRootKey>,
        active_facts: &[usize],
        active_ne: &[usize],
    ) -> Option<BoundsFact> {
        let func = ctx.func;
        let table = ctx.table;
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
            let sub_l = match self.def_kind(func, mc) {
                Some(OpKind::Binary {
                    op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                    l: sl,
                    r: sr,
                    ..
                }) if matches!(
                    self.def_kind(func, self.canon(*sr)),
                    Some(OpKind::Const(ConstTree::Scalar { bits: 1, .. }))
                ) =>
                {
                    *sl
                }
                _ => match self.extract_const_sub_peeled(func, table, ctx.interns, mask_side) {
                    Some((base, 1, _)) => base,
                    _ => continue,
                },
            };
            let sub_l_c = self.canon(sub_l);
            let matches_len = sub_l_c == len_c
                || matches!((one_shl_shift(sub_l_c), len_shl), (Some(a), Some(b)) if a == b);
            if !matches_len {
                // When `sub_l` is statically `>= 1` (e.g. `1 << k`, const `>= 1`, `NonZero*`) and
                // a dominating guard proves `sub_l <= len` (or `<`), `x & (sub_l - 1) <= sub_l - 1
                // < sub_l <= len`. Store that guard in `nonzero_guard` so `ProtectedBoundsInfo`
                // protects it and witness replay checks its dominance.
                if !self.interval(sub_l_c).is_some_and(|iv| iv.lo() >= 1) {
                    continue;
                }
                let le_len_guard = active_facts.iter().find_map(|&fi| {
                    let f = &self.facts[fi];
                    if f.synthetic_interval_only {
                        return None;
                    }
                    let (Bound::Value(fx), Bound::Value(fy)) = (f.x, f.y) else {
                        return None;
                    };
                    if self.canon(fx) != sub_l_c {
                        return None;
                    }
                    let f_same_len = self.canon(fy) == length_term;
                    let f_matched_root =
                        len_rk.filter(|&rk| self.vec_len_root.get(&fy) == Some(&rk));
                    if !f_same_len && f_matched_root.is_none() {
                        return None;
                    }
                    let rhs_reread =
                        raw_len.is_none_or(|rl| !self.same_ssa_scalar(func, table, fy, rl));
                    if rhs_reread {
                        if (!f_same_len || f_matched_root.is_some_and(|rk| rk.field_count() >= 2))
                            && !self.witness_same_vec_container_root(
                                ctx,
                                fy,
                                raw_len.unwrap_or(len),
                            )
                        {
                            return None;
                        }
                        let check = self.rhs_len_effect_check(
                            func,
                            table,
                            ctx.interns,
                            fy,
                            raw_len,
                            f_matched_root.or(len_rk),
                        );
                        if self.reread_value_invalidated(
                            ctx, f.site, fy, site.block, site.index, check,
                        ) {
                            return None;
                        }
                    }
                    Some(f.site.guard())
                });
                if let Some(guard) = le_len_guard {
                    return Some(BoundsFact::Bitmask {
                        and_val: idx_c,
                        mask_val: mc,
                        len_val: sub_l_c,
                        nonzero_guard: Some(guard),
                    });
                }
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
        let OpKind::Const(ConstTree::Scalar { bits: kb, width }) =
            self.def_kind(func, self.canon(*r))?
        else {
            return None;
        };
        let k = mask(*kb, width.bytes());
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

    pub(super) fn peel_copy(&self, func: &Func, mut v: ValueId) -> ValueId {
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

    /// Peels purely SSA value-preserving wrappers (`Copy`, `Move`, same-width unsigned `IntToInt`,
    /// and single-value non-entry block parameters, matching `WitnessCheckCx::peel`) without
    /// consulting `self.canon`, preserving distinct memory/metadata re-read identities.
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
                None => {
                    let blk = self.def_blocks[v];
                    if blk.0 == 0 {
                        break;
                    }
                    let Some(pos) = func.blocks[blk].params.iter().position(|&p| p == v) else {
                        break;
                    };
                    let mut common: Option<ValueId> = None;
                    let mut ok = true;
                    for block in &func.blocks {
                        for (t, args) in block.term.edges() {
                            if t != blk {
                                continue;
                            }
                            let Some(&arg) = args.get(pos) else {
                                ok = false;
                                break;
                            };
                            if arg == v {
                                continue;
                            }
                            match common {
                                None => common = Some(arg),
                                Some(prev) if prev == arg => {}
                                Some(_) => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if !ok {
                            break;
                        }
                    }
                    if ok {
                        if let Some(first) = common {
                            v = first;
                            continue;
                        }
                    }
                    break;
                }
                _ => break,
            }
        }
        v
    }

    /// Peels SSA copies, transparent single-field integer wrappers (`Field`/`Aggregate`), and
    /// same-width unsigned integer casts (`IntToInt` / `Transmute` / `Subtype`) without crossing
    /// transparent unions, returning the canonical representative of the underlying unsigned value.
    pub(super) fn peel_transparent_int(
        &self,
        func: &Func,
        table: &TypeTable,
        mut v: ValueId,
    ) -> ValueId {
        for _ in 0..8 {
            let vc = self.canon(v);
            match self.def_kind(func, vc) {
                Some(OpKind::Copy(src) | OpKind::Move(src)) => v = *src,
                Some(OpKind::Field {
                    base,
                    variant: None,
                    field,
                }) if self.widths[vc].is_some()
                    && !table.crosses_transparent_union(func.values[*base].ty)
                    && table
                        .transparent_field(func.values[*base].ty)
                        .is_some_and(|tf| tf.field.0 == *field)
                    && self.widths[*base] == self.widths[vc] =>
                {
                    v = *base;
                }
                Some(OpKind::Aggregate {
                    ty,
                    variant: 0,
                    active_field: None,
                    fields,
                }) if self.widths[vc].is_some() && !table.crosses_transparent_union(*ty) => {
                    let Some(tf) = table.transparent_field(*ty) else {
                        return vc;
                    };
                    let Some(&inner) = fields.get(tf.field.0 as usize) else {
                        return vc;
                    };
                    if self.widths[inner] != self.widths[vc] {
                        return vc;
                    }
                    v = inner;
                }
                Some(OpKind::Cast {
                    kind: CastKind::IntToInt | CastKind::Transmute | CastKind::Subtype,
                    v: src,
                    from,
                    to,
                }) if !table.crosses_transparent_union(*from)
                    && !table.crosses_transparent_union(*to)
                    && matches!(
                        (table.int_info(*from), table.int_info(*to)),
                        (Some((false, fb)), Some((false, tb))) if fb == tb
                    ) =>
                {
                    v = *src;
                }
                _ => return vc,
            }
        }
        self.canon(v)
    }

    /// Extracts `(peel_transparent_int(l), k, bits)` when `peel_transparent_int(v)` is an
    /// unsigned subtraction of a nonzero scalar constant `k >= 1` (`Sub`, `SubUnchecked`,
    /// `Field(SubWithOverflow, 0)`, or `wrapping_sub` / `unchecked_sub` intrinsic).
    pub(super) fn extract_const_sub_peeled(
        &self,
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
        v: ValueId,
    ) -> Option<(ValueId, u128, u32)> {
        let vc = self.peel_transparent_int(func, table, v);
        let (l, r, ty) = match self.def_kind(func, vc)? {
            OpKind::Binary {
                op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                l,
                r,
                ty,
            } => (*l, *r, *ty),
            OpKind::Field {
                base,
                variant: None,
                field: 0,
            } => match self.def_kind(func, self.canon(*base))? {
                OpKind::Binary {
                    op: BinaryOp::SubWithOverflow,
                    l,
                    r,
                    ty,
                } => (*l, *r, *ty),
                _ => return None,
            },
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 2
                    && interns
                        .and_then(|i| i.str(*name))
                        .is_some_and(|n| matches!(n, "wrapping_sub" | "unchecked_sub")) =>
            {
                (args[0], args[1], func.values[vc].ty)
            }
            _ => return None,
        };
        let (false, bits) = table.int_info(ty)? else {
            return None;
        };
        let OpKind::Const(ConstTree::Scalar { bits: raw, width }) =
            self.def_kind(func, self.peel_transparent_int(func, table, r))?
        else {
            return None;
        };
        let k = mask(*raw, width.bytes()).min(width_max(bits));
        if k == 0 {
            return None;
        }
        Some((self.peel_transparent_int(func, table, l), k, bits))
    }

    /// Extracts `(canon(l), const_k)` when `v` is an unsigned subtraction of a scalar constant
    /// (`Sub`, `SubUnchecked`, or `Field(SubWithOverflow, 0)`), allowing two separately computed
    /// `id - 1` expressions to match even when `id >= 1` is not statically known.
    fn extract_const_sub(
        &self,
        func: &Func,
        table: &TypeTable,
        v: ValueId,
    ) -> Option<(ValueId, u128)> {
        let vc = self.peel_identity(func, table, self.canon(v));
        let (l, r, ty) = match self.def_kind(func, vc)? {
            OpKind::Binary {
                op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                l,
                r,
                ty,
            } => (*l, *r, *ty),
            OpKind::Field {
                base,
                variant: None,
                field: 0,
            } => match self.def_kind(func, self.peel_identity(func, table, self.canon(*base)))? {
                OpKind::Binary {
                    op: BinaryOp::SubWithOverflow,
                    l,
                    r,
                    ty,
                } => (*l, *r, *ty),
                _ => return None,
            },
            _ => return None,
        };
        let (false, bits) = table.int_info(ty)? else {
            return None;
        };
        let OpKind::Const(ConstTree::Scalar { bits: raw, width }) =
            self.def_kind(func, self.peel_identity(func, table, self.canon(r)))?
        else {
            return None;
        };
        Some((
            self.canon(l),
            mask(*raw, width.bytes()).min(width_max(bits)),
        ))
    }

    /// Peels affine `+ const` / `- const` steps without consulting `self.canon`.
    fn peel_identity_affine(&self, func: &Func, table: &TypeTable, mut v: ValueId) -> ValueId {
        for _ in 0..8 {
            v = self.peel_identity(func, table, v);
            let (op, l, r, ty) = match self.def_kind(func, v) {
                Some(OpKind::Binary { op, l, r, ty }) => (*op, *l, *r, *ty),
                Some(OpKind::Field {
                    base,
                    variant: None,
                    field: 0,
                }) => match self.def_kind(func, self.peel_identity(func, table, *base)) {
                    Some(OpKind::Binary {
                        op: BinaryOp::AddWithOverflow,
                        l,
                        r,
                        ty,
                    }) => (BinaryOp::Add, *l, *r, *ty),
                    Some(OpKind::Binary {
                        op: BinaryOp::SubWithOverflow,
                        l,
                        r,
                        ty,
                    }) => (BinaryOp::Sub, *l, *r, *ty),
                    _ => break,
                },
                _ => break,
            };
            if !matches!(table.int_info(ty), Some((false, _))) {
                break;
            }
            match op {
                BinaryOp::Add | BinaryOp::AddUnchecked => {
                    let lc = matches!(
                        self.def_kind(func, self.peel_identity(func, table, l)),
                        Some(OpKind::Const(ConstTree::Scalar { .. }))
                    );
                    let rc = matches!(
                        self.def_kind(func, self.peel_identity(func, table, r)),
                        Some(OpKind::Const(ConstTree::Scalar { .. }))
                    );
                    match (lc, rc) {
                        (false, true) => v = l,
                        (true, false) => v = r,
                        _ => break,
                    }
                }
                BinaryOp::Sub | BinaryOp::SubUnchecked => {
                    if matches!(
                        self.def_kind(func, self.peel_identity(func, table, r)),
                        Some(OpKind::Const(ConstTree::Scalar { .. }))
                    ) {
                        v = l;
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
        self.same_ssa_scalar_at(func, table, a, b, 0)
    }

    fn same_ssa_scalar_at(
        &self,
        func: &Func,
        table: &TypeTable,
        a: ValueId,
        b: ValueId,
        depth: u8,
    ) -> bool {
        let pa = self.peel_identity(func, table, a);
        let pb = self.peel_identity(func, table, b);
        if pa == pb {
            return true;
        }
        if depth >= 6 {
            return false;
        }
        match (self.def_kind(func, pa), self.def_kind(func, pb)) {
            (
                Some(OpKind::Const(ConstTree::Scalar {
                    bits: ba,
                    width: wa,
                })),
                Some(OpKind::Const(ConstTree::Scalar {
                    bits: bb,
                    width: wb,
                })),
            ) => mask(*ba, wa.bytes()) == mask(*bb, wb.bytes()),
            (
                Some(OpKind::Unary {
                    op: op1,
                    v: v1,
                    ty: t1,
                }),
                Some(OpKind::Unary {
                    op: op2,
                    v: v2,
                    ty: t2,
                }),
            ) if op1 == op2 && t1 == t2 && *op1 != UnaryOp::PtrMetadata => {
                self.same_ssa_scalar_at(func, table, *v1, *v2, depth + 1)
            }
            (
                Some(OpKind::Binary {
                    op: op1,
                    l: l1,
                    r: r1,
                    ty: t1,
                }),
                Some(OpKind::Binary {
                    op: op2,
                    l: l2,
                    r: r2,
                    ty: t2,
                }),
            ) if op1 == op2 && t1 == t2 && *op1 != BinaryOp::Offset => {
                self.same_ssa_scalar_at(func, table, *l1, *l2, depth + 1)
                    && self.same_ssa_scalar_at(func, table, *r1, *r2, depth + 1)
            }
            (
                Some(OpKind::Cast {
                    kind: k1,
                    v: v1,
                    from: f1,
                    to: t1,
                }),
                Some(OpKind::Cast {
                    kind: k2,
                    v: v2,
                    from: f2,
                    to: t2,
                }),
            ) if k1 == k2
                && f1 == f2
                && t1 == t2
                && matches!(
                    k1,
                    CastKind::IntToInt | CastKind::Transmute | CastKind::Subtype
                )
                && table.int_info(*f1).is_some()
                && table.int_info(*t1).is_some()
                && !table.crosses_transparent_union(*f1)
                && !table.crosses_transparent_union(*t1) =>
            {
                self.same_ssa_scalar_at(func, table, *v1, *v2, depth + 1)
            }
            (
                Some(OpKind::Field {
                    base: b1,
                    variant: None,
                    field: f1,
                }),
                Some(OpKind::Field {
                    base: b2,
                    variant: None,
                    field: f2,
                }),
            ) if f1 == f2
                && self.widths[pa].is_some()
                && ((table
                    .transparent_field(func.values[*b1].ty)
                    .is_some_and(|tf| tf.field.0 == *f1)
                    && table
                        .transparent_field(func.values[*b2].ty)
                        .is_some_and(|tf| tf.field.0 == *f2))
                    || (*f1 == 0
                        && matches!(
                            (
                                self.def_kind(func, self.peel_identity(func, table, *b1)),
                                self.def_kind(func, self.peel_identity(func, table, *b2)),
                            ),
                            (
                                Some(OpKind::Binary {
                                    op: o1 @ (BinaryOp::AddWithOverflow
                                        | BinaryOp::SubWithOverflow
                                        | BinaryOp::MulWithOverflow),
                                    ..
                                }),
                                Some(OpKind::Binary { op: o2, .. }),
                            ) if o1 == o2
                        ))) =>
            {
                self.same_ssa_scalar_at(func, table, *b1, *b2, depth + 1)
            }
            _ => false,
        }
    }

    /// Checks whether `opt/witness/value_equiv.rs::same_length_value` accepts `a` and `b` as
    /// referring to the same `Vec` container root, ensuring emitted witnesses always verify under
    /// `MIRES_WITNESS_STRICT=1`.
    pub(super) fn witness_same_vec_container_root(
        &self,
        ctx: RangeInputs<'_>,
        a: ValueId,
        b: ValueId,
    ) -> bool {
        let func = ctx.func;
        let table = ctx.table;
        if self.witness_same_ssa_value(ctx, a, b, 0) {
            return true;
        }
        let is_len_like = |v: ValueId| {
            let p = self.peel_identity(func, table, v);
            match self.def_kind(func, p) {
                Some(OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    ..
                }) => true,
                Some(OpKind::Call {
                    semantic:
                        CallSemantic::Standard(StandardOperation::VecLen | StandardOperation::StrLen),
                    ..
                }) => true,
                Some(OpKind::NativeVec(nv))
                    if matches!(nv.action, mires_jir_ssa::repr::NativeVecAction::Len { .. }) =>
                {
                    true
                }
                Some(OpKind::Field { base, .. }) => func
                    .values
                    .get(*base)
                    .is_some_and(|d| is_global_vec_ty(table, d.ty)),
                Some(OpKind::Deref(ptr)) => matches!(
                    self.def_kind(func, self.peel_identity(func, table, *ptr)),
                    Some(OpKind::BorrowView { .. } | OpKind::RawView { .. })
                ),
                _ => false,
            }
        };
        if !is_len_like(a) || !is_len_like(b) {
            return false;
        }
        match (
            self.witness_vec_container_root(ctx, a),
            self.witness_vec_container_root(ctx, b),
        ) {
            (Some(ra), Some(rb)) if ra.steps == rb.steps => match (ra.base, rb.base) {
                (WitnessRoot::Cell(ca), WitnessRoot::Cell(cb)) => ca == cb,
                (WitnessRoot::Value(va), WitnessRoot::Value(vb)) => {
                    self.witness_same_ssa_value(ctx, va, vb, 0)
                }
                _ => false,
            },
            _ => false,
        }
    }

    fn witness_peel_slice(&self, ctx: RangeInputs<'_>, slice: ValueId) -> Result<ValueId, ValueId> {
        let func = ctx.func;
        let table = ctx.table;
        let mut cur = self.peel_identity(func, table, slice);
        for _ in 0..8 {
            let Some(cur_ty) = func.values.get(cur).map(|d| d.ty) else {
                break;
            };
            match self.def_kind(func, cur) {
                Some(OpKind::SliceView { len, .. }) => {
                    return Ok(self.peel_identity(func, table, *len));
                }
                Some(OpKind::Aggregate { ty, fields, .. })
                    if fields.len() == 2 && is_slice_pointer(table, *ty) =>
                {
                    return Ok(self.peel_identity(func, table, fields[1]));
                }
                Some(OpKind::Intrinsic { name, args, .. })
                    if args.len() == 2
                        && is_slice_pointer(table, cur_ty)
                        && ctx
                            .interns
                            .is_some_and(|i| i.str(*name) == Some("aggregate_raw_ptr")) =>
                {
                    return Ok(self.peel_identity(func, table, args[1]));
                }
                Some(OpKind::Intrinsic { name, args, .. })
                    if args.len() == 1
                        && ctx.interns.is_some_and(|i| {
                            matches!(i.str(*name), Some("transmute" | "transmute_unchecked"))
                        })
                        && same_slice_or_str_pointer(table, cur_ty, func.values[args[0]].ty) =>
                {
                    cur = self.peel_identity(func, table, args[0]);
                }
                Some(
                    OpKind::BorrowView {
                        root: Root::Value(inner),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(inner),
                        path,
                        ..
                    },
                ) if path.as_slice() == [Proj::Deref]
                    && is_slice_pointer(table, cur_ty)
                    && is_slice_pointer(table, func.values[*inner].ty) =>
                {
                    cur = self.peel_identity(func, table, *inner);
                }
                Some(OpKind::Cast {
                    kind:
                        CastKind::PtrToPtr
                        | CastKind::PointerCoercion
                        | CastKind::Subtype
                        | CastKind::Transmute,
                    v: inner,
                    from,
                    to,
                }) if same_slice_or_str_pointer(table, *to, *from) => {
                    cur = self.peel_identity(func, table, *inner);
                }
                _ => break,
            }
        }
        Err(cur)
    }

    fn witness_vec_container_root(
        &self,
        ctx: RangeInputs<'_>,
        v: ValueId,
    ) -> Option<WitnessContainerRoot> {
        let func = ctx.func;
        let table = ctx.table;
        let is_ref = |val: ValueId| {
            func.values.get(val).is_some_and(|d| {
                matches!(
                    peeled_desc(table, d.ty).map(|td| &td.kind),
                    Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
                )
            })
        };
        let mut cur = self.peel_identity(func, table, v);
        let mut strip_trailing_vec_field = false;
        // Phase 1: peel length/slice wrappers to reach the `Vec` value or `&[mut] Vec` reference.
        for _ in 0..8 {
            match self.def_kind(func, cur) {
                Some(OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: slice,
                    ..
                }) => {
                    cur = match self.witness_peel_slice(ctx, *slice) {
                        Ok(len) => len,
                        Err(root) => root,
                    };
                    continue;
                }
                Some(OpKind::Call {
                    semantic:
                        CallSemantic::Standard(
                            StandardOperation::VecLen
                            | StandardOperation::VecAsSlice
                            | StandardOperation::NativeVecAsSlice
                            | StandardOperation::VecAsMutSlice
                            | StandardOperation::NativeVecAsMutSlice
                            | StandardOperation::StrLen,
                        ),
                    args,
                    ..
                }) => {
                    cur = self.peel_identity(func, table, *args.first()?);
                    continue;
                }
                Some(OpKind::NativeVec(nv))
                    if matches!(
                        nv.action,
                        mires_jir_ssa::repr::NativeVecAction::Len { .. }
                            | mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                            | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
                    ) =>
                {
                    cur = self.peel_identity(func, table, nv.action.vec_recv()?);
                    continue;
                }
                Some(OpKind::SoaVec(soa))
                    if matches!(
                        soa.action,
                        mires_jir_ssa::repr::SoaVecAction::AsSlice { .. }
                            | mires_jir_ssa::repr::SoaVecAction::AsMutSlice { .. }
                    ) =>
                {
                    cur = self.peel_identity(func, table, soa.action.vec_recv()?);
                    continue;
                }
                Some(OpKind::Field { base, .. })
                    if func
                        .values
                        .get(*base)
                        .is_some_and(|d| is_global_vec_ty(table, d.ty)) =>
                {
                    cur = self.peel_identity(func, table, *base);
                    continue;
                }
                Some(OpKind::Deref(ptr)) if !is_ref(cur) => {
                    cur = self.peel_identity(func, table, *ptr);
                    strip_trailing_vec_field = true;
                    break;
                }
                Some(OpKind::Cast {
                    kind:
                        kind @ (CastKind::PointerCoercion
                        | CastKind::PtrToPtr
                        | CastKind::Subtype
                        | CastKind::Transmute),
                    v: inner,
                    from,
                    to,
                }) if same_slice_or_str_pointer(table, *to, *from)
                    || *kind == CastKind::PointerCoercion =>
                {
                    cur = self.peel_identity(func, table, *inner);
                    continue;
                }
                _ => break,
            }
        }
        // Phase 2: canonicalize flat and chained `BorrowView`/`Deref`/`Field`/`CellLoad` paths
        // with exact field indices preserved.
        let mut expect_ref = strip_trailing_vec_field || is_ref(cur);
        let mut rev_steps: Vec<PlaceStep> = Vec::new();
        for _ in 0..16 {
            match self.def_kind(func, cur) {
                Some(OpKind::BorrowView { root, path, .. }) if expect_ref => {
                    let eff_path = if strip_trailing_vec_field {
                        let Some(trimmed) = strip_final_vec_field_proj(func, table, *root, path)
                        else {
                            break;
                        };
                        strip_trailing_vec_field = false;
                        trimmed
                    } else {
                        path.as_slice()
                    };
                    if !eff_path
                        .iter()
                        .all(|p| matches!(p, Proj::Deref | Proj::Field { .. }))
                    {
                        break;
                    }
                    match *root {
                        Root::Cell(c) => {
                            for p in eff_path.iter().rev() {
                                match p {
                                    Proj::Deref => rev_steps.push(PlaceStep::Deref),
                                    Proj::Field { field, .. } => {
                                        rev_steps.push(PlaceStep::Field(*field));
                                    }
                                    _ => break,
                                }
                            }
                            rev_steps.reverse();
                            return Some(WitnessContainerRoot {
                                base: WitnessRoot::Cell(c),
                                steps: rev_steps,
                            });
                        }
                        Root::Value(inner) => {
                            if matches!(eff_path.first(), Some(Proj::Deref)) {
                                for p in eff_path[1..].iter().rev() {
                                    match p {
                                        Proj::Deref => rev_steps.push(PlaceStep::Deref),
                                        Proj::Field { field, .. } => {
                                            rev_steps.push(PlaceStep::Field(*field));
                                        }
                                        _ => break,
                                    }
                                }
                                cur = self.peel_identity(func, table, inner);
                                expect_ref = true;
                            } else {
                                for p in eff_path.iter().rev() {
                                    match p {
                                        Proj::Deref => rev_steps.push(PlaceStep::Deref),
                                        Proj::Field { field, .. } => {
                                            rev_steps.push(PlaceStep::Field(*field));
                                        }
                                        _ => break,
                                    }
                                }
                                cur = self.peel_identity(func, table, inner);
                                expect_ref = false;
                            }
                            continue;
                        }
                    }
                }
                Some(OpKind::Deref(ptr)) if !strip_trailing_vec_field => {
                    if expect_ref {
                        rev_steps.push(PlaceStep::Deref);
                    }
                    cur = self.peel_identity(func, table, *ptr);
                    expect_ref = true;
                    continue;
                }
                Some(OpKind::Field {
                    base,
                    variant: None,
                    field,
                }) if !expect_ref && !strip_trailing_vec_field => {
                    rev_steps.push(PlaceStep::Field(*field));
                    cur = self.peel_identity(func, table, *base);
                    continue;
                }
                Some(OpKind::CellLoad(c)) if !strip_trailing_vec_field => {
                    if expect_ref {
                        rev_steps.push(PlaceStep::Deref);
                    }
                    rev_steps.reverse();
                    return Some(WitnessContainerRoot {
                        base: WitnessRoot::Cell(*c),
                        steps: rev_steps,
                    });
                }
                Some(OpKind::Cast {
                    kind:
                        kind @ (CastKind::PointerCoercion
                        | CastKind::PtrToPtr
                        | CastKind::Subtype
                        | CastKind::Transmute),
                    v: inner,
                    from,
                    to,
                }) if !strip_trailing_vec_field
                    && (same_slice_or_str_pointer(table, *to, *from)
                        || *kind == CastKind::PointerCoercion) =>
                {
                    cur = self.peel_identity(func, table, *inner);
                    continue;
                }
                _ => break,
            }
        }
        if expect_ref {
            rev_steps.push(PlaceStep::Deref);
        }
        rev_steps.reverse();
        Some(WitnessContainerRoot {
            base: WitnessRoot::Value(cur),
            steps: rev_steps,
        })
    }

    fn witness_same_ssa_value(
        &self,
        ctx: RangeInputs<'_>,
        a: ValueId,
        b: ValueId,
        depth: usize,
    ) -> bool {
        let func = ctx.func;
        let table = ctx.table;
        let pa = self.peel_identity(func, table, a);
        let pb = self.peel_identity(func, table, b);
        if pa == pb {
            return true;
        }
        if depth >= 6 {
            return false;
        }
        match (self.def_kind(func, pa), self.def_kind(func, pb)) {
            (
                Some(OpKind::Const(ConstTree::Scalar {
                    bits: ba,
                    width: wa,
                })),
                Some(OpKind::Const(ConstTree::Scalar {
                    bits: bb,
                    width: wb,
                })),
            ) => mask(*ba, wa.bytes()) == mask(*bb, wb.bytes()),
            (
                Some(OpKind::Unary { op: op1, v: v1, .. }),
                Some(OpKind::Unary { op: op2, v: v2, .. }),
            ) if op1 == op2 => self.witness_same_ssa_value(ctx, *v1, *v2, depth + 1),
            (
                Some(OpKind::Binary {
                    op: op1,
                    l: l1,
                    r: r1,
                    ty: t1,
                }),
                Some(OpKind::Binary {
                    op: op2,
                    l: l2,
                    r: r2,
                    ty: t2,
                }),
            ) if op1 == op2 && t1 == t2 => {
                self.witness_same_ssa_value(ctx, *l1, *l2, depth + 1)
                    && self.witness_same_ssa_value(ctx, *r1, *r2, depth + 1)
            }
            (
                Some(OpKind::Cast {
                    kind: k1,
                    v: v1,
                    from: f1,
                    to: t1,
                }),
                Some(OpKind::Cast {
                    kind: k2,
                    v: v2,
                    from: f2,
                    to: t2,
                }),
            ) if k1 == k2 && f1 == f2 && t1 == t2 => {
                self.witness_same_ssa_value(ctx, *v1, *v2, depth + 1)
            }
            (
                Some(OpKind::Field {
                    base: b1,
                    variant: v1,
                    field: f1,
                }),
                Some(OpKind::Field {
                    base: b2,
                    variant: v2,
                    field: f2,
                }),
            ) if v1 == v2 && f1 == f2 => self.witness_same_ssa_value(ctx, *b1, *b2, depth + 1),
            (Some(OpKind::Deref(p1)), Some(OpKind::Deref(p2))) => {
                self.witness_same_ssa_value(ctx, *p1, *p2, depth + 1)
            }
            (Some(OpKind::CellLoad(c1)), Some(OpKind::CellLoad(c2))) => c1 == c2,
            (
                Some(OpKind::BorrowView {
                    root: r1, path: p1, ..
                }),
                Some(OpKind::BorrowView {
                    root: r2, path: p2, ..
                }),
            )
            | (
                Some(OpKind::RawView {
                    root: r1, path: p1, ..
                }),
                Some(OpKind::RawView {
                    root: r2, path: p2, ..
                }),
            ) => {
                let roots_eq = match (r1, r2) {
                    (Root::Cell(c1), Root::Cell(c2)) => c1 == c2,
                    (Root::Value(v1), Root::Value(v2)) => {
                        self.witness_same_ssa_value(ctx, *v1, *v2, depth + 1)
                    }
                    _ => false,
                };
                roots_eq && p1 == p2
            }
            (
                Some(OpKind::SliceView { ptr: p1, len: l1 }),
                Some(OpKind::SliceView { ptr: p2, len: l2 }),
            ) => {
                self.witness_same_ssa_value(ctx, *p1, *p2, depth + 1)
                    && self.witness_same_ssa_value(ctx, *l1, *l2, depth + 1)
            }
            (
                Some(OpKind::Call {
                    semantic: CallSemantic::Standard(op1),
                    args: a1,
                    ..
                }),
                Some(OpKind::Call {
                    semantic: CallSemantic::Standard(op2),
                    args: a2,
                    ..
                }),
            ) if op1 == op2 && a1.len() == a2.len() => a1
                .iter()
                .zip(a2.iter())
                .all(|(&x, &y)| self.witness_same_ssa_value(ctx, x, y, depth + 1)),
            (Some(OpKind::NativeVec(a)), Some(OpKind::NativeVec(b)))
                if a.action.std_op() == b.action.std_op() =>
            {
                let mut b1 = [ValueId(0); 3];
                let mut b2 = [ValueId(0); 3];
                let a1 = a.action.args_buf(&mut b1);
                let a2 = b.action.args_buf(&mut b2);
                a1.len() == a2.len()
                    && a1
                        .iter()
                        .zip(a2.iter())
                        .all(|(&x, &y)| self.witness_same_ssa_value(ctx, x, y, depth + 1))
            }
            (Some(OpKind::SoaVec(a)), Some(OpKind::SoaVec(b)))
                if a.meta == b.meta
                    && a.action.std_op() == b.action.std_op()
                    && a.action.intrinsic_name() == b.action.intrinsic_name() =>
            {
                let mut b1 = [ValueId(0); 3];
                let mut b2 = [ValueId(0); 3];
                let a1 = a.action.args_buf(&mut b1);
                let a2 = b.action.args_buf(&mut b2);
                a1.len() == a2.len()
                    && a1
                        .iter()
                        .zip(a2.iter())
                        .all(|(&x, &y)| self.witness_same_ssa_value(ctx, x, y, depth + 1))
            }
            _ => false,
        }
    }

    fn is_plain_slice_metadata_expr(&self, func: &Func, table: &TypeTable, val: ValueId) -> bool {
        let v = self.peel_identity(func, table, val);
        let Some(OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: ptr,
            ..
        }) = self.def_kind(func, v)
        else {
            return false;
        };
        let ptr = self.peel_identity(func, table, *ptr);
        !self.vec_len_root.contains_key(&v)
            && !matches!(
                self.def_kind(func, ptr),
                Some(OpKind::Call {
                    semantic: CallSemantic::Standard(
                        StandardOperation::VecAsSlice
                            | StandardOperation::NativeVecAsSlice
                            | StandardOperation::VecAsMutSlice
                            | StandardOperation::NativeVecAsMutSlice
                    ),
                    ..
                })
            )
            && !matches!(
                self.def_kind(func, ptr),
                Some(OpKind::NativeVec(nv))
                    if matches!(
                        nv.action,
                        mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                            | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { .. }
                    )
            )
            && !matches!(
                self.def_kind(func, ptr),
                Some(OpKind::SoaVec(soa))
                    if matches!(
                        soa.action,
                        mires_jir_ssa::repr::SoaVecAction::AsSlice { .. }
                            | mires_jir_ssa::repr::SoaVecAction::AsMutSlice { .. }
                    )
            )
    }

    fn is_length_read_expr(
        &self,
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
        val: ValueId,
    ) -> bool {
        let v = self.peel_identity(func, table, val);
        if self.vec_len_root.contains_key(&v) {
            return true;
        }
        match self.def_kind(func, v) {
            Some(OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice,
                ..
            }) => is_slice_pointer(table, func.values[*slice].ty),
            Some(OpKind::Call {
                semantic:
                    CallSemantic::Standard(
                        StandardOperation::VecLen
                        | StandardOperation::StrLen
                        | StandardOperation::StringLen
                        | StandardOperation::NativeStrLen,
                    ),
                ..
            }) => true,
            Some(OpKind::NativeVec(nv))
                if matches!(nv.action, mires_jir_ssa::repr::NativeVecAction::Len { .. }) =>
            {
                true
            }
            Some(OpKind::Field {
                base,
                variant: None,
                field,
            }) => {
                let bty = func.values[*base].ty;
                is_global_vec_ty(table, bty)
                    && interns.is_some_and(|i| {
                        crate::analysis::heap::is_vec_len_field(table, i, bty, *field)
                    })
            }
            _ => false,
        }
    }

    /// Returns `true` when `ptr` is provably a safe indexed element pointer (`ElemPtr`) into an
    /// array/slice/Vec element buffer (never a `RawView`, never a `Vec.len` header), consulting
    /// precomputed `self.val_place` and falling back to direct `BorrowView`/`slice_get_unchecked`
    /// inspection for slice-only functions where `val_place` is not populated.
    fn ptr_is_safe_elem_ptr(
        &self,
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
        ptr: ValueId,
    ) -> bool {
        if matches!(self.val_place.get(&ptr), Some(PlaceInfo::ElemPtr { .. })) {
            return true;
        }
        let p = self.peel_identity(func, table, ptr);
        if matches!(self.val_place.get(&p), Some(PlaceInfo::ElemPtr { .. })) {
            return true;
        }
        match self.def_kind(func, p) {
            Some(OpKind::BorrowView { root, path, .. }) => {
                if matches!(path.first(), Some(Proj::Deref)) {
                    let root_ty = match *root {
                        Root::Value(v) => func.values.get(v).map(|d| d.ty),
                        Root::Cell(c) => func.cells.get(c).map(|d| d.ty),
                    };
                    let root_is_safe_ref = root_ty.is_some_and(|t| {
                        matches!(
                            table.get(table.peeled(t)).map(|td| &td.kind),
                            Some(TypeKind::Reference { .. })
                        )
                    });
                    if !root_is_safe_ref {
                        return false;
                    }
                }
                let mut saw_index = false;
                for step in path {
                    match step {
                        Proj::Index(_) | Proj::ConstantIndex { .. } => saw_index = true,
                        Proj::Deref if saw_index => return false,
                        Proj::Deref
                        | Proj::Field { .. }
                        | Proj::Downcast { .. }
                        | Proj::Subslice { .. } => {}
                    }
                }
                saw_index
            }
            Some(OpKind::Intrinsic { name, args, .. })
                if interns.and_then(|i| i.str(*name)) == Some("slice_get_unchecked") =>
            {
                args.first()
                    .and_then(|&a| func.values.get(a))
                    .is_some_and(|d| {
                        matches!(
                            table.get(table.peeled(d.ty)).map(|td| &td.kind),
                            Some(TypeKind::Reference { .. })
                        )
                    })
            }
            Some(OpKind::SoaVec(soa)) => match soa.action {
                mires_jir_ssa::repr::SoaVecAction::SliceGetUnchecked { slice, .. } => {
                    func.values.get(slice).is_some_and(|d| {
                        matches!(
                            table.get(table.peeled(d.ty)).map(|td| &td.kind),
                            Some(TypeKind::Reference { .. })
                        )
                    })
                }
                _ => false,
            },
            _ => false,
        }
    }

    /// Selects the most precise sound [`EffectCheck`] for preserving exact equality of a re-read
    /// scalar/length value `val` (`allow_monotone_push: false` so LHS/equality re-reads fail
    /// closed on length-growing `Vec::push`).
    fn scalar_reread_effect_check(
        &self,
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
        val: ValueId,
    ) -> EffectCheck {
        let origin = self.peel_identity_affine(func, table, val);
        if let Some(&rk) = self.vec_len_root.get(&origin) {
            return EffectCheck::VecLen {
                target_rk: Some(rk),
                allow_monotone_push: false,
                is_length_read: true,
            };
        }
        if self.is_plain_slice_metadata_expr(func, table, origin) {
            return EffectCheck::SliceMetadata;
        }
        if self.is_length_read_expr(func, table, interns, origin) {
            return EffectCheck::VecLen {
                target_rk: None,
                allow_monotone_push: false,
                is_length_read: true,
            };
        }
        match self.def_kind(func, origin) {
            Some(OpKind::CellLoad(cell)) if self.is_non_escaped_cell(*cell) => {
                EffectCheck::NonEscapedCell(*cell)
            }
            Some(OpKind::Deref(ptr)) => match self.val_place.get(ptr).copied() {
                Some(PlaceInfo::Place { key, by_ref: true }) => EffectCheck::DisjointPlace { key },
                _ => EffectCheck::AnyWrite,
            },
            _ => EffectCheck::AnyWrite,
        }
    }

    fn rhs_len_effect_check(
        &self,
        func: &Func,
        table: &TypeTable,
        interns: Option<&Interns>,
        fact_y: ValueId,
        raw_len: Option<ValueId>,
        target_rk: Option<VecRootKey>,
    ) -> EffectCheck {
        if target_rk.is_some() {
            return EffectCheck::VecLen {
                target_rk,
                allow_monotone_push: true,
                is_length_read: true,
            };
        }
        if raw_len.is_some_and(|rl| {
            self.is_plain_slice_metadata_expr(func, table, fact_y)
                && self.is_plain_slice_metadata_expr(func, table, rl)
        }) {
            EffectCheck::SliceMetadata
        } else {
            let is_length_read = self.is_length_read_expr(func, table, interns, fact_y)
                && raw_len.is_none_or(|rl| self.is_length_read_expr(func, table, interns, rl));
            EffectCheck::VecLen {
                target_rk: None,
                allow_monotone_push: true,
                is_length_read,
            }
        }
    }

    fn value_def_site(
        &self,
        func: &Func,
        table: &TypeTable,
        fallback_site: Site,
        val: ValueId,
    ) -> Option<Site> {
        let origin = self.peel_identity_affine(func, table, val);
        if let Some(def_site) = self.defs[origin] {
            Some(Site::Assert {
                block: def_site.block,
                index: def_site.index,
                cond: origin,
            })
        } else if self.def_blocks[origin] == RBlockId(0) {
            // Immutable function entry parameter (`bb0`): cannot become stale before `fallback_site`.
            Some(fallback_site)
        } else {
            // Non-entry block parameter (phi): its incoming values may have been loaded before a
            // mutating op in a predecessor block; fail closed.
            None
        }
    }

    fn reread_value_invalidated(
        &self,
        ctx: RangeInputs<'_>,
        fallback_site: Site,
        val: ValueId,
        block: RBlockId,
        index: usize,
        check: EffectCheck,
    ) -> bool {
        let Some(def_site) = self.value_def_site(ctx.func, ctx.table, fallback_site, val) else {
            return true;
        };
        self.effect_between(ctx, def_site, block, index, check)
    }

    fn op_has_no_memory_write(ctx: RangeInputs<'_>, op: &Op) -> bool {
        let is_read_only_callee = |link_name| {
            ctx.interns
                .zip(ctx.effects)
                .and_then(|(i, e)| e.callee(i, link_name))
                .is_some_and(|summary| summary.purity <= Purity::Read)
        };
        match &op.kind {
            OpKind::Assert { .. }
            | OpKind::Drop {
                glue: DropGlue::None,
                ..
            }
            | OpKind::CellAlloc(_) => true,
            OpKind::Drop {
                glue: DropGlue::Direct(target),
                ..
            } => is_read_only_callee(target.link_name),
            OpKind::NativeRc(rc) => rc.is_read_only(),
            OpKind::NativeVec(nv) => {
                is_read_only_native_vec(&nv.action) || !nv.effects().may_mutate_memory()
            }
            OpKind::SoaVec(soa) => {
                is_read_only_soa_vec(&soa.action) || !soa.effects().may_mutate_memory()
            }
            OpKind::Call {
                callee,
                semantic,
                args,
                ..
            } => {
                is_read_only_std_call(semantic)
                    || ctx.interns.is_some_and(|i| {
                        crate::analysis::effects::classify_pure_js_string_op(
                            ctx.func, ctx.table, i, semantic, args, op.result,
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
            OpKind::Intrinsic { name, .. } => ctx
                .interns
                .and_then(|i| i.str(*name))
                .is_some_and(is_len_preserving_intrinsic),
            _ => false,
        }
    }

    fn op_is_non_escaped_cell_safe(op: &Op, rc: CellId) -> bool {
        match &op.kind {
            OpKind::CellStore { cell, .. } => *cell != rc,
            OpKind::Drop {
                root: Root::Cell(c),
                glue: DropGlue::Direct(_) | DropGlue::Dynamic,
                ..
            } => *c != rc,
            _ => true,
        }
    }

    fn op_is_disjoint_place_safe(&self, ctx: RangeInputs<'_>, op: &Op, rk: VecRootKey) -> bool {
        let func = ctx.func;
        let table = ctx.table;
        match &op.kind {
            OpKind::Assert { .. }
            | OpKind::Drop {
                glue: DropGlue::None,
                ..
            }
            | OpKind::CellAlloc(_)
            | OpKind::SetDiscriminant { .. } => true,
            OpKind::CellStore { cell, .. } => {
                let ck = VecRootKey::cell(*cell);
                if self.is_non_escaped_cell(*cell) {
                    !ck.is_prefix_of(&rk)
                } else {
                    ck.provably_disjoint(&rk)
                }
            }
            OpKind::SetField { base, field, .. } => match self.val_place.get(base).copied() {
                Some(PlaceInfo::Place { key, .. }) => key
                    .push_step(PlaceStep::Field(*field))
                    .is_some_and(|wk| wk.provably_disjoint(&rk)),
                Some(PlaceInfo::ElemPtr { vec_key: Some(vk) }) => vk.provably_disjoint(&rk),
                _ => false,
            },
            OpKind::StoreThrough { ptr, v } => {
                if matches!(self.def_kind(func, *ptr), Some(OpKind::RawView { .. })) {
                    return false;
                }
                let place = self.val_place.get(ptr).copied();
                if super::gvn::safe_store_pointee(
                    table,
                    func.values[*ptr].ty,
                    func.values[*v].ty,
                    place.is_some(),
                )
                .is_none()
                {
                    return false;
                }
                match place {
                    Some(PlaceInfo::Place { key: wk, .. }) => wk.provably_disjoint(&rk),
                    Some(PlaceInfo::ElemPtr { vec_key: Some(vk) }) => vk.provably_disjoint(&rk),
                    _ => false,
                }
            }
            _ => Self::op_has_no_memory_write(ctx, op),
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "range-safety effect dispatch over Call, StoreThrough, SetField, NativeRc, and NativeVec"
    )]
    fn op_is_len_safe(&self, ctx: RangeInputs<'_>, op: &Op, check: EffectCheck) -> bool {
        let (target_rk, allow_monotone_push, is_slice_metadata, is_length_read) = match check {
            EffectCheck::AnyWrite => return Self::op_has_no_memory_write(ctx, op),
            EffectCheck::NonEscapedCell(rc) => return Self::op_is_non_escaped_cell_safe(op, rc),
            EffectCheck::DisjointPlace { key } => {
                return self.op_is_disjoint_place_safe(ctx, op, key);
            }
            EffectCheck::SliceMetadata => (None, false, true, true),
            EffectCheck::VecLen {
                target_rk,
                allow_monotone_push,
                is_length_read,
            } => (target_rk, allow_monotone_push, false, is_length_read),
        };
        let func = ctx.func;
        let table = ctx.table;
        let interns = ctx.interns;
        let effects = ctx.effects;
        let is_pure_intrinsic = |kind: &OpKind| match kind {
            OpKind::Intrinsic { name, .. } => interns
                .and_then(|i| i.str(*name))
                .is_some_and(is_len_preserving_intrinsic),
            _ => false,
        };
        let is_read_only_callee = |link_name| {
            interns
                .zip(effects)
                .and_then(|(i, e)| e.callee(i, link_name))
                .is_some_and(|summary| summary.purity <= Purity::Read)
        };
        let is_program_monotone_vec = allow_monotone_push
            && target_rk.is_some_and(|trk| {
                !trk.has_inner_deref()
                    && ctx.arena_facts.is_some_and(|af| {
                        self.vec_root_elem_def
                            .get(&trk)
                            .is_some_and(|def| af.monotone_len_vecs.contains(def))
                    })
            });
        // Whole-program `FieldEffects` non-resizing callee check: sound when `trk` has no inner
        // deref through a mutable pointer field (direct cell, param-rooted struct field chain, or
        // a direct SSA `&[mut] Vec<T>` reference `Value(v)/[Deref]`) and `op` neither calls
        // external code nor resizes `trk`'s exact `Vec<T, Global>` type.
        let target_vec_ty_for_fe = target_rk.and_then(|trk| {
            let root_stable = !trk.has_inner_deref()
                || (matches!(trk.base, PlaceBase::Value(_)) && trk.steps() == [PlaceStep::Deref]);
            root_stable
                .then(|| self.vec_root_ty.get(&trk).copied())
                .flatten()
        });
        let op_is_fe_vec_resize_free = |op: &Op| -> bool {
            let (Some(fe), Some(vty)) = (ctx.field_effects, target_vec_ty_for_fe) else {
                return false;
            };
            let summary = fe.op_effect_summary(func, table, interns, op);
            !summary.may_call_external && summary.vec_resize.is_disjoint_from(vty)
        };
        match &op.kind {
            OpKind::Assert { .. }
            | OpKind::Drop {
                glue: DropGlue::None,
                ..
            }
            | OpKind::CellAlloc(_)
            | OpKind::SetDiscriminant { .. } => true,
            OpKind::Drop {
                root,
                glue: DropGlue::Direct(target),
                ..
            } => {
                is_read_only_callee(target.link_name)
                    || ((is_program_monotone_vec || op_is_fe_vec_resize_free(op))
                        && !matches!(
                            (root, target_rk),
                            (Root::Cell(c), Some(trk)) if VecRootKey::cell(*c).is_prefix_of(&trk)
                        ))
            }
            OpKind::Drop {
                root,
                glue: DropGlue::Dynamic,
                ..
            } => {
                is_program_monotone_vec
                    && !matches!(
                        (root, target_rk),
                        (Root::Cell(c), Some(trk)) if VecRootKey::cell(*c).is_prefix_of(&trk)
                    )
            }
            OpKind::CellStore { cell, .. } => {
                let cty = func.cells[*cell].ty;
                match target_rk {
                    Some(trk) => {
                        let ck = VecRootKey::cell(*cell);
                        if ck.is_prefix_of(&trk) {
                            false
                        } else if matches!(trk.base, PlaceBase::Value(_)) {
                            !type_may_contain_vec(table, cty, trk.has_inner_deref())
                        } else {
                            true
                        }
                    }
                    None => {
                        (is_slice_metadata || (is_length_read && self.is_non_escaped_cell(*cell)))
                            && !type_may_contain_vec(table, cty, true)
                    }
                }
            }
            OpKind::SetField { base, field, .. } => {
                let base_ty = func.values[*base].ty;
                if is_global_vec_ty(table, base_ty) {
                    return match (target_rk, self.val_place.get(base).copied()) {
                        (Some(trk), Some(PlaceInfo::Place { key: wk, .. })) => {
                            wk.provably_disjoint(&trk)
                        }
                        _ => false,
                    };
                }
                let fty = table.field(base_ty, None, FieldIdx(*field)).map(|f| f.ty);
                let Some(trk) = target_rk else {
                    return (is_slice_metadata || is_length_read)
                        && fty.is_some_and(|t| !type_may_contain_vec(table, t, true));
                };
                if fty.is_some_and(|t| !type_may_contain_vec(table, t, trk.has_inner_deref())) {
                    return true;
                }
                match self.val_place.get(base).copied() {
                    Some(PlaceInfo::Place { key, .. }) => key
                        .push_step(PlaceStep::Field(*field))
                        .is_some_and(|wk| wk.provably_disjoint(&trk)),
                    Some(PlaceInfo::ElemPtr { vec_key }) => {
                        vec_key.is_some_and(|wk| wk == trk || wk.provably_disjoint(&trk))
                    }
                    _ => false,
                }
            }
            OpKind::StoreThrough { ptr, v } => {
                if matches!(self.def_kind(func, *ptr), Some(OpKind::RawView { .. })) {
                    return false;
                }
                let place = self.val_place.get(ptr).copied();
                let is_elem_ptr = matches!(place, Some(PlaceInfo::ElemPtr { .. }))
                    || self.ptr_is_safe_elem_ptr(func, table, interns, *ptr);
                let Some(pointee_ty) = super::gvn::safe_store_pointee(
                    table,
                    func.values[*ptr].ty,
                    func.values[*v].ty,
                    place.is_some() || is_elem_ptr,
                ) else {
                    return false;
                };
                match (target_rk, place) {
                    (Some(trk), Some(PlaceInfo::ElemPtr { vec_key })) => {
                        vec_key.is_some_and(|wk| wk == trk || wk.provably_disjoint(&trk))
                            || !type_may_contain_vec(table, pointee_ty, trk.has_inner_deref())
                            || (!self.vec_internal_mutated.contains(&trk)
                                && op_is_fe_vec_resize_free(op))
                    }
                    (Some(trk), Some(PlaceInfo::Place { key: wk, .. })) => {
                        if wk.provably_disjoint(&trk) {
                            true
                        } else if wk.is_prefix_of(&trk) || trk.is_prefix_of(&wk) {
                            false
                        } else {
                            (!type_may_contain_vec(table, pointee_ty, trk.has_inner_deref())
                                || op_is_fe_vec_resize_free(op))
                                && !self.vec_internal_mutated.contains(&trk)
                        }
                    }
                    (Some(trk), None) => {
                        (!type_may_contain_vec(table, pointee_ty, trk.has_inner_deref())
                            || op_is_fe_vec_resize_free(op))
                            && !self.vec_internal_mutated.contains(&trk)
                    }
                    // When `target_rk` is unknown for a `Vec`, an arbitrary non-indexed `usize`
                    // store could be an inlined `Vec::set_len`/`pop`/`truncate` write into `v.len`!
                    // However, writing a non-`Vec`-containing element through a verified safe
                    // `ElemPtr` (`arr[i] = val`, never `RawView`) cannot mutate any `Vec.len` or
                    // slice length header.
                    (None, _) => {
                        let non_vec = !type_may_contain_vec(table, pointee_ty, true);
                        if is_slice_metadata {
                            non_vec
                        } else {
                            is_length_read && non_vec && is_elem_ptr
                        }
                    }
                }
            }
            OpKind::NativeVec(nv) => {
                if is_vec_len_preserving_native_vec(&nv.action) || !nv.effects().may_mutate_memory()
                {
                    return true;
                }
                if is_native_vec_push(&nv.action) {
                    if allow_monotone_push {
                        return true;
                    }
                    if let (Some(trk), Some(PlaceInfo::Place { key: prk, .. })) = (
                        target_rk,
                        nv.action
                            .vec_recv()
                            .and_then(|a| self.val_place.get(&a).copied()),
                    ) {
                        return prk.provably_disjoint(&trk);
                    }
                    return false;
                }
                if is_native_vec_non_dropping_len_mut(&nv.action) {
                    if is_program_monotone_vec {
                        return true;
                    }
                    if let (Some(trk), Some(PlaceInfo::Place { key: mrk, .. })) = (
                        target_rk,
                        nv.action
                            .vec_recv()
                            .and_then(|a| self.val_place.get(&a).copied()),
                    ) {
                        return mrk.provably_disjoint(&trk);
                    }
                    return false;
                }
                op_is_fe_vec_resize_free(op) || is_program_monotone_vec
            }
            OpKind::SoaVec(soa) => {
                if is_vec_len_preserving_soa_vec(&soa.action) || !soa.effects().may_mutate_memory()
                {
                    return true;
                }
                if is_soa_vec_push(&soa.action) {
                    if allow_monotone_push {
                        return true;
                    }
                    if let (Some(trk), Some(PlaceInfo::Place { key: prk, .. })) = (
                        target_rk,
                        soa.action
                            .vec_recv()
                            .and_then(|a| self.val_place.get(&a).copied()),
                    ) {
                        return prk.provably_disjoint(&trk);
                    }
                    return false;
                }
                if is_soa_vec_non_dropping_len_mut(&soa.action) {
                    if is_program_monotone_vec {
                        return true;
                    }
                    if let (Some(trk), Some(PlaceInfo::Place { key: mrk, .. })) = (
                        target_rk,
                        soa.action
                            .vec_recv()
                            .and_then(|a| self.val_place.get(&a).copied()),
                    ) {
                        return mrk.provably_disjoint(&trk);
                    }
                    return false;
                }
                op_is_fe_vec_resize_free(op) || is_program_monotone_vec
            }
            OpKind::Call {
                callee,
                semantic,
                args,
                ..
            } => {
                if is_vec_len_preserving_call(semantic)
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
                {
                    return true;
                }
                if is_vec_push_call(semantic) {
                    if allow_monotone_push {
                        return true;
                    }
                    if let (Some(trk), Some(PlaceInfo::Place { key: prk, .. })) = (
                        target_rk,
                        args.first().and_then(|a| self.val_place.get(a).copied()),
                    ) {
                        return prk.provably_disjoint(&trk);
                    }
                    return false;
                }
                if is_vec_non_dropping_len_mut_call(semantic) {
                    if is_program_monotone_vec {
                        return true;
                    }
                    if let (Some(trk), Some(PlaceInfo::Place { key: mrk, .. })) = (
                        target_rk,
                        args.first().and_then(|a| self.val_place.get(a).copied()),
                    ) {
                        return mrk.provably_disjoint(&trk);
                    }
                    return false;
                }
                if op_is_fe_vec_resize_free(op) {
                    return true;
                }
                is_program_monotone_vec
                    && matches!(
                        callee,
                        RCallee::Direct { .. }
                            | RCallee::Virtual { .. }
                            | RCallee::Indirect { .. }
                            | RCallee::Nop
                    )
                    && matches!(semantic, CallSemantic::Ordinary | CallSemantic::Standard(_))
            }
            kind => is_pure_intrinsic(kind),
        }
    }

    /// Whether an op that may invalidate the re-read value sits on a path from `site` to
    /// `(block, index)` that does not re-establish `site` on the way.
    fn effect_between(
        &self,
        ctx: RangeInputs<'_>,
        site: Site,
        block: RBlockId,
        index: usize,
        check: EffectCheck,
    ) -> bool {
        let func = ctx.func;
        let (start, from) = match site {
            Site::Edge { target, .. } => (target, 0usize),
            Site::Assert {
                block, index: at, ..
            } => (block, at + 1),
        };
        let effectful =
            |op: &Op| op_purity(&op.kind) == Purity::Effect && !self.op_is_len_safe(ctx, op, check);
        let start_block = &func.blocks[start];
        if start == block {
            if from > index {
                return true;
            }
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

fn strip_final_vec_field_proj<'a>(
    func: &Func,
    table: &TypeTable,
    root: Root,
    path: &'a [Proj],
) -> Option<&'a [Proj]> {
    let last_idx = path.len().checked_sub(1)?;
    let mut cur = match root {
        Root::Cell(c) => func.cells.get(c)?.ty,
        Root::Value(v) => func.values.get(v)?.ty,
    };
    for (idx, step) in path.iter().enumerate() {
        if idx == last_idx {
            return (matches!(step, Proj::Field { .. }) && is_global_vec_ty(table, cur))
                .then_some(&path[..last_idx]);
        }
        match step {
            Proj::Deref => {
                cur = match peeled_desc(table, cur).map(|d| &d.kind) {
                    Some(
                        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. },
                    ) => *pointee,
                    _ => return None,
                };
            }
            Proj::Field { ty, .. } => cur = *ty,
            _ => return None,
        }
    }
    None
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum WitnessRoot {
    Cell(CellId),
    Value(ValueId),
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct WitnessContainerRoot {
    base: WitnessRoot,
    steps: Vec<PlaceStep>,
}

#[derive(Clone, Copy)]
struct ShiftedPeel {
    base: ValueId,
    add: u128,
    k_shifted: Option<i128>,
}

#[derive(Clone, Copy)]
enum SubPeel {
    Copy,
    Identity,
}

/// Stateful depth-3 relational chain solver mirroring `witness::check_bounds_chain`.
struct LenChainProver<'a> {
    analysis: &'a Analysis,
    ctx: RangeInputs<'a>,
    target_len: Option<ValueId>,
    length_term: ValueId,
    site: OpSite,
    active_facts: &'a [usize],
    deleted: &'a BTreeSet<OpSite>,
    visited: Vec<ValueId>,
}

impl LenChainProver<'_> {
    fn prove(&mut self, idx: ValueId) -> Option<Vec<ChainStep>> {
        let steps = self.prove_to_len(idx, 0, false, 0)?;
        (!steps.is_empty() && steps.len() <= 6).then_some(steps)
    }

    fn prove_to_len(
        &mut self,
        cur: ValueId,
        cur_add: u128,
        any_strict: bool,
        depth: u8,
    ) -> Option<Vec<ChainStep>> {
        let cur_c = self.analysis.canon(cur);
        if cur_add == 0 && any_strict && cur_c == self.length_term {
            return Some(Vec::new());
        }

        let peeled = self.peel_shifted(cur, cur_add);
        if let Some(steps) = self.try_direct_guard(cur, peeled, any_strict) {
            return Some(steps);
        }
        if depth >= 3 {
            return None;
        }

        // When carrying a pending `AddSubMonotone` offset, only an intermediate `Guard` step
        // (Rule E) may consume it, mirroring `witness::check_bounds_chain`.
        if cur_add > 0 {
            return (depth < 2)
                .then(|| self.try_intermediate_guard(cur, peeled, any_strict, depth))
                .flatten();
        }

        let cur_p = self
            .analysis
            .peel_identity(self.ctx.func, self.ctx.table, cur);
        if let Some(steps) = self.try_bitand(cur_p, any_strict, depth) {
            return Some(steps);
        }
        if let Some(steps) = self.try_sub_monotone(cur_p, any_strict, depth) {
            return Some(steps);
        }
        if let Some(add_ops) = self.extract_add_operands(cur_p) {
            if let Some(steps) = self.try_add_sub_monotone(cur_p, add_ops, any_strict, depth) {
                return Some(steps);
            }
            if let Some(steps) = self.try_sum_cancel(cur_p, add_ops, any_strict, depth) {
                return Some(steps);
            }
        }
        if depth < 2 {
            if let Some(steps) = self.try_intermediate_guard(cur, peeled, any_strict, depth) {
                return Some(steps);
            }
            if let Some(steps) = self.try_min_hop(cur_c, any_strict, depth) {
                return Some(steps);
            }
        }
        None
    }

    fn peel_shifted(&self, cur: ValueId, add: u128) -> ShiftedPeel {
        let (base, k) = self
            .analysis
            .peel(self.ctx.func, self.ctx.table, self.site.block, cur);
        let k_shifted = i128::try_from(add).ok().and_then(|a| k.checked_add(a));
        ShiftedPeel {
            base,
            add,
            k_shifted,
        }
    }

    fn shifted_guard_ok(&self, peeled: ShiftedPeel, fx_base: ValueId, fx_k: i128) -> bool {
        if peeled.base != fx_base {
            return false;
        }
        let Some(ck) = peeled.k_shifted else {
            return false;
        };
        if ck > fx_k {
            return false;
        }
        if peeled.add > 0 && fx_k > 0 {
            let Ok(fx_k_u) = u128::try_from(fx_k) else {
                return false;
            };
            let Some(bits) = self.analysis.widths[peeled.base] else {
                return false;
            };
            let Some(iv) = self.analysis.interval_in(peeled.base, self.site.block) else {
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
    }

    fn has_lhs_reread(&self, a: ValueId, b: ValueId) -> bool {
        let func = self.ctx.func;
        let table = self.ctx.table;
        !self.analysis.same_ssa_scalar(
            func,
            table,
            self.analysis.peel_identity_affine(func, table, a),
            self.analysis.peel_identity_affine(func, table, b),
        )
    }

    fn extract_add_operands(&self, v: ValueId) -> Option<(ValueId, ValueId, TypeId)> {
        let func = self.ctx.func;
        match self.analysis.def_kind(func, v) {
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
            }) => match self
                .analysis
                .def_kind(func, self.analysis.peel_copy(func, *fb))
            {
                Some(OpKind::Binary {
                    op: BinaryOp::AddWithOverflow,
                    l,
                    r,
                    ty,
                }) => Some((*l, *r, *ty)),
                _ => None,
            },
            _ => None,
        }
    }

    fn extract_sub_operands(
        &self,
        v: ValueId,
        mode: SubPeel,
    ) -> Option<(ValueId, ValueId, TypeId)> {
        let func = self.ctx.func;
        let table = self.ctx.table;
        match self.analysis.def_kind(func, v) {
            Some(OpKind::Binary {
                op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                l,
                r,
                ty,
            }) => Some((*l, *r, *ty)),
            Some(OpKind::Field {
                base: fb,
                variant: None,
                field: 0,
            }) => {
                let peeled = match mode {
                    SubPeel::Copy => self.analysis.peel_copy(func, *fb),
                    SubPeel::Identity => self.analysis.peel_identity(func, table, *fb),
                };
                match self.analysis.def_kind(func, peeled) {
                    Some(OpKind::Binary {
                        op: BinaryOp::SubWithOverflow,
                        l,
                        r,
                        ty,
                    }) => Some((*l, *r, *ty)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Rule A: Single dominating guard directly reaching `length_term`.
    fn try_direct_guard(
        &self,
        cur: ValueId,
        peeled: ShiftedPeel,
        any_strict: bool,
    ) -> Option<Vec<ChainStep>> {
        let func = self.ctx.func;
        let table = self.ctx.table;
        for &fi in self.active_facts {
            let fact = &self.analysis.facts[fi];
            if fact.synthetic_interval_only {
                continue;
            }
            if !any_strict && fact.rel != Rel::Lt {
                continue;
            }
            let (Bound::Value(fx), Bound::Value(fy)) = (fact.x, fact.y) else {
                continue;
            };
            if self.analysis.canon(fy) != self.length_term {
                continue;
            }
            let (fx_base, fx_k) = self.analysis.peel(func, table, self.site.block, fx);
            if !self.shifted_guard_ok(peeled, fx_base, fx_k) {
                continue;
            }
            let rhs_reread = self
                .target_len
                .is_none_or(|tl| !self.analysis.same_ssa_scalar(func, table, fy, tl));
            let lhs_reread = self.has_lhs_reread(cur, fx);
            if lhs_reread {
                let lhs_check =
                    self.analysis
                        .scalar_reread_effect_check(func, table, self.ctx.interns, fx);
                if self.analysis.reread_value_invalidated(
                    self.ctx,
                    fact.site,
                    fx,
                    self.site.block,
                    self.site.index,
                    lhs_check,
                ) {
                    continue;
                }
            }
            if rhs_reread {
                let target_rk = self
                    .target_len
                    .and_then(|tl| self.analysis.vec_len_root.get(&tl).copied())
                    .or_else(|| self.analysis.vec_len_root.get(&fy).copied());
                if target_rk.is_some_and(|rk| rk.field_count() >= 2)
                    && !self.analysis.witness_same_vec_container_root(
                        self.ctx,
                        fy,
                        self.target_len.unwrap_or(self.length_term),
                    )
                {
                    continue;
                }
                let check = self.analysis.rhs_len_effect_check(
                    func,
                    table,
                    self.ctx.interns,
                    fy,
                    self.target_len,
                    target_rk,
                );
                if self.analysis.reread_value_invalidated(
                    self.ctx,
                    fact.site,
                    fy,
                    self.site.block,
                    self.site.index,
                    check,
                ) {
                    continue;
                }
            }
            return Some(vec![ChainStep::Guard {
                guard: fact.site.guard(),
                lhs: fx,
                rhs: fy,
                strict: fact.rel == Rel::Lt,
            }]);
        }
        None
    }

    /// Rule E (and pending `AddSubMonotone` offset consumption): intermediate `Guard` hop.
    fn try_intermediate_guard(
        &mut self,
        cur: ValueId,
        peeled: ShiftedPeel,
        any_strict: bool,
        depth: u8,
    ) -> Option<Vec<ChainStep>> {
        let func = self.ctx.func;
        let table = self.ctx.table;
        for &fi in self.active_facts {
            let fact = &self.analysis.facts[fi];
            if fact.synthetic_interval_only {
                continue;
            }
            let (Bound::Value(fx), Bound::Value(fy)) = (fact.x, fact.y) else {
                continue;
            };
            let fyc = self.analysis.canon(fy);
            if fyc == self.length_term || self.visited.contains(&fyc) {
                continue;
            }
            let (fx_base, fx_k) = self.analysis.peel(func, table, self.site.block, fx);
            if !self.shifted_guard_ok(peeled, fx_base, fx_k) {
                continue;
            }
            if self.has_lhs_reread(cur, fx) {
                let lhs_check =
                    self.analysis
                        .scalar_reread_effect_check(func, table, self.ctx.interns, fx);
                if self.analysis.reread_value_invalidated(
                    self.ctx,
                    fact.site,
                    fx,
                    self.site.block,
                    self.site.index,
                    lhs_check,
                ) {
                    continue;
                }
            }
            self.visited.push(fyc);
            let tail = self.prove_to_len(fy, 0, any_strict || fact.rel == Rel::Lt, depth + 1);
            self.visited.pop();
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
        None
    }

    /// Rule B: Unsigned `BitAnd`: `(a & m) <= m`.
    fn try_bitand(
        &mut self,
        cur_p: ValueId,
        any_strict: bool,
        depth: u8,
    ) -> Option<Vec<ChainStep>> {
        let Some(OpKind::Binary {
            op: BinaryOp::BitAnd,
            l,
            r,
            ty,
        }) = self.analysis.def_kind(self.ctx.func, cur_p)
        else {
            return None;
        };
        if !matches!(self.ctx.table.int_info(*ty), Some((false, _))) {
            return None;
        }
        for mask_val in [*l, *r] {
            let mc = self.analysis.canon(mask_val);
            if self.visited.contains(&mc) {
                continue;
            }
            self.visited.push(mc);
            let tail = self.prove_to_len(mask_val, 0, any_strict, depth + 1);
            self.visited.pop();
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
        None
    }

    /// Rule C: Non-underflowing unsigned `Sub`: `minuend - subtrahend <= minuend`.
    fn try_sub_monotone(
        &mut self,
        cur_p: ValueId,
        any_strict: bool,
        depth: u8,
    ) -> Option<Vec<ChainStep>> {
        let func = self.ctx.func;
        let table = self.ctx.table;
        let Some(OpKind::Binary {
            op: BinaryOp::Sub | BinaryOp::SubUnchecked,
            l: minuend,
            r: subtrahend,
            ty,
        }) = self.analysis.def_kind(func, cur_p)
        else {
            return None;
        };
        let Some((false, bits)) = table.int_info(*ty) else {
            return None;
        };
        let min_p = self.analysis.peel_copy(func, *minuend);
        let min_c = self.analysis.canon(*minuend);
        if self.visited.contains(&min_c) {
            return None;
        }
        // Candidate bases: `minuend`, or addends of `minuend = al + ar`.
        let mut bases: Vec<(ValueId, bool)> = vec![(*minuend, true)];
        if let Some(OpKind::Binary {
            op: BinaryOp::Add | BinaryOp::AddUnchecked,
            l: al,
            r: ar,
            ty: aty,
        }) = self.analysis.def_kind(func, min_p)
        {
            if table.int_info(*aty) == Some((false, bits)) {
                let max = width_max(bits);
                let non_wrapping = self
                    .analysis
                    .interval_in(*al, self.site.block)
                    .zip(self.analysis.interval_in(*ar, self.site.block))
                    .is_some_and(|(a, b)| a.hi().checked_add(b.hi()).is_some_and(|s| s <= max));
                bases.push((*al, non_wrapping));
                bases.push((*ar, non_wrapping));
            }
        }

        let (sub_guard, bridge_min, already_nonwrap) =
            bases.into_iter().find_map(|(base, already_nonwrap)| {
                self.find_le_or_min_cert(*subtrahend, base)
                    .map(|(sg, bm)| (sg, bm, already_nonwrap))
            })?;

        self.visited.push(min_c);
        let tail = self.prove_to_len(*minuend, 0, any_strict, depth + 1);
        self.visited.pop();
        let mut tail = tail?;
        // If `base` was an addend of `minuend = al + ar`, require either interval no-wrap or
        // `SumCancel` on `minuend` (which proves no-wrap).
        let tail_proves_nowrap = matches!(
            tail.first(),
            Some(ChainStep::SumCancel { lhs, .. }) if self.analysis.canon(*lhs) == min_c
        );
        if !already_nonwrap && !tail_proves_nowrap {
            return None;
        }
        tail.insert(
            0,
            ChainStep::SubMonotone {
                lhs: cur_p,
                minuend: *minuend,
                sub_guard,
                bridge_min,
            },
        );
        Some(tail)
    }

    /// Rule C2: Non-underflowing subtraction + non-wrapping constant offset:
    /// `(base - subtrahend) + offset <= base + offset` when `subtrahend <= base` and
    /// `base <= width_max(bits) - offset`.
    fn try_add_sub_monotone(
        &mut self,
        cur_p: ValueId,
        (al, ar, ty): (ValueId, ValueId, TypeId),
        any_strict: bool,
        depth: u8,
    ) -> Option<Vec<ChainStep>> {
        let func = self.ctx.func;
        let table = self.ctx.table;
        let Some((false, bits)) = table.int_info(ty) else {
            return None;
        };
        let max = width_max(bits);
        let const_u = |v: ValueId| match self.analysis.def_kind(func, self.analysis.canon(v)) {
            Some(OpKind::Const(ConstTree::Scalar { bits: raw, width })) => {
                Some(mask(*raw, width.bytes()).min(max))
            }
            _ => None,
        };
        let (sub_val, offset) = match (const_u(al), const_u(ar)) {
            (None, Some(k)) if k > 0 => (al, k),
            (Some(k), None) if k > 0 => (ar, k),
            _ => return None,
        };
        let sub_p = self.analysis.peel_copy(func, sub_val);
        let (base, subtrahend, sty) = self.extract_sub_operands(sub_p, SubPeel::Copy)?;
        let base_c = self.analysis.canon(base);
        let nonwrap = table.int_info(sty) == Some((false, bits))
            && !self.visited.contains(&base_c)
            && max.checked_sub(offset).is_some_and(|lim| {
                self.analysis
                    .interval_in(base, self.site.block)
                    .is_some_and(|iv| iv.hi() <= lim)
            });
        if !nonwrap {
            return None;
        }
        let (sub_guard, bridge_min) = self.find_le_or_min_cert(subtrahend, base)?;
        self.visited.push(base_c);
        let tail = self.prove_to_len(base, offset, any_strict, depth + 1);
        self.visited.pop();
        let mut tail = tail?;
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
        Some(tail)
    }

    /// Rule D: Sum cancellation `base + x < hi` (or `<= hi`) via `base <= sub_base <= hi` and
    /// `x </<= (mid <=) hi - sub_base`, supporting both plain and `*WithOverflow` `Field(0)` ops.
    fn try_sum_cancel(
        &mut self,
        cur_p: ValueId,
        (al, ar, ty): (ValueId, ValueId, TypeId),
        any_strict: bool,
        depth: u8,
    ) -> Option<Vec<ChainStep>> {
        let func = self.ctx.func;
        let table = self.ctx.table;
        let Some((false, bits)) = table.int_info(ty) else {
            return None;
        };
        for (base, x) in [(al, ar), (ar, al)] {
            let (x_base, x_k) = self.analysis.peel(func, table, self.site.block, x);
            for &fi in self.active_facts {
                let fact = &self.analysis.facts[fi];
                if fact.synthetic_interval_only {
                    continue;
                }
                let (Bound::Value(fx), Bound::Value(fy)) = (fact.x, fact.y) else {
                    continue;
                };
                let (fx_base, fx_k) = self.analysis.peel(func, table, self.site.block, fx);
                if x_base != fx_base || x_k > fx_k {
                    continue;
                }
                if self.has_lhs_reread(x, fx) {
                    let lhs_check =
                        self.analysis
                            .scalar_reread_effect_check(func, table, self.ctx.interns, fx);
                    if self.analysis.reread_value_invalidated(
                        self.ctx,
                        fact.site,
                        fx,
                        self.site.block,
                        self.site.index,
                        lhs_check,
                    ) {
                        continue;
                    }
                }
                for (diff, bridge_min) in self.collect_min_diffs(fy) {
                    let match_rhs = match bridge_min {
                        None => diff,
                        Some(MinBridge::Param { mid, .. } | MinBridge::Intrinsic { mid }) => mid,
                    };
                    let rhs_reread = !self.analysis.same_ssa_scalar(func, table, fy, match_rhs);
                    if rhs_reread {
                        let rhs_check = self.analysis.scalar_reread_effect_check(
                            func,
                            table,
                            self.ctx.interns,
                            fy,
                        );
                        if self.analysis.reread_value_invalidated(
                            self.ctx,
                            fact.site,
                            fy,
                            self.site.block,
                            self.site.index,
                            rhs_check,
                        ) {
                            continue;
                        }
                    }
                    let diff_p = self.analysis.peel_identity(func, table, diff);
                    let Some((hi, sub_base, sty)) =
                        self.extract_sub_operands(diff_p, SubPeel::Identity)
                    else {
                        continue;
                    };
                    if table.int_info(sty) != Some((false, bits)) {
                        continue;
                    }
                    let Some(base_rel) = self.resolve_sum_base_rel(base, sub_base, bits) else {
                        continue;
                    };
                    let hic = self.analysis.canon(hi);
                    if self.visited.contains(&hic) {
                        continue;
                    }
                    let Some((base_guard, base_bridge_min)) =
                        self.find_le_or_min_cert(sub_base, hi)
                    else {
                        continue;
                    };
                    self.visited.push(hic);
                    let tail =
                        self.prove_to_len(hi, 0, any_strict || fact.rel == Rel::Lt, depth + 1);
                    self.visited.pop();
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
        None
    }

    fn collect_min_diffs(&self, fy: ValueId) -> Vec<(ValueId, Option<MinBridge>)> {
        let mut diffs: Vec<(ValueId, Option<MinBridge>)> = vec![(fy, None)];
        let fyc = self.analysis.canon(fy);
        for mp in &self.analysis.min_param_facts {
            if self.analysis.canon(mp.param) == fyc
                && self.analysis.doms.dominates(mp.block, self.site.block)
                && !Analysis::is_site_deleted(mp.other_guard, self.deleted)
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
        for mf in &self.analysis.min_intrinsic_facts {
            if self.analysis.canon(mf.res) == fyc
                && self.analysis.doms.dominates(mf.block, self.site.block)
            {
                diffs.push((mf.rhs, Some(MinBridge::Intrinsic { mid: mf.res })));
            }
        }
        diffs
    }

    fn resolve_sum_base_rel(
        &self,
        base: ValueId,
        sub_base: ValueId,
        bits: u32,
    ) -> Option<SumBaseRel> {
        if self.analysis.canon(sub_base) == self.analysis.canon(base) {
            return Some(SumBaseRel::Same);
        }
        if let Some(guard) = self.find_direct_le_guard(base, sub_base) {
            return Some(SumBaseRel::LeGuard { sub_base, guard });
        }
        let base_p = self
            .analysis
            .peel_identity(self.ctx.func, self.ctx.table, base);
        let (bl, br, bty) = self.extract_sub_operands(base_p, SubPeel::Identity)?;
        if self.ctx.table.int_info(bty) != Some((false, bits))
            || self.analysis.canon(bl) != self.analysis.canon(sub_base)
        {
            return None;
        }
        let dist_guard = self.find_direct_le_guard(br, sub_base)?;
        Some(SumBaseRel::SubMonotone {
            sub_base,
            dist_guard,
        })
    }

    /// Rule F: Intermediate `MinParam` or `MinIntrinsic` hop.
    fn try_min_hop(
        &mut self,
        cur_c: ValueId,
        any_strict: bool,
        depth: u8,
    ) -> Option<Vec<ChainStep>> {
        for mp in &self.analysis.min_param_facts {
            if self.analysis.canon(mp.param) != cur_c
                || !self.analysis.doms.dominates(mp.block, self.site.block)
                || Analysis::is_site_deleted(mp.other_guard, self.deleted)
            {
                continue;
            }
            let rhsc = self.analysis.canon(mp.rhs);
            if self.visited.contains(&rhsc) {
                continue;
            }
            self.visited.push(rhsc);
            let tail = self.prove_to_len(mp.rhs, 0, any_strict, depth + 1);
            self.visited.pop();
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
        for mf in &self.analysis.min_intrinsic_facts {
            if self.analysis.canon(mf.res) != cur_c
                || !self.analysis.doms.dominates(mf.block, self.site.block)
            {
                continue;
            }
            let rhsc = self.analysis.canon(mf.rhs);
            if self.visited.contains(&rhsc) {
                continue;
            }
            self.visited.push(rhsc);
            let tail = self.prove_to_len(mf.rhs, 0, any_strict, depth + 1);
            self.visited.pop();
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
        None
    }

    fn find_direct_le_guard(&self, lo: ValueId, hi: ValueId) -> Option<GuardSite> {
        let func = self.ctx.func;
        let table = self.ctx.table;
        let (lo_base, lo_k) = self.analysis.peel(func, table, self.site.block, lo);
        let hic = self.analysis.canon(hi);
        for &fi in self.active_facts {
            let fact = &self.analysis.facts[fi];
            if fact.synthetic_interval_only {
                continue;
            }
            let (Bound::Value(fx), Bound::Value(fy)) = (fact.x, fact.y) else {
                continue;
            };
            if self.analysis.canon(fy) != hic {
                continue;
            }
            let (fx_base, fx_k) = self.analysis.peel(func, table, self.site.block, fx);
            if lo_base != fx_base || lo_k > fx_k {
                continue;
            }
            let rhs_reread = !self.analysis.same_ssa_scalar(func, table, fy, hi);
            let lhs_reread = self.has_lhs_reread(lo, fx);
            if lhs_reread {
                let lhs_check =
                    self.analysis
                        .scalar_reread_effect_check(func, table, self.ctx.interns, fx);
                if self.analysis.reread_value_invalidated(
                    self.ctx,
                    fact.site,
                    fx,
                    self.site.block,
                    self.site.index,
                    lhs_check,
                ) {
                    continue;
                }
            }
            if rhs_reread {
                let rhs_check =
                    self.analysis
                        .scalar_reread_effect_check(func, table, self.ctx.interns, fy);
                if self.analysis.reread_value_invalidated(
                    self.ctx,
                    fact.site,
                    fy,
                    self.site.block,
                    self.site.index,
                    rhs_check,
                ) {
                    continue;
                }
            }
            return Some(fact.site.guard());
        }
        None
    }

    fn find_le_or_min_cert(
        &self,
        lo: ValueId,
        hi: ValueId,
    ) -> Option<(GuardSite, Option<MinBridge>)> {
        if let Some(guard) = self.find_direct_le_guard(lo, hi) {
            return Some((guard, None));
        }
        let hic = self.analysis.canon(hi);
        for mp in &self.analysis.min_param_facts {
            if self.analysis.canon(mp.rhs) == hic
                && self.analysis.doms.dominates(mp.block, self.site.block)
                && !Analysis::is_site_deleted(mp.other_guard, self.deleted)
            {
                if let Some(guard) = self.find_direct_le_guard(lo, mp.param) {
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
        for mf in &self.analysis.min_intrinsic_facts {
            if self.analysis.canon(mf.rhs) == hic
                && self.analysis.doms.dominates(mf.block, self.site.block)
            {
                if let Some(guard) = self.find_direct_le_guard(lo, mf.res) {
                    return Some((guard, Some(MinBridge::Intrinsic { mid: mf.res })));
                }
            }
        }
        None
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
    use crate::jir::types::{
        IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, TypeDescriptor, TypeKind,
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
        JsFacts::plain(peeled)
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
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::MIN),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..base_js(USIZE)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: U8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W8,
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
                width: IntWidth::W32,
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
            OpKind::Const(crate::jir::semantic::ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W32,
            }),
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
            OpKind::Const(crate::jir::semantic::ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W32,
            }),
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
            OpKind::Const(crate::jir::semantic::ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W32,
            }),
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
            OpKind::Const(crate::jir::semantic::ConstTree::Scalar {
                bits: 3,
                width: IntWidth::W32,
            }),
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
            OpKind::Const(crate::jir::semantic::ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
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

    #[test]
    fn bounds_check_not_elided_after_vec_shrink_or_dual_reread_mutation() {
        // Review B #3: when BOTH operands of a guard `i < len` are re-read across a mutating call
        // (e.g. `idx` loaded from `&mut usize` and `len` re-read from `Vec::len` after `pop()`),
        // `rhs_reread` invalidation MUST still run even when `lhs_reread` is true, and callback-
        // invoking ops (`VecClone`, `SliceSort`) must NOT be considered len-preserving.
        assert!(!super::super::metadata::is_vec_len_preserving_call(
            &CallSemantic::Standard(crate::jir::semantic::StandardOperation::VecClone)
        ));
        assert!(!super::super::metadata::is_vec_len_preserving_call(
            &CallSemantic::Standard(crate::jir::semantic::StandardOperation::SliceSort)
        ));
        assert!(!super::super::metadata::is_vec_len_preserving_call(
            &CallSemantic::Standard(crate::jir::semantic::StandardOperation::SliceSortCmp)
        ));

        const UNIT: TypeId = TypeId(7);
        const MUT_REF_VEC: TypeId = TypeId(8);
        let mut interns = make_interns();
        let s_vec_len = interns.intern_str("vec_len");
        let s_vec_pop = interns.intern_str("vec_pop");
        interns.intern_type(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: base_js(UNIT),
        });
        interns.intern_type(TypeDescriptor {
            id: MUT_REF_VEC,
            name: None,
            kind: TypeKind::Reference {
                pointee: UNIT,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::MIN),
            js: base_js(MUT_REF_VEC),
        });

        let mut b = FuncBuilder::new(
            item(99),
            Signature {
                arguments: vec![MUT_REF_VEC, MUT_REF_USIZE],
                result: USIZE,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let entry = FuncBuilder::ENTRY;
        let b_then = b.block();
        let b_else = b.block();
        let v_ref = b.param(MUT_REF_VEC, O);
        let idx_ref = b.param(MUT_REF_USIZE, O);

        // Read `i1 = *idx_ref` and `n1 = vec_len(v_ref)` BEFORE mutating `v_ref`.
        let i1 = b.op(entry, OpKind::Deref(idx_ref), USIZE, O);
        let n1 = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(100),
                    link_name: s_vec_len,
                },
                args: vec![v_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(crate::jir::semantic::StandardOperation::VecLen),
            },
            USIZE,
            O,
        );
        // Shrink `v_ref` via `VecPop` (mutating call).
        b.effect(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(101),
                    link_name: s_vec_pop,
                },
                args: vec![v_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(crate::jir::semantic::StandardOperation::VecPop),
            },
            O,
        );
        // Guard `i1 < n1` uses stale `n1`!
        let cmp = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i1,
                r: n1,
                ty: USIZE,
            },
            BOOL,
            O,
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: cmp,
                scrut_ty: BOOL,
                cases: vec![crate::jir::repr::SwitchCase::bare(0, b_else)],
                default: crate::jir::repr::BlockTarget::bare(b_then),
            },
        );

        // In `b_then`, re-read `i2 = *idx_ref` and `n2 = vec_len(v_ref)` and assert `i2 < n2`.
        let i2 = b.op(b_then, OpKind::Deref(idx_ref), USIZE, O);
        let n2 = b.op(
            b_then,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(100),
                    link_name: s_vec_len,
                },
                args: vec![v_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(crate::jir::semantic::StandardOperation::VecLen),
            },
            USIZE,
            O,
        );
        let cond = b.op(
            b_then,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i2,
                r: n2,
                ty: USIZE,
            },
            BOOL,
            O,
        );
        b.effect(
            b_then,
            OpKind::Assert {
                cond,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    length: n2,
                    index: i2,
                },
                track_caller: CallerLocation::None,
            },
            O,
        );
        b.terminate(b_then, RTerm::Return(Some(i2)));
        b.terminate(b_else, RTerm::Return(Some(n1)));

        let mut func = b.finish();
        func.verify(&interns.types).expect("func verifies");
        let mut w = witness::WitnessBatch::new();
        let stats = run_with_interns_facts_and_effects(
            &mut func,
            &interns.types,
            &interns,
            None,
            None,
            &mut w,
        );
        assert_eq!(
            stats.asserts_removed, 0,
            "bounds check after Vec::pop must NOT be elided using pre-pop len"
        );
    }
}
