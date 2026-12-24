//! Shared signed/unsigned integer interval domain, fact scoping, peeling, and comparison helpers.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::BTreeSet;

use mires_object::index_vec::IndexVec;

use crate::jir::repr::{BlockTarget, Dominators, Func, OpKind, RBlockId, SwitchCase, ValueId};
use crate::jir::semantic::{BinaryOp, CastKind, ConstTree, TypeId};
use crate::jir::TypeTable;

use super::super::cfg::{mask, mask_bits, sign_extend};
use super::super::witness::{ClosedWitness, CmpOp, IntBytes, ScalarBits};
use super::iv::{eval_cmp_ord, eval_interval_cmp, signed_bounds, width_max, Iv, SIv};
use super::{Analysis, OpSite, Rel, Site};

/// One side of a recorded comparison fact: either a dynamic SSA value or a constant scalar.
#[derive(Clone, Copy, Debug)]
pub(super) enum Bound<T> {
    Value(ValueId),
    Const(T),
}

/// One known-true disequality `v != c`, established at `site`.
#[derive(Clone, Copy, Debug)]
pub(super) struct NeFactEntry<T> {
    pub(super) v: ValueId,
    pub(super) c: T,
    pub(super) site: Site,
}

/// Site accessor for fact types managed by shared dominator scoping and active-fact filtering.
pub(super) trait HasSite {
    fn site(&self) -> Site;
}

impl<T> HasSite for NeFactEntry<T> {
    #[inline]
    fn site(&self) -> Site {
        self.site
    }
}

/// Read-only view over an ordered comparison fact `x rel y` in either unsigned or signed domain.
pub(super) trait OrderFactView<T: Copy>: HasSite {
    fn x(&self) -> Bound<T>;
    fn rel(&self) -> Rel;
    fn y(&self) -> Bound<T>;
}

/// Active fact and disequality index slices holding at a program point.
#[derive(Clone, Copy)]
pub(super) struct ActiveFacts<'a> {
    pub(super) facts: &'a [usize],
    pub(super) ne_facts: &'a [usize],
}

/// Normalized form of a binary comparison under a known boolean polarity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum NormalizedCmp {
    /// `lhs rel rhs` when `swap == false`, or `rhs rel lhs` when `swap == true`.
    Order { rel: Rel, swap: bool },
    /// `lhs == rhs`.
    Eq,
    /// `lhs != rhs`.
    Ne,
}

/// Normalizes `(op, positive)` into a canonical ordering (`<`/`<=`), equality, or disequality.
pub(super) const fn normalize_cmp_binary(op: BinaryOp, positive: bool) -> Option<NormalizedCmp> {
    match (op, positive) {
        (BinaryOp::Lt, true) | (BinaryOp::Ge, false) => Some(NormalizedCmp::Order {
            rel: Rel::Lt,
            swap: false,
        }),
        (BinaryOp::Lt, false) | (BinaryOp::Ge, true) => Some(NormalizedCmp::Order {
            rel: Rel::Le,
            swap: true,
        }),
        (BinaryOp::Le, true) | (BinaryOp::Gt, false) => Some(NormalizedCmp::Order {
            rel: Rel::Le,
            swap: false,
        }),
        (BinaryOp::Le, false) | (BinaryOp::Gt, true) => Some(NormalizedCmp::Order {
            rel: Rel::Lt,
            swap: true,
        }),
        (BinaryOp::Eq, true) | (BinaryOp::Ne, false) => Some(NormalizedCmp::Eq),
        (BinaryOp::Ne, true) | (BinaryOp::Eq, false) => Some(NormalizedCmp::Ne),
        _ => None,
    }
}

/// Returns `Some(Some(case_value))` when `target` is entered via exactly one `Switch` case arm,
/// `Some(None)` when entered solely via `default`, or `None` when entered via 0 or >1 arms.
pub(super) fn single_switch_edge(
    cases: &[SwitchCase],
    default: &BlockTarget,
    target: RBlockId,
) -> Option<Option<u128>> {
    let mut single: Option<Option<u128>> = None;
    for case in cases {
        if case.target.block == target {
            if single.is_some() {
                return None;
            }
            single = Some(Some(case.value));
        }
    }
    if default.block == target {
        if single.is_some() {
            return None;
        }
        single = Some(None);
    }
    single
}

/// Distributes fact indices from `facts` into per-block `entry` (dominator-inherited) and
/// `block_assert` (same-block assert) lists.
pub(super) fn scope_fact_list<F: HasSite>(
    doms: &Dominators,
    facts: &[F],
    entry: &mut IndexVec<RBlockId, Vec<usize>>,
    block_assert: &mut IndexVec<RBlockId, Vec<usize>>,
) {
    if facts.is_empty() {
        return;
    }
    let n_blocks = entry.len();
    let mut by_edge: IndexVec<RBlockId, Vec<usize>> = IndexVec::from_elem(Vec::new(), n_blocks);
    for list in block_assert.iter_mut() {
        list.clear();
    }
    for (index, fact) in facts.iter().enumerate() {
        match fact.site() {
            Site::Edge { target, .. } => by_edge[target].push(index),
            Site::Assert { block, .. } => block_assert[block].push(index),
        }
    }
    for &block in &doms.rpo {
        let idom = doms.idom[block].filter(|&i| i != block);
        let edges = &by_edge[block];
        let mut list = match idom {
            Some(idom) => {
                let parent_entry = &entry[idom];
                let parent_asserts = &block_assert[idom];
                let mut inherited =
                    Vec::with_capacity(parent_entry.len() + parent_asserts.len() + edges.len());
                inherited.extend_from_slice(parent_entry);
                inherited.extend_from_slice(parent_asserts);
                inherited
            }
            None => Vec::with_capacity(edges.len()),
        };
        list.extend_from_slice(edges);
        entry[block] = list;
    }
}

/// Returns the surviving fact indices active just before `op_index` in `block`
/// (`op_index == usize::MAX` selects all surviving facts at `block`'s terminator).
pub(super) fn active_fact_indices<'a, F: HasSite>(
    facts: &[F],
    entry: &'a [usize],
    local: &[usize],
    op_index: usize,
    deleted: &BTreeSet<OpSite>,
) -> Cow<'a, [usize]> {
    let no_deleted = deleted.is_empty();
    let is_live_local = |&i: &usize| {
        matches!(
            facts[i].site(),
            Site::Assert { block: fb, index: fi, .. }
                if fi < op_index && (no_deleted || !deleted.contains(&OpSite { block: fb, index: fi }))
        )
    };
    let has_local = local.iter().any(is_live_local);
    if no_deleted && !has_local {
        return Cow::Borrowed(entry);
    }
    let mut out = Vec::with_capacity(entry.len() + usize::from(has_local) * local.len());
    if no_deleted {
        out.extend_from_slice(entry);
    } else {
        for &i in entry {
            let keep = match facts[i].site() {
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
            if is_live_local(&i) {
                out.push(i);
            }
        }
    }
    Cow::Owned(out)
}

/// Concatenates entry and block-local assert fact indices for a block's terminator.
pub(super) fn term_fact_indices(entry: &[usize], local: &[usize]) -> Vec<usize> {
    let mut list = Vec::with_capacity(entry.len() + local.len());
    list.extend_from_slice(entry);
    list.extend_from_slice(local);
    list
}

/// Builds per-block terminator fact lists only for blocks marked in `needed`.
pub(super) fn build_term_fact_table(
    entry: &IndexVec<RBlockId, Vec<usize>>,
    local: &IndexVec<RBlockId, Vec<usize>>,
    needed: &IndexVec<RBlockId, bool>,
) -> IndexVec<RBlockId, Vec<usize>> {
    IndexVec::from_fn(entry.len(), |b| {
        if needed[b] {
            term_fact_indices(&entry[b], &local[b])
        } else {
            Vec::new()
        }
    })
}

/// Collects `(src_block, param, arg)` edges targeting tracked non-entry block parameters and
/// reports whether any non-entry block has parameters.
pub(super) fn collect_param_edges(
    func: &Func,
    doms: &Dominators,
    widths: &IndexVec<ValueId, Option<u32>>,
) -> (Vec<(RBlockId, ValueId, ValueId)>, bool) {
    let mut param_edges: Vec<(RBlockId, ValueId, ValueId)> = Vec::new();
    let mut has_non_entry_param = false;
    if func.blocks.len() > 1 {
        for &block in &doms.rpo {
            if block.0 != 0 && !func.blocks[block].params.is_empty() {
                has_non_entry_param = true;
            }
            for (target, args) in func.blocks[block].term.edges() {
                if target.0 == 0 {
                    continue;
                }
                let params = &func.blocks[target].params;
                for (&arg, &param) in args.iter().zip(params.iter()) {
                    if widths[param].is_some() {
                        param_edges.push((block, param, arg));
                    }
                }
            }
        }
    }
    (param_edges, has_non_entry_param)
}

/// Decodes a masked shift count when `r` is a scalar constant.
pub(super) fn const_shift_amount(
    func: &Func,
    unsigned: &Analysis,
    r: ValueId,
    bits: u32,
) -> Option<u32> {
    let OpKind::Const(ConstTree::Scalar {
        bits: shift_raw,
        width,
    }) = unsigned.def_kind(func, unsigned.canon(r))?
    else {
        return None;
    };
    Some((mask(*shift_raw, width.bytes()) as u32) & (bits - 1))
}

/// Static domain abstraction unifying unsigned ([`Iv`]/`u128`) and signed ([`SIv`]/`i128`)
/// interval lookup, disequality refinement, affine peeling, and comparison folding.
pub(super) trait IntDomain: Copy {
    type Scalar: Ord + Copy + Eq;
    type Interval: Copy + Eq;

    const IS_SIGNED: bool;

    fn lo(iv: Self::Interval) -> Self::Scalar;
    fn hi(iv: Self::Interval) -> Self::Scalar;
    fn try_new(lo: Self::Scalar, hi: Self::Scalar) -> Option<Self::Interval>;
    fn decode_scalar(raw: u128, bytes: u8, bits: u32) -> Self::Scalar;
    fn encode_const_fold_bits(s: Self::Scalar, bits: u32) -> u128;
    fn exclude_endpoint(iv: Self::Interval, c: Self::Scalar) -> (Self::Interval, bool);
    fn clamp_hi_rel(iv: Self::Interval, rel: Rel, bound_hi: Self::Scalar) -> Self::Interval;
    fn raise_lo_rel(iv: Self::Interval, rel: Rel, bound_lo: Self::Scalar) -> Self::Interval;
    fn checked_peel_add(iv: Self::Interval, k: Self::Scalar, bits: u32) -> Option<i128>;
    fn checked_peel_sub(iv: Self::Interval, k: Self::Scalar, bits: u32) -> Option<i128>;
    fn point_from_diff(diff: i128, bits: u32) -> Option<Self::Interval>;
}

/// Zero-sized marker implementing [`IntDomain`] for unsigned intervals (`Iv` / `u128`).
#[derive(Clone, Copy)]
pub(super) struct UnsignedDomain;

impl IntDomain for UnsignedDomain {
    type Scalar = u128;
    type Interval = Iv;

    const IS_SIGNED: bool = false;

    #[inline]
    fn lo(iv: Iv) -> u128 {
        iv.lo()
    }

    #[inline]
    fn hi(iv: Iv) -> u128 {
        iv.hi()
    }

    #[inline]
    fn try_new(lo: u128, hi: u128) -> Option<Iv> {
        Iv::try_new(lo, hi)
    }

    #[inline]
    fn decode_scalar(raw: u128, bytes: u8, bits: u32) -> u128 {
        mask(raw, bytes).min(width_max(bits))
    }

    #[inline]
    fn encode_const_fold_bits(s: u128, _bits: u32) -> u128 {
        s
    }

    #[inline]
    fn exclude_endpoint(iv: Iv, c: u128) -> (Iv, bool) {
        iv.exclude_endpoint(c)
    }

    #[inline]
    fn clamp_hi_rel(iv: Iv, rel: Rel, bound_hi: u128) -> Iv {
        match rel {
            Rel::Le => iv.clamp_hi(bound_hi),
            Rel::Lt => match bound_hi.checked_sub(1) {
                Some(cap) => iv.clamp_hi(cap),
                None => iv,
            },
        }
    }

    #[inline]
    fn raise_lo_rel(iv: Iv, rel: Rel, bound_lo: u128) -> Iv {
        let floor = match rel {
            Rel::Le => Some(bound_lo),
            Rel::Lt => bound_lo.checked_add(1),
        };
        match floor {
            Some(f) => iv.raise_lo(f),
            None => iv,
        }
    }

    #[inline]
    fn checked_peel_add(iv: Iv, k: u128, bits: u32) -> Option<i128> {
        let sum = iv.hi().checked_add(k)?;
        if sum > width_max(bits) {
            return None;
        }
        i128::try_from(k).ok()
    }

    #[inline]
    fn checked_peel_sub(iv: Iv, k: u128, _bits: u32) -> Option<i128> {
        if iv.lo() < k {
            return None;
        }
        i128::try_from(k).ok()
    }

    #[inline]
    fn point_from_diff(diff: i128, bits: u32) -> Option<Iv> {
        let u = u128::try_from(diff).ok()?;
        (u <= width_max(bits)).then_some(Iv::point(u))
    }
}

/// Zero-sized marker implementing [`IntDomain`] for signed intervals (`SIv` / `i128`).
#[derive(Clone, Copy)]
pub(super) struct SignedDomain;

impl IntDomain for SignedDomain {
    type Scalar = i128;
    type Interval = SIv;

    const IS_SIGNED: bool = true;

    #[inline]
    fn lo(iv: SIv) -> i128 {
        iv.lo()
    }

    #[inline]
    fn hi(iv: SIv) -> i128 {
        iv.hi()
    }

    #[inline]
    fn try_new(lo: i128, hi: i128) -> Option<SIv> {
        SIv::try_new(lo, hi)
    }

    #[inline]
    fn decode_scalar(raw: u128, bytes: u8, bits: u32) -> i128 {
        sign_extend(mask_bits(mask(raw, bytes), bits), bits)
    }

    #[inline]
    fn encode_const_fold_bits(s: i128, bits: u32) -> u128 {
        mask_bits(s as u128, bits)
    }

    #[inline]
    fn exclude_endpoint(iv: SIv, c: i128) -> (SIv, bool) {
        iv.exclude_endpoint(c)
    }

    #[inline]
    fn clamp_hi_rel(iv: SIv, rel: Rel, bound_hi: i128) -> SIv {
        let cap = match rel {
            Rel::Le => Some(bound_hi),
            Rel::Lt => bound_hi.checked_sub(1),
        };
        match cap {
            Some(c) => iv.clamp_hi(c),
            None => iv,
        }
    }

    #[inline]
    fn raise_lo_rel(iv: SIv, rel: Rel, bound_lo: i128) -> SIv {
        let floor = match rel {
            Rel::Le => Some(bound_lo),
            Rel::Lt => bound_lo.checked_add(1),
        };
        match floor {
            Some(f) => iv.raise_lo(f),
            None => iv,
        }
    }

    #[inline]
    fn checked_peel_add(iv: SIv, k: i128, bits: u32) -> Option<i128> {
        let (smin, smax) = signed_bounds(bits);
        let lo = iv.lo().checked_add(k)?;
        let hi = iv.hi().checked_add(k)?;
        (lo >= smin && hi <= smax).then_some(k)
    }

    #[inline]
    fn checked_peel_sub(iv: SIv, k: i128, bits: u32) -> Option<i128> {
        let (smin, smax) = signed_bounds(bits);
        let lo = iv.lo().checked_sub(k)?;
        let hi = iv.hi().checked_sub(k)?;
        (lo >= smin && hi <= smax).then_some(k)
    }

    #[inline]
    fn point_from_diff(diff: i128, bits: u32) -> Option<SIv> {
        let (smin, smax) = signed_bounds(bits);
        (diff >= smin && diff <= smax).then_some(SIv::point(diff))
    }
}

/// Dominance-safe interval lookup combining `v` with `canon(v)` only when `canon(v)` dominates
/// `block`.
pub(super) fn interval_at_dom<D: IntDomain>(
    intervals: &IndexVec<ValueId, Option<D::Interval>>,
    unsigned: &Analysis,
    v: ValueId,
    block: RBlockId,
) -> Option<D::Interval> {
    let c = unsigned.canon(v);
    if c != v && unsigned.doms.dominates(unsigned.def_blocks[c], block) {
        match (intervals[v], intervals[c]) {
            (Some(a), Some(b)) => {
                D::try_new(D::lo(a).max(D::lo(b)), D::hi(a).min(D::hi(b))).or(Some(b))
            }
            (a, b) => b.or(a),
        }
    } else {
        intervals[v]
    }
}

/// Short 4-round fixpoint excluding `v != c` endpoints from `iv`.
pub(super) fn exclude_ne_endpoints<D: IntDomain>(
    mut iv: D::Interval,
    canon_v: ValueId,
    ne_facts: &[NeFactEntry<D::Scalar>],
    ne_indices: &[usize],
    unsigned: &Analysis,
) -> D::Interval {
    for _ in 0..4 {
        let mut tightened = false;
        for &ni in ne_indices {
            let nf = &ne_facts[ni];
            if unsigned.canon(nf.v) != canon_v {
                continue;
            }
            let (next_iv, did_tighten) = D::exclude_endpoint(iv, nf.c);
            iv = next_iv;
            tightened |= did_tighten;
        }
        if !tightened {
            break;
        }
    }
    iv
}

/// Dominance-safe affine offset peeling shared across unsigned and signed domains: peels `Copy`,
/// `Move`, same-signedness/same-width `IntToInt`, and provably non-wrapping `+ k` / `- k` steps.
pub(super) fn peel_affine_under<D: IntDomain>(
    func: &Func,
    table: &TypeTable,
    unsigned: &Analysis,
    block: RBlockId,
    v: ValueId,
    interval_of: impl Fn(ValueId) -> Option<D::Interval>,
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
                (Some((sa, fb)), Some((sb, tb))) if sa == D::IS_SIGNED && sb == D::IS_SIGNED && fb == tb
            ) =>
            {
                at = *src;
            }
            OpKind::Binary { op, l, r, ty } => {
                let Some((signed, bits)) = table.int_info(*ty) else {
                    break;
                };
                if signed != D::IS_SIGNED {
                    break;
                }
                let point_of = |side: ValueId| -> Option<D::Scalar> {
                    if let Some(OpKind::Const(ConstTree::Scalar { bits: raw, width })) =
                        unsigned.def_kind(func, unsigned.canon(side))
                    {
                        return Some(D::decode_scalar(*raw, width.bytes(), bits));
                    }
                    interval_of(side).and_then(|iv| {
                        let lo = D::lo(iv);
                        (lo == D::hi(iv)).then_some(lo)
                    })
                };
                match op {
                    BinaryOp::Add | BinaryOp::AddUnchecked => {
                        let (base, k) = match (point_of(*l), point_of(*r)) {
                            (None, Some(k)) => (*l, k),
                            (Some(k), None) => (*r, k),
                            _ => break,
                        };
                        let Some(iv) = interval_of(base) else {
                            break;
                        };
                        let Some(k_i) = D::checked_peel_add(iv, k, bits) else {
                            break;
                        };
                        let Some(total) = offset.checked_add(k_i) else {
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
                        let Some(iv) = interval_of(*l) else {
                            break;
                        };
                        let Some(k_i) = D::checked_peel_sub(iv, k, bits) else {
                            break;
                        };
                        let Some(total) = offset.checked_sub(k_i) else {
                            break;
                        };
                        offset = total;
                        at = *l;
                    }
                    _ => break,
                }
            }
            OpKind::Field {
                base,
                variant: None,
                field: 0,
            } => {
                let Some(OpKind::Binary { op, l, r, ty }) =
                    unsigned.def_kind(func, unsigned.canon(*base))
                else {
                    break;
                };
                let Some((signed, bits)) = table.int_info(*ty) else {
                    break;
                };
                if signed != D::IS_SIGNED {
                    break;
                }
                let point_of = |side: ValueId| -> Option<D::Scalar> {
                    if let Some(OpKind::Const(ConstTree::Scalar { bits: raw, width })) =
                        unsigned.def_kind(func, unsigned.canon(side))
                    {
                        return Some(D::decode_scalar(*raw, width.bytes(), bits));
                    }
                    interval_of(side).and_then(|iv| {
                        let lo = D::lo(iv);
                        (lo == D::hi(iv)).then_some(lo)
                    })
                };
                match op {
                    BinaryOp::AddWithOverflow => {
                        let (base_v, k) = match (point_of(*l), point_of(*r)) {
                            (None, Some(k)) => (*l, k),
                            (Some(k), None) => (*r, k),
                            _ => break,
                        };
                        let Some(iv) = interval_of(base_v) else {
                            break;
                        };
                        let Some(k_i) = D::checked_peel_add(iv, k, bits) else {
                            break;
                        };
                        let Some(total) = offset.checked_add(k_i) else {
                            break;
                        };
                        offset = total;
                        at = base_v;
                    }
                    BinaryOp::SubWithOverflow => {
                        let Some(k) = point_of(*r) else { break };
                        if point_of(*l).is_some() {
                            break;
                        }
                        let Some(iv) = interval_of(*l) else {
                            break;
                        };
                        let Some(k_i) = D::checked_peel_sub(iv, k, bits) else {
                            break;
                        };
                        let Some(total) = offset.checked_sub(k_i) else {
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

/// Bundles a comparison op and its typed operands for evaluation.
#[derive(Clone, Copy)]
pub(super) struct CmpQuery {
    pub(super) op: CmpOp,
    pub(super) l: ValueId,
    pub(super) r: ValueId,
    pub(super) ty: TypeId,
    pub(super) bits: u32,
}

/// Two peeled affine values `(a + a_off)` and `(b + b_off)` for relational fact queries.
#[derive(Clone, Copy)]
pub(super) struct PeeledPair {
    pub(super) a: ValueId,
    pub(super) a_off: i128,
    pub(super) b: ValueId,
    pub(super) b_off: i128,
}

/// Shared domain tables and active facts for comparison evaluation.
pub(super) struct DomainEnv<'a, D: IntDomain, F: OrderFactView<D::Scalar>> {
    pub(super) unsigned: &'a Analysis,
    pub(super) facts: &'a [F],
    pub(super) ne_facts: &'a [NeFactEntry<D::Scalar>],
    pub(super) widths: &'a IndexVec<ValueId, Option<u32>>,
    pub(super) active: ActiveFacts<'a>,
}

/// Shared relational-fact comparison evaluator for `(a + a_off) cmp_op (b + b_off)`.
pub(super) fn eval_relational_fact_cmp<D: IntDomain, F: OrderFactView<D::Scalar>>(
    env: &DomainEnv<'_, D, F>,
    cmp_op: CmpOp,
    bits: u32,
    pair: PeeledPair,
) -> Option<bool> {
    let mut rels = PairRelations::default();
    for &fi in env.active.facts {
        let fact = &env.facts[fi];
        let (Bound::Value(vx), Bound::Value(vy)) = (fact.x(), fact.y()) else {
            continue;
        };
        if env.widths[vx] != Some(bits) || env.widths[vy] != Some(bits) {
            continue;
        }
        let cx = env.unsigned.canon(vx);
        let cy = env.unsigned.canon(vy);
        if cx == pair.a && cy == pair.b {
            rels.ab.record(fact.rel());
        } else if cx == pair.b && cy == pair.a {
            rels.ba.record(fact.rel());
        }
    }
    eval_relational_delta(cmp_op, pair.a_off, pair.b_off, rels)
}

/// Operand intervals (both unrefined for `ConstFold` witnesses and refined for interval decision)
/// passed into [`eval_domain_comparison`].
#[derive(Clone, Copy)]
pub(super) struct CmpIntervals<I: Copy> {
    pub(super) orig_l: I,
    pub(super) orig_r: I,
    pub(super) l: I,
    pub(super) r: I,
}

/// Shared domain comparison decision pipeline:
/// 1. Direct interval separation (emitting [`ClosedWitness::ConstFold`] when both original
///    intervals are singletons).
/// 2. Disequality fact `v != c` against a singleton interval.
/// 3. Same-base peeled affine offset comparison.
/// 4. Optional domain-specific extra check (e.g. unsigned non-wrapping `(base +/- delta) op base`).
/// 5. Dominating relational fact implication on raw and peeled pairs.
pub(super) fn eval_domain_comparison<D: IntDomain, F: OrderFactView<D::Scalar>>(
    env: &DomainEnv<'_, D, F>,
    cmp: CmpQuery,
    ivs: CmpIntervals<D::Interval>,
    peel: impl Fn(ValueId) -> (ValueId, i128),
    extra_check: impl FnOnce() -> Option<bool>,
) -> Option<(bool, Option<ClosedWitness>)> {
    if let Some(result) = eval_interval_cmp(
        cmp.op,
        (D::lo(ivs.l), D::hi(ivs.l)),
        (D::lo(ivs.r), D::hi(ivs.r)),
    ) {
        let witness =
            if D::lo(ivs.orig_l) == D::hi(ivs.orig_l) && D::lo(ivs.orig_r) == D::hi(ivs.orig_r) {
                IntBytes::from_bits(cmp.bits).map(|bytes| ClosedWitness::ConstFold {
                    op: cmp.op,
                    ty: cmp.ty,
                    l: ScalarBits {
                        bits: D::encode_const_fold_bits(D::lo(ivs.orig_l), cmp.bits),
                        bytes,
                    },
                    r: ScalarBits {
                        bits: D::encode_const_fold_bits(D::lo(ivs.orig_r), cmp.bits),
                        bytes,
                    },
                    result,
                })
            } else {
                None
            };
        return Some((result, witness));
    }

    if matches!(cmp.op, CmpOp::Eq | CmpOp::Ne) {
        let check_ne = |var: ValueId, pt: D::Scalar| {
            let vc = env.unsigned.canon(var);
            env.active
                .ne_facts
                .iter()
                .any(|&ni| env.unsigned.canon(env.ne_facts[ni].v) == vc && env.ne_facts[ni].c == pt)
        };
        let proven_ne = (D::lo(ivs.r) == D::hi(ivs.r) && check_ne(cmp.l, D::lo(ivs.r)))
            || (D::lo(ivs.l) == D::hi(ivs.l) && check_ne(cmp.r, D::lo(ivs.l)));
        if proven_ne {
            return Some((cmp.op == CmpOp::Ne, None));
        }
    }

    let (l_base, l_off) = peel(cmp.l);
    let (r_base, r_off) = peel(cmp.r);
    if l_base == r_base {
        return Some((eval_cmp_ord(cmp.op, l_off.cmp(&r_off)), None));
    }

    if let Some(res) = extra_check() {
        return Some((res, None));
    }

    let lc = env.unsigned.canon(cmp.l);
    let rc = env.unsigned.canon(cmp.r);
    if lc != rc {
        if let Some(res) = eval_relational_fact_cmp(
            env,
            cmp.op,
            cmp.bits,
            PeeledPair {
                a: lc,
                a_off: 0,
                b: rc,
                b_off: 0,
            },
        ) {
            return Some((res, None));
        }
    }
    if (l_base, l_off) != (lc, 0) || (r_base, r_off) != (rc, 0) {
        if let Some(res) = eval_relational_fact_cmp(
            env,
            cmp.op,
            cmp.bits,
            PeeledPair {
                a: l_base,
                a_off: l_off,
                b: r_base,
                b_off: r_off,
            },
        ) {
            return Some((res, None));
        }
    }

    None
}

/// Strongest known order bound (`None` < `Le` < `Lt`) in one direction.
#[derive(Clone, Copy, Default, Eq, PartialEq)]
enum RelBound {
    #[default]
    None,
    Le,
    Lt,
}

impl RelBound {
    fn record(&mut self, rel: Rel) {
        match rel {
            Rel::Lt => *self = Self::Lt,
            Rel::Le if *self == Self::None => *self = Self::Le,
            Rel::Le => {}
        }
    }
}

/// Strongest known dominating order relations in both directions between two values `(a, b)`.
#[derive(Clone, Copy, Default)]
struct PairRelations {
    ab: RelBound,
    ba: RelBound,
}

/// Decides `(a + a_off) cmp_op (b + b_off)` over non-wrapping integers from active relational
/// facts between `a` and `b`. Returns `None` on contradictory (unreachable) fact sets.
fn eval_relational_delta(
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
