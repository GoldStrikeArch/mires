//! Slice-view forwarding and dominator-tree pure-op sinking for `partial_escape`.
//!
//! 1. [`forward_slice_views`]: forwards `PtrMetadata`, `ConstantIndex(0)`, constant-stride tail
//!    `Subslice`, and small fixed `[u8; N]` (`1..=8`) `Deref` loads through locally constructed
//!    immutable `SliceView` chains back to their underlying `&[T]` / `&[u8]` slice.
//! 2. [`sink_pure_ops`]: sinks strictly pure, non-throwing, memory-independent ops (`SliceView`,
//!    pure pointer/slice `BorrowView`/`RawView`, pure `Cast`/`Unary`/`Binary`, `SoaVec::SliceGetUnchecked`)
//!    and memory-write-free read-only ops (`NativeVec`/`SoaVec` views & queries, read-only `Field`)
//!    down the dominator tree to the LCA of their uses (clamped outside any natural loop not
//!    containing the defining block and guarded against intervening memory writes/irreducible
//!    re-entry), so speculative `split_at` / `split_first` / `Vec::as_slice` views move out of
//!    hot fast paths into cold branches.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use mires_jir_ssa::bitset::BitSet;
use mires_object::index_vec::IndexVec;

use crate::analysis::graph::natural_loops;
use crate::jir::interns::{Interns, StrId};
use crate::jir::origin::{CallerLocation, OriginId};
use crate::jir::repr::{
    Carrier, CellDef, CellId, Func, FuncBuilder, FuncMut, NativeVecAction, Op, OpKind, Proj,
    RBlockId, RCallee, RTerm, Root, SoaVecAction, ValueId,
};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, DropGlue, StandardOperation, TypeId, UnaryOp,
};
use crate::jir::types::{
    AdtKind, AllocatorIdentity, EnumRepr, FieldIdx, FieldKey, IntWidth, JsShape, NominalAbi,
    PinnedBoundary, PointerForm, RepresentationCandidate, SpecializedEnumRepr, TypeKind, TypeTable,
    TypeWalk, VariantIdx,
};

use super::super::cfg::{mask, sign_extend, Cfg, DefUse};
use super::super::slice_forward::{
    propagate_slice_views, slice_pointee_elem, slice_view_parts, SliceViewPropagation,
};
use super::{peeled_desc, substitute_dense, CellProjStep, PeaPresence};
use crate::fast_hash::LookupMap;

/// Whether slice-view forwarding is running before or after PEA scalarization.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum SliceForwardPhase {
    PrePea,
    PostPea,
}

/// Per-function cache for `TypeTable` descriptor lookups (`find_unsigned_int_ty` and
/// `find_ref_ty`) so repeated queries avoid re-scanning the entire descriptor table.
#[derive(Default)]
struct TypeLookupCache {
    unsigned_int: LookupMap<u32, Option<TypeId>>,
    refs: LookupMap<(TypeId, bool), Option<TypeId>>,
    /// Lazily populated index of all non-transparent `TypeKind::Reference` descriptors once
    /// multiple distinct reference queries miss, preserving first-match `.find()` order.
    ref_index: Option<LookupMap<(TypeId, bool), TypeId>>,
}

impl TypeLookupCache {
    fn find_unsigned_int_ty(&mut self, table: &TypeTable, bits: u32) -> Option<TypeId> {
        *self.unsigned_int.entry(bits).or_insert_with(|| {
            table
                .iter()
                .find(|d| {
                    d.js.transparent.is_none()
                        && matches!(
                            d.kind,
                            TypeKind::Integer { signed: false, width } if width.bits() == bits
                        )
                })
                .map(|d| d.id)
        })
    }

    fn find_ref_ty(&mut self, table: &TypeTable, pointee: TypeId, mutable: bool) -> Option<TypeId> {
        let key = (pointee, mutable);
        if let Some(&cached) = self.refs.get(&key) {
            return cached;
        }
        if let Some(ref idx) = self.ref_index {
            return idx.get(&key).copied();
        }
        if self.refs.len() >= 2 {
            let mut idx = LookupMap::new();
            for d in table.iter() {
                if d.js.transparent.is_none() {
                    if let TypeKind::Reference {
                        pointee: p,
                        mutable: m,
                    } = d.kind
                    {
                        idx.entry((p, m)).or_insert(d.id);
                    }
                }
            }
            let res = idx.get(&key).copied();
            self.ref_index = Some(idx);
            return res;
        }
        let found = table
            .iter()
            .find(|d| {
                d.js.transparent.is_none()
                    && matches!(
                        d.kind,
                        TypeKind::Reference {
                            pointee: p,
                            mutable: m,
                        } if p == pointee && m == mutable
                    )
            })
            .map(|d| d.id);
        self.refs.insert(key, found);
        found
    }
}

/// Lazily computed [`DefUse`] cache shared across [`super::run_with_options_tracked`] sub-passes
/// and invalidated strictly whenever any sub-pass mutates `func`.
pub(super) struct DefUseCache {
    du: Option<DefUse>,
    #[cfg(test)]
    builds: usize,
}

impl DefUseCache {
    pub(super) fn new() -> Self {
        Self {
            du: None,
            #[cfg(test)]
            builds: 0,
        }
    }

    pub(super) fn get(&mut self, func: &Func) -> &DefUse {
        if self.du.is_none() {
            self.du = Some(DefUse::of(func));
            #[cfg(test)]
            {
                self.builds += 1;
            }
        }
        self.du.as_ref().expect("DefUse populated")
    }

    pub(super) fn invalidate(&mut self) {
        self.du = None;
    }

    #[cfg(test)]
    pub(super) fn build_count(&self) -> usize {
        self.builds
    }
}

struct OpAndTermUses {
    op_uses: IndexVec<ValueId, Vec<(RBlockId, usize)>>,
    term_used: BitSet<ValueId>,
}

/// Builds deduplicated per-value op use sites and a terminator-use mask in one pass.
fn build_op_and_term_uses(func: &Func) -> OpAndTermUses {
    let mut op_uses: IndexVec<ValueId, Vec<(RBlockId, usize)>> =
        IndexVec::from_elem(Vec::new(), func.values.len());
    let mut term_used: BitSet<ValueId> = BitSet::with_capacity(func.values.len());
    for (bb, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.all_ops().enumerate() {
            op.kind.for_each_use(|v| {
                let list = &mut op_uses[v];
                if list.last().copied() != Some((bb, oi)) {
                    list.push((bb, oi));
                }
            });
        }
        block.term.for_each_use(|v| {
            term_used.insert(v);
        });
    }
    OpAndTermUses { op_uses, term_used }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SliceOffset {
    Zero,
    Dynamic {
        value: ValueId,
        known_const: Option<u64>,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SliceOrigin {
    /// Underlying immutable `&[T]` slice or `&[T; N]` array reference value.
    src_slice: ValueId,
    /// Element type `T`.
    elem_ty: TypeId,
    /// Static element count `Some(N)` when `src_slice` is `&[T; N]`, or `None` for `&[T]`.
    static_len: Option<u64>,
    /// Offset from the start of `src_slice`, in elements.
    offset: SliceOffset,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SliceViewInfo {
    /// Length value passed to `SliceView`.
    len: ValueId,
    /// Underlying immutable `&[T]` / `&[T; N]` origin if traceable.
    origin: Option<SliceOrigin>,
}

fn slice_ref_elem(table: &TypeTable, ty: TypeId) -> Option<(TypeId, bool, Option<u64>)> {
    let peeled = table.peeled(ty);
    let TypeKind::Reference { pointee, mutable } = table.get(peeled)?.kind else {
        return None;
    };
    match table.get(table.peeled(pointee))?.kind {
        TypeKind::Slice(elem) => Some((elem, mutable, None)),
        TypeKind::Array { element, length } => Some((element, mutable, Some(length))),
        _ => None,
    }
}

fn ptr_elem_matches(table: &TypeTable, ptr_ty: TypeId, elem_ty: TypeId) -> bool {
    let Some(pointee) = table.pointee(ptr_ty) else {
        return false;
    };
    let peeled = table.peeled(pointee);
    if peeled == table.peeled(elem_ty) {
        return true;
    }
    matches!(
        table.get(peeled).map(|d| &d.kind),
        Some(TypeKind::Slice(e)) if table.peeled(*e) == table.peeled(elem_ty)
    )
}

fn const_nonneg_u64_of(func: &Func, table: &TypeTable, du: &DefUse, v: ValueId) -> Option<u64> {
    if func
        .values
        .get(v)
        .is_none_or(|d| d.carrier != Carrier::Baseline)
    {
        return None;
    }
    let v = du.peel_copy_move(func, v);
    if func
        .values
        .get(v)
        .is_none_or(|d| d.carrier != Carrier::Baseline)
    {
        return None;
    }
    let OpKind::Const(ConstTree::Scalar {
        bits,
        width: scalar_w,
    }) = du.def_kind(func, v)?
    else {
        return None;
    };
    let (signed, width) = table.int_info(func.values[v].ty)?;
    if width > 64 {
        return None;
    }
    let masked = mask(*bits, scalar_w.bytes());
    if signed {
        u64::try_from(sign_extend(masked, width)).ok()
    } else {
        u64::try_from(masked).ok()
    }
}

fn const_u64_of(func: &Func, table: &TypeTable, du: &DefUse, v: ValueId) -> Option<u64> {
    if func
        .values
        .get(v)
        .is_none_or(|d| d.carrier != Carrier::Baseline)
    {
        return None;
    }
    let v = du.peel_copy_move(func, v);
    if func
        .values
        .get(v)
        .is_none_or(|d| d.carrier != Carrier::Baseline)
    {
        return None;
    }
    let OpKind::Const(ConstTree::Scalar {
        bits,
        width: scalar_w,
    }) = du.def_kind(func, v)?
    else {
        return None;
    };
    let (signed, width) = table.int_info(func.values[v].ty)?;
    if signed || width > 64 {
        return None;
    }
    u64::try_from(mask(*bits, scalar_w.bytes())).ok()
}

/// Checks whether `v` (tracing backward through `Copy`/`Move` hops to an `OpKind::Aggregate`)
/// and all transitive `Move` aliases of every value on that chain have only non-mutating uses
/// (plus an optional single `allowed_op`, such as the `StoreThrough` currently being lowered).
fn unmutated_aggregate_chain(
    func: &Func,
    du: &DefUse,
    uses: &OpAndTermUses,
    start: ValueId,
    allowed_op: Option<(RBlockId, usize)>,
) -> Option<ValueId> {
    let mut chain: Vec<ValueId> = Vec::with_capacity(4);
    let mut cur = start;
    let agg_val = loop {
        if chain.len() >= 16 || chain.contains(&cur) {
            return None;
        }
        chain.push(cur);
        match du.def_kind(func, cur)? {
            OpKind::Copy(prev) | OpKind::Move(prev) => cur = *prev,
            OpKind::Aggregate { .. } => break cur,
            _ => return None,
        }
    };

    let mut visited: Vec<ValueId> = Vec::with_capacity(chain.len() * 2);
    let mut queue: std::collections::VecDeque<ValueId> =
        std::collections::VecDeque::with_capacity(chain.len() * 2);
    for v in chain {
        if !visited.contains(&v) {
            visited.push(v);
            queue.push_back(v);
        }
    }
    while let Some(w) = queue.pop_front() {
        if func.values.get(w).is_none() || uses.term_used.contains(w) {
            return None;
        }
        for &(u_bb, u_oi) in &uses.op_uses[w] {
            if allowed_op == Some((u_bb, u_oi)) {
                continue;
            }
            let u_op = func.blocks[u_bb].op(u_oi)?;
            match &u_op.kind {
                OpKind::Copy(_)
                | OpKind::Discriminant(_)
                | OpKind::VtableEq { .. }
                | OpKind::Field { .. }
                | OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => {}
                OpKind::Move(_) => {
                    let m_res = u_op.result?;
                    if !visited.contains(&m_res) {
                        if visited.len() >= 64 {
                            return None;
                        }
                        visited.push(m_res);
                        queue.push_back(m_res);
                    }
                }
                _ => return None,
            }
        }
    }
    Some(agg_val)
}

fn peel_trivial_alias(func: &Func, du: &DefUse, mut v: ValueId) -> ValueId {
    for _ in 0..12 {
        match du.def_kind(func, v) {
            Some(OpKind::Copy(x) | OpKind::Move(x)) => v = *x,
            Some(OpKind::Field {
                base,
                variant,
                field,
            }) => {
                // Only look through `Field(Aggregate)` when the aggregate chain cannot be mutated
                // in place; otherwise a later `SetField` or `&mut` borrow invalidates the initial
                // field value.
                let uses = build_op_and_term_uses(func);
                if let Some(peeled_base) = unmutated_aggregate_chain(func, du, &uses, *base, None) {
                    if let Some(OpKind::Aggregate {
                        variant: agg_v,
                        fields,
                        ..
                    }) = du.def_kind(func, peeled_base)
                    {
                        if variant.unwrap_or(0) == *agg_v {
                            if let Some(&fv) = fields.get(*field as usize) {
                                v = fv;
                                continue;
                            }
                        }
                    }
                }
                break;
            }
            Some(OpKind::BorrowView {
                root: Root::Value(x),
                path,
                mutable: false,
            }) if path.as_slice() == [Proj::Deref]
                && func.values.get(*x).map(|d| d.ty) == func.values.get(v).map(|d| d.ty) =>
            {
                v = *x;
            }
            _ => break,
        }
    }
    v
}

/// Fast O(Ops) pre-check without building [`Cfg`] or [`DefUse`]: returns `true` iff at least one
/// `OpKind::Field` peels through `<= 8` `OpKind::Move`s to an `OpKind::Aggregate`.
pub(super) fn has_potential_agg_field(func: &Func) -> bool {
    #[derive(Clone, Copy)]
    enum DefTag {
        None,
        Agg,
        Move(ValueId),
    }

    let mut def_tag: IndexVec<ValueId, DefTag> =
        IndexVec::from_elem(DefTag::None, func.values.len());
    let mut has_field = false;
    let mut has_agg = false;
    for block in &func.blocks {
        for op in block.all_ops() {
            match op.kind {
                OpKind::Aggregate { .. } => {
                    has_agg = true;
                    if let Some(res) = op.result {
                        def_tag[res] = DefTag::Agg;
                    }
                }
                OpKind::Move(src) => {
                    if let Some(res) = op.result {
                        def_tag[res] = DefTag::Move(src);
                    }
                }
                OpKind::Field { .. } => {
                    has_field = true;
                }
                _ => {}
            }
        }
    }
    if !has_field || !has_agg {
        return false;
    }
    for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::Field { base, .. } = op.kind {
                let mut cur = base;
                for _ in 0..8 {
                    match def_tag[cur] {
                        DefTag::Agg => return true,
                        DefTag::Move(src) => cur = src,
                        DefTag::None => break,
                    }
                }
                if matches!(def_tag[cur], DefTag::Agg) {
                    return true;
                }
            }
        }
    }
    false
}

/// Fast pre-check: whether at least one live `Field` op peels through `Move` to an `Aggregate` of
/// matching variant, avoiding full-function taint maps when no candidate exists.
fn has_candidate_agg_field(func: &Func, cfg: &Cfg, du: &DefUse) -> bool {
    for &bb in &cfg.doms.rpo {
        for op in func.blocks[bb].all_ops() {
            let (
                Some(res),
                OpKind::Field {
                    base,
                    variant,
                    field,
                },
            ) = (op.result, &op.kind)
            else {
                continue;
            };
            if du.use_count(res) == 0 {
                continue;
            }
            let mut cur = *base;
            for _ in 0..8 {
                match du.def_kind(func, cur) {
                    Some(OpKind::Move(src)) => cur = *src,
                    _ => break,
                }
            }
            if let Some(OpKind::Aggregate {
                variant: agg_v,
                fields,
                ..
            }) = du.def_kind(func, cur)
            {
                if variant.unwrap_or(0) == *agg_v && fields.get(*field as usize).is_some() {
                    return true;
                }
            }
        }
    }
    false
}

/// Replaces uses of `res = Field(agg, v, i)` directly with `fields[i]` whenever `agg` traces
/// through `Move` to an unmutated `OpKind::Aggregate { variant: v, fields }` and `res` itself is
/// never mutated (e.g. `NullNiche` `Option<(&[u8], &[u8])>` wrappers around `split_at` /
/// `split_first` / `split_at_checked` results that `partial_escape` skips).
///
/// Leaves the now-unused `Field` and `Aggregate` ops in place so `Func::verify` stays valid until
/// `dce` sweeps them.
fn fold_immutable_aggregate_fields(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    cfg: &Cfg,
    du_cache: &mut DefUseCache,
) -> bool {
    if du_cache.du.is_none() && !has_potential_agg_field(func) {
        return false;
    }
    let mut changed_any = false;
    for _ in 0..4 {
        let replace: Vec<(ValueId, ValueId)> = {
            let du = du_cache.get(func);
            if !has_candidate_agg_field(func, cfg, du) {
                break;
            }
            // Compute values whose storage can be mutated or observed through any reference/call/
            // escaping container (including backwards through `Aggregate`, `Move`, and `Field`).
            let mut tainted: BitSet<ValueId> = BitSet::with_capacity(func.values.len());
            let mut worklist: Vec<ValueId> = Vec::new();
            let mark_tainted =
                |v: ValueId, tainted: &mut BitSet<ValueId>, worklist: &mut Vec<ValueId>| {
                    if func.values.get(v).is_some() && tainted.insert(v) {
                        worklist.push(v);
                    }
                };

            for block in &func.blocks {
                for op in block.all_ops() {
                    match &op.kind {
                        OpKind::Field { .. }
                        | OpKind::Discriminant(_)
                        | OpKind::Move(_)
                        | OpKind::Aggregate { .. } => {}
                        OpKind::Drop {
                            glue: DropGlue::None,
                            ..
                        } => {}
                        _ => {
                            op.kind
                                .for_each_use(|v| mark_tainted(v, &mut tainted, &mut worklist));
                        }
                    }
                }
                match &block.term {
                    crate::jir::repr::RTerm::Switch { scrut, .. } => {
                        mark_tainted(*scrut, &mut tainted, &mut worklist);
                    }
                    crate::jir::repr::RTerm::Return(Some(v))
                    | crate::jir::repr::RTerm::Throw(Some(v)) => {
                        mark_tainted(*v, &mut tainted, &mut worklist);
                    }
                    crate::jir::repr::RTerm::Invoke { op, .. } => {
                        op.kind
                            .for_each_use(|v| mark_tainted(v, &mut tainted, &mut worklist));
                    }
                    _ => {}
                }
                for (target, args) in block.term.edges() {
                    let target_params = &func.blocks[target].params;
                    for (pos, &arg) in args.iter().enumerate() {
                        if target_params.get(pos).is_some_and(|p| du.use_count(*p) > 0) {
                            mark_tainted(arg, &mut tainted, &mut worklist);
                        }
                    }
                }
            }
            // Also track values whose fields/storage are directly mutated (these propagate back
            // through `Field` as well as `Move`/`Aggregate`, unlike read-only `Cast`/`Call` uses of
            // an extracted slice or scalar field) and values consumed by `OpKind::Move`.
            let mut directly_mutated: BitSet<ValueId> = BitSet::with_capacity(func.values.len());
            let mut moved: BitSet<ValueId> = BitSet::with_capacity(func.values.len());
            for block in &func.blocks {
                for op in block.all_ops() {
                    if let Some(v) = op.kind.moved() {
                        if func.values.get(v).is_some() {
                            moved.insert(v);
                        }
                    }
                    match &op.kind {
                        OpKind::SetField { base: v, .. }
                        | OpKind::SetDiscriminant { base: v, .. }
                        | OpKind::BorrowView {
                            root: Root::Value(v),
                            mutable: true,
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Value(v),
                            mutable: true,
                            ..
                        } => {
                            if func.values.get(*v).is_some() {
                                directly_mutated.insert(*v);
                            }
                        }
                        OpKind::Drop {
                            root: Root::Value(v),
                            glue,
                            ..
                        } if !matches!(glue, crate::jir::semantic::DropGlue::None)
                            && func.values.get(*v).is_some() =>
                        {
                            directly_mutated.insert(*v);
                        }
                        _ => {}
                    }
                }
            }
            let mark_directly_mutated =
                |v: ValueId,
                 directly_mutated: &mut BitSet<ValueId>,
                 tainted: &mut BitSet<ValueId>,
                 worklist: &mut Vec<ValueId>| {
                    if func.values.get(v).is_some() && directly_mutated.insert(v) {
                        tainted.insert(v);
                        worklist.push(v);
                        return;
                    }
                    mark_tainted(v, tainted, worklist);
                };
            while let Some(v) = worklist.pop() {
                match du.def_kind(func, v) {
                    Some(OpKind::Move(src)) => {
                        if directly_mutated.contains(v) {
                            mark_directly_mutated(
                                *src,
                                &mut directly_mutated,
                                &mut tainted,
                                &mut worklist,
                            );
                        } else {
                            mark_tainted(*src, &mut tainted, &mut worklist);
                        }
                    }
                    Some(OpKind::Field { base: src, .. }) if directly_mutated.contains(v) => {
                        mark_directly_mutated(
                            *src,
                            &mut directly_mutated,
                            &mut tainted,
                            &mut worklist,
                        );
                    }
                    Some(OpKind::Aggregate { fields, .. }) => {
                        for &f in fields {
                            if table.needs_clone(func.values[f].ty) {
                                if directly_mutated.contains(v) {
                                    mark_directly_mutated(
                                        f,
                                        &mut directly_mutated,
                                        &mut tainted,
                                        &mut worklist,
                                    );
                                } else {
                                    mark_tainted(f, &mut tainted, &mut worklist);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }

            let mut replace: Vec<(ValueId, ValueId)> = Vec::new();
            for &bb in &cfg.doms.rpo {
                for op in func.blocks[bb].all_ops() {
                    let (
                        Some(res),
                        OpKind::Field {
                            base,
                            variant,
                            field,
                        },
                    ) = (op.result, &op.kind)
                    else {
                        continue;
                    };
                    if du.use_count(res) == 0 || moved.contains(res) {
                        continue;
                    }
                    // Walk `base` through `Move` while verifying nothing on the chain is tainted.
                    let mut cur = *base;
                    let mut ok = !tainted.contains(cur);
                    for _ in 0..8 {
                        if !ok {
                            break;
                        }
                        match du.def_kind(func, cur) {
                            Some(OpKind::Move(src)) => {
                                cur = *src;
                                if tainted.contains(cur) {
                                    ok = false;
                                }
                            }
                            _ => break,
                        }
                    }
                    if !ok {
                        continue;
                    }
                    let Some(OpKind::Aggregate {
                        variant: agg_v,
                        fields,
                        ..
                    }) = du.def_kind(func, cur)
                    else {
                        continue;
                    };
                    if variant.unwrap_or(0) != *agg_v {
                        continue;
                    }
                    let Some(&fv) = fields.get(*field as usize) else {
                        continue;
                    };
                    // Never forward into or out of a moved value: turning `Move(res)` into
                    // `Move(fv)` or adding uses of an already-moved `fv` can introduce
                    // `UseAfterMove` on another path or sibling field read.
                    if moved.contains(fv) {
                        continue;
                    }
                    let rdef = func.values[res];
                    let fdef = func.values[fv];
                    if rdef.ty != fdef.ty || rdef.carrier != fdef.carrier {
                        continue;
                    }
                    // Only forward when `fv` is immutable/non-cloning, a pointer/slice, or `cur`
                    // itself is never aliased elsewhere (purely unpacking a fresh local wrapper).
                    let safe_ty = !table.needs_clone(fdef.ty)
                        || matches!(
                            table.get(table.peeled(fdef.ty)).map(|d| &d.kind),
                            Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
                        )
                        || !tainted.contains(fv);
                    if !safe_ty {
                        continue;
                    }
                    if du
                        .def_block(fv)
                        .is_some_and(|def_bb| cfg.doms.dominates(def_bb, bb))
                    {
                        replace.push((res, fv));
                    }
                }
            }
            replace
        };
        if replace.is_empty() {
            break;
        }
        substitute_dense(func.raw_mut(), &replace);
        du_cache.invalidate();
        changed_any = true;
    }
    changed_any
}

/// Extracts `(base_ptr, offset)` from a pointer-offset op (`BinaryOp::Offset` or
/// `OpKind::Intrinsic { name: "offset" | "arith_offset" }`).
fn extract_ptr_offset_args(op: &OpKind, interns: Option<&Interns>) -> Option<(ValueId, ValueId)> {
    match op {
        OpKind::Binary {
            op: BinaryOp::Offset,
            l,
            r,
            ..
        } => Some((*l, *r)),
        OpKind::Intrinsic { name, args, .. }
            if args.len() == 2
                && interns
                    .is_some_and(|i| matches!(i.str(*name), Some("offset" | "arith_offset"))) =>
        {
            Some((args[0], args[1]))
        }
        _ => None,
    }
}

struct PtrOriginCtx<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    interns: Option<&'a Interns>,
    du: &'a DefUse,
    views: &'a BTreeMap<ValueId, SliceViewInfo>,
}

/// Traces a thin/slice/array element pointer back through `Cast(PtrToPtr|Subtype|PointerCoercion)`,
/// `Copy`/`Move`, `Binary(Offset)` / `Intrinsic("offset" | "arith_offset")`, and `RawView`/`BorrowView`
/// to an underlying immutable `&[T]` slice or `&[T; N]` array reference.
fn trace_ptr_origin(
    ctx: &PtrOriginCtx<'_>,
    elem_ty: TypeId,
    start: ValueId,
    depth: u8,
) -> Option<SliceOrigin> {
    let PtrOriginCtx {
        func,
        table,
        interns,
        du,
        views,
    } = *ctx;
    if depth == 0 {
        return None;
    }
    if func
        .values
        .get(start)
        .is_none_or(|d| d.carrier != Carrier::Baseline)
    {
        return None;
    }
    let as_base_slice_ref = |v: ValueId| -> Option<SliceOrigin> {
        if let Some(info) = views.get(&v) {
            if let Some(orig) = info.origin {
                if table.peeled(orig.elem_ty) == table.peeled(elem_ty) {
                    return Some(orig);
                }
            }
        }
        if func.values.get(v)?.carrier != Carrier::Baseline {
            return None;
        }
        let (s_elem, mutable, static_len) = slice_ref_elem(table, func.values[v].ty)?;
        if !mutable && table.peeled(s_elem) == table.peeled(elem_ty) {
            Some(SliceOrigin {
                src_slice: v,
                elem_ty: s_elem,
                static_len,
                offset: SliceOffset::Zero,
            })
        } else {
            None
        }
    };
    let Some(def) = du.def_kind(func, start) else {
        return as_base_slice_ref(start);
    };
    if let Some((l, r)) = extract_ptr_offset_args(def, interns) {
        if !ptr_elem_matches(table, func.values[l].ty, elem_ty) {
            return None;
        }
        let r_def = func.values.get(r)?;
        if r_def.carrier != Carrier::Baseline {
            return None;
        }
        let (signed, width) = table.int_info(r_def.ty)?;
        if width > 64 {
            return None;
        }
        let (off_val, known_const) = if !signed {
            (r, const_u64_of(func, table, du, r))
        } else if let Some(c) = const_nonneg_u64_of(func, table, du, r) {
            (r, Some(c))
        } else {
            // Allow zero-extension from a strictly narrower unsigned integer (always `>= 0`).
            let peeled_r = du.peel_copy_move(func, r);
            if let Some(OpKind::Cast {
                kind: CastKind::IntToInt,
                v: src,
                ..
            }) = du.def_kind(func, peeled_r)
            {
                let src_def = func.values.get(*src)?;
                let (src_signed, src_width) = table.int_info(src_def.ty)?;
                if !src_signed && src_width < width && src_def.carrier == Carrier::Baseline {
                    (*src, const_u64_of(func, table, du, *src))
                } else {
                    return None;
                }
            } else {
                return None;
            }
        };
        let base = trace_ptr_origin(ctx, elem_ty, l, depth - 1)?;
        if !matches!(base.offset, SliceOffset::Zero) {
            return None;
        }
        return Some(SliceOrigin {
            src_slice: base.src_slice,
            elem_ty: base.elem_ty,
            static_len: base.static_len,
            offset: SliceOffset::Dynamic {
                value: off_val,
                known_const,
            },
        });
    }
    match def {
        OpKind::Copy(x) | OpKind::Move(x) => trace_ptr_origin(ctx, elem_ty, *x, depth - 1),
        OpKind::Cast {
            kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
            v,
            ..
        } => {
            if !ptr_elem_matches(table, func.values[start].ty, elem_ty)
                && !matches!(
                    table
                        .pointee(func.values[start].ty)
                        .and_then(|p| table.get(table.peeled(p)))
                        .map(|d| &d.kind),
                    Some(TypeKind::Array { element, .. }) if table.peeled(*element) == table.peeled(elem_ty)
                )
            {
                return None;
            }
            trace_ptr_origin(ctx, elem_ty, *v, depth - 1)
        }
        OpKind::RawView {
            root: Root::Value(src),
            path,
            mutable: false,
        }
        | OpKind::BorrowView {
            root: Root::Value(src),
            path,
            mutable: false,
        } if path.as_slice() == [Proj::Deref] => {
            let src = peel_trivial_alias(func, du, *src);
            if let Some(info) = views.get(&src) {
                if let Some(orig) = info.origin {
                    if table.peeled(orig.elem_ty) == table.peeled(elem_ty) {
                        return Some(orig);
                    }
                }
            }
            if func.values.get(src)?.carrier != Carrier::Baseline {
                return None;
            }
            if let Some((s_elem, mutable, static_len)) = slice_ref_elem(table, func.values[src].ty)
            {
                if !mutable && table.peeled(s_elem) == table.peeled(elem_ty) {
                    // When `src` itself is an unsizing/subtype coercion (e.g. `&[u8; 128] -> &[u8]`),
                    // look through it to the underlying immutable array reference.
                    if matches!(
                        du.def_kind(func, src),
                        Some(OpKind::Cast {
                            kind: CastKind::PointerCoercion | CastKind::Subtype,
                            ..
                        })
                    ) {
                        if let Some(deeper) = trace_ptr_origin(ctx, elem_ty, src, depth - 1) {
                            return Some(deeper);
                        }
                    }
                    return Some(SliceOrigin {
                        src_slice: src,
                        elem_ty: s_elem,
                        static_len,
                        offset: SliceOffset::Zero,
                    });
                }
                return None;
            }
            // Otherwise `src` may be a thin/array raw pointer (e.g. `&*(*const [u8; 8])` cast
            // from `*const [u8]`) — continue tracing through `src`.
            trace_ptr_origin(ctx, elem_ty, src, depth - 1)
        }
        _ => as_base_slice_ref(start),
    }
}

fn collect_slice_views(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    cfg: &Cfg,
    du: &DefUse,
) -> BTreeMap<ValueId, SliceViewInfo> {
    propagate_slice_views(
        func,
        table,
        cfg,
        SliceViewPropagation {
            baseline_only: true,
            allow_raw_reborrow: true,
            def_use: Some(du),
            interns,
        },
        |res, ptr, len, views| {
            let elem_ty = slice_pointee_elem(table, func.values[res].ty)?;
            if !ptr_elem_matches(table, func.values[ptr].ty, elem_ty)
                || func.values[len].carrier != Carrier::Baseline
            {
                return None;
            }
            let ptr_ctx = PtrOriginCtx {
                func,
                table,
                interns,
                du,
                views,
            };
            let origin = trace_ptr_origin(&ptr_ctx, elem_ty, ptr, 12);
            Some(SliceViewInfo { len, origin })
        },
    )
}

/// Returns `true` if `len_val` is `Sub`/`SubUnchecked`/`unchecked_sub`/`wrapping_sub` of
/// `(PtrMetadata(src_slice), Const(k))`.
fn matches_len_minus_const(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    du: &DefUse,
    len_val: ValueId,
    src_slice: ValueId,
    k: u64,
) -> bool {
    let len_val = peel_trivial_alias(func, du, len_val);
    let (l, r) = match du.def_kind(func, len_val) {
        Some(OpKind::Binary {
            op: BinaryOp::Sub | BinaryOp::SubUnchecked,
            l,
            r,
            ..
        }) => (*l, *r),
        Some(OpKind::Intrinsic { name, args, .. })
            if args.len() == 2
                && interns.is_some_and(|i| {
                    matches!(i.str(*name), Some("unchecked_sub" | "wrapping_sub"))
                }) =>
        {
            (args[0], args[1])
        }
        _ => return false,
    };
    if const_u64_of(func, table, du, r) != Some(k) {
        return false;
    }
    let lhs = peel_trivial_alias(func, du, l);
    let Some(OpKind::Unary {
        op: UnaryOp::PtrMetadata,
        v,
        ..
    }) = du.def_kind(func, lhs)
    else {
        return false;
    };
    peel_trivial_alias(func, du, *v) == src_slice
}

/// Traces `ptr` backward through `Copy`/`Move`, `Cast(PtrToPtr|Subtype)`, and `[Deref]` reborrows
/// to a raw mutable byte pointer (`*mut u8`), returning `Some((byte_ptr, byte_ptr_ty, u8_ty, chain))`
/// only when at least one type-changing cast occurred. `chain` lists every intermediate pointer
/// value from `start` down to (excluding) `byte_ptr`.
fn trace_mut_u8_ptr(
    func: &Func,
    table: &TypeTable,
    du: &DefUse,
    start: ValueId,
) -> Option<(ValueId, TypeId, TypeId, Vec<ValueId>)> {
    let mut cur = start;
    let mut saw_cast = false;
    let mut chain = Vec::new();
    for _ in 0..10 {
        let cur_def = func.values.get(cur)?;
        if cur_def.carrier != Carrier::Baseline {
            return None;
        }
        if saw_cast {
            if let Some(TypeKind::RawPointer {
                pointee,
                mutable: true,
            }) = table.get(table.peeled(cur_def.ty)).map(|d| &d.kind)
            {
                if *pointee == table.peeled(*pointee)
                    && table.int_info(*pointee) == Some((false, 8))
                {
                    return Some((cur, cur_def.ty, *pointee, chain));
                }
            }
        }
        chain.push(cur);
        match du.def_kind(func, cur)? {
            OpKind::Copy(x) | OpKind::Move(x) => cur = *x,
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Subtype,
                v,
                ..
            } => {
                if func.values.get(*v)?.ty != cur_def.ty {
                    saw_cast = true;
                }
                cur = *v;
            }
            OpKind::BorrowView {
                root: Root::Value(x),
                path,
                mutable: true,
            }
            | OpKind::RawView {
                root: Root::Value(x),
                path,
                mutable: true,
            } if path.as_slice() == [Proj::Deref] => {
                cur = *x;
            }
            _ => return None,
        }
    }
    None
}

/// True when `ty` is a raw pointer or reference whose peeled pointee is NOT a single byte (`u8`/`i8`).
fn is_non_byte_ptr_ty(table: &TypeTable, ty: TypeId) -> bool {
    let Some(pointee) = (match table.get(table.peeled(ty)).map(|d| &d.kind) {
        Some(TypeKind::RawPointer { pointee, .. } | TypeKind::Reference { pointee, .. }) => {
            Some(*pointee)
        }
        _ => None,
    }) else {
        return false;
    };
    !matches!(table.int_info(table.peeled(pointee)), Some((_, 8)))
}

struct ByteStorePlan {
    bb: RBlockId,
    op_idx: usize,
    byte_ptr: ValueId,
    byte_ptr_ty: TypeId,
    u8_ty: TypeId,
    val: ValueId,
    ptr_chain: Vec<ValueId>,
    unwrap_steps: Vec<(u32, TypeId)>,
    elem_ty: TypeId,
    elem_ref_ty: Option<TypeId>,
    direct_elems: Option<Vec<ValueId>>,
    elem_count: Option<u32>,
    elem_bytes: u32,
}

fn collect_byte_store_plans(
    func: &Func,
    table: &TypeTable,
    cfg: &Cfg,
    du: &DefUse,
    ty_cache: &mut TypeLookupCache,
) -> Vec<ByteStorePlan> {
    let mut op_term_uses: Option<OpAndTermUses> = None;
    let mut plans: Vec<ByteStorePlan> = Vec::new();
    for &bb in &cfg.doms.rpo {
        for (op_idx, op) in func.blocks[bb].plain_ops.iter().enumerate() {
            let OpKind::StoreThrough { ptr, v } = &op.kind else {
                continue;
            };
            if func.values[*v].carrier != Carrier::Baseline
                || func.values[*ptr].carrier != Carrier::Baseline
            {
                continue;
            }
            let Some((byte_ptr, byte_ptr_ty, u8_ty, ptr_chain)) =
                trace_mut_u8_ptr(func, table, du, *ptr)
            else {
                continue;
            };
            if !du
                .def_block(byte_ptr)
                .is_some_and(|def_bb| cfg.doms.dominates(def_bb, bb))
            {
                continue;
            }

            let mut cur_ty = func.values[*v].ty;
            let mut unwrap_steps = Vec::new();
            let mut unwrap_ok = true;
            for _ in 0..4 {
                let Some(desc) = table.get(cur_ty) else {
                    unwrap_ok = false;
                    break;
                };
                if let Some(tf) = desc.js.transparent {
                    if table.field(cur_ty, None, tf.field).is_none() {
                        unwrap_ok = false;
                        break;
                    }
                    unwrap_steps.push((tf.field.0, tf.ty));
                    cur_ty = tf.ty;
                } else {
                    break;
                }
            }
            if !unwrap_ok {
                continue;
            }
            let Some(inner_desc) = table.get(cur_ty) else {
                continue;
            };
            let (elem_ty, elem_ref_ty, direct_elems, elem_count, elem_bytes) = match inner_desc.kind
            {
                TypeKind::Integer { width, .. } if matches!(width.bits(), 16 | 32 | 64) => {
                    (cur_ty, None, None, None, u32::from(width.bytes()))
                }
                TypeKind::Array { element, length } if (1..=4).contains(&length) => {
                    let Some(ed) = table.get(element) else {
                        continue;
                    };
                    if ed.js.transparent.is_some() {
                        continue;
                    }
                    let TypeKind::Integer { width, .. } = ed.kind else {
                        continue;
                    };
                    if !matches!(width.bits(), 8 | 16 | 32 | 64) {
                        continue;
                    }
                    let eb = u32::from(width.bytes());
                    if (length as u32) * eb > 16 {
                        continue;
                    }
                    // Check if the array is a direct dominating unmutated `Aggregate`
                    // (zero ref type needed), otherwise require `&elem_ty` for
                    // `BorrowView([ConstantIndex]) + Deref`.
                    let direct = if unwrap_steps.is_empty() {
                        let uses = op_term_uses.get_or_insert_with(|| build_op_and_term_uses(func));
                        unmutated_aggregate_chain(func, du, uses, *v, Some((bb, op_idx))).and_then(
                            |peeled_v| {
                                let OpKind::Aggregate { fields, .. } =
                                    du.def_kind(func, peeled_v)?
                                else {
                                    return None;
                                };
                                (fields.len() == length as usize
                                    && fields.iter().all(|&f| {
                                        func.values[f].ty == element
                                            && func.values[f].carrier == Carrier::Baseline
                                            && du
                                                .def_block(f)
                                                .is_some_and(|db| cfg.doms.dominates(db, bb))
                                    }))
                                .then(|| fields.clone())
                            },
                        )
                    } else {
                        None
                    };
                    let ref_ty = if direct.is_some() {
                        None
                    } else {
                        let Some(rty) = ty_cache.find_ref_ty(table, element, false) else {
                            continue;
                        };
                        Some(rty)
                    };
                    (element, ref_ty, direct, Some(length as u32), eb)
                }
                _ => continue,
            };

            plans.push(ByteStorePlan {
                bb,
                op_idx,
                byte_ptr,
                byte_ptr_ty,
                u8_ty,
                val: *v,
                ptr_chain,
                unwrap_steps,
                elem_ty,
                elem_ref_ty,
                direct_elems,
                elem_count,
                elem_bytes,
            });
        }
    }
    plans
}

fn filter_sound_byte_store_plans(func: &Func, table: &TypeTable, plans: &mut Vec<ByteStorePlan>) {
    // Soundness guard: rewriting `StoreThrough(bp as *mut T, v)` into raw `u8` stores on `bp`
    // is only legal (and only eliminates the typed cast) when every typed pointer along the cast
    // chain becomes dead after decomposition AND `bp` has no other live wide-typed cast. Otherwise
    // a live typed view (e.g. `let raw = alloc(...) as *mut u32; *raw = 41; Box::from_raw(raw)`)
    // would alias newly introduced raw byte writes after `byte_views::analyze_reachable` has run.
    let uses = build_op_and_term_uses(func);
    loop {
        let planned_sites: BTreeSet<(RBlockId, usize)> =
            plans.iter().map(|p| (p.bb, p.op_idx)).collect();
        let chain_vals: BTreeSet<ValueId> = plans
            .iter()
            .flat_map(|p| p.ptr_chain.iter().copied())
            .collect();
        let mut dead_after: BTreeSet<ValueId> = chain_vals;
        loop {
            let next_dead: BTreeSet<ValueId> = dead_after
                .iter()
                .copied()
                .filter(|&v| {
                    if uses.term_used.contains(v) {
                        return false;
                    }
                    uses.op_uses[v].iter().all(|&(ubb, uoi)| {
                        if planned_sites.contains(&(ubb, uoi)) {
                            return matches!(
                                func.blocks[ubb].op(uoi).map(|op| &op.kind),
                                Some(OpKind::StoreThrough { ptr, v: val_v })
                                    if *ptr == v && *val_v != v
                            );
                        }
                        let Some(uop) = func.blocks[ubb].op(uoi) else {
                            return false;
                        };
                        let Some(ures) = uop.result else {
                            return false;
                        };
                        dead_after.contains(&ures)
                            && (matches!(
                                &uop.kind,
                                OpKind::Copy(x)
                                    | OpKind::Move(x)
                                    | OpKind::Cast {
                                        kind: CastKind::PtrToPtr | CastKind::Subtype,
                                        v: x,
                                        ..
                                    }
                                    if *x == v
                            ) || matches!(
                                &uop.kind,
                                OpKind::BorrowView {
                                    root: Root::Value(x),
                                    path,
                                    ..
                                } | OpKind::RawView {
                                    root: Root::Value(x),
                                    path,
                                    ..
                                } if *x == v && path.as_slice() == [Proj::Deref]
                            ))
                    })
                })
                .collect();
            if next_dead.len() == dead_after.len() {
                break;
            }
            dead_after = next_dead;
        }
        let prev_len = plans.len();
        plans.retain(|plan| {
            if !plan.ptr_chain.iter().all(|v| dead_after.contains(v)) {
                return false;
            }
            // Also ensure `byte_ptr` has no surviving wide-typed pointer cast aliasing the buffer.
            !uses.op_uses[plan.byte_ptr].iter().any(|&(ubb, uoi)| {
                let Some(uop) = func.blocks[ubb].op(uoi) else {
                    return false;
                };
                matches!(
                    &uop.kind,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                        v,
                        to,
                        ..
                    } if *v == plan.byte_ptr
                        && is_non_byte_ptr_ty(table, *to)
                        && uop.result.is_none_or(|r| !dead_after.contains(&r))
                )
            })
        });
        if plans.len() == prev_len {
            break;
        }
    }
}

fn splice_byte_store_plans(
    func: &mut Func,
    table: &TypeTable,
    ty_cache: &mut TypeLookupCache,
    mut plans: Vec<ByteStorePlan>,
) {
    let u32_ty = ty_cache.find_unsigned_int_ty(table, 32);
    plans.sort_by(|a, b| b.bb.cmp(&a.bb).then_with(|| b.op_idx.cmp(&a.op_idx)));

    for plan in plans {
        let origin = func.blocks[plan.bb].plain_ops[plan.op_idx].origin;
        let off_ty = u32_ty.unwrap_or(plan.u8_ty);
        let off_width = if u32_ty.is_some() {
            IntWidth::W32
        } else {
            IntWidth::W8
        };
        let shift_ty = off_ty;
        let shift_width = off_width;

        let mut ops: Vec<Op> = Vec::new();
        let mut cur_val = plan.val;
        for (field_idx, next_ty) in plan.unwrap_steps {
            let next_v = func.push_value(next_ty, Carrier::Baseline, origin);
            ops.push(Op {
                result: Some(next_v),
                origin,
                kind: OpKind::Field {
                    base: cur_val,
                    variant: None,
                    field: field_idx,
                },
            });
            cur_val = next_v;
        }

        let elem_count = plan.elem_count.unwrap_or(1);
        for k in 0..elem_count {
            let elem_val = if let Some(ref direct) = plan.direct_elems {
                direct[k as usize]
            } else if let Some(ref_ty) = plan.elem_ref_ty {
                let ptr_v = func.push_value(ref_ty, Carrier::Baseline, origin);
                ops.push(Op {
                    result: Some(ptr_v),
                    origin,
                    kind: OpKind::BorrowView {
                        root: Root::Value(cur_val),
                        path: vec![Proj::ConstantIndex {
                            offset: u64::from(k),
                            min_length: u64::from(elem_count),
                            from_end: false,
                        }],
                        mutable: false,
                    },
                });
                let ev = func.push_value(plan.elem_ty, Carrier::Baseline, origin);
                ops.push(Op {
                    result: Some(ev),
                    origin,
                    kind: OpKind::Deref(ptr_v),
                });
                ev
            } else {
                cur_val
            };

            for b in 0..plan.elem_bytes {
                let byte_off = k * plan.elem_bytes + b;
                let byte_val = if plan.elem_bytes == 1 {
                    if plan.elem_ty == plan.u8_ty {
                        elem_val
                    } else {
                        let cv = func.push_value(plan.u8_ty, Carrier::Baseline, origin);
                        ops.push(Op {
                            result: Some(cv),
                            origin,
                            kind: OpKind::Cast {
                                kind: CastKind::IntToInt,
                                v: elem_val,
                                from: plan.elem_ty,
                                to: plan.u8_ty,
                            },
                        });
                        cv
                    }
                } else if b == 0 {
                    let cv = func.push_value(plan.u8_ty, Carrier::Baseline, origin);
                    ops.push(Op {
                        result: Some(cv),
                        origin,
                        kind: OpKind::Cast {
                            kind: CastKind::IntToInt,
                            v: elem_val,
                            from: plan.elem_ty,
                            to: plan.u8_ty,
                        },
                    });
                    cv
                } else {
                    let sh_amt = func.push_value(shift_ty, Carrier::Baseline, origin);
                    ops.push(Op {
                        result: Some(sh_amt),
                        origin,
                        kind: OpKind::Const(ConstTree::Scalar {
                            bits: u128::from(b * 8),
                            width: shift_width,
                        }),
                    });
                    let shifted = func.push_value(plan.elem_ty, Carrier::Baseline, origin);
                    ops.push(Op {
                        result: Some(shifted),
                        origin,
                        kind: OpKind::Binary {
                            op: BinaryOp::Shr,
                            l: elem_val,
                            r: sh_amt,
                            ty: plan.elem_ty,
                        },
                    });
                    let cv = func.push_value(plan.u8_ty, Carrier::Baseline, origin);
                    ops.push(Op {
                        result: Some(cv),
                        origin,
                        kind: OpKind::Cast {
                            kind: CastKind::IntToInt,
                            v: shifted,
                            from: plan.elem_ty,
                            to: plan.u8_ty,
                        },
                    });
                    cv
                };

                let dst_b = if byte_off == 0 {
                    plan.byte_ptr
                } else {
                    let off_v = func.push_value(off_ty, Carrier::Baseline, origin);
                    ops.push(Op {
                        result: Some(off_v),
                        origin,
                        kind: OpKind::Const(ConstTree::Scalar {
                            bits: u128::from(byte_off),
                            width: off_width,
                        }),
                    });
                    let ptr_b = func.push_value(plan.byte_ptr_ty, Carrier::Baseline, origin);
                    ops.push(Op {
                        result: Some(ptr_b),
                        origin,
                        kind: OpKind::Binary {
                            op: BinaryOp::Offset,
                            l: plan.byte_ptr,
                            r: off_v,
                            ty: plan.byte_ptr_ty,
                        },
                    });
                    ptr_b
                };

                ops.push(Op {
                    result: None,
                    origin,
                    kind: OpKind::StoreThrough {
                        ptr: dst_b,
                        v: byte_val,
                    },
                });
            }
        }

        func.blocks[plan.bb]
            .plain_ops
            .splice(plan.op_idx..=plan.op_idx, ops);
    }
}

/// Decomposes `StoreThrough { ptr, v }` of a little-endian primitive integer (`u16`/`u32`/`u64`/
/// `i16`/`i32`/`i64`) or small fixed integer array (`[u8/u16/u32/u64; 1..=4]`, `<= 16` bytes,
/// including transparent wrappers such as `Unaligned<[u64; 2]>`) written through a `Cast(PtrToPtr)`
/// from `*mut u8` into direct little-endian `u8` byte stores (`StoreThrough(Offset(bp, i), b_i)`).
///
/// Running this pre-PEA lets `partial_escape` scalarize the now-unescaped `[u64; 2]` aggregate
/// into pure 32-bit `(lo, hi)` lanes and eliminates `__rt.unscale_scalar`, `__rt.scalar_view`,
/// `__rt.pod_window_slot`, `__rt.write_array`, and `BigInt` packing on float/byte formatters.
fn decompose_byte_ptr_stores(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    cfg: &Cfg,
    du_cache: &mut DefUseCache,
    ty_cache: &mut TypeLookupCache,
) -> bool {
    if !func.blocks.iter().any(|b| {
        b.plain_ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::StoreThrough { .. }))
    }) {
        return false;
    }

    let mut plans = {
        let du = du_cache.get(func);
        collect_byte_store_plans(func, table, cfg, du, ty_cache)
    };
    if plans.is_empty() {
        return false;
    }
    filter_sound_byte_store_plans(func, table, &mut plans);
    if plans.is_empty() {
        return false;
    }
    splice_byte_store_plans(func.raw_mut(), table, ty_cache, plans);
    du_cache.invalidate();
    true
}

/// Unwraps transparent 1-field wrapper structs (e.g. `itoa::Buffer { bytes: [MaybeUninit<u8>; 40] }`)
/// down to a byte array `[elem_ty; m]` (`m > 1`, `peeled(elem_ty) == u8`), returning
/// `(array_ty, elem_ty, m, wrapper_fields)`.
fn peel_byte_array_wrapper(
    table: &TypeTable,
    mut ty: TypeId,
) -> Option<(TypeId, TypeId, u64, Vec<u32>)> {
    let mut fields = Vec::new();
    for _ in 0..4 {
        let desc = table.get(ty)?;
        if let TypeKind::Array { element, length } = desc.kind {
            if length > 1 && table.int_info(table.peeled(element)) == Some((false, 8)) {
                return Some((ty, element, length, fields));
            }
            return None;
        }
        if let Some(tf) = desc.js.transparent {
            fields.push(tf.field.0);
            ty = tf.ty;
        } else if let TypeKind::Adt {
            kind:
                crate::jir::types::AdtKind::Struct {
                    fields: sfields, ..
                },
            ..
        } = &desc.kind
        {
            let non_zst: Vec<(u32, TypeId)> = sfields
                .iter()
                .enumerate()
                .filter(|(_, f)| !table.is_zst(f.ty))
                .map(|(i, f)| (i as u32, f.ty))
                .collect();
            let &[(fidx, fty)] = non_zst.as_slice() else {
                return None;
            };
            fields.push(fidx);
            ty = fty;
        } else {
            return None;
        }
    }
    None
}

fn path_matches_prefix_zero(path: &[Proj], wrapper_fields: &[u32]) -> bool {
    let mut idx = 0usize;
    for &wf in wrapper_fields {
        match path.get(idx) {
            Some(Proj::Field { field, .. }) if *field == wf => idx += 1,
            _ => return false,
        }
    }
    matches!(
        &path[idx..],
        [] | [Proj::ConstantIndex {
            offset: 0,
            from_end: false,
            ..
        }]
    )
}

struct PrefixLeaf {
    bb: RBlockId,
    oi: usize,
    is_raw: bool,
    /// When a raw leaf `*mut [T; N]` is ONLY consumed by `BorrowView(Value(leaf), [Deref], mut)`
    /// (e.g. `&mut *buf_ptr`), also rewrite that `BorrowView` directly to `BorrowView(root, [])`
    /// so `lower/js` emits `d = D` with zero `__rt.array_ref` call.
    direct_ref_borrows: Vec<(RBlockId, usize)>,
}

fn audit_prefix_views(
    func: &Func,
    table: &TypeTable,
    uses: &OpAndTermUses,
    roots: &[ValueId],
    elem_ty: TypeId,
    m: u64,
) -> Option<(TypeId, u64, Vec<PrefixLeaf>)> {
    use crate::jir::semantic::DropGlue;

    let elem_peeled = table.peeled(elem_ty);
    let mut target_arr: Option<(TypeId, u64)> = None;
    let mut leaves: Vec<PrefixLeaf> = Vec::new();
    let mut visited: BTreeSet<ValueId> = BTreeSet::new();
    let mut stack: Vec<ValueId> = Vec::new();
    for &r in roots {
        if visited.insert(r) {
            stack.push(r);
        }
    }
    while let Some(v) = stack.pop() {
        if uses.term_used.contains(v) || func.values[v].carrier != Carrier::Baseline {
            return None;
        }
        for &(bb, oi) in &uses.op_uses[v] {
            if oi >= func.blocks[bb].plain_ops.len() {
                return None;
            }
            let op = &func.blocks[bb].plain_ops[oi];
            match &op.kind {
                OpKind::Drop {
                    root: Root::Value(r),
                    glue: DropGlue::None,
                    ..
                } if *r == v => {}
                OpKind::Copy(x) | OpKind::Move(x) if *x == v => {
                    let res = op.result?;
                    if visited.insert(res) {
                        stack.push(res);
                    }
                }
                OpKind::RawView {
                    root: Root::Value(r),
                    path,
                    ..
                }
                | OpKind::BorrowView {
                    root: Root::Value(r),
                    path,
                    ..
                } if *r == v
                    && (matches!(path.as_slice(), [Proj::Deref])
                        || matches!(
                            path.as_slice(),
                            [
                                Proj::Deref,
                                Proj::ConstantIndex {
                                    offset: 0,
                                    from_end: false,
                                    ..
                                }
                            ]
                        )) =>
                {
                    let res = op.result?;
                    if visited.insert(res) {
                        stack.push(res);
                    }
                }
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion,
                    v: src,
                    to,
                    ..
                } if *src == v => {
                    let res = op.result?;
                    let to_desc = table.get(table.peeled(*to))?;
                    let (pointee, is_raw) = match to_desc.kind {
                        TypeKind::RawPointer { pointee, .. } => (pointee, true),
                        TypeKind::Reference { pointee, .. } => (pointee, false),
                        _ => return None,
                    };
                    let p_desc = table.get(pointee)?;
                    match p_desc.kind {
                        TypeKind::Array { element, length }
                            if element == elem_ty && length > 0 && length < m =>
                        {
                            match target_arr {
                                None => target_arr = Some((pointee, length)),
                                Some((prev_ty, _)) if prev_ty == pointee => {}
                                Some(_) => return None,
                            }
                            let mut direct_ref_borrows = Vec::new();
                            if is_raw && !uses.term_used.contains(res) {
                                let all_deref_borrows =
                                    uses.op_uses[res].iter().all(|&(u_bb, u_oi)| {
                                        if u_oi >= func.blocks[u_bb].plain_ops.len() {
                                            return false;
                                        }
                                        match &func.blocks[u_bb].plain_ops[u_oi].kind {
                                            OpKind::Drop {
                                                root: Root::Value(r),
                                                glue: DropGlue::None,
                                                ..
                                            } if *r == res => true,
                                            OpKind::BorrowView {
                                                root: Root::Value(r),
                                                path,
                                                ..
                                            } if *r == res && path.as_slice() == [Proj::Deref] => {
                                                direct_ref_borrows.push((u_bb, u_oi));
                                                true
                                            }
                                            _ => false,
                                        }
                                    });
                                if !all_deref_borrows {
                                    direct_ref_borrows.clear();
                                }
                            }
                            leaves.push(PrefixLeaf {
                                bb,
                                oi,
                                is_raw,
                                direct_ref_borrows,
                            });
                        }
                        TypeKind::Array { element, length }
                            if element == elem_ty && length == m =>
                        {
                            if visited.insert(res) {
                                stack.push(res);
                            }
                        }
                        TypeKind::Slice(e) if table.peeled(e) == elem_peeled => {
                            if visited.insert(res) {
                                stack.push(res);
                            }
                        }
                        _ if table.peeled(pointee) == elem_peeled => {
                            if visited.insert(res) {
                                stack.push(res);
                            }
                        }
                        _ => return None,
                    }
                }
                _ => return None,
            }
        }
    }
    let (arr_n_ty, n) = target_arr?;
    if leaves.is_empty() {
        return None;
    }
    Some((arr_n_ty, n, leaves))
}

/// Inspects an array/wrapper initialization value `v`, returning how to shrink it in-place to
/// `[elem_ty; n]` directly (stripping any wrapper `Aggregate` when `wrapper_fields` is non-empty).
enum InitShrinkPlan {
    /// `v` is directly `Repeat { v: elem, count: m }` at `(bb, oi)`.
    DirectRepeat {
        v: ValueId,
        bb: RBlockId,
        oi: usize,
        elem_v: ValueId,
    },
    /// `v` is directly `Const(ConstTree::Aggregate(elems))` at `(bb, oi)`.
    DirectConst { v: ValueId, bb: RBlockId, oi: usize },
    /// `v` is a wrapper `Aggregate` whose inner array field is `Repeat` or `Const(Aggregate)`
    /// (peeling `wrapper_fields`), rewritten to `Repeat`/`Const` of `[elem_ty; n]`.
    WrappedConst {
        v: ValueId,
        bb: RBlockId,
        oi: usize,
        depth: usize,
    },
    WrappedRepeat {
        v: ValueId,
        bb: RBlockId,
        oi: usize,
        elem_v: ValueId,
    },
}

fn classify_array_init(
    func: &Func,
    du: &DefUse,
    uses: &OpAndTermUses,
    v: ValueId,
    m: u64,
    wrapper_fields: &[u32],
    require_single_use: bool,
) -> Option<InitShrinkPlan> {
    if uses.term_used.contains(v) || (require_single_use && uses.op_uses[v].len() != 1) {
        return None;
    }
    let (v_bb, v_oi) = du.def_site(v)?;
    if v_oi >= func.blocks[v_bb].plain_ops.len() {
        return None;
    }
    if wrapper_fields.is_empty() {
        return match &func.blocks[v_bb].plain_ops[v_oi].kind {
            OpKind::Repeat { v: elem_v, count } if *count == m => {
                Some(InitShrinkPlan::DirectRepeat {
                    v,
                    bb: v_bb,
                    oi: v_oi,
                    elem_v: *elem_v,
                })
            }
            OpKind::Const(ConstTree::Aggregate(elems)) if elems.len() as u64 == m => {
                Some(InitShrinkPlan::DirectConst {
                    v,
                    bb: v_bb,
                    oi: v_oi,
                })
            }
            _ => None,
        };
    }
    // Check nested ConstTree::Aggregate matching `wrapper_fields`.
    if let OpKind::Const(tree) = &func.blocks[v_bb].plain_ops[v_oi].kind {
        let mut cur = tree;
        let mut ok_tree = true;
        for &wf in wrapper_fields {
            if let ConstTree::Aggregate(fields) = cur {
                if let Some(next) = fields.get(wf as usize) {
                    cur = next;
                    continue;
                }
            }
            ok_tree = false;
            break;
        }
        if ok_tree {
            if let ConstTree::Aggregate(elems) = cur {
                if elems.len() as u64 == m {
                    return Some(InitShrinkPlan::WrappedConst {
                        v,
                        bb: v_bb,
                        oi: v_oi,
                        depth: wrapper_fields.len(),
                    });
                }
            }
        }
    }
    // Check nested OpKind::Aggregate chain matching `wrapper_fields`.
    let mut cur_v = v;
    for &wf in wrapper_fields {
        let Some(OpKind::Aggregate { fields, .. }) = du.def_kind(func, cur_v) else {
            return None;
        };
        cur_v = *fields.get(wf as usize)?;
    }
    match du.def_kind(func, cur_v)? {
        OpKind::Repeat { v: elem_v, count } if *count == m => Some(InitShrinkPlan::WrappedRepeat {
            v,
            bb: v_bb,
            oi: v_oi,
            elem_v: *elem_v,
        }),
        OpKind::Const(ConstTree::Aggregate(elems)) if elems.len() as u64 == m => {
            // Re-materialize the shrunk array directly at `(v_bb, v_oi)`.
            Some(InitShrinkPlan::WrappedConst {
                v,
                bb: v_bb,
                oi: v_oi,
                depth: 0,
            })
        }
        _ => None,
    }
}

fn rewrite_prefix_leaves(func: &mut Func, table: &TypeTable, root: Root, leaves: Vec<PrefixLeaf>) {
    for leaf in leaves {
        if !leaf.direct_ref_borrows.is_empty() {
            for (b_bb, b_oi) in leaf.direct_ref_borrows {
                let b_res = func.blocks[b_bb].plain_ops[b_oi]
                    .result
                    .expect("borrow result");
                let mutable = matches!(
                    table
                        .get(table.peeled(func.values[b_res].ty))
                        .map(|d| &d.kind),
                    Some(TypeKind::Reference { mutable: true, .. })
                );
                func.blocks[b_bb].plain_ops[b_oi].kind = OpKind::BorrowView {
                    root,
                    path: Vec::new(),
                    mutable,
                };
            }
            func.blocks[leaf.bb].plain_ops[leaf.oi].kind = OpKind::Const(ConstTree::Address(0));
        } else {
            let res = func.blocks[leaf.bb].plain_ops[leaf.oi]
                .result
                .expect("cast result");
            let mutable = matches!(
                table
                    .get(table.peeled(func.values[res].ty))
                    .map(|d| &d.kind),
                Some(
                    TypeKind::RawPointer { mutable: true, .. }
                        | TypeKind::Reference { mutable: true, .. }
                )
            );
            func.blocks[leaf.bb].plain_ops[leaf.oi].kind = if leaf.is_raw {
                OpKind::RawView {
                    root,
                    path: Vec::new(),
                    mutable,
                }
            } else {
                OpKind::BorrowView {
                    root,
                    path: Vec::new(),
                    mutable,
                }
            };
        }
    }
}

fn apply_init_shrink(
    func: &mut Func,
    plan: InitShrinkPlan,
    arr_n_ty: TypeId,
    n: u64,
    wrapper_fields: &[u32],
) {
    match plan {
        InitShrinkPlan::DirectRepeat { v, bb, oi, elem_v }
        | InitShrinkPlan::WrappedRepeat { v, bb, oi, elem_v } => {
            func.values[v].ty = arr_n_ty;
            func.blocks[bb].plain_ops[oi].kind = OpKind::Repeat {
                v: elem_v,
                count: n,
            };
        }
        InitShrinkPlan::DirectConst { v, bb, oi } => {
            func.values[v].ty = arr_n_ty;
            if let OpKind::Const(ConstTree::Aggregate(elems)) =
                &mut func.blocks[bb].plain_ops[oi].kind
            {
                elems.truncate(n as usize);
            }
        }
        InitShrinkPlan::WrappedConst { v, bb, oi, depth } => {
            func.values[v].ty = arr_n_ty;
            if depth > 0 {
                let mut extracted = None;
                if let OpKind::Const(tree) = &func.blocks[bb].plain_ops[oi].kind {
                    let mut cur = tree;
                    let mut ok = true;
                    for &wf in wrapper_fields {
                        if let ConstTree::Aggregate(fields) = cur {
                            if let Some(next) = fields.get(wf as usize) {
                                cur = next;
                                continue;
                            }
                        }
                        ok = false;
                        break;
                    }
                    if ok {
                        if let ConstTree::Aggregate(elems) = cur {
                            extracted = Some(elems[..n as usize].to_vec());
                        }
                    }
                }
                if let Some(elems) = extracted {
                    func.blocks[bb].plain_ops[oi].kind = OpKind::Const(ConstTree::Aggregate(elems));
                }
            } else {
                // `Aggregate(wrapper, [const_arr])`: extract from inner const def.
                let mut cur_v = v;
                for &wf in wrapper_fields {
                    if let Some((coi, _)) = func.blocks[bb]
                        .plain_ops
                        .iter()
                        .enumerate()
                        .find(|(_, op)| op.result == Some(cur_v))
                    {
                        if let OpKind::Aggregate { fields, .. } =
                            &func.blocks[bb].plain_ops[coi].kind
                        {
                            cur_v = fields[wf as usize];
                        }
                    }
                }
                let mut extracted = None;
                for blk in &func.blocks {
                    for op in &blk.plain_ops {
                        if op.result == Some(cur_v) {
                            if let OpKind::Const(ConstTree::Aggregate(elems)) = &op.kind {
                                extracted = Some(elems[..n as usize].to_vec());
                            }
                        }
                    }
                }
                if let Some(elems) = extracted {
                    func.blocks[bb].plain_ops[oi].kind = OpKind::Const(ConstTree::Aggregate(elems));
                }
            }
        }
    }
}

/// Shrinks unobserved local byte arrays (`Cell` or SSA `Value` of `[T; M]` or single-field wrapper
/// over `[T; M]` where `peeled(T) == u8`) whose ONLY address-taking ops are offset-0 views feeding
/// `Cast(PtrToPtr)` to a single narrower `[T; N]` pointer/ref type (`0 < N < M`). Eliminates
/// `__rt.array_ref` + JS `Proxy` traps when stack format buffers (e.g. `itoa::Buffer` wrapping
/// `[MaybeUninit<u8>; 40]`) are narrowed to `[MaybeUninit<u8>; 10]`.
fn shrink_prefix_cast_arrays(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    du_cache: &mut DefUseCache,
) -> bool {
    use crate::jir::semantic::DropGlue;

    let has_candidate = func
        .cells
        .iter()
        .any(|c| peel_byte_array_wrapper(table, c.ty).is_some())
        || func.values.iter().any(|v| {
            v.carrier == Carrier::Baseline && peel_byte_array_wrapper(table, v.ty).is_some()
        });
    if !has_candidate {
        return false;
    }

    let uses = build_op_and_term_uses(func);

    // 1. Local `Cell` arrays or single-field wrappers over `[T; M]`.
    let mut cell_ops: IndexVec<CellId, Vec<(RBlockId, usize)>> =
        IndexVec::from_elem(Vec::new(), func.cells.len());
    for (bb, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.all_ops().enumerate() {
            let cell = match &op.kind {
                OpKind::CellAlloc(c)
                | OpKind::CellLoad(c)
                | OpKind::CellStore { cell: c, .. }
                | OpKind::BorrowView {
                    root: Root::Cell(c),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                }
                | OpKind::Drop {
                    root: Root::Cell(c),
                    ..
                } => Some(*c),
                _ => None,
            };
            if let Some(c) = cell {
                cell_ops[c].push((bb, oi));
            }
        }
    }

    struct CellShrinkPlan {
        cell: CellId,
        arr_n_ty: TypeId,
        n: u64,
        wrapper_fields: Vec<u32>,
        init_plans: Vec<InitShrinkPlan>,
        leaves: Vec<PrefixLeaf>,
        view_roots: Vec<ValueId>,
    }

    struct ValShrinkPlan {
        v: ValueId,
        arr_n_ty: TypeId,
        n: u64,
        wrapper_fields: Vec<u32>,
        init_plan: InitShrinkPlan,
        leaves: Vec<PrefixLeaf>,
        view_ops: Vec<(RBlockId, usize)>,
    }

    let (cell_plans, val_plans) = {
        let du = du_cache.get(func);
        let mut cell_plans: Vec<CellShrinkPlan> = Vec::new();
        for (cell, ops_for_cell) in cell_ops.iter_enumerated() {
            let cell_ty = func.cells[cell].ty;
            let Some((_arr_ty, elem_ty, m, wrapper_fields)) =
                peel_byte_array_wrapper(table, cell_ty)
            else {
                continue;
            };
            let mut init_plans: Vec<InitShrinkPlan> = Vec::new();
            let mut view_roots: Vec<ValueId> = Vec::new();
            let mut ok = true;
            for &(bb, oi) in ops_for_cell {
                if oi >= func.blocks[bb].plain_ops.len() {
                    ok = false;
                    break;
                }
                let op = &func.blocks[bb].plain_ops[oi];
                match &op.kind {
                    OpKind::CellAlloc(_) => {}
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::CellStore { v, .. } => {
                        let Some(plan) =
                            classify_array_init(func, du, &uses, *v, m, &wrapper_fields, true)
                        else {
                            ok = false;
                            break;
                        };
                        init_plans.push(plan);
                    }
                    OpKind::RawView { path, .. } | OpKind::BorrowView { path, .. }
                        if path_matches_prefix_zero(path, &wrapper_fields) =>
                    {
                        let Some(res) = op.result else {
                            ok = false;
                            break;
                        };
                        view_roots.push(res);
                    }
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok || view_roots.is_empty() {
                continue;
            }
            let Some((arr_n_ty, n, leaves)) =
                audit_prefix_views(func, table, &uses, &view_roots, elem_ty, m)
            else {
                continue;
            };
            cell_plans.push(CellShrinkPlan {
                cell,
                arr_n_ty,
                n,
                wrapper_fields,
                init_plans,
                leaves,
                view_roots,
            });
        }

        // 2. SSA `Value` arrays (or single-field wrappers) promoted out of cells by mem2reg.
        let mut val_plans: Vec<ValShrinkPlan> = Vec::new();
        for v in func.values.indices() {
            if uses.term_used.contains(v) || func.values[v].carrier != Carrier::Baseline {
                continue;
            }
            let arr_ty = func.values[v].ty;
            let Some((_inner_ty, elem_ty, m, wrapper_fields)) =
                peel_byte_array_wrapper(table, arr_ty)
            else {
                continue;
            };
            let Some(init_plan) =
                classify_array_init(func, du, &uses, v, m, &wrapper_fields, false)
            else {
                continue;
            };
            let mut view_ops: Vec<(RBlockId, usize)> = Vec::new();
            let mut view_roots: Vec<ValueId> = Vec::new();
            let mut ok = true;
            for &(u_bb, u_oi) in &uses.op_uses[v] {
                if u_oi >= func.blocks[u_bb].plain_ops.len() {
                    ok = false;
                    break;
                }
                let op = &func.blocks[u_bb].plain_ops[u_oi];
                match &op.kind {
                    OpKind::Drop {
                        root: Root::Value(r),
                        glue: DropGlue::None,
                        ..
                    } if *r == v => {}
                    OpKind::RawView {
                        root: Root::Value(r),
                        path,
                        ..
                    }
                    | OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        ..
                    } if *r == v && path_matches_prefix_zero(path, &wrapper_fields) => {
                        let Some(res) = op.result else {
                            ok = false;
                            break;
                        };
                        view_ops.push((u_bb, u_oi));
                        view_roots.push(res);
                    }
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok || view_ops.is_empty() {
                continue;
            }
            let Some((arr_n_ty, n, leaves)) =
                audit_prefix_views(func, table, &uses, &view_roots, elem_ty, m)
            else {
                continue;
            };
            val_plans.push(ValShrinkPlan {
                v,
                arr_n_ty,
                n,
                wrapper_fields,
                init_plan,
                leaves,
                view_ops,
            });
        }
        (cell_plans, val_plans)
    };

    if cell_plans.is_empty() && val_plans.is_empty() {
        return false;
    }

    let func = func.raw_mut();
    for plan in cell_plans {
        func.cells[plan.cell].ty = plan.arr_n_ty;
        for init_plan in plan.init_plans {
            apply_init_shrink(func, init_plan, plan.arr_n_ty, plan.n, &plan.wrapper_fields);
        }
        rewrite_prefix_leaves(func, table, Root::Cell(plan.cell), plan.leaves);
        for &(bb, oi) in &cell_ops[plan.cell] {
            if matches!(
                func.blocks[bb].plain_ops[oi].kind,
                OpKind::RawView { .. } | OpKind::BorrowView { .. }
            ) && func.blocks[bb].plain_ops[oi]
                .result
                .is_some_and(|r| plan.view_roots.contains(&r))
            {
                func.blocks[bb].plain_ops[oi].kind = OpKind::Const(ConstTree::Address(0));
            }
        }
    }

    for plan in val_plans {
        apply_init_shrink(
            func,
            plan.init_plan,
            plan.arr_n_ty,
            plan.n,
            &plan.wrapper_fields,
        );
        rewrite_prefix_leaves(func, table, Root::Value(plan.v), plan.leaves);
        for (v_bb, v_oi) in plan.view_ops {
            func.blocks[v_bb].plain_ops[v_oi].kind = OpKind::Const(ConstTree::Address(0));
        }
    }

    du_cache.invalidate();
    true
}

/// Upgrades local raw pointers (`*mut T` / `*const T`) of indirect types (`table.is_indirect(T)`)
/// produced from `&mut T` / `&T` (`Cast(PtrToPtr)` or `RawView(src, [Deref])`) or from a whole
/// local indirect `Value` (`RawView(local, [])`) back to `&mut T` / `&T` references whenever their
/// transitive uses are exclusively `Deref`, `StoreThrough` (pointer operand), and `Drop(None)`.
///
/// For `is_indirect(T)`, raw pointers force `PointerForm::Slot` (`__rt.box`, `WeakMap`/`WeakSet`,
/// `__rt._put_tracked`, `__rt.overwrite`), whereas `&mut T` uses `PointerForm::Direct` with inline
/// field overwrites (`std::mem::swap(&mut a, &mut b)` -> direct field swaps).
fn upgrade_local_raw_ptrs(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    ty_cache: &mut TypeLookupCache,
) -> bool {
    use crate::jir::semantic::DropGlue;

    let has_indirect_raw = func.blocks.iter().any(|b| {
        b.plain_ops.iter().any(|op| {
            let Some(res) = op.result else {
                return false;
            };
            if func.values[res].carrier != Carrier::Baseline {
                return false;
            }
            let Some(res_desc) = table.get(func.values[res].ty) else {
                return false;
            };
            res_desc.js.transparent.is_none()
                && matches!(
                    res_desc.kind,
                    TypeKind::RawPointer { pointee, .. } if table.is_indirect(pointee)
                )
        })
    });
    if !has_indirect_raw {
        return false;
    }

    let uses = build_op_and_term_uses(func);

    let mut changed = false;
    for bb in func.blocks.indices() {
        let plain_len = func.blocks[bb].plain_ops.len();
        for oi in 0..plain_len {
            let op = &func.blocks[bb].plain_ops[oi];
            let Some(res) = op.result else {
                continue;
            };
            if func.values[res].carrier != Carrier::Baseline {
                continue;
            }
            let Some(res_desc) = table.get(func.values[res].ty) else {
                continue;
            };
            if res_desc.js.transparent.is_some() {
                continue;
            }
            let TypeKind::RawPointer {
                pointee: pty,
                mutable: dst_mut,
            } = res_desc.kind
            else {
                continue;
            };
            if !table.is_indirect(pty) {
                continue;
            }

            let candidate: Option<(OpKind, TypeId)> = match &op.kind {
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype,
                    v: src,
                    ..
                } if func.values[*src].carrier == Carrier::Baseline => {
                    match table.get(func.values[*src].ty) {
                        Some(sd)
                            if sd.js.transparent.is_none()
                                && matches!(
                                    sd.kind,
                                    TypeKind::Reference {
                                        pointee,
                                        mutable: src_mut,
                                    } if pointee == pty && (src_mut || !dst_mut)
                                ) =>
                        {
                            let src_mut =
                                matches!(sd.kind, TypeKind::Reference { mutable: true, .. });
                            if src_mut == dst_mut {
                                Some((OpKind::Copy(*src), func.values[*src].ty))
                            } else {
                                ty_cache.find_ref_ty(table, pty, false).map(|rty| {
                                    (
                                        OpKind::BorrowView {
                                            root: Root::Value(*src),
                                            path: vec![Proj::Deref],
                                            mutable: false,
                                        },
                                        rty,
                                    )
                                })
                            }
                        }
                        _ => None,
                    }
                }
                OpKind::RawView {
                    root: Root::Value(src),
                    path,
                    mutable,
                } if *mutable == dst_mut && func.values[*src].carrier == Carrier::Baseline => {
                    if path.is_empty() && func.values[*src].ty == pty {
                        ty_cache.find_ref_ty(table, pty, dst_mut).map(|rty| {
                            (
                                OpKind::BorrowView {
                                    root: Root::Value(*src),
                                    path: Vec::new(),
                                    mutable: dst_mut,
                                },
                                rty,
                            )
                        })
                    } else if path.as_slice() == [Proj::Deref] {
                        match table.get(func.values[*src].ty) {
                            Some(sd)
                                if sd.js.transparent.is_none()
                                    && matches!(
                                        sd.kind,
                                        TypeKind::Reference {
                                            pointee,
                                            mutable: src_mut,
                                        } if pointee == pty && (src_mut || !dst_mut)
                                    ) =>
                            {
                                let rty = if matches!(
                                    sd.kind,
                                    TypeKind::Reference { mutable, .. } if mutable == dst_mut
                                ) {
                                    Some(func.values[*src].ty)
                                } else {
                                    ty_cache.find_ref_ty(table, pty, dst_mut)
                                };
                                rty.map(|rty| {
                                    (
                                        OpKind::BorrowView {
                                            root: Root::Value(*src),
                                            path: vec![Proj::Deref],
                                            mutable: dst_mut,
                                        },
                                        rty,
                                    )
                                })
                            }
                            _ => None,
                        }
                    } else {
                        None
                    }
                }
                _ => None,
            };

            let Some((new_root_kind, target_ref_ty)) = candidate else {
                continue;
            };

            let mut visited: BTreeSet<ValueId> = BTreeSet::new();
            let mut stack: Vec<ValueId> = vec![res];
            let mut chain_casts: Vec<(RBlockId, usize, ValueId)> = Vec::new();
            visited.insert(res);
            let mut ok = true;

            while let Some(cur) = stack.pop() {
                if uses.term_used.contains(cur) || func.values[cur].carrier != Carrier::Baseline {
                    ok = false;
                    break;
                }
                for &(u_bb, u_oi) in &uses.op_uses[cur] {
                    if u_oi >= func.blocks[u_bb].plain_ops.len() {
                        ok = false;
                        break;
                    }
                    let u_op = &func.blocks[u_bb].plain_ops[u_oi];
                    match &u_op.kind {
                        OpKind::Deref(x) if *x == cur => {}
                        OpKind::StoreThrough { ptr, v } if dst_mut && *ptr == cur && *v != cur => {}
                        OpKind::Drop {
                            root: Root::Value(x),
                            glue: DropGlue::None,
                            ..
                        } if *x == cur => {}
                        OpKind::Copy(x) | OpKind::Move(x) if *x == cur => {
                            let Some(u_res) = u_op.result else {
                                ok = false;
                                break;
                            };
                            if visited.insert(u_res) {
                                stack.push(u_res);
                            }
                        }
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr | CastKind::Subtype,
                            v: x,
                            ..
                        } if *x == cur => {
                            let Some(u_res) = u_op.result else {
                                ok = false;
                                break;
                            };
                            let same_raw = table.get(func.values[u_res].ty).is_some_and(|d| {
                                d.js.transparent.is_none()
                                    && matches!(
                                        d.kind,
                                        TypeKind::RawPointer {
                                            pointee,
                                            mutable,
                                        } if pointee == pty && mutable == dst_mut
                                    )
                            });
                            if !same_raw {
                                ok = false;
                                break;
                            }
                            chain_casts.push((u_bb, u_oi, *x));
                            if visited.insert(u_res) {
                                stack.push(u_res);
                            }
                        }
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok {
                    break;
                }
            }

            if !ok {
                continue;
            }

            func.plain_ops_mut(bb)[oi].kind = new_root_kind;
            for (c_bb, c_oi, c_src) in chain_casts {
                func.plain_ops_mut(c_bb)[c_oi].kind = OpKind::Copy(c_src);
            }
            for v in visited {
                func.value_mut(v).ty = target_ref_ty;
            }
            changed = true;
        }
    }

    changed
}

/// Interns-aware slice-view forwarding; when `interns` is `Some`, pointer-offset
/// tracing also recognizes `OpKind::Intrinsic { name: "offset" | "arith_offset" }`.
#[cfg(test)]
pub(super) fn forward_slice_views_with_interns(
    func: &mut Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    cfg: &Cfg,
    fold_fields: bool,
) -> bool {
    let phase = if fold_fields {
        SliceForwardPhase::PostPea
    } else {
        SliceForwardPhase::PrePea
    };
    let presence = PeaPresence::scan(func, table, interns);
    let mut du_cache = DefUseCache::new();
    let (changed, _) = FuncMut::track(func, |fm| {
        forward_slice_views_with_presence(
            fm,
            table,
            interns,
            cfg,
            phase,
            presence,
            false,
            &mut du_cache,
        )
    });
    changed
}

enum ByteLoadOffset {
    Const(u64),
    Dynamic {
        val: ValueId,
        ty: TypeId,
        width: IntWidth,
    },
}

enum SliceViewRewrite {
    ReplaceKind(OpKind),
    ByteArrayLoad {
        src_slice: ValueId,
        off: ByteLoadOffset,
        n: u64,
        u8_ty: TypeId,
        u8_ref_ty: TypeId,
        arr_ty: TypeId,
    },
}

fn scan_slice_view_presence(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
) -> (bool, bool) {
    let mut has_slice_view = false;
    let mut has_byte_array_deref = false;
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::SliceView { .. } => has_slice_view = true,
                OpKind::Intrinsic { .. }
                    if !has_slice_view
                        && op.result.is_some_and(|res| {
                            slice_view_parts(table, interns, &op.kind, func.values[res].ty)
                                .is_some()
                        }) =>
                {
                    has_slice_view = true;
                }
                OpKind::Deref(_) if !has_byte_array_deref => {
                    if let Some(res) = op.result {
                        if let Some(TypeKind::Array { element, length }) = table
                            .get(table.peeled(func.values[res].ty))
                            .map(|d| &d.kind)
                        {
                            if (1..=8).contains(length)
                                && table.int_info(*element) == Some((false, 8))
                            {
                                has_byte_array_deref = true;
                            }
                        }
                    }
                }
                _ => {}
            }
            if has_slice_view && has_byte_array_deref {
                return (true, true);
            }
        }
    }
    (has_slice_view, has_byte_array_deref)
}

fn plan_byte_array_deref(
    ptr_ctx: &PtrOriginCtx<'_>,
    cfg: &Cfg,
    ty_cache: &mut TypeLookupCache,
    bb: RBlockId,
    res: ValueId,
    ptr: ValueId,
) -> Option<SliceViewRewrite> {
    let func = ptr_ctx.func;
    let table = ptr_ctx.table;
    let du = ptr_ctx.du;
    let arr_ty = func.values[res].ty;
    let Some(TypeKind::Array { element, length }) =
        table.get(table.peeled(arr_ty)).map(|d| &d.kind)
    else {
        return None;
    };
    let n = *length;
    let u8_ty = *element;
    if !(1..=8).contains(&n)
        || table.int_info(u8_ty) != Some((false, 8))
        || table
            .get(arr_ty)
            .is_some_and(|d| d.js.transparent.is_some())
    {
        return None;
    }
    // Require an immutable `&[u8; N]` reference so Rust validity guarantees all
    // `N` bytes are in bounds of the backing immutable `&[u8]` / `&[u8; M]`.
    let ptr_ty = func.values[ptr].ty;
    if !matches!(
        table.get(table.peeled(ptr_ty)).map(|d| &d.kind),
        Some(TypeKind::Reference { mutable: false, .. })
    ) {
        return None;
    }
    let orig = trace_ptr_origin(ptr_ctx, u8_ty, ptr, 12)?;
    // Do not churn a plain `Deref` of an already-typed `&[u8; N]` value.
    if orig.src_slice == peel_trivial_alias(func, du, ptr) {
        return None;
    }
    let load_off = match orig.offset {
        SliceOffset::Zero => {
            if orig.static_len.is_some_and(|m| n > m) {
                return None;
            }
            ByteLoadOffset::Const(0)
        }
        SliceOffset::Dynamic {
            known_const: Some(off),
            ..
        } => {
            let end = off.checked_add(n)?;
            if orig.static_len.is_some_and(|m| end > m) {
                return None;
            }
            ByteLoadOffset::Const(off)
        }
        SliceOffset::Dynamic {
            value: dyn_off,
            known_const: None,
        } => {
            let off_ty = func.values[dyn_off].ty;
            let (false, bits) = table.int_info(off_ty)? else {
                return None;
            };
            if !matches!(bits, 32 | 64)
                || func.values[dyn_off].carrier != Carrier::Baseline
                || !du
                    .def_block(dyn_off)
                    .is_some_and(|def_bb| cfg.doms.dominates(def_bb, bb))
            {
                return None;
            }
            let width = IntWidth::from_bits(bits)?;
            ByteLoadOffset::Dynamic {
                val: dyn_off,
                ty: off_ty,
                width,
            }
        }
    };
    if !du
        .def_block(orig.src_slice)
        .is_some_and(|def_bb| cfg.doms.dominates(def_bb, bb))
    {
        return None;
    }
    let u8_ref_ty = ty_cache.find_ref_ty(table, u8_ty, false)?;
    Some(SliceViewRewrite::ByteArrayLoad {
        src_slice: orig.src_slice,
        off: load_off,
        n,
        u8_ty,
        u8_ref_ty,
        arr_ty,
    })
}

fn collect_slice_view_rewrites(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    cfg: &Cfg,
    du: &DefUse,
    ty_cache: &mut TypeLookupCache,
    has_slice_view: bool,
) -> Vec<(RBlockId, usize, SliceViewRewrite)> {
    let views = if has_slice_view {
        collect_slice_views(func, table, interns, cfg, du)
    } else {
        BTreeMap::new()
    };
    let ptr_ctx = PtrOriginCtx {
        func,
        table,
        interns,
        du,
        views: &views,
    };
    let mut rewrites: Vec<(RBlockId, usize, SliceViewRewrite)> = Vec::new();

    for &bb in &cfg.doms.rpo {
        let plain_len = func.blocks[bb].plain_ops.len();
        for op_idx in 0..plain_len {
            let op = &func.blocks[bb].plain_ops[op_idx];
            let Some(res) = op.result else {
                continue;
            };
            if func.values[res].carrier != Carrier::Baseline {
                continue;
            }
            match &op.kind {
                // Rewrite 1: `PtrMetadata(SliceView(ptr, len))` -> `Copy(len)`.
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v,
                    ..
                } => {
                    let Some(info) = views.get(v) else {
                        continue;
                    };
                    if func.values[info.len].ty == func.values[res].ty
                        && func.values[info.len].carrier == Carrier::Baseline
                        && du
                            .def_block(info.len)
                            .is_some_and(|def_bb| cfg.doms.dominates(def_bb, bb))
                    {
                        rewrites.push((
                            bb,
                            op_idx,
                            SliceViewRewrite::ReplaceKind(OpKind::Copy(info.len)),
                        ));
                    }
                }
                // Rewrite 2: `BorrowView(sv, [Deref, ConstantIndex { offset: 0, from_end: false }])`
                // -> `BorrowView(src_slice, [Deref, Index(idx)])`.
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path,
                    mutable: false,
                } if matches!(
                    path.as_slice(),
                    [
                        Proj::Deref,
                        Proj::ConstantIndex {
                            offset: 0,
                            from_end: false,
                            ..
                        }
                    ]
                ) =>
                {
                    let Some(info) = views.get(v) else {
                        continue;
                    };
                    let Some(orig) = info.origin else {
                        continue;
                    };
                    let SliceOffset::Dynamic { value: idx, .. } = orig.offset else {
                        continue;
                    };
                    if !matches!(table.int_info(func.values[idx].ty), Some((false, _))) {
                        continue;
                    }
                    if func.values[*v].ty != func.values[orig.src_slice].ty {
                        continue;
                    }
                    if matches!(
                        table.get(table.peeled(orig.elem_ty)).map(|d| &d.kind),
                        Some(TypeKind::Array { .. })
                    ) {
                        continue;
                    }
                    if table.pointee(func.values[res].ty).map(|p| table.peeled(p))
                        != Some(table.peeled(orig.elem_ty))
                    {
                        continue;
                    }
                    let dominates_src = du
                        .def_block(orig.src_slice)
                        .is_some_and(|def_bb| cfg.doms.dominates(def_bb, bb));
                    let dominates_idx = du
                        .def_block(idx)
                        .is_some_and(|def_bb| cfg.doms.dominates(def_bb, bb));
                    if dominates_src && dominates_idx {
                        rewrites.push((
                            bb,
                            op_idx,
                            SliceViewRewrite::ReplaceKind(OpKind::BorrowView {
                                root: Root::Value(orig.src_slice),
                                path: vec![Proj::Deref, Proj::Index(idx)],
                                mutable: false,
                            }),
                        ));
                    }
                }
                // Rewrite 3: `BorrowView(SliceView(Offset(ptr_of(s), k), PtrMetadata(s) - k), [Deref])`
                // -> `BorrowView(s, [Deref, Subslice { from: k, to: 0, from_end: true }])`.
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path,
                    mutable: false,
                } if path.as_slice() == [Proj::Deref] => {
                    if !du.def_kind(func, *v).is_some_and(|k| {
                        slice_view_parts(table, interns, k, func.values[*v].ty).is_some()
                    }) {
                        continue;
                    }
                    let Some(info) = views.get(v) else {
                        continue;
                    };
                    let Some(orig) = info.origin else {
                        continue;
                    };
                    let SliceOffset::Dynamic {
                        known_const: Some(k),
                        ..
                    } = orig.offset
                    else {
                        continue;
                    };
                    if k == 0 || func.values[res].ty != func.values[orig.src_slice].ty {
                        continue;
                    }
                    if matches!(
                        table.get(table.peeled(orig.elem_ty)).map(|d| &d.kind),
                        Some(TypeKind::Array { .. })
                    ) {
                        continue;
                    }
                    if !matches_len_minus_const(
                        func,
                        table,
                        interns,
                        du,
                        info.len,
                        orig.src_slice,
                        k,
                    ) {
                        continue;
                    }
                    if du
                        .def_block(orig.src_slice)
                        .is_some_and(|def_bb| cfg.doms.dominates(def_bb, bb))
                    {
                        rewrites.push((
                            bb,
                            op_idx,
                            SliceViewRewrite::ReplaceKind(OpKind::BorrowView {
                                root: Root::Value(orig.src_slice),
                                path: vec![
                                    Proj::Deref,
                                    Proj::Subslice {
                                        from: k,
                                        to: 0,
                                        from_end: true,
                                    },
                                ],
                                mutable: false,
                            }),
                        ));
                    }
                }
                // Rewrite 4: `Deref(ptr)` of `[u8; N]` (`1 <= N <= 8`) backed by immutable
                // `&[u8]` or `&[u8; M]` -> `N` byte loads + `Aggregate([u8; N])`, which PEA
                // immediately scalarizes (including `[u8; N] -> u16/u32/u64` transmutation via
                // `bytes_to_int`).
                OpKind::Deref(ptr) => {
                    if let Some(rewrite) =
                        plan_byte_array_deref(&ptr_ctx, cfg, ty_cache, bb, res, *ptr)
                    {
                        rewrites.push((bb, op_idx, rewrite));
                    }
                }
                _ => {}
            }
        }
    }
    rewrites
}

fn apply_slice_view_rewrites(
    func: &mut Func,
    mut rewrites: Vec<(RBlockId, usize, SliceViewRewrite)>,
) {
    // Apply in reverse `(bb, op_idx)` order so earlier op indices stay exact when splicing.
    rewrites.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    for (bb, op_idx, rewrite) in rewrites {
        match rewrite {
            SliceViewRewrite::ReplaceKind(new_kind) => {
                func.blocks[bb].plain_ops[op_idx].kind = new_kind;
            }
            SliceViewRewrite::ByteArrayLoad {
                src_slice,
                off,
                n,
                u8_ty,
                u8_ref_ty,
                arr_ty,
            } => {
                let origin = func.blocks[bb].plain_ops[op_idx].origin;
                let mut inserted = Vec::with_capacity((n as usize) * 4);
                let mut bytes = Vec::with_capacity(n as usize);
                for i in 0..n {
                    let elem_proj = match off {
                        ByteLoadOffset::Const(base_off) => Proj::ConstantIndex {
                            offset: base_off + i,
                            min_length: base_off + n,
                            from_end: false,
                        },
                        ByteLoadOffset::Dynamic {
                            val: dyn_off,
                            ty: off_ty,
                            width: off_width,
                        } => {
                            let idx = if i == 0 {
                                dyn_off
                            } else {
                                let k_id = func.push_value(off_ty, Carrier::Baseline, origin);
                                inserted.push(Op {
                                    result: Some(k_id),
                                    origin,
                                    kind: OpKind::Const(ConstTree::Scalar {
                                        bits: u128::from(i),
                                        width: off_width,
                                    }),
                                });
                                let sum_id = func.push_value(off_ty, Carrier::Baseline, origin);
                                inserted.push(Op {
                                    result: Some(sum_id),
                                    origin,
                                    kind: OpKind::Binary {
                                        op: BinaryOp::Add,
                                        l: dyn_off,
                                        r: k_id,
                                        ty: off_ty,
                                    },
                                });
                                sum_id
                            };
                            Proj::Index(idx)
                        }
                    };
                    let ptr_id = func.push_value(u8_ref_ty, Carrier::Baseline, origin);
                    let byte_id = func.push_value(u8_ty, Carrier::Baseline, origin);
                    inserted.push(Op {
                        result: Some(ptr_id),
                        origin,
                        kind: OpKind::BorrowView {
                            root: Root::Value(src_slice),
                            path: vec![Proj::Deref, elem_proj],
                            mutable: false,
                        },
                    });
                    inserted.push(Op {
                        result: Some(byte_id),
                        origin,
                        kind: OpKind::Deref(ptr_id),
                    });
                    bytes.push(byte_id);
                }
                func.blocks[bb].plain_ops[op_idx].kind = OpKind::Aggregate {
                    ty: arr_ty,
                    variant: 0,
                    active_field: None,
                    fields: bytes,
                };
                func.blocks[bb].plain_ops.splice(op_idx..op_idx, inserted);
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "shares caller-managed Cfg, PeaPresence, and DefUseCache across PrePea/PostPea phases"
)]
pub(super) fn forward_slice_views_with_presence(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    interns: Option<&Interns>,
    cfg: &Cfg,
    phase: SliceForwardPhase,
    presence: PeaPresence,
    pre_slice_clean: bool,
    du_cache: &mut DefUseCache,
) -> bool {
    let mut ty_cache = TypeLookupCache::default();
    let mut pre_mutated = false;
    if !(phase == SliceForwardPhase::PostPea && pre_slice_clean) {
        if phase == SliceForwardPhase::PrePea
            && presence.needs_decompose_byte_ptr_stores()
            && decompose_byte_ptr_stores(func, table, cfg, du_cache, &mut ty_cache)
        {
            pre_mutated = true;
        }
        if (pre_mutated || presence.has(PeaPresence::PREFIX_CAST_ARRAY))
            && shrink_prefix_cast_arrays(func, table, du_cache)
        {
            pre_mutated = true;
        }
        if (pre_mutated || presence.has(PeaPresence::LOCAL_RAW_PTR))
            && upgrade_local_raw_ptrs(func, table, &mut ty_cache)
        {
            du_cache.invalidate();
            pre_mutated = true;
        }
    }
    let folded_fields = if phase == SliceForwardPhase::PostPea
        && (pre_mutated
            || (presence.has(PeaPresence::FIELD) && presence.has(PeaPresence::AGGREGATE)))
    {
        fold_immutable_aggregate_fields(func, table, cfg, du_cache)
    } else {
        false
    };
    let pre_changed = pre_mutated || folded_fields;
    if phase == SliceForwardPhase::PostPea && pre_slice_clean && !folded_fields {
        return false;
    }
    let (has_slice_view, has_byte_array_deref) = if !pre_mutated {
        (
            presence.has(PeaPresence::SLICE_VIEW),
            presence.has(PeaPresence::BYTE_ARRAY_DEREF),
        )
    } else {
        scan_slice_view_presence(func, table, interns)
    };
    if !has_slice_view && !has_byte_array_deref {
        return pre_changed;
    }

    let rewrites = {
        let du = du_cache.get(func);
        collect_slice_view_rewrites(func, table, interns, cfg, du, &mut ty_cache, has_slice_view)
    };
    if rewrites.is_empty() {
        return pre_changed;
    }
    apply_slice_view_rewrites(func.raw_mut(), rewrites);
    du_cache.invalidate();
    true
}

fn is_pure_address_proj(table: &TypeTable, root_ty: TypeId, path: &[Proj]) -> bool {
    match path {
        [Proj::Deref]
        | [Proj::Deref, Proj::Subslice { .. } | Proj::Index(_) | Proj::ConstantIndex { .. }] => {
            true
        }
        // Any non-empty chain of transparent field projections (`&Node` -> `&Rc<NodeInner>`, etc.)
        // is a zero-read pure address retype regardless of `Thin` vs `Slot` pointer form.
        [Proj::Deref, rest @ ..]
            if !rest.is_empty()
                && table.pointee(root_ty).is_some_and(|pt| {
                    resolve_transparent_field_projs(table, pt, rest).is_some()
                }) =>
        {
            true
        }
        // `&(*ptr).field` is a pure address computation (no memory deref) only when `ptr` is an
        // immutable `PointerForm::Thin` reference (the JS object itself) AND the projected field
        // is direct (`!table.is_indirect(ty)`), so the resulting reference lowers to `{ $b: ptr,
        // $o: "field" }` without reading `ptr.field` (sound even under interior mutability).
        [Proj::Deref, Proj::Field { ty, .. }] => {
            !table.is_indirect(*ty)
                && peeled_desc(table, root_ty).is_some_and(|desc| {
                    matches!(desc.kind, TypeKind::Reference { mutable: false, .. })
                        && matches!(desc.js.shape, JsShape::Pointer(PointerForm::Thin))
                })
        }
        _ => false,
    }
}

/// Pure, zero-heap-read, zero-side-effect mutable `PointerForm::Slot` address projection
/// (`&mut slice[i]`, `&mut arr[i]`, `&mut (*ptr).field` on a non-union thin struct ref, or
/// transparent field retypes). Rejects `PointerForm::Thin` (which reads the array/object slot
/// in JS), unions (whose mutable borrow clears sibling fields), and `str` (which detaches or
/// converts to mutable bytes).
fn is_pure_mut_slot_address_proj(
    table: &TypeTable,
    root_ty: TypeId,
    path: &[Proj],
    res_ty: TypeId,
) -> bool {
    let Some(res_desc) = peeled_desc(table, res_ty) else {
        return false;
    };
    if res_desc.js.pointer_form() != Some(PointerForm::Slot) {
        return false;
    }
    let Some(res_pt) = table.pointee(res_ty) else {
        return false;
    };
    let is_str_or_union = |ty: TypeId| {
        table.crosses_transparent_union(ty)
            || matches!(
                peeled_desc(table, ty).map(|d| &d.kind),
                Some(
                    TypeKind::Str
                        | TypeKind::Adt {
                            kind: AdtKind::Union { .. },
                            ..
                        }
                )
            )
    };
    if table.is_indirect(res_pt) || is_str_or_union(res_pt) {
        return false;
    }
    let Some(root_desc) = peeled_desc(table, root_ty) else {
        return false;
    };
    if !matches!(
        root_desc.kind,
        TypeKind::Reference { .. } | TypeKind::RawPointer { .. }
    ) {
        return false;
    }
    let Some(root_pt) = table.pointee(root_ty) else {
        return false;
    };
    if is_str_or_union(root_pt) {
        return false;
    }
    match path {
        [Proj::Deref] | [Proj::Deref, Proj::Index(_) | Proj::ConstantIndex { .. }] => true,
        [Proj::Deref, rest @ ..]
            if !rest.is_empty()
                && resolve_transparent_field_projs(table, root_pt, rest).is_some() =>
        {
            true
        }
        [Proj::Deref, Proj::Field { ty, .. }] => {
            !table.is_indirect(*ty)
                && matches!(root_desc.kind, TypeKind::Reference { .. })
                && matches!(root_desc.js.shape, JsShape::Pointer(PointerForm::Thin))
                && matches!(
                    peeled_desc(table, root_pt).map(|d| &d.kind),
                    Some(TypeKind::Adt {
                        kind: AdtKind::Struct { .. },
                        ..
                    })
                )
        }
        _ => false,
    }
}

/// Classification of a mutable `PointerForm::FatSlice` slice reborrow or subslice projection
/// (`&mut *slice`, `&mut slice[from..to]`, `&raw mut *slice`, `&raw mut slice[from..to]`).
///
/// Returns `Some(SinkKind::Pure)` when the projection is purely address arithmetic with zero
/// heap reads or byte-view initialization, `Some(SinkKind::MemRead)` when promoting a raw
/// `*mut [u8]`/`*mut [i8]` pointer into `&mut [u8]`/`&mut [i8]` (which lowers through
/// `__rt.byte_slice_ref` and must not cross intervening memory writes), or `None` otherwise.
fn classify_mut_slice_address_proj(
    table: &TypeTable,
    root_ty: TypeId,
    path: &[Proj],
    res_ty: TypeId,
) -> Option<SinkKind> {
    if !matches!(path, [Proj::Deref] | [Proj::Deref, Proj::Subslice { .. }]) {
        return None;
    }
    let res_desc = peeled_desc(table, res_ty)?;
    if res_desc.js.pointer_form() != Some(PointerForm::FatSlice) {
        return None;
    }
    let root_desc = peeled_desc(table, root_ty)?;
    if root_desc.js.pointer_form() != Some(PointerForm::FatSlice) {
        return None;
    }
    let (root_pt, res_pt) = (table.pointee(root_ty)?, table.pointee(res_ty)?);
    let (Some(TypeKind::Slice(r_elem)), Some(TypeKind::Slice(res_elem))) = (
        peeled_desc(table, root_pt).map(|d| &d.kind),
        peeled_desc(table, res_pt).map(|d| &d.kind),
    ) else {
        return None;
    };
    if table.peeled(*r_elem) != table.peeled(*res_elem)
        || table.crosses_transparent_union(*res_elem)
        || matches!(
            peeled_desc(table, *res_elem).map(|d| &d.kind),
            Some(TypeKind::Adt {
                kind: AdtKind::Union { .. },
                ..
            })
        )
    {
        return None;
    }
    let promotes_raw_byte_slice = matches!(root_desc.kind, TypeKind::RawPointer { .. })
        && matches!(res_desc.kind, TypeKind::Reference { .. })
        && matches!(
            peeled_desc(table, *res_elem).map(|d| &d.kind),
            Some(TypeKind::Integer {
                width: IntWidth::W8,
                ..
            })
        );
    Some(if promotes_raw_byte_slice {
        SinkKind::MemRead
    } else {
        SinkKind::Pure
    })
}

fn is_pure_local_array_view_path(func: &Func, path: &[Proj], moved: &BitSet<ValueId>) -> bool {
    match path {
        [] => true,
        [Proj::ConstantIndex { .. } | Proj::Subslice { .. }] => true,
        [Proj::Index(idx)] => {
            func.values
                .get(*idx)
                .is_some_and(|d| d.carrier == Carrier::Baseline)
                && !moved.contains(*idx)
        }
        _ => false,
    }
}

fn is_pure_scalar_array_aggregate(
    func: &Func,
    table: &TypeTable,
    res_ty: TypeId,
    op: &Op,
    moved: &BitSet<ValueId>,
) -> bool {
    let OpKind::Aggregate {
        ty,
        variant: 0,
        active_field: None,
        fields,
    } = &op.kind
    else {
        return false;
    };
    if *ty != res_ty || table.crosses_transparent_union(*ty) {
        return false;
    }
    let Some(TypeKind::Array { element, length }) = table.get(*ty).map(|d| &d.kind) else {
        return false;
    };
    if !(1..=8).contains(length) || fields.len() != *length as usize {
        return false;
    }
    // Check the unpeeled element descriptor so `UnsafeCell` / `Cell<T>` / `MaybeUninit<T>`
    // never qualify as a pure scalar array.
    let Some(elem_desc) = table.get(*element) else {
        return false;
    };
    if !matches!(elem_desc.kind, TypeKind::Integer { .. })
        || elem_desc.js.is_indirect
        || elem_desc.js.needs_clone
    {
        return false;
    }
    fields.iter().all(|&f| {
        func.values
            .get(f)
            .is_some_and(|d| d.carrier == Carrier::Baseline)
            && !moved.contains(f)
    })
}

fn is_pure_int_to_byte_array_transmute(
    func: &Func,
    table: &TypeTable,
    res_ty: TypeId,
    op: &Op,
    moved: &BitSet<ValueId>,
) -> bool {
    let OpKind::Cast {
        kind: CastKind::Transmute,
        from,
        to,
        v,
    } = &op.kind
    else {
        return false;
    };
    if *to != res_ty || table.is_indirect(*from) || table.crosses_transparent_union(*to) {
        return false;
    }
    if !func
        .values
        .get(*v)
        .is_some_and(|d| d.carrier == Carrier::Baseline)
        || moved.contains(*v)
    {
        return false;
    }
    let Some((_, bits)) = table.int_info(*from) else {
        return false;
    };
    if !matches!(bits, 8 | 16 | 32 | 64) {
        return false;
    }
    let Some(TypeKind::Array { element, length }) = table.get(*to).map(|d| &d.kind) else {
        return false;
    };
    if !(1..=8).contains(length) || *length * 8 != u64::from(bits) {
        return false;
    }
    let Some(elem_desc) = table.get(*element) else {
        return false;
    };
    matches!(
        elem_desc.kind,
        TypeKind::Integer {
            width: IntWidth::W8,
            ..
        }
    ) && !elem_desc.js.is_indirect
        && !elem_desc.js.needs_clone
}

/// Whether `op` is a pure, non-dropping, non-escaping small closure `Aggregate` (`<= 4` upvars)
/// whose upvar values are neither moved nor mutated, so it can safely sink down the dominator tree
/// into a cold branch without changing JS or value semantics.
fn is_pure_small_closure_aggregate(
    func: &Func,
    table: &TypeTable,
    res_ty: TypeId,
    op: &Op,
    moved: &BitSet<ValueId>,
    mutated_or_stored: &BitSet<ValueId>,
) -> bool {
    let OpKind::Aggregate {
        ty,
        variant: 0,
        active_field: None,
        fields,
    } = &op.kind
    else {
        return false;
    };
    if *ty != res_ty || fields.is_empty() || fields.len() > 4 {
        return false;
    }
    let Some(desc) = table.get(res_ty) else {
        return false;
    };
    if !desc.layout.is_sized()
        || desc.layout.is_zst()
        || desc.layout.needs_drop()
        || desc.js.crosses_transparent_union
    {
        return false;
    }
    let TypeKind::Closure { upvars, .. } = &desc.kind else {
        return false;
    };
    if upvars.len() != fields.len() {
        return false;
    }
    fields.iter().all(|&f| {
        !moved.contains(f)
            && !mutated_or_stored.contains(f)
            && func
                .values
                .get(f)
                .is_some_and(|d| d.carrier == Carrier::Baseline)
    })
}

fn is_unsize_ptr_or_rc_box_ty(table: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = peeled_desc(table, ty) else {
        return false;
    };
    if matches!(
        desc.kind,
        TypeKind::Reference { .. } | TypeKind::RawPointer { .. }
    ) {
        return !desc.js.needs_clone;
    }
    desc.layout.is_sized()
        && !desc.layout.is_zst()
        && desc.boundary() == PinnedBoundary::None
        && desc.abi() == NominalAbi::Rust
        && desc.allocator() == AllocatorIdentity::Global
        && !desc.js.needs_clone
        && matches!(
            desc.candidate(),
            RepresentationCandidate::Rc
                | RepresentationCandidate::Arc
                | RepresentationCandidate::Box
        )
}

fn is_pure_cold_aggregate(
    func: &Func,
    table: &TypeTable,
    res_ty: TypeId,
    op: &Op,
    moved: &BitSet<ValueId>,
    mutated_base: &BitSet<ValueId>,
) -> bool {
    let OpKind::Aggregate {
        ty,
        active_field: None,
        fields,
        ..
    } = &op.kind
    else {
        return false;
    };
    if *ty != res_ty || fields.len() > 8 {
        return false;
    }
    let Some(desc) = table.get(res_ty) else {
        return false;
    };
    if !desc.layout.is_sized()
        || desc.layout.is_zst()
        || desc.boundary() != PinnedBoundary::None
        || desc.js.crosses_transparent_union
    {
        return false;
    }
    fields.iter().all(|&f| {
        !moved.contains(f)
            && !mutated_base.contains(f)
            && func
                .values
                .get(f)
                .is_some_and(|d| d.carrier == Carrier::Baseline && !table.needs_clone(d.ty))
    })
}

struct SinkFacts {
    moved: BitSet<ValueId>,
    escaped_for_view: BitSet<ValueId>,
    local_scalar_array: BitSet<ValueId>,
    local_pure_closure: BitSet<ValueId>,
    local_pure_alloc: BitSet<ValueId>,
}

fn collect_sink_facts(func: &Func, table: &TypeTable) -> SinkFacts {
    let n = func.values.len();
    let mut moved: BitSet<ValueId> = BitSet::with_capacity(n);
    let mut mutated_or_stored: BitSet<ValueId> = BitSet::with_capacity(n);
    let mut mutated_base: BitSet<ValueId> = BitSet::with_capacity(n);
    let mut escaped_for_view: BitSet<ValueId> = BitSet::with_capacity(n);
    let mut has_alloc_candidate = false;

    let mark = |flags: &mut BitSet<ValueId>, v: ValueId| {
        if func.values.get(v).is_some() {
            flags.insert(v);
        }
    };

    for block in &func.blocks {
        for op in block.all_ops() {
            if let Some(v) = op.kind.moved() {
                mark(&mut moved, v);
            }
            match &op.kind {
                OpKind::Aggregate { .. }
                | OpKind::Cast {
                    kind:
                        CastKind::Transmute | CastKind::PointerCoercion | CastKind::DynUpcast { .. },
                    ..
                } => {
                    has_alloc_candidate = true;
                    op.kind.for_each_use(|v| mark(&mut escaped_for_view, v));
                }
                OpKind::Call {
                    semantic:
                        CallSemantic::Standard(
                            StandardOperation::RcNew | StandardOperation::NativeRcNew,
                        ),
                    ..
                } => {
                    has_alloc_candidate = true;
                    op.kind.for_each_use(|v| mark(&mut escaped_for_view, v));
                }
                OpKind::NativeRc(rc)
                    if matches!(rc.action, mires_jir_ssa::repr::NativeRcAction::New { .. }) =>
                {
                    has_alloc_candidate = true;
                    op.kind.for_each_use(|v| mark(&mut escaped_for_view, v));
                }
                OpKind::SetField { base, v, .. } => {
                    mark(&mut mutated_or_stored, *base);
                    mark(&mut mutated_or_stored, *v);
                    mark(&mut mutated_base, *base);
                    mark(&mut escaped_for_view, *base);
                    mark(&mut escaped_for_view, *v);
                }
                OpKind::SetDiscriminant { base, .. } => {
                    mark(&mut mutated_or_stored, *base);
                    mark(&mut mutated_base, *base);
                    mark(&mut escaped_for_view, *base);
                }
                OpKind::StoreThrough { ptr, v } => {
                    mark(&mut mutated_or_stored, *ptr);
                    mark(&mut mutated_or_stored, *v);
                    mark(&mut escaped_for_view, *ptr);
                    mark(&mut escaped_for_view, *v);
                }
                OpKind::BorrowView {
                    root: Root::Value(r),
                    path,
                    mutable,
                }
                | OpKind::RawView {
                    root: Root::Value(r),
                    path,
                    mutable,
                } => {
                    if *mutable || matches!(op.kind, OpKind::RawView { .. }) {
                        mark(&mut mutated_base, *r);
                    }
                    if *mutable {
                        mark(&mut mutated_or_stored, *r);
                        mark(&mut escaped_for_view, *r);
                    }
                    for proj in path {
                        if let Proj::Index(idx) = proj {
                            mark(&mut escaped_for_view, *idx);
                        }
                    }
                }
                OpKind::Copy(_) | OpKind::Field { .. } => {}
                OpKind::Drop { glue, .. } => {
                    if *glue != DropGlue::None {
                        op.kind.for_each_use(|v| {
                            mark(&mut mutated_or_stored, v);
                            mark(&mut mutated_base, v);
                            mark(&mut escaped_for_view, v);
                        });
                    }
                }
                _ => {
                    op.kind.for_each_use(|v| mark(&mut escaped_for_view, v));
                }
            }
        }
        block.term.for_each_use(|v| mark(&mut escaped_for_view, v));
    }

    let mut local_scalar_array: BitSet<ValueId> = BitSet::with_capacity(n);
    let mut local_pure_closure: BitSet<ValueId> = BitSet::with_capacity(n);
    let mut local_pure_alloc: BitSet<ValueId> = BitSet::with_capacity(n);
    if has_alloc_candidate {
        for block in &func.blocks {
            for op in &block.plain_ops {
                let Some(res) = op.result else {
                    continue;
                };
                let Some(res_def) = func.values.get(res) else {
                    continue;
                };
                if res_def.carrier != Carrier::Baseline {
                    continue;
                }
                match &op.kind {
                    OpKind::Call {
                        semantic:
                            CallSemantic::Standard(
                                StandardOperation::RcNew | StandardOperation::NativeRcNew,
                            ),
                        args,
                        ..
                    } if args.len() == 1 => {
                        let arg = args[0];
                        if let Some(arg_def) = func.values.get(arg) {
                            let arg_ok = arg_def.carrier == Carrier::Baseline
                                && (table.is_zst(arg_def.ty)
                                    || (!table.needs_clone(arg_def.ty)
                                        && !table
                                            .get(arg_def.ty)
                                            .is_some_and(|d| d.layout.needs_drop())
                                        && !moved.contains(arg)
                                        && !mutated_or_stored.contains(arg)));
                            if arg_ok {
                                local_pure_alloc.insert(res);
                            }
                        }
                    }
                    OpKind::NativeRc(rc)
                        if matches!(rc.action, mires_jir_ssa::repr::NativeRcAction::New { .. }) =>
                    {
                        if let mires_jir_ssa::repr::NativeRcAction::New { val: arg } = rc.action {
                            if let Some(arg_def) = func.values.get(arg) {
                                let arg_ok = arg_def.carrier == Carrier::Baseline
                                    && (table.is_zst(arg_def.ty)
                                        || (!table.needs_clone(arg_def.ty)
                                            && !table
                                                .get(arg_def.ty)
                                                .is_some_and(|d| d.layout.needs_drop())
                                            && !moved.contains(arg)
                                            && !mutated_or_stored.contains(arg)));
                                if arg_ok {
                                    local_pure_alloc.insert(res);
                                }
                            }
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion | CastKind::DynUpcast { .. },
                        v,
                        from,
                        to,
                    } => {
                        if func
                            .values
                            .get(*v)
                            .is_some_and(|d| d.carrier == Carrier::Baseline)
                            && !moved.contains(*v)
                            && !mutated_base.contains(*v)
                            && is_unsize_ptr_or_rc_box_ty(table, *from)
                            && !is_thin_ref_to_raw_box_cast(table, *from, *to)
                        {
                            local_pure_alloc.insert(res);
                        }
                    }
                    _ => {
                        if !mutated_or_stored.contains(res) {
                            if is_pure_scalar_array_aggregate(func, table, res_def.ty, op, &moved)
                                || is_pure_int_to_byte_array_transmute(
                                    func, table, res_def.ty, op, &moved,
                                )
                            {
                                local_scalar_array.insert(res);
                                continue;
                            }
                            if is_pure_small_closure_aggregate(
                                func,
                                table,
                                res_def.ty,
                                op,
                                &moved,
                                &mutated_or_stored,
                            ) {
                                local_pure_closure.insert(res);
                                continue;
                            }
                        }
                        if !mutated_base.contains(res)
                            && is_pure_cold_aggregate(
                                func,
                                table,
                                res_def.ty,
                                op,
                                &moved,
                                &mutated_base,
                            )
                        {
                            local_pure_alloc.insert(res);
                        }
                    }
                }
            }
        }
    }

    SinkFacts {
        moved,
        escaped_for_view,
        local_scalar_array,
        local_pure_closure,
        local_pure_alloc,
    }
}

fn is_sinkable_pure_intrinsic(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    name: StrId,
    args: &[ValueId],
    res_ty: TypeId,
) -> bool {
    let Some(iname) = interns.and_then(|i| i.str(name)) else {
        return false;
    };
    let arg_ty = |idx: usize| {
        args.get(idx)
            .and_then(|v| func.values.get(*v))
            .map(|d| d.ty)
    };
    match iname {
        "aggregate_raw_ptr" => args.len() == 2 && slice_pointee_elem(table, res_ty).is_some(),
        "offset" | "arith_offset" | "ptr_mask" => {
            args.len() == 2 && arg_ty(0).and_then(|ty| table.pointee(ty)).is_some()
        }
        "ptr_metadata" => {
            args.len() == 1
                && arg_ty(0)
                    .and_then(|ty| table.pointee(ty))
                    .is_some_and(|pointee| {
                        matches!(
                            peeled_desc(table, pointee).map(|d| &d.kind),
                            Some(TypeKind::Slice(_) | TypeKind::Dynamic { .. } | TypeKind::Str)
                        ) || table.get(pointee).is_some_and(|d| d.layout.is_sized())
                            || table.unsized_tail(pointee).is_some()
                    })
        }
        "wrapping_add" | "unchecked_add" | "wrapping_sub" | "unchecked_sub" | "wrapping_mul"
        | "unchecked_mul" => {
            args.len() == 2
                && arg_ty(0).is_some_and(|ty| table.int_info(ty).is_some())
                && arg_ty(1).is_some_and(|ty| table.int_info(ty).is_some())
                && table.int_info(res_ty).is_some()
        }
        "likely" | "unlikely" => args.len() == 1,
        _ => false,
    }
}

/// True iff `CastKind::Transmute` from `from` to `to` is a pure layout-preserving pointer
/// transmute between same-pointee pointer/reference/transparent-pointer types with identical
/// `PointerForm` and `!needs_clone(to)` (e.g. `NonNull<T>` <-> `*const T` <-> `&T`).
fn is_pure_ptr_transmute(table: &TypeTable, from: TypeId, to: TypeId) -> bool {
    let (Some((from_pt, _, _)), Some((to_pt, _, _))) = (table.ptr_info(from), table.ptr_info(to))
    else {
        return false;
    };
    if table.peeled(from_pt) != table.peeled(to_pt) || table.needs_clone(to) {
        return false;
    }
    let from_form = peeled_desc(table, from).and_then(|d| d.js.pointer_form());
    let to_form = peeled_desc(table, to).and_then(|d| d.js.pointer_form());
    from_form.is_some() && from_form == to_form
}

/// Like [`is_pure_ptr_transmute`], restricted to `PointerForm::Slot` and returning whether `to`
/// (after transparent peeling) is a mutable reference (`&mut T`).
fn is_pure_slot_ptr_transmute(table: &TypeTable, from: TypeId, to: TypeId) -> Option<bool> {
    if !is_pure_ptr_transmute(table, from, to) {
        return None;
    }
    let to_desc = peeled_desc(table, to)?;
    if to_desc.js.pointer_form() != Some(PointerForm::Slot) {
        return None;
    }
    let to_is_mut_ref = matches!(to_desc.kind, TypeKind::Reference { mutable: true, .. });
    Some(to_is_mut_ref)
}

/// True when converting `from` -> `to` promotes a thin JS reference (`&T`, represented as the
/// bare JS object itself) into a raw pointer (`*const/mut ...`), which lowers through
/// `ref_to_raw` / `__rt.box(v)` and reads/mutates `_boxes` and live `slot.$b[slot.$o]` ownership.
fn is_thin_ref_to_raw_box_cast(table: &TypeTable, from: TypeId, to: TypeId) -> bool {
    let Some(from_desc) = peeled_desc(table, from) else {
        return false;
    };
    let Some(to_desc) = peeled_desc(table, to) else {
        return false;
    };
    matches!(from_desc.kind, TypeKind::Reference { .. })
        && from_desc.js.pointer_form() == Some(PointerForm::Thin)
        && matches!(to_desc.kind, TypeKind::RawPointer { .. })
}

/// True when `OpKind::RawView` takes a raw pointer to the thin JS reference object itself
/// (`&raw const *r` or transparent wrapper projections over `*r`), lowering via `ref_to_raw` /
/// `__rt.box(v)` rather than constructing a direct `{ $b, $o }` index/field slot.
fn is_thin_ref_raw_view_box(
    table: &TypeTable,
    src_ty: TypeId,
    path: &[Proj],
    res_ty: TypeId,
) -> bool {
    if !is_thin_ref_to_raw_box_cast(table, src_ty, res_ty) {
        return false;
    }
    match path {
        [Proj::Deref] => true,
        [Proj::Deref, rest @ ..] => {
            !rest.is_empty()
                && table
                    .pointee(src_ty)
                    .is_some_and(|pt| resolve_transparent_field_projs(table, pt, rest).is_some())
        }
        _ => false,
    }
}

/// Pure, non-throwing `CastKind::PtrToPtr` casts that neither consult `_boxes` via `ref_to_raw`
/// nor inspect/retype `p.$b[p.$o]` (`unwindow`, `_retype`, byte views, field views).
fn is_sinkable_ptr_to_ptr_cast(table: &TypeTable, from: TypeId, to: TypeId) -> bool {
    if is_thin_ref_to_raw_box_cast(table, from, to) {
        return false;
    }
    if crate::opt::gvn::is_pure_str_to_bytes_cast(table, CastKind::PtrToPtr, from, to) {
        return true;
    }
    let (Some(from_pt), Some(to_pt)) = (table.pointee(from), table.pointee(to)) else {
        return false;
    };
    let from_peeled = table.peeled(from_pt);
    let to_peeled = table.peeled(to_pt);
    if from_peeled == to_peeled {
        return true;
    }
    if let Some(TypeKind::Slice(elem)) = table.get(from_peeled).map(|d| &d.kind) {
        if table.peeled(*elem) == to_peeled {
            return true;
        }
    }
    table.is_zst(to_peeled)
}

fn is_ptr_or_fn_ptr_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        peeled_desc(table, ty).map(|d| &d.kind),
        Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. } | TypeKind::FnPtr { .. })
    )
}

/// Sinking safety class of an SSA op.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SinkKind {
    /// Zero-memory-read pure op (or local pure alloc): independent of intervening heap mutations.
    Pure,
    /// Non-throwing, non-mutating memory-reading op (`NativeVec`/`SoaVec` views & queries,
    /// read-only `Field`, raw-to-mut byte-slice reborrow): MUST only sink when no path from
    /// `(def_bb, def_oi)` to `target_bb` can mutate memory (`may_mutate_memory()` / `Invoke`)
    /// and `target_bb` cannot re-enter itself without passing through `def_bb`.
    MemRead,
}

/// Precomputed bitsets of cross-block sinkable values and the subset requiring memory-write
/// freedom along every path from `def_bb` to `target_bb`.
struct SinkCandidates {
    sinkable: BitSet<ValueId>,
    mem_read: BitSet<ValueId>,
}

fn classify_sinkable_op(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    facts: &SinkFacts,
    op: &Op,
) -> Option<SinkKind> {
    let res = op.result?;
    let res_def = func.values.get(res)?;
    if res_def.carrier != Carrier::Baseline {
        return None;
    }
    if facts.local_pure_alloc.contains(res) {
        return Some(SinkKind::Pure);
    }
    match &op.kind {
        OpKind::SliceView { .. } => Some(SinkKind::Pure),
        OpKind::Intrinsic { name, args, .. } => {
            is_sinkable_pure_intrinsic(func, table, interns, *name, args, res_def.ty)
                .then_some(SinkKind::Pure)
        }
        OpKind::Aggregate { .. } => (facts.local_scalar_array.contains(res)
            || facts.local_pure_closure.contains(res))
        .then_some(SinkKind::Pure),
        OpKind::Cast {
            kind: CastKind::Transmute,
            from,
            to,
            ..
        } => (facts.local_scalar_array.contains(res) || is_pure_ptr_transmute(table, *from, *to))
            .then_some(SinkKind::Pure),
        OpKind::Copy(_) | OpKind::Move(_) => {
            let ok = match table.get(res_def.ty) {
                None => true,
                Some(desc) => {
                    if !desc.js.needs_clone {
                        true
                    } else {
                        let peeled = if desc.js.peeled == res_def.ty {
                            Some(desc)
                        } else {
                            table.get(desc.js.peeled)
                        };
                        matches!(
                            peeled.map(|d| &d.kind),
                            Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
                        )
                    }
                }
            };
            ok.then_some(SinkKind::Pure)
        }
        OpKind::BorrowView {
            root: Root::Value(v),
            path,
            mutable,
        }
        | OpKind::RawView {
            root: Root::Value(v),
            path,
            mutable,
        } => {
            let is_raw_view = matches!(op.kind, OpKind::RawView { .. });
            if *mutable {
                let d = func.values.get(*v)?;
                if d.carrier != Carrier::Baseline
                    || facts.moved.contains(*v)
                    || (is_raw_view && is_thin_ref_raw_view_box(table, d.ty, path, res_def.ty))
                    || path
                        .iter()
                        .any(|p| matches!(p, Proj::Index(idx) if facts.moved.contains(*idx)))
                {
                    return None;
                }
                if is_pure_mut_slot_address_proj(table, d.ty, path, res_def.ty) {
                    return Some(SinkKind::Pure);
                }
                classify_mut_slice_address_proj(table, d.ty, path, res_def.ty)
            } else {
                let is_ptr_deref = func.values.get(*v).is_some_and(|d| {
                    is_pure_address_proj(table, d.ty, path)
                        && matches!(
                            peeled_desc(table, d.ty).map(|td| &td.kind),
                            Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
                        )
                        && (!is_raw_view
                            || !is_thin_ref_raw_view_box(table, d.ty, path, res_def.ty))
                });
                let is_immutable_local_arr_view = {
                    facts.local_scalar_array.contains(*v)
                        && !facts.escaped_for_view.contains(*v)
                        && !facts.moved.contains(*v)
                        && is_pure_local_array_view_path(func, path, &facts.moved)
                };
                (is_ptr_deref || is_immutable_local_arr_view).then_some(SinkKind::Pure)
            }
        }
        OpKind::NativeVec(nv) => match nv.action {
            NativeVecAction::AsSlice { vec }
            | NativeVecAction::AsMutSlice { vec }
            | NativeVecAction::AsPtr { vec }
            | NativeVecAction::AsMutPtr { vec }
            | NativeVecAction::Len { vec }
            | NativeVecAction::IsEmpty { vec }
            | NativeVecAction::Capacity { vec }
                if func
                    .values
                    .get(vec)
                    .is_some_and(|d| d.carrier == Carrier::Baseline)
                    && !facts.moved.contains(vec) =>
            {
                Some(SinkKind::MemRead)
            }
            _ => None,
        },
        OpKind::SoaVec(soa) => match soa.action {
            SoaVecAction::SliceGetUnchecked { slice, index }
                if func
                    .values
                    .get(slice)
                    .is_some_and(|d| d.carrier == Carrier::Baseline)
                    && func
                        .values
                        .get(index)
                        .is_some_and(|d| d.carrier == Carrier::Baseline)
                    && !facts.moved.contains(slice)
                    && !facts.moved.contains(index) =>
            {
                Some(SinkKind::Pure)
            }
            SoaVecAction::AsSlice { vec }
            | SoaVecAction::AsMutSlice { vec }
            | SoaVecAction::AsPtr { vec }
            | SoaVecAction::AsMutPtr { vec }
            | SoaVecAction::Capacity { vec }
                if func
                    .values
                    .get(vec)
                    .is_some_and(|d| d.carrier == Carrier::Baseline)
                    && !facts.moved.contains(vec) =>
            {
                Some(SinkKind::MemRead)
            }
            _ => None,
        },
        OpKind::Field { base, .. } => func
            .values
            .get(*base)
            .is_some_and(|d| {
                d.carrier == Carrier::Baseline
                    && !facts.moved.contains(*base)
                    && !table.crosses_transparent_union(d.ty)
                    && !table.crosses_transparent_union(res_def.ty)
                    && !matches!(
                        peeled_desc(table, d.ty).map(|td| &td.kind),
                        Some(TypeKind::Adt {
                            kind: AdtKind::Union { .. },
                            ..
                        })
                    )
            })
            .then_some(SinkKind::MemRead),
        OpKind::Cast {
            kind: CastKind::Subtype | CastKind::IntToInt,
            ..
        } => Some(SinkKind::Pure),
        OpKind::Cast {
            kind: CastKind::PointerCoercion,
            from,
            to,
            ..
        } => (!is_thin_ref_to_raw_box_cast(table, *from, *to)).then_some(SinkKind::Pure),
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            from,
            to,
            ..
        } => is_sinkable_ptr_to_ptr_cast(table, *from, *to).then_some(SinkKind::Pure),
        OpKind::Unary {
            op: UnaryOp::PtrMetadata | UnaryOp::Not | UnaryOp::Neg,
            ..
        } => Some(SinkKind::Pure),
        OpKind::Binary {
            op:
                BinaryOp::Offset
                | BinaryOp::Add
                | BinaryOp::AddUnchecked
                | BinaryOp::Sub
                | BinaryOp::SubUnchecked
                | BinaryOp::Mul
                | BinaryOp::MulUnchecked
                | BinaryOp::BitAnd
                | BinaryOp::BitOr
                | BinaryOp::BitXor
                | BinaryOp::Shl
                | BinaryOp::ShlUnchecked
                | BinaryOp::Shr
                | BinaryOp::ShrUnchecked,
            ..
        } => Some(SinkKind::Pure),
        OpKind::Binary {
            op:
                BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge,
            ty,
            ..
        } => (!is_ptr_or_fn_ptr_ty(table, *ty)).then_some(SinkKind::Pure),
        _ => None,
    }
}

/// Fast O(Ops) check for whether any sinkable op is used exclusively outside its defining block.
/// The first op sunk by [`sink_pure_ops`] must satisfy this (any use inside `def_bb` pins
/// `lca == def_bb`), so returning `None` avoids building [`Cfg`] and `natural_loops` completely.
/// When `Some(candidates)` is returned, `sink_pure_ops_checked` reuses the precomputed masks.
fn find_cross_block_sinkable(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
) -> Option<SinkCandidates> {
    if func.blocks.len() <= 1 {
        return None;
    }
    let facts = collect_sink_facts(func, table);
    let n_values = func.values.len();
    let mut sinkable_def: IndexVec<ValueId, Option<(RBlockId, SinkKind)>> =
        IndexVec::from_elem(None, n_values);
    let mut any_sinkable = false;
    for (bb, block) in func.blocks.iter_enumerated() {
        for op in &block.plain_ops {
            if let Some(kind) = classify_sinkable_op(func, table, interns, &facts, op) {
                if let Some(val) = op.result {
                    if let Some(slot) = sinkable_def.get_mut(val) {
                        *slot = Some((bb, kind));
                        any_sinkable = true;
                    }
                }
            }
        }
    }
    if !any_sinkable {
        return None;
    }
    const USED_IN_DEF: u8 = 1;
    const USED_OUTSIDE: u8 = 2;
    let mut use_flags: IndexVec<ValueId, u8> = IndexVec::from_elem(0, n_values);
    for (bb, block) in func.blocks.iter_enumerated() {
        let mut mark = |v: ValueId| {
            if let Some(&Some((def_bb, _))) = sinkable_def.get(v) {
                use_flags[v] |= if def_bb == bb {
                    USED_IN_DEF
                } else {
                    USED_OUTSIDE
                };
            }
        };
        for op in &block.plain_ops {
            if matches!(
                &op.kind,
                OpKind::Drop {
                    root: Root::Value(_),
                    path,
                    glue: DropGlue::None,
                } if path.is_empty()
            ) {
                continue;
            }
            op.kind.for_each_use(&mut mark);
        }
        if let Some(inv_op) = block.invoke_op() {
            inv_op.kind.for_each_use(&mut mark);
        }
        block.term.for_each_use(&mut mark);
    }
    if !use_flags.as_slice().contains(&USED_OUTSIDE) {
        return None;
    }
    let mut sinkable: BitSet<ValueId> = BitSet::with_capacity(n_values);
    let mut mem_read: BitSet<ValueId> = BitSet::with_capacity(n_values);
    for (v, def_info) in sinkable_def.iter_enumerated() {
        if let Some((_, kind)) = *def_info {
            sinkable.insert(v);
            if kind == SinkKind::MemRead {
                mem_read.insert(v);
            }
        }
    }
    Some(SinkCandidates { sinkable, mem_read })
}

/// Clamps `lca` outside every natural loop that does not contain `origin_bb`, and never sinks
/// to a strictly deeper natural-loop nesting depth.
fn clamp_sink_target_outside_loops(
    cfg: &Cfg,
    loop_info: &crate::analysis::graph::LoopInfo,
    loop_members: &[BitSet<RBlockId>],
    origin_bb: RBlockId,
    lca: RBlockId,
) -> RBlockId {
    let mut target = lca;
    if !loop_members.is_empty() {
        let origin_depth = loop_info.depth(origin_bb);
        while target != origin_bb {
            let enters_new_loop = loop_info.depth(target) > origin_depth
                || loop_members
                    .iter()
                    .any(|members| members.contains(target) && !members.contains(origin_bb));
            if !enters_new_loop {
                break;
            }
            match cfg.doms.idom[target] {
                Some(parent) => target = parent,
                None => return origin_bb,
            }
        }
    }
    target
}

/// Fast pre-`Cfg` check for whether [`sink_cold_single_store_cells`] has any boxed cell candidate.
fn has_boxed_cell_sink_candidate(func: &Func, table: &TypeTable) -> bool {
    func.blocks.len() > 1
        && func
            .cells
            .iter()
            .any(|cell| cell.boxed && !table.needs_clone(cell.ty))
}

/// Fast pre-`Cfg` check for whether [`sink_cold_cell_allocs`] has any `CellId` with a unique
/// `CellAlloc` in some block `D` and at least one real use strictly outside `D` (with zero real
/// uses in `D`).
fn has_cell_alloc_sink_candidate(func: &Func) -> bool {
    if func.blocks.len() <= 1 || func.cells.is_empty() {
        return false;
    }
    let n_cells = func.cells.len();
    let mut alloc_bb: Vec<Option<RBlockId>> = vec![None; n_cells];
    let mut alloc_multi: Vec<bool> = vec![false; n_cells];
    for (bb, block) in func.blocks.iter_enumerated() {
        for op in &block.plain_ops {
            if let OpKind::CellAlloc(c) = op.kind {
                let ci = c.0 as usize;
                if ci < n_cells {
                    if alloc_bb[ci].is_some() {
                        alloc_multi[ci] = true;
                    } else {
                        alloc_bb[ci] = Some(bb);
                    }
                }
            }
        }
        if let Some(inv) = block.invoke_op() {
            if let OpKind::CellAlloc(c) = inv.kind {
                let ci = c.0 as usize;
                if ci < n_cells {
                    alloc_multi[ci] = true;
                }
            }
        }
    }
    let mut used_in_alloc: Vec<bool> = vec![false; n_cells];
    let mut used_outside: Vec<bool> = vec![false; n_cells];
    for (bb, block) in func.blocks.iter_enumerated() {
        for op in block.all_ops() {
            let cell = match &op.kind {
                OpKind::CellStore { cell, .. }
                | OpKind::CellLoad(cell)
                | OpKind::BorrowView {
                    root: Root::Cell(cell),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    ..
                } => Some(*cell),
                OpKind::Drop {
                    root: Root::Cell(cell),
                    path,
                    glue,
                } if !path.is_empty() || *glue != DropGlue::None => Some(*cell),
                _ => None,
            };
            let Some(c) = cell else {
                continue;
            };
            let ci = c.0 as usize;
            if ci < n_cells && !alloc_multi[ci] {
                if let Some(ab) = alloc_bb[ci] {
                    if bb == ab {
                        used_in_alloc[ci] = true;
                    } else {
                        used_outside[ci] = true;
                    }
                }
            }
        }
    }
    (0..n_cells).any(|ci| {
        alloc_bb[ci].is_some() && !alloc_multi[ci] && !used_in_alloc[ci] && used_outside[ci]
    })
}

/// Fast pre-`Cfg` check for whether [`rematerialize_non_escaping_view_derefs`] has any pure
/// pointer-deref `BorrowView`/`RawView` candidate.
fn has_remat_view_candidate(func: &Func, table: &TypeTable) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let multi_block = func.blocks.len() > 1;
    for block in &func.blocks {
        for op in &block.plain_ops {
            let Some(res) = op.result else {
                continue;
            };
            if let OpKind::BorrowView {
                root: Root::Value(v),
                path,
                mutable,
            }
            | OpKind::RawView {
                root: Root::Value(v),
                path,
                mutable,
            } = &op.kind
            {
                let res_ty = func.values[res].ty;
                if *mutable {
                    let is_raw_view = matches!(op.kind, OpKind::RawView { .. });
                    if multi_block
                        && func.values.get(*v).is_some_and(|d| {
                            is_pure_mut_slot_address_proj(table, d.ty, path, res_ty)
                                && (!is_raw_view
                                    || !is_thin_ref_raw_view_box(table, d.ty, path, res_ty))
                        })
                    {
                        return true;
                    }
                } else if func.values.get(*v).is_some_and(|d| {
                    is_pure_address_proj(table, d.ty, path)
                        && matches!(
                            peeled_desc(table, d.ty).map(|td| &td.kind),
                            Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
                        )
                }) && (multi_block
                    || table.pointer_form(res_ty) == Some(PointerForm::Slot))
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Sinks single-store boxed cells (`CellAlloc` + `CellStore { cell, v }`) into the single
/// dominating branch (`target_bb != store_bb`, loop-clamped) that contains ALL address-taking /
/// drop uses of the cell, forwarding any earlier or sibling-branch `CellLoad(cell)` to
/// `OpKind::Copy(v)` when provably unaffected by any mutation after `target_bb`.
#[expect(
    clippy::too_many_lines,
    reason = "single-store cell sinking auditing CellLoad and read-only BorrowView uses before planning cold-path sink"
)]
fn sink_cold_single_store_cells(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    cfg: &Cfg,
    loop_info: &crate::analysis::graph::LoopInfo,
    loop_members: &[BitSet<RBlockId>],
) -> bool {
    if !has_boxed_cell_sink_candidate(func, table) {
        return false;
    }

    // Collect values that are moved or mutated in place so `OpKind::Copy(v)` never aliases a
    // mutated value or causes a use-after-move.
    let n_vals = func.values.len();
    let mut moved: BitSet<ValueId> = BitSet::with_capacity(n_vals);
    let mut mutated_val: BitSet<ValueId> = BitSet::with_capacity(n_vals);
    for block in &func.blocks {
        for op in block.all_ops() {
            if let Some(m) = op.kind.moved() {
                if func.values.get(m).is_some() {
                    moved.insert(m);
                }
            }
            match &op.kind {
                OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                    if func.values.get(*base).is_some() {
                        mutated_val.insert(*base);
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(r),
                    mutable: true,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(r),
                    mutable: true,
                    ..
                } if func.values.get(*r).is_some() => {
                    mutated_val.insert(*r);
                }
                _ => {}
            }
        }
    }

    struct CellScan {
        alloc: Option<(RBlockId, usize)>,
        alloc_count: usize,
        store: Option<(RBlockId, usize, ValueId)>,
        store_count: usize,
        loads: Vec<(RBlockId, usize, ValueId)>,
        /// Immutable `BorrowView { root: Root::Cell(c), path: [Proj::Deref, ..], mutable: false }`
        /// reading through a pointer/ref stored in `c`; rewrites cleanly to `Root::Value(v)`.
        ro_deref_views: Vec<(RBlockId, usize)>,
        /// Candidate immutable `BorrowView { root: Root::Cell(c), path, mutable: false }` on a
        /// `Freeze` cell whose `path` does not start with `Proj::Deref`; promoted if every use of
        /// its result `bv` is strictly a read-only `OpKind::Deref(bv)` outside `reach_from_target`.
        ro_direct_views: Vec<(RBlockId, usize, ValueId, Vec<Proj>)>,
        noop_drops: Vec<(RBlockId, usize)>,
        box_use_bbs: Vec<RBlockId>,
        disqualified: bool,
    }

    let n_cells = func.cells.len();
    let mut scans: IndexVec<CellId, CellScan> = IndexVec::from(
        (0..n_cells)
            .map(|_| CellScan {
                alloc: None,
                alloc_count: 0,
                store: None,
                store_count: 0,
                loads: Vec::new(),
                ro_deref_views: Vec::new(),
                ro_direct_views: Vec::new(),
                noop_drops: Vec::new(),
                box_use_bbs: Vec::new(),
                disqualified: false,
            })
            .collect::<Vec<_>>(),
    );
    for cell_id in func.cells.indices() {
        let cell = func.cells[cell_id];
        if !cell.boxed || table.needs_clone(cell.ty) {
            scans[cell_id].disqualified = true;
        }
    }

    let op_cell = |kind: &OpKind| -> Option<CellId> {
        match kind {
            OpKind::CellAlloc(c)
            | OpKind::CellLoad(c)
            | OpKind::CellStore { cell: c, .. }
            | OpKind::BorrowView {
                root: Root::Cell(c),
                ..
            }
            | OpKind::RawView {
                root: Root::Cell(c),
                ..
            }
            | OpKind::Drop {
                root: Root::Cell(c),
                ..
            } => Some(*c),
            _ => None,
        }
    };

    let mut has_ro_direct_view_cand = false;
    for (bb, block) in func.blocks.iter_enumerated() {
        let reachable = cfg.doms.is_reachable(bb);
        for (idx, op) in block.plain_ops.iter().enumerate() {
            let Some(c) = op_cell(&op.kind) else {
                continue;
            };
            let s = &mut scans[c];
            if s.disqualified {
                continue;
            }
            if !reachable {
                s.disqualified = true;
                continue;
            }
            match &op.kind {
                OpKind::CellAlloc(_) => {
                    s.alloc_count += 1;
                    s.alloc = Some((bb, idx));
                }
                OpKind::CellStore { v, .. } => {
                    s.store_count += 1;
                    s.store = Some((bb, idx, *v));
                }
                OpKind::CellLoad(_) => {
                    if let Some(res) = op.result {
                        let res_ok = func.values.get(res).is_some_and(|d| {
                            d.carrier == Carrier::Baseline && d.ty == func.cells[c].ty
                        });
                        if res_ok && !mutated_val.contains(res) {
                            s.loads.push((bb, idx, res));
                        } else {
                            s.disqualified = true;
                        }
                    } else {
                        s.disqualified = true;
                    }
                }
                OpKind::Drop { path, glue, .. } if path.is_empty() && *glue == DropGlue::None => {
                    s.noop_drops.push((bb, idx));
                }
                OpKind::BorrowView {
                    root: Root::Cell(_),
                    path,
                    mutable: false,
                } => {
                    let cell_ty = func.cells[c].ty;
                    if matches!(path.first(), Some(Proj::Deref))
                        && table.pointee(cell_ty).is_some()
                        && op
                            .result
                            .is_some_and(|r| func.values[r].carrier == Carrier::Baseline)
                    {
                        s.ro_deref_views.push((bb, idx));
                    } else if table.is_freeze(cell_ty)
                        && path
                            .iter()
                            .all(|p| matches!(p, Proj::Field { .. } | Proj::Downcast { .. }))
                        && op
                            .result
                            .is_some_and(|r| func.values[r].carrier == Carrier::Baseline)
                    {
                        if let Some(res) = op.result {
                            s.ro_direct_views.push((bb, idx, res, path.clone()));
                            has_ro_direct_view_cand = true;
                        } else if s.box_use_bbs.last().copied() != Some(bb) {
                            s.box_use_bbs.push(bb);
                        }
                    } else if s.box_use_bbs.last().copied() != Some(bb) {
                        s.box_use_bbs.push(bb);
                    }
                }
                _ => {
                    if s.box_use_bbs.last().copied() != Some(bb) {
                        s.box_use_bbs.push(bb);
                    }
                }
            }
        }
        if let Some(inv_op) = block.invoke_op() {
            if let Some(c) = op_cell(&inv_op.kind) {
                scans[c].disqualified = true;
            }
        }
    }

    // Audit candidate `ro_direct_views`: any view `bv` whose uses are NOT strictly plain-op
    // `OpKind::Deref(bv)` + no-op `Drop(bv)` (e.g. escaping `&e` into `fmt::Debug` on an error
    // branch) is reclassified into `box_use_bbs`.
    struct DirectViewAudit {
        ok: bool,
        deref_bbs: Vec<RBlockId>,
    }
    let mut direct_view_audits: BTreeMap<ValueId, DirectViewAudit> = BTreeMap::new();
    if has_ro_direct_view_cand {
        for cell_id in func.cells.indices() {
            let s = &scans[cell_id];
            if s.disqualified || s.alloc_count != 1 || s.store_count != 1 {
                continue;
            }
            for &(_, _, bv, _) in &s.ro_direct_views {
                direct_view_audits.insert(
                    bv,
                    DirectViewAudit {
                        ok: true,
                        deref_bbs: Vec::new(),
                    },
                );
            }
        }
        if !direct_view_audits.is_empty() {
            for (bb, block) in func.blocks.iter_enumerated() {
                let reachable = cfg.doms.is_reachable(bb);
                for op in &block.plain_ops {
                    op.kind.for_each_use(|u| {
                        let Some(audit) = direct_view_audits.get_mut(&u) else {
                            return;
                        };
                        if !audit.ok {
                            return;
                        }
                        if !reachable {
                            audit.ok = false;
                            return;
                        }
                        match &op.kind {
                            OpKind::Deref(p) if *p == u && op.result.is_some() => {
                                if audit.deref_bbs.last().copied() != Some(bb) {
                                    audit.deref_bbs.push(bb);
                                }
                            }
                            OpKind::Drop {
                                root: Root::Value(r),
                                path,
                                glue: DropGlue::None,
                            } if *r == u && path.is_empty() => {}
                            _ => {
                                audit.ok = false;
                            }
                        }
                    });
                }
                if let Some(inv_op) = block.invoke_op() {
                    inv_op.kind.for_each_use(|u| {
                        if let Some(audit) = direct_view_audits.get_mut(&u) {
                            audit.ok = false;
                        }
                    });
                }
                block.term.for_each_use(|u| {
                    if let Some(audit) = direct_view_audits.get_mut(&u) {
                        audit.ok = false;
                    }
                });
            }
            for cell_id in func.cells.indices() {
                let s = &mut scans[cell_id];
                if s.disqualified || s.ro_direct_views.is_empty() {
                    continue;
                }
                let mut kept = Vec::new();
                for entry in std::mem::take(&mut s.ro_direct_views) {
                    let (bb, _, bv, _) = &entry;
                    let is_ro_deref_only = direct_view_audits.get(bv).is_some_and(|a| a.ok);
                    if is_ro_deref_only {
                        kept.push(entry);
                    } else if !s.box_use_bbs.contains(bb) {
                        s.box_use_bbs.push(*bb);
                    }
                }
                s.ro_direct_views = kept;
            }
        }
    }

    // Plan valid cell sinks first (deterministic CellId order) before mutating block ops.
    let mut plans: Vec<PlannedCellSink> = Vec::new();
    let n_blocks = func.blocks.len();

    for cell_id in func.cells.indices() {
        let s = &scans[cell_id];
        if s.disqualified || s.alloc_count != 1 || s.store_count != 1 || s.box_use_bbs.is_empty() {
            continue;
        }
        let (Some((alloc_bb, alloc_idx)), Some((store_bb, store_idx, v))) = (s.alloc, s.store)
        else {
            continue;
        };
        if !cfg.doms.dominates(alloc_bb, store_bb)
            || (alloc_bb == store_bb && alloc_idx >= store_idx)
        {
            continue;
        }
        if func
            .values
            .get(v)
            .is_none_or(|d| d.carrier != Carrier::Baseline)
            || moved.contains(v)
            || mutated_val.contains(v)
        {
            continue;
        }

        // Compute LCA of all box/escape/drop uses of `cell_id`, clamped outside deeper loops.
        let mut lca = s.box_use_bbs[0];
        let mut lca_ok = true;
        for &u_bb in &s.box_use_bbs[1..] {
            match cfg.dom_lca(lca, u_bb) {
                Some(next) => lca = next,
                None => {
                    lca_ok = false;
                    break;
                }
            }
        }
        if !lca_ok {
            continue;
        }
        let target_bb =
            clamp_sink_target_outside_loops(cfg, loop_info, loop_members, store_bb, lca);
        if target_bb == store_bb
            || target_bb == alloc_bb
            || !cfg.doms.dominates(alloc_bb, target_bb)
            || !cfg.doms.dominates(store_bb, target_bb)
            || clamp_sink_target_outside_loops(cfg, loop_info, loop_members, alloc_bb, target_bb)
                != target_bb
        {
            continue;
        }

        // Compute blocks reachable from `target_bb` without crossing back through `store_bb`.
        let mut reach_from_target: BitSet<RBlockId> = BitSet::with_capacity(n_blocks);
        let mut work: VecDeque<RBlockId> = VecDeque::new();
        reach_from_target.insert(target_bb);
        work.push_back(target_bb);
        while let Some(cur) = work.pop_front() {
            for succ in func.blocks[cur].term.successors() {
                if succ != store_bb && reach_from_target.insert(succ) {
                    work.push_back(succ);
                }
            }
        }

        // Verify every `CellLoad(cell_id)` is either dominated by `target_bb` (kept as CellLoad)
        // or dominated by `store_bb` and NOT reachable from `target_bb` without re-entering
        // `store_bb` (safely forwarded to `OpKind::Copy(v)`).
        let loads_ok = s.loads.iter().all(|&(lb, l_idx, _)| {
            if cfg.doms.dominates(target_bb, lb) {
                true
            } else {
                cfg.doms.dominates(store_bb, lb)
                    && (lb != store_bb || l_idx > store_idx)
                    && !reach_from_target.contains(lb)
            }
        });
        if !loads_ok {
            continue;
        }

        // Verify every immutable `BorrowView(Cell(c), [Deref, ..], false)` is either dominated by
        // `target_bb` or strictly after `store_bb` and unreachable from `target_bb`.
        let deref_views_ok = s.ro_deref_views.iter().all(|&(vb, v_idx)| {
            if cfg.doms.dominates(target_bb, vb) {
                true
            } else {
                cfg.doms.dominates(store_bb, vb)
                    && (vb != store_bb || v_idx > store_idx)
                    && !reach_from_target.contains(vb)
            }
        });
        if !deref_views_ok {
            continue;
        }

        // Verify every non-escaping `ro_direct_view` outside `dom(target_bb)` has both its view
        // def and every `Deref(bv)` strictly after `store_bb` and unreachable from `target_bb`.
        let mut direct_view_rewrites: BTreeMap<ValueId, DirectViewRewrite> = BTreeMap::new();
        let mut direct_views_ok = true;
        for &(vb, v_idx, bv, ref path) in &s.ro_direct_views {
            if cfg.doms.dominates(target_bb, vb) {
                continue;
            }
            let Some(audit) = direct_view_audits.get(&bv) else {
                direct_views_ok = false;
                break;
            };
            if !cfg.doms.dominates(store_bb, vb)
                || (vb == store_bb && v_idx <= store_idx)
                || reach_from_target.contains(vb)
                || audit
                    .deref_bbs
                    .iter()
                    .any(|&db| reach_from_target.contains(db))
            {
                direct_views_ok = false;
                break;
            }
            let rewrite = if path.is_empty() {
                DirectViewRewrite::CopyStored
            } else if let Some((variant, field)) = match path.as_slice() {
                [Proj::Field { field, .. }] => Some((None, *field)),
                [Proj::Downcast { variant }, Proj::Field { field, .. }] => {
                    Some((Some(*variant), *field))
                }
                _ => None,
            } {
                DirectViewRewrite::SingleField { variant, field }
            } else {
                DirectViewRewrite::RewriteRoot
            };
            direct_view_rewrites.insert(bv, rewrite);
        }
        if !direct_views_ok {
            continue;
        }

        plans.push(PlannedCellSink {
            cell: cell_id,
            alloc_bb,
            store_bb,
            stored_val: v,
            target_bb,
            direct_view_rewrites,
        });
    }

    if plans.is_empty() {
        return false;
    }

    apply_cell_sink_plans(func.raw_mut(), cfg, plans);
    true
}

#[derive(Clone, Copy)]
enum DirectViewRewrite {
    CopyStored,
    SingleField { variant: Option<u32>, field: u32 },
    RewriteRoot,
}

struct PlannedCellSink {
    cell: CellId,
    alloc_bb: RBlockId,
    store_bb: RBlockId,
    stored_val: ValueId,
    target_bb: RBlockId,
    direct_view_rewrites: BTreeMap<ValueId, DirectViewRewrite>,
}

fn apply_cell_sink_plans(raw: &mut Func, cfg: &Cfg, plans: Vec<PlannedCellSink>) {
    for plan in plans {
        // 1. Forward non-dominated `CellLoad(cell)` to `OpKind::Copy(v)`, forward non-dominated
        //    read-only `BorrowView(Cell(cell), ..)` reads directly to `plan.stored_val`, and drop
        //    non-dominated no-op `Drop` ops so `CellAlloc` in `target_bb` dominates every remaining
        //    use.
        for (bb, block) in raw.blocks.iter_enumerated_mut() {
            if cfg.doms.dominates(plan.target_bb, bb) {
                continue;
            }
            block.plain_ops.retain_mut(|op| match &mut op.kind {
                OpKind::CellLoad(c) if *c == plan.cell => {
                    op.kind = OpKind::Copy(plan.stored_val);
                    true
                }
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path,
                    mutable: false,
                } if *c == plan.cell => {
                    // Rewrite `Root::Cell(c)` to `Root::Value(plan.stored_val)` in place so
                    // `op.result` remains defined with its exact type; when `direct_view_rewrites`
                    // folds all `Deref` uses to `Copy`/`Field`, this op becomes dead for DCE.
                    op.kind = OpKind::BorrowView {
                        root: Root::Value(plan.stored_val),
                        path: std::mem::take(path),
                        mutable: false,
                    };
                    true
                }
                OpKind::Deref(p) => {
                    if let Some(&rw) = plan.direct_view_rewrites.get(p) {
                        match rw {
                            DirectViewRewrite::CopyStored => {
                                op.kind = OpKind::Copy(plan.stored_val);
                            }
                            DirectViewRewrite::SingleField { variant, field } => {
                                op.kind = OpKind::Field {
                                    base: plan.stored_val,
                                    variant,
                                    field,
                                };
                            }
                            DirectViewRewrite::RewriteRoot => {}
                        }
                    }
                    true
                }
                OpKind::Drop {
                    root: Root::Value(r),
                    path,
                    glue: DropGlue::None,
                } if path.is_empty()
                    && plan.direct_view_rewrites.get(r).is_some_and(|rw| {
                        matches!(
                            rw,
                            DirectViewRewrite::CopyStored | DirectViewRewrite::SingleField { .. }
                        )
                    }) =>
                {
                    false
                }
                OpKind::Drop {
                    root: Root::Cell(c),
                    path,
                    glue: DropGlue::None,
                } if *c == plan.cell && path.is_empty() => false,
                _ => true,
            });
        }

        // 2. Extract the unique `CellAlloc` and `CellStore` ops and splice them at index 0 of
        //    `plan.target_bb`.
        let store_pos = raw.blocks[plan.store_bb]
            .plain_ops
            .iter()
            .position(|op| matches!(op.kind, OpKind::CellStore { cell, .. } if cell == plan.cell))
            .expect("planned CellStore exists");
        let store_op = raw.blocks[plan.store_bb].plain_ops.remove(store_pos);
        let alloc_pos = raw.blocks[plan.alloc_bb]
            .plain_ops
            .iter()
            .position(|op| matches!(op.kind, OpKind::CellAlloc(cell) if cell == plan.cell))
            .expect("planned CellAlloc exists");
        let alloc_op = raw.blocks[plan.alloc_bb].plain_ops.remove(alloc_pos);

        let target_ops = &mut raw.blocks[plan.target_bb].plain_ops;
        target_ops.insert(0, store_op);
        target_ops.insert(0, alloc_op);
    }
}

/// Whether control can reach `target_bb` again from `target_bb` without passing through `alloc_bb`.
///
/// Used as a fail-closed backstop against irreducible subcycles: when `alloc_bb` dominates
/// `target_bb` and this returns `false`, `target_bb` is guaranteed to execute at most once per
/// execution of `alloc_bb`.
fn can_reenter_without(func: &Func, target_bb: RBlockId, alloc_bb: RBlockId) -> bool {
    let mut visited: BitSet<RBlockId> = BitSet::with_capacity(func.blocks.len());
    let mut work: VecDeque<RBlockId> = VecDeque::new();
    for succ in func.blocks[target_bb].term.successors() {
        if succ == target_bb {
            return true;
        }
        if succ != alloc_bb && visited.insert(succ) {
            work.push_back(succ);
        }
    }
    while let Some(cur) = work.pop_front() {
        for succ in func.blocks[cur].term.successors() {
            if succ == target_bb {
                return true;
            }
            if succ != alloc_bb && visited.insert(succ) {
                work.push_back(succ);
            }
        }
    }
    false
}

struct PlannedCellAllocSink {
    cell: CellId,
    alloc_bb: RBlockId,
    target_bb: RBlockId,
}

/// General dominator-LCA sinking of `OpKind::CellAlloc(cell)` ops: moves a unique `CellAlloc` from
/// dominating block `D` to the start of a strictly dominated block `B` (`dom(D, B)`) that dominates
/// every real use (`CellStore`, `CellLoad`, `BorrowView`, `RawView`, non-noop `Drop`) of `cell`,
/// clamped so `B` never enters a deeper/new natural loop or an irreducible cycle relative to `D`.
fn sink_cold_cell_allocs(
    func: &mut FuncMut<'_>,
    cfg: &Cfg,
    loop_info: &crate::analysis::graph::LoopInfo,
    loop_members: &[BitSet<RBlockId>],
) -> bool {
    if !has_cell_alloc_sink_candidate(func) {
        return false;
    }

    struct AllocScan {
        alloc_bb: Option<RBlockId>,
        alloc_count: usize,
        use_bbs: Vec<RBlockId>,
        disqualified: bool,
    }

    let n_cells = func.cells.len();
    let mut scans: IndexVec<CellId, AllocScan> = IndexVec::from(
        (0..n_cells)
            .map(|_| AllocScan {
                alloc_bb: None,
                alloc_count: 0,
                use_bbs: Vec::new(),
                disqualified: false,
            })
            .collect::<Vec<_>>(),
    );

    for (bb, block) in func.blocks.iter_enumerated() {
        let reachable = cfg.doms.is_reachable(bb);
        for op in &block.plain_ops {
            match &op.kind {
                OpKind::CellAlloc(c) => {
                    let s = &mut scans[*c];
                    if !reachable {
                        s.disqualified = true;
                    } else if !s.disqualified {
                        s.alloc_count += 1;
                        s.alloc_bb = Some(bb);
                    }
                }
                OpKind::Drop {
                    root: Root::Cell(c),
                    path,
                    glue,
                } if path.is_empty() && *glue == DropGlue::None => {
                    if !reachable {
                        scans[*c].disqualified = true;
                    }
                }
                OpKind::CellStore { cell: c, .. }
                | OpKind::CellLoad(c)
                | OpKind::BorrowView {
                    root: Root::Cell(c),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                }
                | OpKind::Drop {
                    root: Root::Cell(c),
                    ..
                } => {
                    let s = &mut scans[*c];
                    if !reachable {
                        s.disqualified = true;
                    } else if !s.disqualified && s.use_bbs.last().copied() != Some(bb) {
                        s.use_bbs.push(bb);
                    }
                }
                _ => {}
            }
        }
        if let Some(inv_op) = block.invoke_op() {
            match &inv_op.kind {
                OpKind::CellAlloc(c) => {
                    scans[*c].disqualified = true;
                }
                OpKind::Drop {
                    root: Root::Cell(c),
                    path,
                    glue,
                } if path.is_empty() && *glue == DropGlue::None => {
                    // Cannot strip an `Invoke` op if it ends up outside `dom(target_bb)`.
                    scans[*c].disqualified = true;
                }
                OpKind::CellStore { cell: c, .. }
                | OpKind::CellLoad(c)
                | OpKind::BorrowView {
                    root: Root::Cell(c),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                }
                | OpKind::Drop {
                    root: Root::Cell(c),
                    ..
                } => {
                    let s = &mut scans[*c];
                    if !reachable {
                        s.disqualified = true;
                    } else if !s.disqualified && s.use_bbs.last().copied() != Some(bb) {
                        s.use_bbs.push(bb);
                    }
                }
                _ => {}
            }
        }
    }

    let mut looping: Option<Vec<bool>> = None;
    let mut plans: Vec<PlannedCellAllocSink> = Vec::new();

    for cell_id in func.cells.indices() {
        let s = &scans[cell_id];
        if s.disqualified || s.alloc_count != 1 || s.use_bbs.is_empty() {
            continue;
        }
        let Some(alloc_bb) = s.alloc_bb else {
            continue;
        };
        if s.use_bbs.contains(&alloc_bb) {
            continue;
        }
        let mut lca = s.use_bbs[0];
        let mut lca_ok = true;
        for &u_bb in &s.use_bbs[1..] {
            match cfg.dom_lca(lca, u_bb) {
                Some(next) => lca = next,
                None => {
                    lca_ok = false;
                    break;
                }
            }
        }
        if !lca_ok || lca == alloc_bb || !cfg.doms.dominates(alloc_bb, lca) {
            continue;
        }
        let mut target_bb =
            clamp_sink_target_outside_loops(cfg, loop_info, loop_members, alloc_bb, lca);
        if target_bb != alloc_bb {
            let in_cycle = looping.get_or_insert_with(|| cfg.looping_blocks());
            while target_bb != alloc_bb
                && in_cycle[target_bb.0 as usize]
                && can_reenter_without(func, target_bb, alloc_bb)
            {
                match cfg.doms.idom[target_bb] {
                    Some(parent) => target_bb = parent,
                    None => {
                        target_bb = alloc_bb;
                        break;
                    }
                }
            }
        }
        if target_bb == alloc_bb
            || !cfg.doms.dominates(alloc_bb, target_bb)
            || !s
                .use_bbs
                .iter()
                .all(|&u_bb| cfg.doms.dominates(target_bb, u_bb))
        {
            continue;
        }
        plans.push(PlannedCellAllocSink {
            cell: cell_id,
            alloc_bb,
            target_bb,
        });
    }

    if plans.is_empty() {
        return false;
    }

    let raw = func.raw_mut();
    // Insert in reverse plan order at index 0 so `CellId` order is preserved at block entry.
    for plan in plans.into_iter().rev() {
        for (bb, block) in raw.blocks.iter_enumerated_mut() {
            if cfg.doms.dominates(plan.target_bb, bb) {
                continue;
            }
            block.plain_ops.retain(|op| {
                !matches!(
                    &op.kind,
                    OpKind::Drop {
                        root: Root::Cell(c),
                        path,
                        glue: DropGlue::None,
                    } if *c == plan.cell && path.is_empty()
                )
            });
        }
        let alloc_pos = raw.blocks[plan.alloc_bb]
            .plain_ops
            .iter()
            .position(|op| matches!(op.kind, OpKind::CellAlloc(c) if c == plan.cell))
            .expect("planned CellAlloc exists");
        let alloc_op = raw.blocks[plan.alloc_bb].plain_ops.remove(alloc_pos);
        raw.blocks[plan.target_bb].plain_ops.insert(0, alloc_op);
    }

    true
}

/// For a pure immutable pointer-deref `BorrowView`/`RawView` `d` whose escaping uses are all
/// Verifies that every step in `projs` is a transparent `Proj::Field` step starting from
/// `start_ty`, returning the final pointee type if so.
fn resolve_transparent_field_projs(
    table: &TypeTable,
    mut cur_ty: TypeId,
    projs: &[Proj],
) -> Option<TypeId> {
    for proj in projs {
        let Proj::Field { field, ty } = *proj else {
            return None;
        };
        let tf = table.transparent_field(cur_ty)?;
        if tf.field != FieldIdx(field) || tf.ty != ty {
            return None;
        }
        cur_ty = ty;
    }
    Some(cur_ty)
}

/// Checks whether `op` is a pure transparent pointer-derivation step from `parent` (producing a
/// `Baseline` non-moved pointer), returning `(derived_val, extra_transparent_projs, out_pointee)`.
fn match_transparent_ptr_step(
    func: &Func,
    table: &TypeTable,
    moved: &BitSet<ValueId>,
    parent: ValueId,
    parent_pointee: TypeId,
    op: &Op,
) -> Option<(ValueId, Vec<Proj>, TypeId)> {
    let res = op.result?;
    let res_def = func.values.get(res)?;
    if res_def.carrier != Carrier::Baseline || moved.contains(res) {
        return None;
    }
    let out_pointee = table.pointee(res_def.ty)?;
    match &op.kind {
        OpKind::Copy(src) | OpKind::Move(src) if *src == parent => {
            (out_pointee == parent_pointee).then_some((res, Vec::new(), out_pointee))
        }
        OpKind::BorrowView {
            root: Root::Value(src),
            path,
            mutable: false,
        }
        | OpKind::RawView {
            root: Root::Value(src),
            path,
            mutable: false,
        } if *src == parent => {
            let [Proj::Deref, rest @ ..] = path.as_slice() else {
                return None;
            };
            let end_ty = resolve_transparent_field_projs(table, parent_pointee, rest)?;
            (end_ty == out_pointee).then(|| (res, rest.to_vec(), out_pointee))
        }
        OpKind::Cast {
            kind: CastKind::PtrToPtr | CastKind::Subtype,
            v: src,
            from,
            to,
        } if *src == parent => {
            let from_pt = table.pointee(*from)?;
            let to_pt = table.pointee(*to)?;
            if from_pt != parent_pointee || to_pt != out_pointee {
                return None;
            }
            let mut peel_steps = Vec::new();
            if !append_transparent_peel_projs(table, from_pt, to_pt, &mut peel_steps) {
                return None;
            }
            Some((res, peel_steps, out_pointee))
        }
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: src,
            from,
            to,
        } if *src == parent && is_pure_slot_ptr_transmute(table, *from, *to) == Some(false) => {
            let from_pt = table.pointee(*from)?;
            let to_pt = table.pointee(*to)?;
            if from_pt != parent_pointee || to_pt != out_pointee {
                return None;
            }
            let mut peel_steps = Vec::new();
            if !append_transparent_peel_projs(table, from_pt, to_pt, &mut peel_steps) {
                return None;
            }
            Some((res, peel_steps, out_pointee))
        }
        _ => None,
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum RematLeafKind {
    Deref,
    RcDeref,
}

/// Returns `(recv, is_legacy_rc_deref)` when `kind` is a read-only `RcDeref`/`NativeRcDeref`
/// call or lowered `OpKind::NativeRc(NativeRcAction::Deref { recv })`.
fn readonly_rc_deref_recv(kind: &OpKind) -> Option<(ValueId, bool)> {
    match kind {
        OpKind::Call {
            semantic:
                CallSemantic::Standard(
                    std_op @ (StandardOperation::RcDeref | StandardOperation::NativeRcDeref),
                ),
            args,
            ..
        } => {
            let &[recv] = args.as_slice() else {
                return None;
            };
            Some((recv, *std_op == StandardOperation::RcDeref))
        }
        OpKind::NativeRc(rc) => match rc.action {
            mires_jir_ssa::repr::NativeRcAction::Deref { recv } => Some((recv, false)),
            _ => None,
        },
        _ => None,
    }
}

/// Mutable counterpart of [`readonly_rc_deref_recv`]: returns a mutable reference to the single
/// `&Rc<T>` / `&Arc<T>` receiver operand iff it matches `expected_recv`.
///
/// Pairing this with [`readonly_rc_deref_recv`] keeps audit and rewrite shapes synchronized so
/// every `OpKind` accepted by [`is_readonly_rc_or_native_rc_deref`] rewrites cleanly.
fn readonly_rc_deref_recv_mut(kind: &mut OpKind, expected_recv: ValueId) -> Option<&mut ValueId> {
    match kind {
        OpKind::Call {
            semantic:
                CallSemantic::Standard(StandardOperation::RcDeref | StandardOperation::NativeRcDeref),
            args,
            ..
        } if args.as_slice() == [expected_recv] => Some(&mut args[0]),
        OpKind::NativeRc(rc) => match &mut rc.action {
            mires_jir_ssa::repr::NativeRcAction::Deref { recv } if *recv == expected_recv => {
                Some(recv)
            }
            _ => None,
        },
        _ => None,
    }
}

/// Whether `op` is a read-only `Call(StandardOperation::RcDeref | NativeRcDeref, [ptr_val])` or
/// `OpKind::NativeRc(NativeRcAction::Deref { recv: ptr_val })` on an immutable `&Rc<T>` /
/// `&Arc<T>` reference (including link-time erased transparent wrappers around `Rc`/`Arc`, for
/// both `rcfree` direct `RcDeref` and Tier-2 `NativeRcDeref`), returning a baseline immutable
/// reference `&T`.
fn is_readonly_rc_or_native_rc_deref(
    func: &Func,
    table: &TypeTable,
    op: &Op,
    ptr_val: ValueId,
    ptr_pointee: TypeId,
) -> bool {
    let Some((recv, is_legacy_rc_deref)) = readonly_rc_deref_recv(&op.kind) else {
        return false;
    };
    if recv != ptr_val {
        return false;
    }
    let Some(pt_desc) = peeled_desc(table, ptr_pointee) else {
        return false;
    };
    // Legacy `RcDeref` only lowers zero-overhead when the `Rc`/`Arc` pointee is direct (`rcfree`).
    // Indirect non-rcfree `Rc` must fail closed here; Tier-2 `NativeRcDeref` handles indirect
    // `{ $rc, $wc, $v }` cells natively.
    if is_legacy_rc_deref && pt_desc.js.is_indirect {
        return false;
    }
    if !pt_desc.layout.is_sized()
        || pt_desc.layout.is_zst()
        || pt_desc.boundary() != PinnedBoundary::None
        || pt_desc.abi() != NominalAbi::Rust
        || pt_desc.allocator() != AllocatorIdentity::Global
        || !matches!(
            pt_desc.candidate(),
            RepresentationCandidate::Rc | RepresentationCandidate::Arc
        )
    {
        return false;
    }
    let Some(ptr_def) = func.values.get(ptr_val) else {
        return false;
    };
    if !matches!(
        peeled_desc(table, ptr_def.ty).map(|d| &d.kind),
        Some(TypeKind::Reference { mutable: false, .. })
    ) {
        return false;
    }
    op.result.is_some_and(|res| {
        func.values.get(res).is_some_and(|d| {
            d.carrier == Carrier::Baseline
                && matches!(
                    peeled_desc(table, d.ty).map(|td| &td.kind),
                    Some(TypeKind::Reference { mutable: false, .. })
                )
        })
    })
}

struct RematLeaf {
    deref_bb: RBlockId,
    deref_oi: usize,
    leaf_ptr: ValueId,
    leaf_ptr_ty: TypeId,
    extra_projs: Vec<Proj>,
    leaf_kind: RematLeafKind,
}

struct DerivedDerefSubtree {
    leaves: Vec<RematLeaf>,
    nodes: Vec<(RBlockId, usize, ValueId)>,
    drops: Vec<(RBlockId, usize)>,
}

/// For a pure immutable pointer-deref `BorrowView`/`RawView` `d` whose non-`Deref` escaping uses
/// (e.g. a cold miss call like `OnceCell::try_insert(d, val)`) are all dominated by a strictly
/// deeper block `target_bb != def_bb` (clamped outside deeper loops), clones `d`'s address
/// computation directly before its (`<= 4`) non-escaping `OpKind::Deref` uses outside
/// `dom(target_bb)` — including through pure transparent `RawView`/`BorrowView`/`Cast` chains
/// (`&OnceCell<T>` -> `*const UnsafeCell<Option<T>>` -> `*const Option<T>` -> `Deref`).
/// Downstream `sink_pure_ops_checked` then sinks `d` into `target_bb`, while JS expression fusion
/// eliminates the cloned `{ $b, $o }` allocations at the hot `Deref` sites.
#[expect(
    clippy::too_many_lines,
    reason = "audits direct and transparent-chain non-escaping Deref subtrees before splicing"
)]
fn rematerialize_non_escaping_view_derefs(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    cfg: &Cfg,
    loop_info: &crate::analysis::graph::LoopInfo,
    loop_members: &[BitSet<RBlockId>],
) -> bool {
    if !has_remat_view_candidate(func, table) {
        return false;
    }

    let n_vals = func.values.len();
    let mut moved: BitSet<ValueId> = BitSet::with_capacity(n_vals);
    let mut plain_uses: IndexVec<ValueId, Vec<(RBlockId, usize)>> =
        IndexVec::from_elem(Vec::new(), n_vals);
    let mut non_plain_use: BitSet<ValueId> = BitSet::with_capacity(n_vals);

    for (bb, block) in func.blocks.iter_enumerated() {
        let reachable = cfg.doms.is_reachable(bb);
        for (op_idx, op) in block.plain_ops.iter().enumerate() {
            if let Some(m) = op.kind.moved() {
                if func.values.get(m).is_some() {
                    moved.insert(m);
                }
            }
            op.kind.for_each_use(|v| {
                if func.values.get(v).is_none() {
                    return;
                }
                if !reachable {
                    non_plain_use.insert(v);
                } else {
                    let list = &mut plain_uses[v];
                    if list.last().copied() != Some((bb, op_idx)) {
                        list.push((bb, op_idx));
                    }
                }
            });
        }
        if let Some(inv_op) = block.invoke_op() {
            if let Some(m) = inv_op.kind.moved() {
                if func.values.get(m).is_some() {
                    moved.insert(m);
                }
            }
            inv_op.kind.for_each_use(|v| {
                if func.values.get(v).is_some() {
                    non_plain_use.insert(v);
                }
            });
        }
        block.term.for_each_use(|v| {
            if func.values.get(v).is_some() {
                non_plain_use.insert(v);
            }
        });
    }

    // Collect candidate pure pointer-deref `BorrowView`/`RawView` defs in RPO + op order so
    // outermost views run before any inner derived views. Note: `moved.contains(res)` is allowed
    // for Mode B (cloning fresh views before hot non-escaping reads while leaving `res` intact for
    // `sink_pure_ops_checked` to sink alongside its cold `Move(res)`), while Mode A (deleting
    // `def_oi`) still strictly requires `!moved.contains(res)` and `!is_mut`.
    struct RematViewCand {
        res: ValueId,
        def_bb: RBlockId,
        def_oi: usize,
        root_v: ValueId,
        path: Vec<Proj>,
        res_moved: bool,
        is_mut: bool,
    }
    let mut candidates: Vec<RematViewCand> = Vec::new();
    for &bb in &cfg.doms.rpo {
        for (op_idx, op) in func.blocks[bb].plain_ops.iter().enumerate() {
            let Some(res) = op.result else {
                continue;
            };
            let Some(res_def) = func.values.get(res) else {
                continue;
            };
            if res_def.carrier != Carrier::Baseline {
                continue;
            }
            let res_moved = moved.contains(res);
            match &op.kind {
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path,
                    mutable,
                }
                | OpKind::RawView {
                    root: Root::Value(v),
                    path,
                    mutable,
                } => {
                    let is_raw_view = matches!(op.kind, OpKind::RawView { .. });
                    let root_ok = func.values.get(*v).is_some_and(|d| {
                        d.carrier == Carrier::Baseline
                            && if *mutable {
                                is_pure_mut_slot_address_proj(table, d.ty, path, res_def.ty)
                                    && (!is_raw_view
                                        || !is_thin_ref_raw_view_box(table, d.ty, path, res_def.ty))
                            } else {
                                is_pure_address_proj(table, d.ty, path)
                                    && matches!(
                                        peeled_desc(table, d.ty).map(|td| &td.kind),
                                        Some(
                                            TypeKind::Reference { .. }
                                                | TypeKind::RawPointer { .. }
                                        )
                                    )
                            }
                    }) && !moved.contains(*v);
                    let path_ok = path.iter().all(|p| match p {
                        Proj::Index(idx) => {
                            func.values
                                .get(*idx)
                                .is_some_and(|d| d.carrier == Carrier::Baseline)
                                && !moved.contains(*idx)
                        }
                        _ => true,
                    });
                    if root_ok && path_ok {
                        candidates.push(RematViewCand {
                            res,
                            def_bb: bb,
                            def_oi: op_idx,
                            root_v: *v,
                            path: path.clone(),
                            res_moved,
                            is_mut: *mutable,
                        });
                    }
                }
                _ => {}
            }
        }
    }
    if candidates.is_empty() {
        return false;
    }

    // Also record every non-plain (invoke / terminator) reachable block where a candidate is used,
    // plus whether a candidate is used in an unreachable block.
    let mut non_plain_bbs: IndexVec<ValueId, Vec<RBlockId>> =
        IndexVec::from_elem(Vec::new(), n_vals);
    let mut used_in_unreach: BitSet<ValueId> = BitSet::with_capacity(n_vals);
    let mut is_cand: BitSet<ValueId> = BitSet::with_capacity(n_vals);
    for cand in &candidates {
        is_cand.insert(cand.res);
    }
    for (bb, block) in func.blocks.iter_enumerated() {
        let reachable = cfg.doms.is_reachable(bb);
        if !reachable {
            block.for_each_use(|v| {
                if is_cand.contains(v) {
                    used_in_unreach.insert(v);
                }
            });
            continue;
        }
        if let Some(inv_op) = block.invoke_op() {
            inv_op.kind.for_each_use(|v| {
                if is_cand.contains(v) && non_plain_bbs[v].last().copied() != Some(bb) {
                    non_plain_bbs[v].push(bb);
                }
            });
        }
        block.term.for_each_use(|v| {
            if is_cand.contains(v) && non_plain_bbs[v].last().copied() != Some(bb) {
                non_plain_bbs[v].push(bb);
            }
        });
    }

    // Collect non-overlapping per-block edits:
    // - `leaf_splices`: `(deref_bb, deref_oi, orig_leaf_ptr, root_v, combined_path, leaf_ptr_ty)`
    // - `neutralize_ops`: `(bb, oi, val, root_v, root_ty)`
    // - `drop_removals`: `(bb, oi)`
    struct LeafSplice {
        deref_oi: usize,
        orig_leaf_ptr: ValueId,
        root_v: ValueId,
        combined_path: Vec<Proj>,
        leaf_ptr_ty: TypeId,
        is_raw: bool,
        is_mut: bool,
        leaf_kind: RematLeafKind,
        reuse_val: Option<ValueId>,
    }
    enum RematEdit {
        SpliceBeforeDeref(LeafSplice),
        NeutralizeToCopy {
            oi: usize,
            val: ValueId,
            root_v: ValueId,
            root_ty: TypeId,
        },
        RemoveOp(usize),
    }
    impl RematEdit {
        fn oi(&self) -> usize {
            match self {
                Self::SpliceBeforeDeref(s) => s.deref_oi,
                Self::NeutralizeToCopy { oi, .. } | Self::RemoveOp(oi) => *oi,
            }
        }
    }

    let mut per_block_edits: BTreeMap<RBlockId, Vec<RematEdit>> = BTreeMap::new();
    let mut claimed_ops: BTreeSet<(RBlockId, usize)> = BTreeSet::new();

    for cand in candidates {
        let RematViewCand {
            res: v,
            def_bb,
            def_oi,
            root_v,
            path: base_path,
            res_moved,
            is_mut,
        } = cand;
        if used_in_unreach.contains(v) || claimed_ops.contains(&(def_bb, def_oi)) {
            continue;
        }
        let v_ty = func.values[v].ty;
        let Some(v_pointee) = table.pointee(v_ty) else {
            continue;
        };
        let root_ty = func.values[root_v].ty;
        let can_neutralize = !is_mut && !table.needs_clone(root_ty);

        let mut direct_derefs: Vec<RematLeaf> = Vec::new();
        let mut derived_subtrees: Vec<DerivedDerefSubtree> = Vec::new();
        let mut direct_noop_drops: Vec<(RBlockId, usize)> = Vec::new();
        let mut direct_dead_copies: Vec<(RBlockId, usize)> = Vec::new();
        let mut escape_bbs: Vec<RBlockId> = non_plain_bbs[v].clone();

        for &(u_bb, u_oi) in &plain_uses[v] {
            if claimed_ops.contains(&(u_bb, u_oi)) {
                if !escape_bbs.contains(&u_bb) {
                    escape_bbs.push(u_bb);
                }
                continue;
            }
            let u_op = &func.blocks[u_bb].plain_ops[u_oi];
            if matches!(u_op.kind, OpKind::Copy(p) if p == v)
                && u_op.result.is_some_and(|r| {
                    plain_uses[r].is_empty()
                        && !non_plain_use.contains(r)
                        && !used_in_unreach.contains(r)
                })
            {
                direct_dead_copies.push((u_bb, u_oi));
                continue;
            }
            if let OpKind::Deref(ptr) = u_op.kind {
                if ptr == v && u_op.result.is_some() {
                    direct_derefs.push(RematLeaf {
                        deref_bb: u_bb,
                        deref_oi: u_oi,
                        leaf_ptr: v,
                        leaf_ptr_ty: v_ty,
                        extra_projs: Vec::new(),
                        leaf_kind: RematLeafKind::Deref,
                    });
                    continue;
                }
            }
            if is_readonly_rc_or_native_rc_deref(func, table, u_op, v, v_pointee) {
                direct_derefs.push(RematLeaf {
                    deref_bb: u_bb,
                    deref_oi: u_oi,
                    leaf_ptr: v,
                    leaf_ptr_ty: v_ty,
                    extra_projs: Vec::new(),
                    leaf_kind: RematLeafKind::RcDeref,
                });
                continue;
            }
            if matches!(
                &u_op.kind,
                OpKind::Drop {
                    root: Root::Value(p),
                    path,
                    glue: DropGlue::None,
                } if *p == v && path.is_empty()
            ) {
                direct_noop_drops.push((u_bb, u_oi));
                continue;
            }
            if can_neutralize {
                if let Some((first_w, first_projs, first_pt)) =
                    match_transparent_ptr_step(func, table, &moved, v, v_pointee, u_op)
                {
                    // Walk the derived subtree rooted at `first_w`.
                    let mut subtree = DerivedDerefSubtree {
                        leaves: Vec::new(),
                        nodes: vec![(u_bb, u_oi, first_w)],
                        drops: Vec::new(),
                    };
                    let mut seen_nodes: BTreeSet<ValueId> = BTreeSet::new();
                    seen_nodes.insert(first_w);
                    let mut queue: VecDeque<(ValueId, TypeId, Vec<Proj>, usize)> = VecDeque::new();
                    queue.push_back((first_w, first_pt, first_projs, 1));
                    let mut subtree_ok = !non_plain_use.contains(first_w);

                    while subtree_ok {
                        let Some((cur_w, cur_pt, cur_projs, depth)) = queue.pop_front() else {
                            break;
                        };
                        for &(w_bb, w_oi) in &plain_uses[cur_w] {
                            if claimed_ops.contains(&(w_bb, w_oi)) {
                                subtree_ok = false;
                                break;
                            }
                            let w_op = &func.blocks[w_bb].plain_ops[w_oi];
                            match &w_op.kind {
                                OpKind::Deref(p) if *p == cur_w && w_op.result.is_some() => {
                                    subtree.leaves.push(RematLeaf {
                                        deref_bb: w_bb,
                                        deref_oi: w_oi,
                                        leaf_ptr: cur_w,
                                        leaf_ptr_ty: func.values[cur_w].ty,
                                        extra_projs: cur_projs.clone(),
                                        leaf_kind: RematLeafKind::Deref,
                                    });
                                }
                                _ if is_readonly_rc_or_native_rc_deref(
                                    func, table, w_op, cur_w, cur_pt,
                                ) =>
                                {
                                    subtree.leaves.push(RematLeaf {
                                        deref_bb: w_bb,
                                        deref_oi: w_oi,
                                        leaf_ptr: cur_w,
                                        leaf_ptr_ty: func.values[cur_w].ty,
                                        extra_projs: cur_projs.clone(),
                                        leaf_kind: RematLeafKind::RcDeref,
                                    });
                                }
                                OpKind::Drop {
                                    root: Root::Value(r),
                                    path,
                                    glue: DropGlue::None,
                                } if *r == cur_w && path.is_empty() => {
                                    subtree.drops.push((w_bb, w_oi));
                                }
                                _ => {
                                    if depth >= 6 || subtree.nodes.len() >= 8 {
                                        subtree_ok = false;
                                        break;
                                    }
                                    if let Some((next_w, step_projs, next_pt)) =
                                        match_transparent_ptr_step(
                                            func, table, &moved, cur_w, cur_pt, w_op,
                                        )
                                    {
                                        if non_plain_use.contains(next_w)
                                            || !seen_nodes.insert(next_w)
                                        {
                                            subtree_ok = false;
                                            break;
                                        }
                                        let mut next_projs = cur_projs.clone();
                                        next_projs.extend(step_projs);
                                        subtree.nodes.push((w_bb, w_oi, next_w));
                                        queue.push_back((next_w, next_pt, next_projs, depth + 1));
                                    } else {
                                        subtree_ok = false;
                                        break;
                                    }
                                }
                            }
                        }
                    }

                    if subtree_ok && !subtree.leaves.is_empty() {
                        derived_subtrees.push(subtree);
                        continue;
                    }
                }
            }
            if !escape_bbs.contains(&u_bb) {
                escape_bbs.push(u_bb);
            }
        }

        // Fast-fuse purely non-escaping `PointerForm::Slot` immutable views (e.g. `slice_iter`'s
        // `BorrowView(slice, [Deref, Index(i)])`) adjacent to each of their `1..=4` `Deref` uses
        // so `fuse.rs` emits `slice.$b[slice.$o + i]` directly with zero `{ $b, $o }` allocation.
        if escape_bbs.is_empty() {
            if !is_mut
                && !res_moved
                && derived_subtrees.is_empty()
                && table.pointer_form(v_ty) == Some(PointerForm::Slot)
                && !direct_derefs.is_empty()
                && direct_derefs.len() <= 4
            {
                let already_adjacent = direct_derefs.len() == 1
                    && direct_noop_drops.is_empty()
                    && direct_dead_copies.is_empty()
                    && direct_derefs[0].deref_bb == def_bb
                    && direct_derefs[0].deref_oi == def_oi + 1;
                let loops_ok = direct_derefs.iter().all(|leaf| {
                    loop_members
                        .iter()
                        .all(|m| !m.contains(leaf.deref_bb) || m.contains(def_bb))
                });
                if !already_adjacent && loops_ok {
                    let mut local_claim: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
                    let mut clash = false;
                    for leaf in &direct_derefs {
                        let loc = (leaf.deref_bb, leaf.deref_oi);
                        if claimed_ops.contains(&loc) || !local_claim.insert(loc) {
                            clash = true;
                            break;
                        }
                    }
                    for &loc in direct_noop_drops.iter().chain(direct_dead_copies.iter()) {
                        if claimed_ops.contains(&loc) || !local_claim.insert(loc) {
                            clash = true;
                            break;
                        }
                    }
                    if !clash && !local_claim.contains(&(def_bb, def_oi)) {
                        claimed_ops.insert((def_bb, def_oi));
                        claimed_ops.extend(local_claim);
                        per_block_edits
                            .entry(def_bb)
                            .or_default()
                            .push(RematEdit::RemoveOp(def_oi));
                        for (dr_bb, dr_oi) in
                            direct_noop_drops.into_iter().chain(direct_dead_copies)
                        {
                            per_block_edits
                                .entry(dr_bb)
                                .or_default()
                                .push(RematEdit::RemoveOp(dr_oi));
                        }
                        let is_raw = matches!(
                            peeled_desc(table, v_ty).map(|d| &d.kind),
                            Some(TypeKind::RawPointer { .. })
                        );
                        for (idx, leaf) in direct_derefs.into_iter().enumerate() {
                            per_block_edits.entry(leaf.deref_bb).or_default().push(
                                RematEdit::SpliceBeforeDeref(LeafSplice {
                                    deref_oi: leaf.deref_oi,
                                    orig_leaf_ptr: leaf.leaf_ptr,
                                    root_v,
                                    combined_path: base_path.clone(),
                                    leaf_ptr_ty: leaf.leaf_ptr_ty,
                                    is_raw,
                                    is_mut: false,
                                    leaf_kind: leaf.leaf_kind,
                                    reuse_val: (idx == 0).then_some(v),
                                }),
                            );
                        }
                    }
                }
            }
            continue;
        }
        if direct_derefs.is_empty() && derived_subtrees.is_empty() {
            continue;
        }
        let mut lca = escape_bbs[0];
        let mut ok = true;
        for &eb in &escape_bbs[1..] {
            match cfg.dom_lca(lca, eb) {
                Some(next) => lca = next,
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            continue;
        }
        let target_bb = clamp_sink_target_outside_loops(cfg, loop_info, loop_members, def_bb, lca);
        if target_bb == def_bb || !cfg.doms.dominates(def_bb, target_bb) {
            continue;
        }

        let loop_ok = |leaf: &RematLeaf| {
            loop_members
                .iter()
                .all(|m| !m.contains(leaf.deref_bb) || m.contains(def_bb))
        };
        let mut selected_leaves: Vec<RematLeaf> = direct_derefs
            .into_iter()
            .filter(|leaf| !cfg.doms.dominates(target_bb, leaf.deref_bb) && loop_ok(leaf))
            .collect();
        let mut selected_nodes: Vec<(RBlockId, usize, ValueId)> = Vec::new();
        let mut selected_drops: Vec<(RBlockId, usize)> = Vec::new();

        for subtree in derived_subtrees {
            // If ALL leaf Derefs lie outside `dom(target_bb)`, neutralize the intermediate pure
            // derived views as well; if SOME leaves lie inside `dom(target_bb)` and SOME outside
            // (e.g. a shared transparent `&Node -> &Rc<NodeInner>` view read both before and inside
            // a guard), rematerialize ONLY the hot leaves outside `dom(target_bb)` and keep the
            // intermediate pure views intact so `sink_pure_ops_checked` sinks them into `target_bb`.
            let all_outside = subtree
                .leaves
                .iter()
                .all(|leaf| !cfg.doms.dominates(target_bb, leaf.deref_bb));
            if all_outside {
                if subtree.leaves.iter().all(&loop_ok) {
                    selected_leaves.extend(subtree.leaves);
                    selected_nodes.extend(subtree.nodes);
                    selected_drops.extend(subtree.drops);
                }
            } else {
                for leaf in subtree.leaves {
                    if !cfg.doms.dominates(target_bb, leaf.deref_bb) && loop_ok(&leaf) {
                        selected_leaves.push(leaf);
                    }
                }
            }
        }

        let outside_noop_drops: Vec<(RBlockId, usize)> = direct_noop_drops
            .into_iter()
            .filter(|&(bb, _)| !cfg.doms.dominates(target_bb, bb))
            .collect();
        if (selected_leaves.is_empty()
            && direct_dead_copies.is_empty()
            && outside_noop_drops.is_empty())
            || selected_leaves.len() > 4
        {
            continue;
        }

        // Verify none of the selected ops overlap with each other or prior claims.
        let mut local_claim: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
        let mut clash = false;
        for leaf in &selected_leaves {
            let loc = (leaf.deref_bb, leaf.deref_oi);
            if claimed_ops.contains(&loc) || !local_claim.insert(loc) {
                clash = true;
                break;
            }
        }
        for &(n_bb, n_oi, _) in &selected_nodes {
            let loc = (n_bb, n_oi);
            if claimed_ops.contains(&loc) || !local_claim.insert(loc) {
                clash = true;
                break;
            }
        }
        for &loc in selected_drops
            .iter()
            .chain(direct_dead_copies.iter())
            .chain(outside_noop_drops.iter())
        {
            if claimed_ops.contains(&loc) || !local_claim.insert(loc) {
                clash = true;
                break;
            }
        }
        if clash {
            continue;
        }

        claimed_ops.insert((def_bb, def_oi));
        claimed_ops.extend(local_claim);

        for leaf in selected_leaves {
            let mut combined_path = base_path.clone();
            combined_path.extend(leaf.extra_projs);
            let is_raw = matches!(
                peeled_desc(table, leaf.leaf_ptr_ty).map(|d| &d.kind),
                Some(TypeKind::RawPointer { .. })
            );
            per_block_edits
                .entry(leaf.deref_bb)
                .or_default()
                .push(RematEdit::SpliceBeforeDeref(LeafSplice {
                    deref_oi: leaf.deref_oi,
                    orig_leaf_ptr: leaf.leaf_ptr,
                    root_v,
                    combined_path,
                    leaf_ptr_ty: leaf.leaf_ptr_ty,
                    is_raw,
                    is_mut,
                    leaf_kind: leaf.leaf_kind,
                    reuse_val: None,
                }));
        }
        for (n_bb, n_oi, n_val) in selected_nodes {
            per_block_edits
                .entry(n_bb)
                .or_default()
                .push(RematEdit::NeutralizeToCopy {
                    oi: n_oi,
                    val: n_val,
                    root_v,
                    root_ty,
                });
        }
        for (dr_bb, dr_oi) in selected_drops
            .into_iter()
            .chain(direct_dead_copies)
            .chain(outside_noop_drops)
        {
            per_block_edits
                .entry(dr_bb)
                .or_default()
                .push(RematEdit::RemoveOp(dr_oi));
        }
    }

    if per_block_edits.is_empty() {
        return false;
    }

    let mut needs_compact = false;
    let raw = func.raw_mut();
    for (bb, mut edits) in per_block_edits {
        // Apply back-to-front so earlier op indices stay exact.
        edits.sort_by_key(|e| std::cmp::Reverse(e.oi()));
        for edit in edits {
            match edit {
                RematEdit::SpliceBeforeDeref(s) => {
                    let origin = raw.blocks[bb].plain_ops[s.deref_oi].origin;
                    let fresh_v = match s.reuse_val {
                        Some(orig) => orig,
                        None => raw.push_value(s.leaf_ptr_ty, Carrier::Baseline, origin),
                    };
                    let view_kind = if s.is_raw {
                        OpKind::RawView {
                            root: Root::Value(s.root_v),
                            path: s.combined_path,
                            mutable: s.is_mut,
                        }
                    } else {
                        OpKind::BorrowView {
                            root: Root::Value(s.root_v),
                            path: s.combined_path,
                            mutable: s.is_mut,
                        }
                    };
                    match s.leaf_kind {
                        RematLeafKind::Deref => {
                            debug_assert!(matches!(
                                raw.blocks[bb].plain_ops[s.deref_oi].kind,
                                OpKind::Deref(p) if p == s.orig_leaf_ptr
                            ));
                            raw.blocks[bb].plain_ops[s.deref_oi].kind = OpKind::Deref(fresh_v);
                        }
                        RematLeafKind::RcDeref => {
                            if let Some(recv) = readonly_rc_deref_recv_mut(
                                &mut raw.blocks[bb].plain_ops[s.deref_oi].kind,
                                s.orig_leaf_ptr,
                            ) {
                                *recv = fresh_v;
                            } else {
                                unreachable!("invariant: audited RcDeref leaf op kind changed");
                            }
                        }
                    }
                    raw.blocks[bb].plain_ops.insert(
                        s.deref_oi,
                        Op {
                            result: Some(fresh_v),
                            origin,
                            kind: view_kind,
                        },
                    );
                }
                RematEdit::NeutralizeToCopy {
                    oi,
                    val,
                    root_v,
                    root_ty,
                } => {
                    raw.values[val].ty = root_ty;
                    raw.blocks[bb].plain_ops[oi].kind = OpKind::Copy(root_v);
                }
                RematEdit::RemoveOp(oi) => {
                    if raw.blocks[bb].plain_ops.remove(oi).result.is_some() {
                        needs_compact = true;
                    }
                }
            }
        }
    }
    if needs_compact {
        crate::opt::dce::cleanup::compact_values(raw);
    }

    true
}

/// Standalone entry point for [`sink_pure_ops`], fast-exiting before building [`Cfg`] when no
/// sinkable pure op, boxed cell, or rematerializable view can move across blocks.
#[cfg(test)]
pub(super) fn sink_pure_ops_standalone(func: &mut Func, table: &TypeTable) -> bool {
    let (changed, _) = FuncMut::track(func, |fm| {
        sink_pure_ops_standalone_with_interns(fm, table, None)
    });
    changed
}

/// Fast pre-`Cfg` check for whether [`promote_deref_only_ptr_block_params`] or
/// [`forward_post_merge_direct_view_derefs`] can fire.
fn has_ptr_merge_deref_candidate(func: &Func, table: &TypeTable) -> bool {
    if func.blocks.len() <= 2 {
        return false;
    }
    let has_deref = func.blocks.iter().any(|b| {
        b.plain_ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::Deref(_)))
    });
    if !has_deref {
        return false;
    }
    let has_ref_param = func.blocks.iter().skip(1).any(|b| {
        b.params.iter().any(|&p| {
            let def = func.values[p];
            def.carrier == Carrier::Baseline
                && table.get(def.ty).is_some_and(|d| {
                    d.js.transparent.is_none()
                        && matches!(
                            d.kind,
                            TypeKind::Reference {
                                pointee,
                                mutable: false
                            } if !table.is_indirect(pointee) && !table.needs_clone(pointee)
                        )
                })
        })
    });
    has_ref_param || has_remat_view_candidate(func, table)
}

/// Strictly fail-closed check: returns `true` iff `op` cannot write memory or invoke user code.
fn op_is_read_only_no_mem_barrier(op: &Op) -> bool {
    matches!(
        op.kind,
        OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Field { .. }
            | OpKind::Discriminant(_)
            | OpKind::Unary { .. }
            | OpKind::Binary { .. }
            | OpKind::Cast { .. }
            | OpKind::Aggregate { .. }
            | OpKind::Deref(_)
            | OpKind::CellLoad(_)
            | OpKind::CellAlloc(_)
            | OpKind::SliceView { .. }
            | OpKind::BorrowView { mutable: false, .. }
            | OpKind::RawView { mutable: false, .. }
            | OpKind::Drop {
                glue: DropGlue::None,
                ..
            }
    )
}

/// Returns `true` iff every CFG path from `(from_bb, from_after_idx)` to `(to_bb, to_before_idx)`
/// is dominated by `from_bb`, never re-enters `to_bb`, and executes zero memory writes or calls.
fn no_mem_barrier_between(
    func: &Func,
    cfg: &Cfg,
    from_bb: RBlockId,
    from_after_idx: usize,
    to_bb: RBlockId,
    to_before_idx: usize,
) -> bool {
    if !cfg.doms.dominates(from_bb, to_bb) {
        return false;
    }
    if from_bb == to_bb {
        if from_after_idx > to_before_idx {
            return false;
        }
        return func.blocks[from_bb].plain_ops[from_after_idx..to_before_idx]
            .iter()
            .all(op_is_read_only_no_mem_barrier);
    }
    if func.blocks[from_bb].invoke_op().is_some()
        || !func.blocks[from_bb].plain_ops[from_after_idx..]
            .iter()
            .all(op_is_read_only_no_mem_barrier)
    {
        return false;
    }
    if !func.blocks[to_bb].plain_ops[..to_before_idx]
        .iter()
        .all(op_is_read_only_no_mem_barrier)
    {
        return false;
    }
    let mut visited: BitSet<RBlockId> = BitSet::with_capacity(func.blocks.len());
    let mut work: Vec<RBlockId> = Vec::new();
    for pred in cfg.reachable_preds(to_bb) {
        if pred == from_bb {
            continue;
        }
        if pred == to_bb || !cfg.doms.dominates(from_bb, pred) {
            return false;
        }
        if visited.insert(pred) {
            work.push(pred);
        }
    }
    while let Some(mid) = work.pop() {
        if func.blocks[mid].invoke_op().is_some()
            || !func.blocks[mid]
                .plain_ops
                .iter()
                .all(op_is_read_only_no_mem_barrier)
        {
            return false;
        }
        for pred in cfg.reachable_preds(mid) {
            if pred == from_bb {
                continue;
            }
            if pred == to_bb || !cfg.doms.dominates(from_bb, pred) {
                return false;
            }
            if visited.insert(pred) {
                work.push(pred);
            }
        }
    }
    true
}

/// Returns `true` when `ty` contains no `UnsafeCell`, union, or opaque interior-mutable type by
/// value (Rust `Freeze`), so an immutable `&ty` reference cannot be mutated while live.
fn ty_is_freeze(table: &TypeTable, interns: Option<&Interns>, ty: TypeId) -> bool {
    let Some(interns) = interns else {
        return false;
    };
    let mut freeze = true;
    table.visit_types(ty, TypeWalk::ByValue, &mut |cur| {
        if !freeze {
            return;
        }
        let Some(desc) = table.get(cur) else {
            freeze = false;
            return;
        };
        if desc.js.crosses_transparent_union
            || crate::analysis::heap::is_unsafe_cell_descriptor(desc, interns)
            || matches!(
                desc.kind,
                TypeKind::Adt {
                    kind: AdtKind::Union { .. } | AdtKind::Opaque,
                    ..
                } | TypeKind::Opaque
                    | TypeKind::Foreign(_)
            )
        {
            freeze = false;
        }
    });
    freeze
}

/// Resolves a pure `Downcast`/`Field` projection chain from `start_ty`, permitting transparent
/// single-field wrappers (`OnceCell<T>` -> `UnsafeCell<Option<T>>` -> `Option<T>` -> `T`) while
/// requiring the final target type to be direct and non-cloning.
fn resolve_deref_proj_steps(
    table: &TypeTable,
    start_ty: TypeId,
    projs: &[Proj],
) -> Option<(Vec<CellProjStep>, TypeId)> {
    let mut steps = Vec::with_capacity(projs.len());
    let mut cur_ty = start_ty;
    let mut pending_variant: Option<u32> = None;
    for step in projs {
        match *step {
            Proj::Downcast { variant } => {
                if pending_variant.is_some() {
                    return None;
                }
                let peeled = table.peeled(cur_ty);
                if !matches!(
                    table.get(peeled).map(|d| &d.kind),
                    Some(TypeKind::Adt {
                        kind: AdtKind::Enum { .. },
                        ..
                    })
                ) {
                    return None;
                }
                pending_variant = Some(variant);
            }
            Proj::Field { field, ty } => {
                let peeled = table.peeled(cur_ty);
                match table.get(peeled).map(|d| &d.kind) {
                    Some(TypeKind::Adt {
                        kind: AdtKind::Struct { .. } | AdtKind::Enum { .. },
                        ..
                    })
                    | Some(TypeKind::Tuple(_)) => {}
                    _ => return None,
                }
                let desc = table.field(cur_ty, pending_variant.map(VariantIdx), FieldIdx(field))?;
                if desc.ty != ty {
                    return None;
                }
                let is_transparent_step = pending_variant.is_none()
                    && table
                        .transparent_field(cur_ty)
                        .is_some_and(|tf| tf.field == FieldIdx(field) && tf.ty == ty);
                if !is_transparent_step && table.needs_clone(ty) {
                    return None;
                }
                steps.push((pending_variant.take(), field, ty));
                cur_ty = ty;
            }
            _ => return None,
        }
    }
    if pending_variant.is_some() || table.is_indirect(cur_ty) || table.needs_clone(cur_ty) {
        return None;
    }
    Some((steps, cur_ty))
}

/// If `from_ty` transparently unwraps to `to_ty` in 1..=8 steps, appends the corresponding
/// `Proj::Field` steps to `out`.
fn append_transparent_peel_projs(
    table: &TypeTable,
    mut from_ty: TypeId,
    to_ty: TypeId,
    out: &mut Vec<Proj>,
) -> bool {
    for _ in 0..8 {
        if from_ty == to_ty {
            return true;
        }
        let Some(tf) = table.transparent_field(from_ty) else {
            return false;
        };
        out.push(Proj::Field {
            field: tf.field.0,
            ty: tf.ty,
        });
        from_ty = tf.ty;
    }
    from_ty == to_ty
}

fn is_direct_rc_field_ty(table: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = table.get(ty) else {
        return false;
    };
    !desc.js.is_indirect
        && !desc.js.needs_clone
        && desc.layout.is_sized()
        && !desc.layout.is_zst()
        && desc.boundary() == PinnedBoundary::None
        && desc.abi() == NominalAbi::Rust
        && desc.allocator() == AllocatorIdentity::Global
        && matches!(
            desc.candidate(),
            RepresentationCandidate::Rc | RepresentationCandidate::Arc
        )
}

enum MergeEdgePlan {
    Reuse {
        base_val: ValueId,
        steps: Vec<CellProjStep>,
        /// Optional sole-use `BorrowView`/`RawView`/`Cast`/`Copy`/`Move` in `pred_bb` producing
        /// `orig_arg`, which can be removed and redefined in place at the end of `pred_bb` so it
        /// immediately detaches from the hot pointer before `rematerialize_non_escaping_view_derefs`.
        reusable_pred_op: Option<(usize, ValueId)>,
    },
    EmitDeref(ValueId),
}

struct ProjDerefPlan {
    sub_bb: RBlockId,
    sub_oi: usize,
    view_val: ValueId,
    field_ty: TypeId,
    steps: Vec<CellProjStep>,
    sub_derefs: Vec<(RBlockId, usize, ValueId)>,
    sub_dead_ops: Vec<(RBlockId, usize)>,
}

struct ProjRcDerefPlan {
    sub_bb: RBlockId,
    sub_oi: usize,
    view_val: ValueId,
    field_ty: TypeId,
    steps: Vec<CellProjStep>,
}

struct PtrParamMemberPlan {
    merge_bb: RBlockId,
    orig_param: ValueId,
    derefs: Vec<(RBlockId, usize, ValueId)>,
    proj_derefs: Vec<ProjDerefPlan>,
    proj_rc_derefs: Vec<ProjRcDerefPlan>,
    dead_ops: Vec<(RBlockId, usize)>,
}

struct PtrParamGroupPlan {
    elem_ty: TypeId,
    members: Vec<PtrParamMemberPlan>,
    /// External incoming edges `(pred_bb, target_bb, param_pos, orig_arg, edge_plan)` feeding
    /// any member of `members` from outside the group.
    boundary_edges: Vec<(RBlockId, RBlockId, usize, ValueId, MergeEdgePlan)>,
}

/// Promotes deref-only immutable `&T` merge `BlockParam` groups (`OnceCell::get_or_init` diamonds,
/// including chained inner -> outer merges and projected field-deref / direct `RcDeref` borrows)
/// into direct `T` value parameters when at least one incoming (hot) edge can reuse an
/// already-loaded dominating `OpKind::Deref` (directly or through pure `Downcast`/`Field`
/// projections), removing both the second hot-path load and the hot-path pointer escape so
/// downstream [`rematerialize_non_escaping_view_derefs`] + [`sink_pure_ops_checked`] can sink the
/// `{ $b, $o }` slot allocation exclusively into the cold miss branch.
struct PtrMergeUseIndex {
    def_plain: IndexVec<ValueId, Option<(RBlockId, usize)>>,
    def_invoke_bb: IndexVec<ValueId, Option<RBlockId>>,
    param_def: IndexVec<ValueId, Option<(RBlockId, usize)>>,
    moved: BitSet<ValueId>,
    op_uses: IndexVec<ValueId, Vec<(RBlockId, usize)>>,
    non_edge_term_uses: BitSet<ValueId>,
    edge_arg_targets: IndexVec<ValueId, Vec<(RBlockId, RBlockId, usize)>>,
    all_preds: IndexVec<RBlockId, Vec<RBlockId>>,
}

impl PtrMergeUseIndex {
    fn build(func: &Func) -> Self {
        let n_vals = func.values.len();
        let mut def_plain: IndexVec<ValueId, Option<(RBlockId, usize)>> =
            IndexVec::from_elem(None, n_vals);
        let mut def_invoke_bb: IndexVec<ValueId, Option<RBlockId>> =
            IndexVec::from_elem(None, n_vals);
        let mut param_def: IndexVec<ValueId, Option<(RBlockId, usize)>> =
            IndexVec::from_elem(None, n_vals);
        let mut moved: BitSet<ValueId> = BitSet::with_capacity(n_vals);
        let mut op_uses: IndexVec<ValueId, Vec<(RBlockId, usize)>> =
            IndexVec::from_elem(Vec::new(), n_vals);
        let mut non_edge_term_uses: BitSet<ValueId> = BitSet::with_capacity(n_vals);
        let mut edge_arg_targets: IndexVec<ValueId, Vec<(RBlockId, RBlockId, usize)>> =
            IndexVec::from_elem(Vec::new(), n_vals);
        let mut all_preds: IndexVec<RBlockId, Vec<RBlockId>> =
            IndexVec::from_elem(Vec::new(), func.blocks.len());

        for (bb, block) in func.blocks.iter_enumerated() {
            for (pos, &p) in block.params.iter().enumerate() {
                if let Some(slot) = param_def.get_mut(p) {
                    *slot = Some((bb, pos));
                }
            }
            for (oi, op) in block.plain_ops.iter().enumerate() {
                if let Some(res) = op.result {
                    def_plain[res] = Some((bb, oi));
                }
                if let Some(m) = op.kind.moved() {
                    if func.values.get(m).is_some() {
                        moved.insert(m);
                    }
                }
                op.kind.for_each_use(|v| {
                    if let Some(list) = op_uses.get_mut(v) {
                        if list.last().copied() != Some((bb, oi)) {
                            list.push((bb, oi));
                        }
                    }
                });
            }
            if let Some(inv) = block.invoke_op() {
                let oi = block.plain_ops.len();
                if let Some(res) = inv.result {
                    def_invoke_bb[res] = Some(bb);
                }
                if let Some(m) = inv.kind.moved() {
                    if func.values.get(m).is_some() {
                        moved.insert(m);
                    }
                }
                inv.kind.for_each_use(|v| {
                    if let Some(list) = op_uses.get_mut(v) {
                        if list.last().copied() != Some((bb, oi)) {
                            list.push((bb, oi));
                        }
                    }
                });
            }
            match &block.term {
                RTerm::Switch { scrut, .. }
                | RTerm::Return(Some(scrut))
                | RTerm::Throw(Some(scrut))
                    if func.values.get(*scrut).is_some() =>
                {
                    non_edge_term_uses.insert(*scrut);
                }
                _ => {}
            }
            block.term.for_each_target(|target| {
                all_preds[target.block].push(bb);
                for (arg_pos, &arg) in target.args.iter().enumerate() {
                    if let Some(list) = edge_arg_targets.get_mut(arg) {
                        list.push((bb, target.block, arg_pos));
                    }
                }
            });
        }

        Self {
            def_plain,
            def_invoke_bb,
            param_def,
            moved,
            op_uses,
            non_edge_term_uses,
            edge_arg_targets,
            all_preds,
        }
    }
}

enum AuditedProjBorrow {
    Deref(ProjDerefPlan),
    RcDeref(ProjRcDerefPlan),
}

struct AuditedMember {
    plan: PtrParamMemberPlan,
    aliases: BTreeSet<ValueId>,
    claimed_ops: Vec<(RBlockId, usize)>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "audits a projected BorrowView against the shared PtrMergeUseIndex and claim table"
)]
fn audit_projected_borrow_use(
    func: &Func,
    table: &TypeTable,
    cfg: &Cfg,
    idx: &PtrMergeUseIndex,
    claimed_ops: &BTreeSet<(RBlockId, usize)>,
    member_bb: RBlockId,
    elem_ty: TypeId,
    freeze: bool,
    sub_bb: RBlockId,
    sub_oi: usize,
    v_sub: ValueId,
    rest_projs: &[Proj],
) -> Option<AuditedProjBorrow> {
    if rest_projs.is_empty()
        || func.values[v_sub].carrier != Carrier::Baseline
        || idx.moved.contains(v_sub)
    {
        return None;
    }
    let (steps, field_ty) = resolve_deref_proj_steps(table, elem_ty, rest_projs)?;
    if table.pointee(func.values[v_sub].ty) != Some(field_ty) {
        return None;
    }
    if !freeze && !no_mem_barrier_between(func, cfg, member_bb, 0, sub_bb, sub_oi) {
        return None;
    }

    let mut sub_aliases: BTreeSet<ValueId> = BTreeSet::new();
    let mut work: Vec<ValueId> = vec![v_sub];
    sub_aliases.insert(v_sub);
    let mut sub_derefs: Vec<(RBlockId, usize, ValueId)> = Vec::new();
    let mut sub_dead_ops: Vec<(RBlockId, usize)> = Vec::new();
    let mut rc_deref_sites: Vec<(RBlockId, usize)> = Vec::new();

    while let Some(cur) = work.pop() {
        if idx.non_edge_term_uses.contains(cur) || !idx.edge_arg_targets[cur].is_empty() {
            return None;
        }
        for &(u_bb, u_oi) in &idx.op_uses[cur] {
            if !cfg.doms.is_reachable(u_bb) || claimed_ops.contains(&(u_bb, u_oi)) {
                return None;
            }
            let u_op = func.blocks[u_bb].op(u_oi)?;
            let is_plain = u_oi < func.blocks[u_bb].plain_ops.len();
            match &u_op.kind {
                OpKind::Deref(p) if is_plain && *p == cur => {
                    let res = u_op.result?;
                    let r_def = func.values[res];
                    if r_def.ty != field_ty || r_def.carrier != Carrier::Baseline {
                        return None;
                    }
                    if !freeze && !no_mem_barrier_between(func, cfg, member_bb, 0, u_bb, u_oi) {
                        return None;
                    }
                    sub_derefs.push((u_bb, u_oi, res));
                }
                OpKind::Call {
                    semantic: CallSemantic::Standard(StandardOperation::RcDeref),
                    args,
                    ..
                } if args.as_slice() == [cur] => {
                    if !freeze
                        && !no_mem_barrier_between(
                            func,
                            cfg,
                            member_bb,
                            0,
                            u_bb,
                            u_oi.min(func.blocks[u_bb].plain_ops.len()),
                        )
                    {
                        return None;
                    }
                    rc_deref_sites.push((u_bb, u_oi));
                }
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype,
                    v: src,
                    ..
                } if is_plain && *src == cur => {
                    let res = u_op.result?;
                    let r_def = func.values[res];
                    if r_def.carrier != Carrier::Baseline
                        || table.pointee(r_def.ty) != Some(field_ty)
                    {
                        return None;
                    }
                    sub_dead_ops.push((u_bb, u_oi));
                    if sub_aliases.insert(res) {
                        work.push(res);
                    }
                }
                OpKind::Drop {
                    root: Root::Value(v),
                    path,
                    glue: DropGlue::None,
                } if is_plain && *v == cur && path.is_empty() => {
                    sub_dead_ops.push((u_bb, u_oi));
                }
                _ => return None,
            }
        }
    }

    if !rc_deref_sites.is_empty() {
        if !is_direct_rc_field_ty(table, field_ty) {
            return None;
        }
        return Some(AuditedProjBorrow::RcDeref(ProjRcDerefPlan {
            sub_bb,
            sub_oi,
            view_val: v_sub,
            field_ty,
            steps,
        }));
    }
    if sub_derefs.is_empty() {
        return None;
    }
    Some(AuditedProjBorrow::Deref(ProjDerefPlan {
        sub_bb,
        sub_oi,
        view_val: v_sub,
        field_ty,
        steps,
        sub_derefs,
        sub_dead_ops,
    }))
}

#[expect(
    clippy::too_many_arguments,
    reason = "audits alias closure, projected borrows, and edge-arg confinement for one merge param"
)]
fn audit_ptr_merge_member(
    func: &Func,
    table: &TypeTable,
    cfg: &Cfg,
    idx: &PtrMergeUseIndex,
    claimed_ops: &BTreeSet<(RBlockId, usize)>,
    merge_bb: RBlockId,
    p_merge: ValueId,
    elem_ty: TypeId,
    freeze: bool,
    allowed_edge_targets: &BTreeSet<(RBlockId, usize)>,
    require_local_read: bool,
) -> Option<AuditedMember> {
    let mut aliases: BTreeSet<ValueId> = BTreeSet::new();
    let mut work: Vec<ValueId> = vec![p_merge];
    aliases.insert(p_merge);
    let mut derefs: Vec<(RBlockId, usize, ValueId)> = Vec::new();
    let mut proj_derefs: Vec<ProjDerefPlan> = Vec::new();
    let mut proj_rc_derefs: Vec<ProjRcDerefPlan> = Vec::new();
    let mut dead_ops: Vec<(RBlockId, usize)> = Vec::new();
    let mut local_claimed: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    let mut any_allowed_edge = false;

    while let Some(cur) = work.pop() {
        if idx.non_edge_term_uses.contains(cur) {
            return None;
        }
        for &(src_bb, target_bb, target_pos) in &idx.edge_arg_targets[cur] {
            if !allowed_edge_targets.contains(&(target_bb, target_pos)) {
                return None;
            }
            if !freeze
                && (func.blocks[src_bb].invoke_op().is_some()
                    || !no_mem_barrier_between(
                        func,
                        cfg,
                        merge_bb,
                        0,
                        src_bb,
                        func.blocks[src_bb].plain_ops.len(),
                    ))
            {
                return None;
            }
            any_allowed_edge = true;
        }
        for &(u_bb, u_oi) in &idx.op_uses[cur] {
            if !cfg.doms.is_reachable(u_bb)
                || u_oi >= func.blocks[u_bb].plain_ops.len()
                || claimed_ops.contains(&(u_bb, u_oi))
                || local_claimed.contains(&(u_bb, u_oi))
            {
                return None;
            }
            let u_op = &func.blocks[u_bb].plain_ops[u_oi];
            match &u_op.kind {
                OpKind::Deref(p) if *p == cur => {
                    let res = u_op.result?;
                    let r_def = func.values[res];
                    if r_def.ty != elem_ty || r_def.carrier != Carrier::Baseline {
                        return None;
                    }
                    if !freeze && !no_mem_barrier_between(func, cfg, merge_bb, 0, u_bb, u_oi) {
                        return None;
                    }
                    local_claimed.insert((u_bb, u_oi));
                    derefs.push((u_bb, u_oi, res));
                }
                OpKind::BorrowView {
                    root: Root::Value(r),
                    path,
                    mutable: false,
                } if *r == cur => {
                    let v_sub = u_op.result?;
                    let [Proj::Deref, rest @ ..] = path.as_slice() else {
                        return None;
                    };
                    let mut combined_claimed = claimed_ops.clone();
                    combined_claimed.extend(local_claimed.iter().copied());
                    combined_claimed.insert((u_bb, u_oi));
                    match audit_projected_borrow_use(
                        func,
                        table,
                        cfg,
                        idx,
                        &combined_claimed,
                        merge_bb,
                        elem_ty,
                        freeze,
                        u_bb,
                        u_oi,
                        v_sub,
                        rest,
                    )? {
                        AuditedProjBorrow::Deref(plan) => {
                            local_claimed.insert((u_bb, u_oi));
                            for &(db, do_, _) in &plan.sub_derefs {
                                local_claimed.insert((db, do_));
                            }
                            for &loc in &plan.sub_dead_ops {
                                local_claimed.insert(loc);
                            }
                            proj_derefs.push(plan);
                        }
                        AuditedProjBorrow::RcDeref(plan) => {
                            local_claimed.insert((u_bb, u_oi));
                            proj_rc_derefs.push(plan);
                        }
                    }
                }
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype,
                    v: src,
                    ..
                } if *src == cur => {
                    let res = u_op.result?;
                    let r_def = func.values[res];
                    if r_def.carrier != Carrier::Baseline
                        || table.pointee(r_def.ty) != Some(elem_ty)
                    {
                        return None;
                    }
                    local_claimed.insert((u_bb, u_oi));
                    dead_ops.push((u_bb, u_oi));
                    if aliases.insert(res) {
                        work.push(res);
                    }
                }
                OpKind::Drop {
                    root: Root::Value(v),
                    path,
                    glue: DropGlue::None,
                } if *v == cur && path.is_empty() => {
                    local_claimed.insert((u_bb, u_oi));
                    dead_ops.push((u_bb, u_oi));
                }
                _ => return None,
            }
        }
    }

    let has_local_read =
        !derefs.is_empty() || !proj_derefs.is_empty() || !proj_rc_derefs.is_empty();
    if require_local_read {
        if !has_local_read {
            return None;
        }
    } else if !has_local_read && !any_allowed_edge {
        return None;
    }

    Some(AuditedMember {
        plan: PtrParamMemberPlan {
            merge_bb,
            orig_param: p_merge,
            derefs,
            proj_derefs,
            proj_rc_derefs,
            dead_ops,
        },
        aliases,
        claimed_ops: local_claimed.into_iter().collect(),
    })
}

fn apply_ptr_param_merge_plans(func: &mut FuncMut<'_>, plans: Vec<PtrParamGroupPlan>) -> bool {
    if plans.is_empty() {
        return false;
    }

    let raw = func.raw_mut();
    let mut replacements: Vec<(ValueId, ValueId)> = Vec::new();
    let mut per_block_replaces: BTreeMap<RBlockId, Vec<(usize, Vec<Op>)>> = BTreeMap::new();
    let mut per_block_appends: BTreeMap<RBlockId, Vec<Op>> = BTreeMap::new();

    for plan in plans {
        for member in plan.members {
            let origin = raw.values[member.orig_param].origin;
            let v_merge = member.orig_param;
            raw.values[v_merge].ty = plan.elem_ty;

            for (d_bb, d_oi, d_res) in member.derefs {
                let d_origin = raw.blocks[d_bb].plain_ops[d_oi].origin;
                per_block_replaces.entry(d_bb).or_default().push((
                    d_oi,
                    vec![Op {
                        result: Some(d_res),
                        origin: d_origin,
                        kind: OpKind::Copy(v_merge),
                    }],
                ));
                replacements.push((d_res, v_merge));
            }
            for (a_bb, a_oi) in member.dead_ops {
                let a_origin = raw.blocks[a_bb].plain_ops[a_oi].origin;
                if let Some(alias_res) = raw.blocks[a_bb].plain_ops[a_oi].result {
                    raw.values[alias_res].ty = plan.elem_ty;
                    per_block_replaces.entry(a_bb).or_default().push((
                        a_oi,
                        vec![Op {
                            result: Some(alias_res),
                            origin: a_origin,
                            kind: OpKind::Copy(v_merge),
                        }],
                    ));
                } else {
                    per_block_replaces
                        .entry(a_bb)
                        .or_default()
                        .push((a_oi, Vec::new()));
                }
            }
            for proj in member.proj_derefs {
                let sub_origin = raw.blocks[proj.sub_bb].plain_ops[proj.sub_oi].origin;
                let mut ops = Vec::with_capacity(proj.steps.len());
                let mut cur = v_merge;
                for (si, (variant, field, step_ty)) in proj.steps.iter().copied().enumerate() {
                    let is_last = si + 1 == proj.steps.len();
                    let res = if is_last {
                        raw.values[proj.view_val].ty = proj.field_ty;
                        proj.view_val
                    } else {
                        raw.push_value(step_ty, Carrier::Baseline, sub_origin)
                    };
                    ops.push(Op {
                        result: Some(res),
                        origin: sub_origin,
                        kind: OpKind::Field {
                            base: cur,
                            variant,
                            field,
                        },
                    });
                    cur = res;
                }
                per_block_replaces
                    .entry(proj.sub_bb)
                    .or_default()
                    .push((proj.sub_oi, ops));
                for (d_bb, d_oi, d_res) in proj.sub_derefs {
                    let d_origin = raw.blocks[d_bb].plain_ops[d_oi].origin;
                    per_block_replaces.entry(d_bb).or_default().push((
                        d_oi,
                        vec![Op {
                            result: Some(d_res),
                            origin: d_origin,
                            kind: OpKind::Copy(proj.view_val),
                        }],
                    ));
                    replacements.push((d_res, proj.view_val));
                }
                for (a_bb, a_oi) in proj.sub_dead_ops {
                    let a_origin = raw.blocks[a_bb].plain_ops[a_oi].origin;
                    if let Some(alias_res) = raw.blocks[a_bb].plain_ops[a_oi].result {
                        raw.values[alias_res].ty = proj.field_ty;
                        per_block_replaces.entry(a_bb).or_default().push((
                            a_oi,
                            vec![Op {
                                result: Some(alias_res),
                                origin: a_origin,
                                kind: OpKind::Copy(proj.view_val),
                            }],
                        ));
                    } else {
                        per_block_replaces
                            .entry(a_bb)
                            .or_default()
                            .push((a_oi, Vec::new()));
                    }
                }
            }
            for rc_proj in member.proj_rc_derefs {
                let sub_origin = raw.blocks[rc_proj.sub_bb].plain_ops[rc_proj.sub_oi].origin;
                let cell_id = raw.cells.push(CellDef {
                    ty: rc_proj.field_ty,
                    boxed: true,
                    preserve_identity: false,
                    origin: sub_origin,
                });
                let mut ops = Vec::with_capacity(rc_proj.steps.len() + 3);
                let mut cur = v_merge;
                for (variant, field, step_ty) in rc_proj.steps {
                    let mid = raw.push_value(step_ty, Carrier::Baseline, sub_origin);
                    ops.push(Op {
                        result: Some(mid),
                        origin: sub_origin,
                        kind: OpKind::Field {
                            base: cur,
                            variant,
                            field,
                        },
                    });
                    cur = mid;
                }
                ops.push(Op {
                    result: None,
                    origin: sub_origin,
                    kind: OpKind::CellAlloc(cell_id),
                });
                ops.push(Op {
                    result: None,
                    origin: sub_origin,
                    kind: OpKind::CellStore {
                        cell: cell_id,
                        v: cur,
                    },
                });
                ops.push(Op {
                    result: Some(rc_proj.view_val),
                    origin: sub_origin,
                    kind: OpKind::BorrowView {
                        root: Root::Cell(cell_id),
                        path: Vec::new(),
                        mutable: false,
                    },
                });
                per_block_replaces
                    .entry(rc_proj.sub_bb)
                    .or_default()
                    .push((rc_proj.sub_oi, ops));
            }
            let _ = origin;
        }

        for (pred_bb, target_bb, param_pos, _orig_arg, edge_plan) in plan.boundary_edges {
            let origin = raw.values[raw.blocks[target_bb].params[param_pos]].origin;
            let new_val = match edge_plan {
                MergeEdgePlan::Reuse {
                    base_val,
                    steps,
                    reusable_pred_op,
                } => {
                    let appends = per_block_appends.entry(pred_bb).or_default();
                    if let Some((arg_oi, reuse_val)) = reusable_pred_op {
                        per_block_replaces
                            .entry(pred_bb)
                            .or_default()
                            .push((arg_oi, Vec::new()));
                        raw.values[reuse_val].ty = plan.elem_ty;
                        if steps.is_empty() {
                            appends.push(Op {
                                result: Some(reuse_val),
                                origin,
                                kind: OpKind::Copy(base_val),
                            });
                        } else {
                            let mut cur = base_val;
                            for (si, (variant, field, step_ty)) in steps.iter().copied().enumerate()
                            {
                                let is_last = si + 1 == steps.len();
                                let res = if is_last {
                                    reuse_val
                                } else {
                                    raw.push_value(step_ty, Carrier::Baseline, origin)
                                };
                                appends.push(Op {
                                    result: Some(res),
                                    origin,
                                    kind: OpKind::Field {
                                        base: cur,
                                        variant,
                                        field,
                                    },
                                });
                                cur = res;
                            }
                        }
                        reuse_val
                    } else {
                        let mut cur = base_val;
                        for (variant, field, step_ty) in steps {
                            let mid = raw.push_value(step_ty, Carrier::Baseline, origin);
                            appends.push(Op {
                                result: Some(mid),
                                origin,
                                kind: OpKind::Field {
                                    base: cur,
                                    variant,
                                    field,
                                },
                            });
                            cur = mid;
                        }
                        cur
                    }
                }
                MergeEdgePlan::EmitDeref(ptr_arg) => {
                    let loaded = raw.push_value(plan.elem_ty, Carrier::Baseline, origin);
                    per_block_appends.entry(pred_bb).or_default().push(Op {
                        result: Some(loaded),
                        origin,
                        kind: OpKind::Deref(ptr_arg),
                    });
                    loaded
                }
            };

            raw.blocks[pred_bb].term.for_each_target_mut(|target| {
                if target.block == target_bb {
                    if let Some(slot) = target.args.get_mut(param_pos) {
                        *slot = new_val;
                    }
                }
            });
        }
    }

    for (bb, mut edits) in per_block_replaces {
        edits.sort_by_key(|a| std::cmp::Reverse(a.0));
        for (oi, ops) in edits {
            raw.blocks[bb].plain_ops.splice(oi..=oi, ops);
        }
    }
    for (bb, ops) in per_block_appends {
        raw.blocks[bb].plain_ops.extend(ops);
    }

    substitute_dense(raw, &replacements);
    true
}

/// Proves that `val` (at the end of `pred_bb`) is a guaranteed-non-null, initialized Rust `&T`
/// reference that may be safely dereferenced speculatively in `pred_bb` by
/// `promote_deref_only_ptr_block_params`.
///
/// Fails closed on `OpKind::Const(_)` (such as `ConstTree::Unit` materialized by PEA for an
/// inactive `Option<&T>` / `Bound<&T>` payload), `RawView`, pointer casts from integers, bounds-
/// checked slice/index projections, and unverified `BlockParam`s.
fn ptr_arg_is_guaranteed_deref(
    func: &Func,
    table: &TypeTable,
    cfg: &Cfg,
    idx: &PtrMergeUseIndex,
    mut val: ValueId,
    pred_bb: RBlockId,
    depth: u8,
) -> bool {
    if depth >= 4 {
        return false;
    }
    for _ in 0..8 {
        let Some((bb, oi)) = idx.def_plain[val] else {
            break;
        };
        match &func.blocks[bb].plain_ops[oi].kind {
            OpKind::Copy(src) | OpKind::Move(src) => val = *src,
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Subtype,
                v: src,
                from,
                to,
            } if table.pointee(*from).is_some() && table.pointee(*from) == table.pointee(*to) => {
                val = *src;
            }
            _ => break,
        }
    }
    if let Some((param_bb, param_pos)) = idx.param_def[val] {
        if param_bb == FuncBuilder::ENTRY {
            return matches!(
                table.get(func.values[val].ty).map(|d| &d.kind),
                Some(TypeKind::Reference { .. })
            );
        }
        let mut saw_edge = false;
        for &p_bb in &idx.all_preds[param_bb] {
            if !cfg.doms.is_reachable(p_bb) {
                continue;
            }
            let mut edge_ok = true;
            func.blocks[p_bb].term.for_each_target(|t| {
                if t.block != param_bb {
                    return;
                }
                let Some(&arg) = t.args.get(param_pos) else {
                    edge_ok = false;
                    return;
                };
                saw_edge = true;
                if arg != val
                    && !ptr_arg_is_guaranteed_deref(func, table, cfg, idx, arg, p_bb, depth + 1)
                {
                    edge_ok = false;
                }
            });
            if !edge_ok {
                return false;
            }
        }
        return saw_edge;
    }
    if let Some(inv_bb) = idx.def_invoke_bb[val] {
        return cfg.doms.dominates(inv_bb, pred_bb)
            && matches!(
                table.get(func.values[val].ty).map(|d| &d.kind),
                Some(TypeKind::Reference { .. })
            );
    }
    let Some((def_bb, def_oi)) = idx.def_plain[val] else {
        return false;
    };
    match &func.blocks[def_bb].plain_ops[def_oi].kind {
        OpKind::BorrowView {
            root,
            path,
            mutable: false,
        } => {
            let (has_leading_deref, rest) = match path.as_slice() {
                [Proj::Deref, rest @ ..] => (true, rest),
                other => (false, other),
            };
            if !rest.iter().all(|p| matches!(p, Proj::Field { .. })) {
                return false;
            }
            match *root {
                Root::Value(r) => {
                    if has_leading_deref {
                        ptr_arg_is_guaranteed_deref(func, table, cfg, idx, r, def_bb, depth + 1)
                    } else {
                        true
                    }
                }
                Root::Cell(c) => {
                    if has_leading_deref {
                        return false;
                    }
                    // Require a dominating `CellStore` to `c` before `def_oi` (or in a strictly
                    // dominating block) so we never speculatively read an uninitialized cell.
                    let in_same_bb = func.blocks[def_bb].plain_ops[..def_oi]
                        .iter()
                        .any(|op| matches!(op.kind, OpKind::CellStore { cell, .. } if cell == c));
                    if in_same_bb {
                        return true;
                    }
                    let mut cur = cfg.doms.idom[def_bb];
                    while let Some(dom_bb) = cur {
                        if func.blocks[dom_bb].plain_ops.iter().any(
                            |op| matches!(op.kind, OpKind::CellStore { cell, .. } if cell == c),
                        ) {
                            return true;
                        }
                        if dom_bb == FuncBuilder::ENTRY {
                            break;
                        }
                        cur = cfg.doms.idom[dom_bb];
                    }
                    false
                }
            }
        }
        OpKind::Call { .. } => matches!(
            table.get(func.values[val].ty).map(|d| &d.kind),
            Some(TypeKind::Reference { .. })
        ),
        OpKind::Deref(inner) => {
            matches!(
                table.get(func.values[val].ty).map(|d| &d.kind),
                Some(TypeKind::Reference { .. })
            ) && ptr_arg_is_guaranteed_deref(func, table, cfg, idx, *inner, def_bb, depth + 1)
        }
        // Fail closed on `OpKind::Const(_)` (inactive `Option<&T>` / `Bound<&T>` `ConstTree::Unit`),
        // `RawView`, `Cast`, `Field`, `CellLoad`, etc.
        _ => false,
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "verifies alias closure, chained merge groups, and per-edge dominating-Deref reuse"
)]
fn promote_deref_only_ptr_block_params(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    interns: Option<&Interns>,
    cfg: &Cfg,
) -> bool {
    let idx = PtrMergeUseIndex::build(func);

    let peel_ptr_alias = |mut v: ValueId| -> ValueId {
        for _ in 0..8 {
            let Some((bb, oi)) = idx.def_plain[v] else {
                break;
            };
            match &func.blocks[bb].plain_ops[oi].kind {
                OpKind::Copy(src) | OpKind::Move(src) => v = *src,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype,
                    v: src,
                    from,
                    to,
                } if table.pointee(*from).is_some()
                    && table.pointee(*from) == table.pointee(*to) =>
                {
                    v = *src;
                }
                _ => break,
            }
        }
        v
    };

    // Index all baseline plain-op `OpKind::Deref(ptr)` by peeled `ptr`.
    let mut derefs_by_ptr: BTreeMap<ValueId, Vec<(ValueId, RBlockId, usize)>> = BTreeMap::new();
    for &bb in &cfg.doms.rpo {
        for (oi, op) in func.blocks[bb].plain_ops.iter().enumerate() {
            if let OpKind::Deref(ptr) = op.kind {
                if let Some(res) = op.result {
                    if func.values[res].carrier == Carrier::Baseline && !idx.moved.contains(res) {
                        derefs_by_ptr
                            .entry(peel_ptr_alias(ptr))
                            .or_default()
                            .push((res, bb, oi));
                    }
                }
            }
        }
    }
    if derefs_by_ptr.is_empty() {
        return false;
    }

    let mut plans: Vec<PtrParamGroupPlan> = Vec::new();
    let mut claimed_ops: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    let mut claimed_params: BTreeSet<(RBlockId, usize)> = BTreeSet::new();

    for &root_bb in &cfg.doms.rpo {
        if root_bb == FuncBuilder::ENTRY || func.blocks[root_bb].params.is_empty() {
            continue;
        }
        if idx.all_preds[root_bb].len() < 2
            || idx.all_preds[root_bb]
                .iter()
                .any(|&p| p == root_bb || !cfg.doms.is_reachable(p))
        {
            continue;
        }

        for (root_pos, &p_root) in func.blocks[root_bb].params.iter().enumerate() {
            if claimed_params.contains(&(root_bb, root_pos)) {
                continue;
            }
            let p_def = func.values[p_root];
            if p_def.carrier != Carrier::Baseline || idx.moved.contains(p_root) {
                continue;
            }
            let Some(ptr_desc) = table.get(p_def.ty) else {
                continue;
            };
            if ptr_desc.js.transparent.is_some() {
                continue;
            }
            let TypeKind::Reference {
                pointee: elem_ty,
                mutable: false,
            } = ptr_desc.kind
            else {
                continue;
            };
            if table.is_indirect(elem_ty) || table.needs_clone(elem_ty) {
                continue;
            }

            let freeze = ty_is_freeze(table, interns, elem_ty);
            let empty_targets = BTreeSet::new();
            let Some(root_audited) = audit_ptr_merge_member(
                func,
                table,
                cfg,
                &idx,
                &claimed_ops,
                root_bb,
                p_root,
                elem_ty,
                freeze,
                &empty_targets,
                true,
            ) else {
                continue;
            };

            // Expand backward into chained inner merge `BlockParam`s (`B146(v430) -> B128(v40)`)
            // while resolving every external boundary edge.
            let mut group_members: Vec<PtrParamMemberPlan> = vec![root_audited.plan];
            let mut group_param_set: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
            group_param_set.insert((root_bb, root_pos));
            let mut group_aliases: BTreeSet<ValueId> = root_audited.aliases;
            let mut group_claimed_ops: BTreeSet<(RBlockId, usize)> =
                root_audited.claimed_ops.into_iter().collect();
            let mut boundary_edges: Vec<(RBlockId, RBlockId, usize, ValueId, MergeEdgePlan)> =
                Vec::new();
            let mut any_reused = false;
            let mut edges_ok = true;
            let mut queue: VecDeque<(RBlockId, usize)> = VecDeque::new();
            queue.push_back((root_bb, root_pos));

            while let Some((cur_bb, cur_pos)) = queue.pop_front() {
                let mut unique_preds: Vec<RBlockId> = idx.all_preds[cur_bb].clone();
                unique_preds.sort_unstable();
                unique_preds.dedup();

                for pred_bb in unique_preds {
                    let mut pred_args: Vec<ValueId> = Vec::new();
                    func.blocks[pred_bb].term.for_each_target(|t| {
                        if t.block == cur_bb {
                            if let Some(&arg) = t.args.get(cur_pos) {
                                pred_args.push(arg);
                            }
                        }
                    });
                    if pred_args.is_empty() {
                        edges_ok = false;
                        break;
                    }
                    let first_arg = pred_args[0];
                    if !pred_args.iter().all(|&a| a == first_arg) {
                        edges_ok = false;
                        break;
                    }
                    if idx.def_invoke_bb[first_arg] == Some(pred_bb) {
                        edges_ok = false;
                        break;
                    }
                    if group_aliases.contains(&first_arg) {
                        // Internal edge from an already-accepted group member to a later group
                        // member? Never allow cyclic/self edges; only accept if `first_arg`'s
                        // defining block is NOT dominated by `cur_bb` (already checked on inner
                        // expansion, so hitting an existing alias here means a cycle or self-use).
                        edges_ok = false;
                        break;
                    }

                    // Try to match `first_arg` against an existing dominating `OpKind::Deref`.
                    let mut reused: Option<MergeEdgePlan> = None;
                    let mut cur_ptr = first_arg;
                    let mut rev_projs: Vec<Proj> = Vec::new();
                    'trace: for _ in 0..6 {
                        let peeled_cur = peel_ptr_alias(cur_ptr);
                        if let Some(cands) = derefs_by_ptr.get(&peeled_cur) {
                            let projs: Vec<Proj> = rev_projs.iter().rev().cloned().collect();
                            for &(v0, v0_bb, v0_oi) in cands {
                                if func.blocks[pred_bb].invoke_op().is_some() {
                                    continue;
                                }
                                if !no_mem_barrier_between(
                                    func,
                                    cfg,
                                    v0_bb,
                                    v0_oi + 1,
                                    pred_bb,
                                    func.blocks[pred_bb].plain_ops.len(),
                                ) {
                                    continue;
                                }
                                let v0_ty = func.values[v0].ty;
                                let matched_steps = if projs.is_empty() && v0_ty == elem_ty {
                                    Some(Vec::new())
                                } else if !projs.is_empty() {
                                    resolve_deref_proj_steps(table, v0_ty, &projs).and_then(
                                        |(steps, end_ty)| (end_ty == elem_ty).then_some(steps),
                                    )
                                } else {
                                    None
                                };
                                if let Some(steps) = matched_steps {
                                    // Check if `first_arg` is a sole-use pure view/cast op in
                                    // `pred_bb` so we can remove and redefine it at the end of
                                    // `pred_bb`, immediately detaching it from `peeled_cur`.
                                    let reusable_pred_op =
                                        idx.def_plain[first_arg].and_then(|(arg_bb, arg_oi)| {
                                            if arg_bb != pred_bb
                                                || claimed_ops.contains(&(arg_bb, arg_oi))
                                                || group_claimed_ops.contains(&(arg_bb, arg_oi))
                                                || !idx.op_uses[first_arg].is_empty()
                                                || idx.non_edge_term_uses.contains(first_arg)
                                                || idx.edge_arg_targets[first_arg].is_empty()
                                                || !idx.edge_arg_targets[first_arg].iter().all(
                                                    |&(sb, tb, tp)| {
                                                        sb == pred_bb
                                                            && tb == cur_bb
                                                            && tp == cur_pos
                                                    },
                                                )
                                            {
                                                return None;
                                            }
                                            let pure_view_or_alias = matches!(
                                                func.blocks[arg_bb].plain_ops[arg_oi].kind,
                                                OpKind::BorrowView { mutable: false, .. }
                                                    | OpKind::RawView { mutable: false, .. }
                                                    | OpKind::Copy(_)
                                                    | OpKind::Move(_)
                                                    | OpKind::Cast {
                                                        kind: CastKind::PtrToPtr
                                                            | CastKind::Subtype,
                                                        ..
                                                    }
                                            );
                                            pure_view_or_alias.then_some((arg_oi, first_arg))
                                        });
                                    reused = Some(MergeEdgePlan::Reuse {
                                        base_val: v0,
                                        steps,
                                        reusable_pred_op,
                                    });
                                    break 'trace;
                                }
                            }
                        }

                        let Some((def_bb, def_oi)) = idx.def_plain[peeled_cur] else {
                            break;
                        };
                        match &func.blocks[def_bb].plain_ops[def_oi].kind {
                            OpKind::BorrowView {
                                root: Root::Value(src),
                                path,
                                mutable: false,
                            }
                            | OpKind::RawView {
                                root: Root::Value(src),
                                path,
                                mutable: false,
                            } => {
                                let [Proj::Deref, rest @ ..] = path.as_slice() else {
                                    break;
                                };
                                for p in rest.iter().rev() {
                                    rev_projs.push(*p);
                                }
                                cur_ptr = *src;
                            }
                            OpKind::Cast {
                                kind: CastKind::PtrToPtr | CastKind::Subtype,
                                v: src,
                                from,
                                to,
                            } => {
                                let (Some(from_p), Some(to_p)) =
                                    (table.pointee(*from), table.pointee(*to))
                                else {
                                    break;
                                };
                                let mut peel_steps = Vec::new();
                                if !append_transparent_peel_projs(
                                    table,
                                    from_p,
                                    to_p,
                                    &mut peel_steps,
                                ) {
                                    break;
                                }
                                for p in peel_steps.into_iter().rev() {
                                    rev_projs.push(p);
                                }
                                cur_ptr = *src;
                            }
                            _ => break,
                        }
                    }

                    if let Some(plan) = reused {
                        if let MergeEdgePlan::Reuse {
                            reusable_pred_op: Some((arg_oi, _)),
                            ..
                        } = &plan
                        {
                            group_claimed_ops.insert((pred_bb, *arg_oi));
                        }
                        any_reused = true;
                        boundary_edges.push((pred_bb, cur_bb, cur_pos, first_arg, plan));
                        continue;
                    }

                    // Before falling back to `EmitDeref(first_arg)`, check if `first_arg` is
                    // itself an inner merge `BlockParam` of `pred_bb` that can join this group.
                    let peeled_arg = peel_ptr_alias(first_arg);
                    let expanded_inner = if group_members.len() < 8 {
                        idx.param_def[peeled_arg].and_then(|(inner_bb, inner_pos)| {
                            if inner_bb != pred_bb
                                || inner_bb == FuncBuilder::ENTRY
                                || claimed_params.contains(&(inner_bb, inner_pos))
                                || group_param_set.contains(&(inner_bb, inner_pos))
                                || idx.all_preds[inner_bb].len() < 2
                                || idx.all_preds[inner_bb]
                                    .iter()
                                    .any(|&p| p == inner_bb || !cfg.doms.is_reachable(p))
                                || group_members
                                    .iter()
                                    .any(|m| cfg.doms.dominates(m.merge_bb, inner_bb))
                            {
                                return None;
                            }
                            let inner_def = func.values[peeled_arg];
                            if inner_def.carrier != Carrier::Baseline
                                || idx.moved.contains(peeled_arg)
                            {
                                return None;
                            }
                            let inner_desc = table.get(inner_def.ty)?;
                            if inner_desc.js.transparent.is_some()
                                || !matches!(
                                    inner_desc.kind,
                                    TypeKind::Reference {
                                        pointee,
                                        mutable: false
                                    } if pointee == elem_ty
                                )
                            {
                                return None;
                            }
                            let mut combined_claimed = claimed_ops.clone();
                            combined_claimed.extend(group_claimed_ops.iter().copied());
                            audit_ptr_merge_member(
                                func,
                                table,
                                cfg,
                                &idx,
                                &combined_claimed,
                                inner_bb,
                                peeled_arg,
                                elem_ty,
                                freeze,
                                &group_param_set,
                                false,
                            )
                            .map(|audited| (inner_bb, inner_pos, audited))
                        })
                    } else {
                        None
                    };

                    if let Some((inner_bb, inner_pos, inner_audited)) = expanded_inner {
                        group_param_set.insert((inner_bb, inner_pos));
                        group_aliases.extend(inner_audited.aliases);
                        group_claimed_ops.extend(inner_audited.claimed_ops);
                        group_members.push(inner_audited.plan);
                        queue.push_back((inner_bb, inner_pos));
                        continue;
                    }

                    if func.blocks[pred_bb].invoke_op().is_some()
                        || !ptr_arg_is_guaranteed_deref(
                            func, table, cfg, &idx, peeled_arg, pred_bb, 0,
                        )
                    {
                        edges_ok = false;
                        break;
                    }
                    boundary_edges.push((
                        pred_bb,
                        cur_bb,
                        cur_pos,
                        first_arg,
                        MergeEdgePlan::EmitDeref(first_arg),
                    ));
                }
                if !edges_ok {
                    break;
                }
            }

            if !edges_ok || !any_reused {
                continue;
            }

            claimed_params.extend(group_param_set);
            claimed_ops.extend(group_claimed_ops);
            plans.push(PtrParamGroupPlan {
                elem_ty,
                members: group_members,
                boundary_edges,
            });
        }
    }

    apply_ptr_param_merge_plans(func, plans)
}

/// For a pure immutable `BorrowView`/`RawView` `d` that is dereferenced (`v0 = Deref(d)`) in
/// `def_bb`, escaped/mutated ONLY inside a single strictly dominated `cold_bb`, and dereferenced
/// again in a post-merge block `merge_bb` (`>= 2` incoming edges), introduces a `BlockParam` on
/// `merge_bb` receiving `v0` on hot edges and `Deref(d)` on cold edges, eliminating the hot-path
/// second load and allowing [`rematerialize_non_escaping_view_derefs`] + [`sink_pure_ops_checked`]
/// to sink `d` exclusively into `cold_bb`.
fn forward_post_merge_direct_view_derefs(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    interns: Option<&Interns>,
    cfg: &Cfg,
) -> bool {
    if !has_remat_view_candidate(func, table) {
        return false;
    }

    let n_vals = func.values.len();
    let mut moved: BitSet<ValueId> = BitSet::with_capacity(n_vals);
    let mut all_preds: IndexVec<RBlockId, Vec<RBlockId>> =
        IndexVec::from_elem(Vec::new(), func.blocks.len());
    for (bb, block) in func.blocks.iter_enumerated() {
        for op in block.all_ops() {
            if let Some(m) = op.kind.moved() {
                if func.values.get(m).is_some() {
                    moved.insert(m);
                }
            }
        }
        block.term.for_each_target(|t| {
            all_preds[t.block].push(bb);
        });
    }

    let mut cand_def: IndexVec<ValueId, Option<(RBlockId, usize, TypeId)>> =
        IndexVec::from_elem(None, n_vals);
    let mut any_cand = false;
    for &bb in &cfg.doms.rpo {
        if func.blocks[bb].invoke_op().is_some() {
            continue;
        }
        for (oi, op) in func.blocks[bb].plain_ops.iter().enumerate() {
            let Some(res) = op.result else {
                continue;
            };
            let res_def = func.values[res];
            if res_def.carrier != Carrier::Baseline || moved.contains(res) {
                continue;
            }
            let Some(elem_ty) = table.pointee(res_def.ty) else {
                continue;
            };
            if table.is_indirect(elem_ty) || table.needs_clone(elem_ty) {
                continue;
            }
            let is_pure_view = match &op.kind {
                OpKind::BorrowView {
                    root: Root::Value(v),
                    path,
                    mutable: false,
                }
                | OpKind::RawView {
                    root: Root::Value(v),
                    path,
                    mutable: false,
                } => {
                    func.values.get(*v).is_some_and(|d| {
                        d.carrier == Carrier::Baseline
                            && is_pure_address_proj(table, d.ty, path)
                            && matches!(
                                peeled_desc(table, d.ty).map(|td| &td.kind),
                                Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
                            )
                    }) && !moved.contains(*v)
                        && path.iter().all(|p| match p {
                            Proj::Index(idx) => {
                                func.values
                                    .get(*idx)
                                    .is_some_and(|d| d.carrier == Carrier::Baseline)
                                    && !moved.contains(*idx)
                            }
                            _ => true,
                        })
                }
                _ => false,
            };
            if is_pure_view {
                cand_def[res] = Some((bb, oi, elem_ty));
                any_cand = true;
            }
        }
    }
    if !any_cand {
        return false;
    }

    let mut deref_uses: IndexVec<ValueId, Vec<(RBlockId, usize, ValueId)>> =
        IndexVec::from_elem(Vec::new(), n_vals);
    let mut escape_bbs: IndexVec<ValueId, Vec<RBlockId>> = IndexVec::from_elem(Vec::new(), n_vals);
    let mut bad_val: BitSet<ValueId> = BitSet::with_capacity(n_vals);

    for (bb, block) in func.blocks.iter_enumerated() {
        let reachable = cfg.doms.is_reachable(bb);
        for (oi, op) in block.plain_ops.iter().enumerate() {
            if let OpKind::Deref(ptr) = op.kind {
                if cand_def.get(ptr).copied().flatten().is_some() {
                    if !reachable {
                        bad_val.insert(ptr);
                    } else if let Some(res) = op.result {
                        if func.values[res].carrier == Carrier::Baseline {
                            deref_uses[ptr].push((bb, oi, res));
                        } else {
                            bad_val.insert(ptr);
                        }
                    } else {
                        bad_val.insert(ptr);
                    }
                    continue;
                }
            }
            op.kind.for_each_use(|v| {
                if cand_def.get(v).copied().flatten().is_some() {
                    if !reachable {
                        bad_val.insert(v);
                    } else if escape_bbs[v].last().copied() != Some(bb) {
                        escape_bbs[v].push(bb);
                    }
                }
            });
        }
        if let Some(inv) = block.invoke_op() {
            inv.kind.for_each_use(|v| {
                if cand_def.get(v).copied().flatten().is_some() {
                    if !reachable {
                        bad_val.insert(v);
                    } else if escape_bbs[v].last().copied() != Some(bb) {
                        escape_bbs[v].push(bb);
                    }
                }
            });
        }
        block.term.for_each_use(|v| {
            if cand_def.get(v).copied().flatten().is_some() {
                if !reachable {
                    bad_val.insert(v);
                } else if escape_bbs[v].last().copied() != Some(bb) {
                    escape_bbs[v].push(bb);
                }
            }
        });
    }

    let mut plans: Vec<DirectMergePlan> = Vec::new();
    let mut claimed_derefs: BTreeSet<(RBlockId, usize)> = BTreeSet::new();

    for v in func.values.indices() {
        let Some((def_bb, _def_oi, elem_ty)) = cand_def[v] else {
            continue;
        };
        if bad_val.contains(v) || escape_bbs[v].is_empty() || deref_uses[v].len() < 2 {
            continue;
        }
        let mut cold_bb = escape_bbs[v][0];
        let mut lca_ok = true;
        for &eb in &escape_bbs[v][1..] {
            match cfg.dom_lca(cold_bb, eb) {
                Some(next) => cold_bb = next,
                None => {
                    lca_ok = false;
                    break;
                }
            }
        }
        if !lca_ok || cold_bb == def_bb || !cfg.doms.dominates(def_bb, cold_bb) {
            continue;
        }

        // Find a dominating hot `v0 = Deref(v)` in `def_bb` with no trailing memory barrier.
        let Some(&(_, def_d_oi, hot_val)) = deref_uses[v].iter().find(|&&(bb, oi, res)| {
            bb == def_bb
                && func.values[res].ty == elem_ty
                && !moved.contains(res)
                && no_mem_barrier_between(
                    func,
                    cfg,
                    def_bb,
                    oi + 1,
                    def_bb,
                    func.blocks[def_bb].plain_ops.len(),
                )
        }) else {
            continue;
        };

        // Collect all post-merge `Deref(v)` uses outside `def_bb` and `dom(cold_bb)`.
        let post_derefs: Vec<(RBlockId, usize, ValueId)> = deref_uses[v]
            .iter()
            .copied()
            .filter(|&(bb, oi, res)| {
                bb != def_bb
                    && !cfg.doms.dominates(cold_bb, bb)
                    && func.values[res].ty == elem_ty
                    && !claimed_derefs.contains(&(bb, oi))
            })
            .collect();
        if post_derefs.is_empty() {
            continue;
        }
        let merge_bb = post_derefs[0].0;
        if merge_bb == FuncBuilder::ENTRY
            || merge_bb == def_bb
            || merge_bb == cold_bb
            || !cfg.doms.dominates(def_bb, merge_bb)
            || !post_derefs.iter().all(|&(bb, _, _)| bb == merge_bb)
        {
            continue;
        }
        if all_preds[merge_bb].len() < 2
            || all_preds[merge_bb]
                .iter()
                .any(|&p| p == merge_bb || !cfg.doms.is_reachable(p))
        {
            continue;
        }

        let freeze = ty_is_freeze(table, interns, elem_ty);
        if !freeze
            && !post_derefs
                .iter()
                .all(|&(_, oi, _)| no_mem_barrier_between(func, cfg, merge_bb, 0, merge_bb, oi))
        {
            continue;
        }

        let mut cold_preds: BTreeSet<RBlockId> = BTreeSet::new();
        let mut any_hot = false;
        let mut preds_ok = true;
        for &pred in &all_preds[merge_bb] {
            if func.blocks[pred].invoke_op().is_some() {
                preds_ok = false;
                break;
            }
            if cfg.doms.dominates(cold_bb, pred) {
                cold_preds.insert(pred);
            } else if no_mem_barrier_between(
                func,
                cfg,
                def_bb,
                def_d_oi + 1,
                pred,
                func.blocks[pred].plain_ops.len(),
            ) {
                any_hot = true;
            } else {
                preds_ok = false;
                break;
            }
        }
        if !preds_ok || !any_hot || cold_preds.is_empty() {
            continue;
        }

        for &(bb, oi, _) in &post_derefs {
            claimed_derefs.insert((bb, oi));
        }
        plans.push(DirectMergePlan {
            view_val: v,
            elem_ty,
            hot_val,
            merge_bb,
            cold_preds,
            merge_derefs: post_derefs,
        });
    }

    apply_direct_merge_view_plans(func, plans, &all_preds)
}

struct DirectMergePlan {
    view_val: ValueId,
    elem_ty: TypeId,
    hot_val: ValueId,
    merge_bb: RBlockId,
    cold_preds: BTreeSet<RBlockId>,
    merge_derefs: Vec<(RBlockId, usize, ValueId)>,
}

fn apply_direct_merge_view_plans(
    func: &mut FuncMut<'_>,
    plans: Vec<DirectMergePlan>,
    all_preds: &IndexVec<RBlockId, Vec<RBlockId>>,
) -> bool {
    if plans.is_empty() {
        return false;
    }

    let raw = func.raw_mut();
    let mut replacements: Vec<(ValueId, ValueId)> = Vec::new();

    for plan in plans {
        let origin = raw.values[plan.view_val].origin;
        let v_merge = raw.push_value(plan.elem_ty, Carrier::Baseline, origin);
        raw.blocks[plan.merge_bb].params.push(v_merge);

        let mut cold_val_by_pred: BTreeMap<RBlockId, ValueId> = BTreeMap::new();
        for &pred in &plan.cold_preds {
            let loaded = raw.push_value(plan.elem_ty, Carrier::Baseline, origin);
            raw.blocks[pred].plain_ops.push(Op {
                result: Some(loaded),
                origin,
                kind: OpKind::Deref(plan.view_val),
            });
            cold_val_by_pred.insert(pred, loaded);
        }

        let mut unique_preds: Vec<RBlockId> = all_preds[plan.merge_bb].clone();
        unique_preds.sort_unstable();
        unique_preds.dedup();
        for pred in unique_preds {
            let edge_val = cold_val_by_pred.get(&pred).copied().unwrap_or(plan.hot_val);
            raw.blocks[pred].term.for_each_target_mut(|target| {
                if target.block == plan.merge_bb {
                    target.args.push(edge_val);
                }
            });
        }

        for (bb, oi, res) in plan.merge_derefs {
            raw.blocks[bb].plain_ops[oi].kind = OpKind::Copy(v_merge);
            replacements.push((res, v_merge));
        }
    }

    substitute_dense(raw, &replacements);
    true
}

#[inline]
fn is_global_string_ty(table: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = table.get(ty) else {
        return false;
    };
    desc.js.is_indirect
        && desc.js.transparent.is_none()
        && desc.candidate() == RepresentationCandidate::String
        && desc.allocator() == AllocatorIdentity::Global
}

#[inline]
fn is_shared_str_ref_ty(table: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = table.get(ty) else {
        return false;
    };
    if desc.js.transparent.is_some() {
        return false;
    }
    matches!(
        desc.kind,
        TypeKind::Reference {
            pointee,
            mutable: false
        } if matches!(peeled_desc(table, pointee).map(|d| &d.kind), Some(TypeKind::Str))
    )
}

fn has_string_as_str_candidate(func: &Func, table: &TypeTable) -> bool {
    let has_string_param = func.blocks.iter().skip(1).any(|block| {
        block.params.iter().any(|&p| {
            func.values
                .get(p)
                .is_some_and(|d| d.carrier == Carrier::Baseline && is_global_string_ty(table, d.ty))
        })
    });
    let has_string_cell = func.cells.iter().any(|c| is_global_string_ty(table, c.ty));
    if !has_string_param && !has_string_cell {
        return false;
    }
    func.blocks.iter().any(|block| {
        block.plain_ops.iter().any(|op| {
            matches!(
                op.kind,
                OpKind::Call {
                    callee: RCallee::Direct { .. },
                    semantic: CallSemantic::Standard(
                        StandardOperation::StringAsStr | StandardOperation::NativeStrAsStr
                    ),
                    ..
                }
            )
        })
    })
}

/// Whether `target` is reachable along CFG edges from `start` without passing through `blocker`
/// (except when `start == target`, which is trivially reachable in 0 steps).
fn can_reach_block_without(
    func: &Func,
    start: RBlockId,
    target: RBlockId,
    blocker: RBlockId,
) -> bool {
    if start == target {
        return true;
    }
    if start == blocker {
        return false;
    }
    let mut visited: BitSet<RBlockId> = BitSet::with_capacity(func.blocks.len());
    let mut work: VecDeque<RBlockId> = VecDeque::new();
    visited.insert(start);
    work.push_back(start);
    while let Some(cur) = work.pop_front() {
        for succ in func.blocks[cur].term.successors() {
            if succ == blocker {
                continue;
            }
            if succ == target {
                return true;
            }
            if visited.insert(succ) {
                work.push_back(succ);
            }
        }
    }
    false
}

/// Returns the defining block and optional plain-op index of `v`.
fn value_def_loc(idx: &PtrMergeUseIndex, v: ValueId) -> Option<(RBlockId, Option<usize>)> {
    if let Some((bb, oi)) = idx.def_plain[v] {
        return Some((bb, Some(oi)));
    }
    if let Some(bb) = idx.def_invoke_bb[v] {
        return Some((bb, None));
    }
    idx.param_def[v].map(|(bb, _)| (bb, None))
}

/// Verifies that `edge_val` (peeled through `Copy`/`Move` chains, plus any source cell if
/// loaded via `CellLoad`) cannot be mutated, raw-aliased, or re-observed after `(use_bb,
/// use_oi_opt)` along paths starting at `after_bb`.
fn string_edge_val_safe_to_hoist_as_str(
    func: &Func,
    idx: &PtrMergeUseIndex,
    edge_val: ValueId,
    use_bb: RBlockId,
    use_oi_opt: Option<usize>,
    after_bb: RBlockId,
    exempt_targets: &BTreeSet<(RBlockId, usize)>,
) -> bool {
    let mut chain: Vec<ValueId> = vec![edge_val];
    let mut cur = edge_val;
    for _ in 0..8 {
        let Some((d_bb, d_oi)) = idx.def_plain[cur] else {
            break;
        };
        match func.blocks[d_bb].plain_ops[d_oi].kind {
            OpKind::Copy(src) | OpKind::Move(src) if !chain.contains(&src) => {
                chain.push(src);
                cur = src;
            }
            _ => break,
        }
    }

    for &val in &chain {
        let Some((def_bb, def_oi_opt)) = value_def_loc(idx, val) else {
            return false;
        };
        if idx.non_edge_term_uses.contains(val) {
            return false;
        }
        for &(u_bb, u_oi) in &idx.op_uses[val] {
            let u_plain = func.blocks[u_bb].plain_ops.get(u_oi);
            if u_plain.is_some_and(|op| {
                matches!(
                    op.kind,
                    OpKind::RawView {
                        root: Root::Value(v),
                        ..
                    } if v == val
                )
            }) {
                return false;
            }
            if u_bb == use_bb {
                if let Some(limit_oi) = use_oi_opt {
                    if u_oi <= limit_oi {
                        continue;
                    }
                } else {
                    // `use_oi_opt == None` means the edge at `use_bb`'s terminator: every plain op
                    // in `use_bb` runs strictly before the terminator.
                    if u_oi < func.blocks[use_bb].plain_ops.len() {
                        continue;
                    }
                }
            }
            // Allow the single Copy/Move link inside our own peeled chain.
            if u_plain.is_some_and(|op| {
                op.result.is_some_and(|r| chain.contains(&r))
                    && matches!(op.kind, OpKind::Copy(s) | OpKind::Move(s) if s == val)
            }) {
                continue;
            }
            if can_reach_block_without(func, after_bb, u_bb, def_bb) {
                return false;
            }
        }
        for &(from_bb, to_bb, to_pos) in &idx.edge_arg_targets[val] {
            if exempt_targets.contains(&(to_bb, to_pos)) {
                continue;
            }
            if can_reach_block_without(func, after_bb, from_bb, def_bb) {
                return false;
            }
        }
        if let Some(def_oi) = def_oi_opt {
            if let OpKind::CellLoad(src_cell) = func.blocks[def_bb].plain_ops[def_oi].kind {
                let mut alloc_bb: Option<RBlockId> = None;
                let mut alloc_count = 0usize;
                for (bb, block) in func.blocks.iter_enumerated() {
                    for op in block.all_ops() {
                        if matches!(op.kind, OpKind::CellAlloc(c) if c == src_cell) {
                            alloc_bb = Some(bb);
                            alloc_count += 1;
                        }
                        if matches!(
                            op.kind,
                            OpKind::RawView {
                                root: Root::Cell(c),
                                ..
                            } if c == src_cell
                        ) {
                            return false;
                        }
                    }
                }
                let Some(blocker_bb) = (alloc_count == 1).then_some(alloc_bb).flatten() else {
                    return false;
                };
                for (bb, block) in func.blocks.iter_enumerated() {
                    for (oi, op) in block.all_ops().enumerate() {
                        let mutates_src = matches!(
                            &op.kind,
                            OpKind::CellStore { cell, .. } if *cell == src_cell
                        ) || matches!(
                            &op.kind,
                            OpKind::BorrowView { root: Root::Cell(c), mutable: true, .. }
                            | OpKind::Drop { root: Root::Cell(c), .. }
                                if *c == src_cell
                        );
                        if !mutates_src {
                            continue;
                        }
                        if bb == use_bb {
                            if let Some(limit_oi) = use_oi_opt {
                                if oi < limit_oi {
                                    continue;
                                }
                            } else if oi < block.plain_ops.len() {
                                continue;
                            }
                        }
                        if can_reach_block_without(func, after_bb, bb, blocker_bb) {
                            return false;
                        }
                    }
                }
            }
        }
    }
    true
}

#[derive(Clone)]
struct AsStrCallSpec {
    ref_str_obj_ty: TypeId,
    str_ty: TypeId,
    callee: RCallee,
    semantic: CallSemantic,
    origin: OriginId,
}

struct StringAsStrMemberPlan {
    merge_bb: RBlockId,
    orig_param: ValueId,
    as_str_calls: Vec<(RBlockId, usize, ValueId)>,
    dead_val_ops: Vec<(RBlockId, usize)>,
    dead_ref_ops: Vec<(RBlockId, usize)>,
}

struct AuditedStringMember {
    plan: StringAsStrMemberPlan,
    spec: Option<AsStrCallSpec>,
    val_aliases: BTreeSet<ValueId>,
    claimed_ops: Vec<(RBlockId, usize)>,
}

/// Audits an immutable `&String` borrow `r_val` to verify that every transitive `Copy`/`Move`/
/// `Subtype` alias is consumed exclusively by `StringAsStr` or `NativeStrAsStr` direct calls.
#[expect(
    clippy::too_many_arguments,
    reason = "shared &String borrow-closure auditor for String BlockParam and Cell promotion"
)]
fn audit_ref_string_as_str_uses(
    func: &Func,
    table: &TypeTable,
    cfg: &Cfg,
    idx: &PtrMergeUseIndex,
    claimed_ops: &BTreeSet<(RBlockId, usize)>,
    local_claimed: &mut BTreeSet<(RBlockId, usize)>,
    r_val: ValueId,
    ref_str_obj_ty: TypeId,
    expected_str_ty: Option<TypeId>,
    spec: &mut Option<AsStrCallSpec>,
    dead_ref_ops: &mut Vec<(RBlockId, usize)>,
    as_str_calls: &mut Vec<(RBlockId, usize, ValueId)>,
) -> bool {
    let mut ref_aliases: BTreeSet<ValueId> = BTreeSet::new();
    let mut ref_queue: VecDeque<ValueId> = VecDeque::new();
    ref_aliases.insert(r_val);
    ref_queue.push_back(r_val);
    while let Some(ra) = ref_queue.pop_front() {
        if idx.non_edge_term_uses.contains(ra) || !idx.edge_arg_targets[ra].is_empty() {
            return false;
        }
        for &(r_bb, r_oi) in &idx.op_uses[ra] {
            if !cfg.doms.is_reachable(r_bb)
                || r_oi >= func.blocks[r_bb].plain_ops.len()
                || claimed_ops.contains(&(r_bb, r_oi))
                || !local_claimed.insert((r_bb, r_oi))
            {
                return false;
            }
            let r_op = &func.blocks[r_bb].plain_ops[r_oi];
            match &r_op.kind {
                OpKind::Copy(s)
                | OpKind::Move(s)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: s,
                    ..
                } if *s == ra => {
                    let Some(r_next) = r_op.result else {
                        return false;
                    };
                    if func.values[r_next].carrier != Carrier::Baseline {
                        return false;
                    }
                    dead_ref_ops.push((r_bb, r_oi));
                    if ref_aliases.insert(r_next) {
                        ref_queue.push_back(r_next);
                    }
                }
                OpKind::Call {
                    callee: callee @ RCallee::Direct { .. },
                    args,
                    track_caller: CallerLocation::None,
                    semantic:
                        sem @ CallSemantic::Standard(
                            StandardOperation::StringAsStr | StandardOperation::NativeStrAsStr,
                        ),
                } if args.as_slice() == [ra] => {
                    let Some(s_res) = r_op.result else {
                        return false;
                    };
                    let s_def = func.values[s_res];
                    if s_def.carrier != Carrier::Baseline || !is_shared_str_ref_ty(table, s_def.ty)
                    {
                        return false;
                    }
                    if let Some(exp) = expected_str_ty {
                        if s_def.ty != exp {
                            return false;
                        }
                    }
                    match spec {
                        Some(existing) if existing.str_ty != s_def.ty => return false,
                        None => {
                            *spec = Some(AsStrCallSpec {
                                ref_str_obj_ty,
                                str_ty: s_def.ty,
                                callee: *callee,
                                semantic: sem.clone(),
                                origin: r_op.origin,
                            });
                        }
                        Some(_) => {}
                    }
                    as_str_calls.push((r_bb, r_oi, s_res));
                }
                _ => return false,
            }
        }
    }
    true
}

/// Audits a `String` `BlockParam` to verify it has zero `Drop`, mutating, or escaping uses, and
/// that every non-group use is strictly an immutable whole-value `BorrowView` consumed solely by
/// `StringAsStr` / `NativeStrAsStr`.
#[expect(
    clippy::too_many_arguments,
    reason = "audits String BlockParam alias and &String borrow closure against shared PtrMergeUseIndex"
)]
fn audit_string_as_str_member(
    func: &Func,
    table: &TypeTable,
    cfg: &Cfg,
    idx: &PtrMergeUseIndex,
    claimed_ops: &BTreeSet<(RBlockId, usize)>,
    merge_bb: RBlockId,
    v_param: ValueId,
    str_obj_ty: TypeId,
    expected_str_ty: Option<TypeId>,
    group_params: &BTreeSet<(RBlockId, usize)>,
    require_as_str: bool,
) -> Option<AuditedStringMember> {
    let mut val_aliases: BTreeSet<ValueId> = BTreeSet::new();
    let mut val_queue: VecDeque<ValueId> = VecDeque::new();
    val_aliases.insert(v_param);
    val_queue.push_back(v_param);

    let mut as_str_calls: Vec<(RBlockId, usize, ValueId)> = Vec::new();
    let mut dead_val_ops: Vec<(RBlockId, usize)> = Vec::new();
    let mut dead_ref_ops: Vec<(RBlockId, usize)> = Vec::new();
    let mut local_claimed: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    let mut spec: Option<AsStrCallSpec> = None;

    while let Some(alias) = val_queue.pop_front() {
        if idx.non_edge_term_uses.contains(alias) {
            return None;
        }
        for &(from_bb, to_bb, to_pos) in &idx.edge_arg_targets[alias] {
            if !cfg.doms.is_reachable(from_bb) || !group_params.contains(&(to_bb, to_pos)) {
                return None;
            }
        }
        for &(u_bb, u_oi) in &idx.op_uses[alias] {
            if !cfg.doms.is_reachable(u_bb)
                || u_oi >= func.blocks[u_bb].plain_ops.len()
                || claimed_ops.contains(&(u_bb, u_oi))
                || !local_claimed.insert((u_bb, u_oi))
            {
                return None;
            }
            let u_op = &func.blocks[u_bb].plain_ops[u_oi];
            match &u_op.kind {
                OpKind::Copy(src) | OpKind::Move(src) if *src == alias => {
                    let res = u_op.result?;
                    let res_def = func.values[res];
                    if res_def.carrier != Carrier::Baseline || res_def.ty != str_obj_ty {
                        return None;
                    }
                    dead_val_ops.push((u_bb, u_oi));
                    if val_aliases.insert(res) {
                        val_queue.push_back(res);
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(src),
                    path,
                    mutable: false,
                } if *src == alias && path.is_empty() => {
                    let r_val = u_op.result?;
                    let r_def = func.values[r_val];
                    if r_def.carrier != Carrier::Baseline {
                        return None;
                    }
                    let is_ref_str_obj = table.get(r_def.ty).is_some_and(|d| {
                        d.js.transparent.is_none()
                            && matches!(
                                d.kind,
                                TypeKind::Reference {
                                    pointee,
                                    mutable: false
                                } if pointee == str_obj_ty
                            )
                    });
                    if !is_ref_str_obj {
                        return None;
                    }
                    dead_ref_ops.push((u_bb, u_oi));
                    if !audit_ref_string_as_str_uses(
                        func,
                        table,
                        cfg,
                        idx,
                        claimed_ops,
                        &mut local_claimed,
                        r_val,
                        r_def.ty,
                        expected_str_ty,
                        &mut spec,
                        &mut dead_ref_ops,
                        &mut as_str_calls,
                    ) {
                        return None;
                    }
                }
                _ => return None,
            }
        }
    }

    if require_as_str && as_str_calls.is_empty() {
        return None;
    }

    Some(AuditedStringMember {
        plan: StringAsStrMemberPlan {
            merge_bb,
            orig_param: v_param,
            as_str_calls,
            dead_val_ops,
            dead_ref_ops,
        },
        spec,
        val_aliases,
        claimed_ops: local_claimed.into_iter().collect(),
    })
}

struct StringAsStrGroupPlan {
    spec: AsStrCallSpec,
    members: Vec<StringAsStrMemberPlan>,
    boundary_edges: Vec<(RBlockId, RBlockId, usize, ValueId)>,
}

fn apply_string_as_str_merge_plans(
    func: &mut FuncMut<'_>,
    plans: Vec<StringAsStrGroupPlan>,
) -> bool {
    if plans.is_empty() {
        return false;
    }

    let raw = func.raw_mut();
    let mut replacements: Vec<(ValueId, ValueId)> = Vec::new();
    let mut per_block_replaces: BTreeMap<RBlockId, Vec<(usize, Vec<Op>)>> = BTreeMap::new();
    let mut per_block_appends: BTreeMap<RBlockId, Vec<Op>> = BTreeMap::new();

    for plan in plans {
        let spec = &plan.spec;
        for member in plan.members {
            let v_merge = member.orig_param;
            raw.values[v_merge].ty = spec.str_ty;

            for (s_bb, s_oi, s_res) in member.as_str_calls {
                let s_origin = raw.blocks[s_bb].plain_ops[s_oi].origin;
                per_block_replaces.entry(s_bb).or_default().push((
                    s_oi,
                    vec![Op {
                        result: Some(s_res),
                        origin: s_origin,
                        kind: OpKind::Copy(v_merge),
                    }],
                ));
                replacements.push((s_res, v_merge));
            }
            for (a_bb, a_oi) in member.dead_val_ops {
                let a_origin = raw.blocks[a_bb].plain_ops[a_oi].origin;
                if let Some(a_res) = raw.blocks[a_bb].plain_ops[a_oi].result {
                    raw.values[a_res].ty = spec.str_ty;
                    per_block_replaces.entry(a_bb).or_default().push((
                        a_oi,
                        vec![Op {
                            result: Some(a_res),
                            origin: a_origin,
                            kind: OpKind::Copy(v_merge),
                        }],
                    ));
                } else {
                    per_block_replaces
                        .entry(a_bb)
                        .or_default()
                        .push((a_oi, Vec::new()));
                }
            }
            for (r_bb, r_oi) in member.dead_ref_ops {
                let r_origin = raw.blocks[r_bb].plain_ops[r_oi].origin;
                if let Some(r_res) = raw.blocks[r_bb].plain_ops[r_oi].result {
                    raw.values[r_res].ty = spec.str_ty;
                    per_block_replaces.entry(r_bb).or_default().push((
                        r_oi,
                        vec![Op {
                            result: Some(r_res),
                            origin: r_origin,
                            kind: OpKind::Copy(v_merge),
                        }],
                    ));
                } else {
                    per_block_replaces
                        .entry(r_bb)
                        .or_default()
                        .push((r_oi, Vec::new()));
                }
            }
        }

        let mut emitted_edge_strs: BTreeMap<(RBlockId, ValueId), ValueId> = BTreeMap::new();
        for (pred_bb, target_bb, param_pos, orig_arg) in plan.boundary_edges {
            let s_edge = *emitted_edge_strs
                .entry((pred_bb, orig_arg))
                .or_insert_with(|| {
                    let origin = spec.origin;
                    let r_edge = raw.push_value(spec.ref_str_obj_ty, Carrier::Baseline, origin);
                    let s_val = raw.push_value(spec.str_ty, Carrier::Baseline, origin);
                    let appends = per_block_appends.entry(pred_bb).or_default();
                    appends.push(Op {
                        result: Some(r_edge),
                        origin,
                        kind: OpKind::BorrowView {
                            root: Root::Value(orig_arg),
                            path: Vec::new(),
                            mutable: false,
                        },
                    });
                    appends.push(Op {
                        result: Some(s_val),
                        origin,
                        kind: OpKind::Call {
                            callee: spec.callee,
                            args: vec![r_edge],
                            track_caller: CallerLocation::None,
                            semantic: spec.semantic.clone(),
                        },
                    });
                    s_val
                });

            raw.blocks[pred_bb].term.for_each_target_mut(|target| {
                if target.block == target_bb {
                    if let Some(slot) = target.args.get_mut(param_pos) {
                        if *slot == orig_arg {
                            *slot = s_edge;
                        }
                    }
                }
            });
        }
    }

    for (bb, mut edits) in per_block_replaces {
        edits.sort_by_key(|a| std::cmp::Reverse(a.0));
        for (oi, ops) in edits {
            raw.blocks[bb].plain_ops.splice(oi..=oi, ops);
        }
    }
    for (bb, ops) in per_block_appends {
        raw.blocks[bb].plain_ops.extend(ops);
    }

    substitute_dense(raw, &replacements);
    true
}

/// Promotes drop-free, read-only `String` merge `BlockParam` groups (including chained inner ->
/// outer diamonds) whose every use is `BorrowView(&s)` -> `StringAsStr`/`NativeStrAsStr` into
/// direct `&str` parameters, extracting `as_str` at each incoming boundary edge before any
/// intervening calls so downstream native-string lowering eliminates per-branch `{ s }` wrappers.
fn promote_as_str_only_string_block_params(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    cfg: &Cfg,
) -> bool {
    let idx = PtrMergeUseIndex::build(func);
    let mut plans: Vec<StringAsStrGroupPlan> = Vec::new();
    let mut claimed_params: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    let mut claimed_ops: BTreeSet<(RBlockId, usize)> = BTreeSet::new();

    for &root_bb in cfg.doms.rpo.iter().rev() {
        if root_bb == FuncBuilder::ENTRY
            || idx.all_preds[root_bb].len() < 2
            || idx.all_preds[root_bb]
                .iter()
                .any(|&p| p == root_bb || !cfg.doms.is_reachable(p))
        {
            continue;
        }
        let n_params = func.blocks[root_bb].params.len();
        for root_pos in 0..n_params {
            if claimed_params.contains(&(root_bb, root_pos)) {
                continue;
            }
            let v_root = func.blocks[root_bb].params[root_pos];
            let v_def = func.values[v_root];
            if v_def.carrier != Carrier::Baseline || !is_global_string_ty(table, v_def.ty) {
                continue;
            }
            let str_obj_ty = v_def.ty;

            let mut group_param_set: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
            group_param_set.insert((root_bb, root_pos));
            let Some(root_audited) = audit_string_as_str_member(
                func,
                table,
                cfg,
                &idx,
                &claimed_ops,
                root_bb,
                v_root,
                str_obj_ty,
                None,
                &group_param_set,
                true,
            ) else {
                continue;
            };
            let Some(spec) = root_audited.spec else {
                continue;
            };

            let mut group_members: Vec<StringAsStrMemberPlan> = vec![root_audited.plan];
            let mut group_val_aliases: BTreeSet<ValueId> = root_audited.val_aliases;
            let mut group_claimed_ops: BTreeSet<(RBlockId, usize)> =
                root_audited.claimed_ops.into_iter().collect();
            let mut boundary_edges: Vec<(RBlockId, RBlockId, usize, ValueId)> = Vec::new();
            let mut queue: VecDeque<(RBlockId, usize)> = VecDeque::new();
            queue.push_back((root_bb, root_pos));
            let mut edges_ok = true;

            while let Some((cur_bb, cur_pos)) = queue.pop_front() {
                let mut seen_preds: BTreeSet<RBlockId> = BTreeSet::new();
                for &pred_bb in &idx.all_preds[cur_bb] {
                    if !seen_preds.insert(pred_bb) {
                        continue;
                    }
                    if cfg.doms.dominates(cur_bb, pred_bb) {
                        edges_ok = false;
                        break;
                    }
                    let mut edge_args: Vec<ValueId> = Vec::new();
                    func.blocks[pred_bb].term.for_each_target(|target| {
                        if target.block == cur_bb {
                            if let Some(&arg) = target.args.get(cur_pos) {
                                edge_args.push(arg);
                            }
                        }
                    });
                    if edge_args.is_empty() {
                        edges_ok = false;
                        break;
                    }
                    let first_arg = edge_args[0];
                    if edge_args.iter().any(|&a| a != first_arg) {
                        edges_ok = false;
                        break;
                    }
                    if group_val_aliases.contains(&first_arg) {
                        continue;
                    }

                    // Peel `Copy`/`Move` chains across dominating blocks when checking for a
                    // chained inner `String` merge `BlockParam`.
                    let mut peeled_arg = first_arg;
                    for _ in 0..4 {
                        let Some((d_bb, d_oi)) = idx.def_plain[peeled_arg] else {
                            break;
                        };
                        if !cfg.doms.dominates(d_bb, pred_bb) {
                            break;
                        }
                        match func.blocks[d_bb].plain_ops[d_oi].kind {
                            OpKind::Copy(src) | OpKind::Move(src) => peeled_arg = src,
                            _ => break,
                        }
                    }

                    let expanded_inner = if group_members.len() < 8 {
                        idx.param_def[peeled_arg].and_then(|(inner_bb, inner_pos)| {
                            if !cfg.doms.dominates(inner_bb, pred_bb)
                                || inner_bb == FuncBuilder::ENTRY
                                || claimed_params.contains(&(inner_bb, inner_pos))
                                || group_param_set.contains(&(inner_bb, inner_pos))
                                || idx.all_preds[inner_bb].len() < 2
                                || idx.all_preds[inner_bb]
                                    .iter()
                                    .any(|&p| p == inner_bb || !cfg.doms.is_reachable(p))
                                || group_members
                                    .iter()
                                    .any(|m| cfg.doms.dominates(m.merge_bb, inner_bb))
                            {
                                return None;
                            }
                            let inner_def = func.values[peeled_arg];
                            if inner_def.carrier != Carrier::Baseline || inner_def.ty != str_obj_ty
                            {
                                return None;
                            }
                            let mut combined_claimed = claimed_ops.clone();
                            combined_claimed.extend(group_claimed_ops.iter().copied());
                            audit_string_as_str_member(
                                func,
                                table,
                                cfg,
                                &idx,
                                &combined_claimed,
                                inner_bb,
                                peeled_arg,
                                str_obj_ty,
                                Some(spec.str_ty),
                                &group_param_set,
                                false,
                            )
                            .map(|audited| (inner_bb, inner_pos, audited))
                        })
                    } else {
                        None
                    };

                    if let Some((inner_bb, inner_pos, inner_audited)) = expanded_inner {
                        group_param_set.insert((inner_bb, inner_pos));
                        group_val_aliases.extend(inner_audited.val_aliases);
                        group_claimed_ops.extend(inner_audited.claimed_ops);
                        group_members.push(inner_audited.plan);
                        queue.push_back((inner_bb, inner_pos));
                        continue;
                    }

                    if func.blocks[pred_bb].invoke_op().is_some() {
                        edges_ok = false;
                        break;
                    }
                    if !string_edge_val_safe_to_hoist_as_str(
                        func,
                        &idx,
                        first_arg,
                        pred_bb,
                        None,
                        cur_bb,
                        &group_param_set,
                    ) {
                        edges_ok = false;
                        break;
                    }
                    boundary_edges.push((pred_bb, cur_bb, cur_pos, first_arg));
                }
                if !edges_ok {
                    break;
                }
            }

            if !edges_ok || boundary_edges.is_empty() {
                continue;
            }

            claimed_params.extend(group_param_set);
            claimed_ops.extend(group_claimed_ops);
            plans.push(StringAsStrGroupPlan {
                spec,
                members: group_members,
                boundary_edges,
            });
        }
    }

    apply_string_as_str_merge_plans(func, plans)
}

/// Companion to [`promote_as_str_only_string_block_params`] for `Cell`-backed drop-free local
/// `String`s whose only uses are `CellAlloc`, `CellStore`, and whole-cell immutable `BorrowView`
/// consumed exclusively by `StringAsStr`/`NativeStrAsStr`: converts the cell to an unboxed
/// `Cell(&str)` and extracts `as_str` at each `CellStore`.
fn promote_as_str_only_string_cells(func: &mut FuncMut<'_>, table: &TypeTable, cfg: &Cfg) -> bool {
    let string_cells: Vec<(CellId, TypeId)> = func
        .cells
        .iter_enumerated()
        .filter_map(|(cid, cell)| is_global_string_ty(table, cell.ty).then_some((cid, cell.ty)))
        .collect();
    if string_cells.is_empty() {
        return false;
    }

    let idx = PtrMergeUseIndex::build(func);
    let empty_exempt: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    let mut claimed_ops: BTreeSet<(RBlockId, usize)> = BTreeSet::new();

    struct StringCellPlan {
        cell: CellId,
        spec: AsStrCallSpec,
        stores: Vec<(RBlockId, usize, ValueId)>,
        as_str_calls: Vec<(RBlockId, usize, ValueId)>,
        dead_ref_ops: Vec<(RBlockId, usize)>,
    }

    let mut plans: Vec<StringCellPlan> = Vec::new();
    for (cell, str_obj_ty) in string_cells {
        let mut ok = true;
        let mut stores: Vec<(RBlockId, usize, ValueId)> = Vec::new();
        let mut as_str_calls: Vec<(RBlockId, usize, ValueId)> = Vec::new();
        let mut dead_ref_ops: Vec<(RBlockId, usize)> = Vec::new();
        let mut local_claimed: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
        let mut spec: Option<AsStrCallSpec> = None;

        'scan: for (bb, block) in func.blocks.iter_enumerated() {
            let reachable = cfg.doms.is_reachable(bb);
            for (oi, op) in block.all_ops().enumerate() {
                let is_plain = oi < block.plain_ops.len();
                match &op.kind {
                    OpKind::CellAlloc(c) if *c == cell => {}
                    OpKind::CellStore { cell: c, v } if *c == cell => {
                        if !reachable
                            || !is_plain
                            || claimed_ops.contains(&(bb, oi))
                            || !local_claimed.insert((bb, oi))
                        {
                            ok = false;
                            break 'scan;
                        }
                        let v_def = func.values[*v];
                        if v_def.carrier != Carrier::Baseline
                            || v_def.ty != str_obj_ty
                            || !string_edge_val_safe_to_hoist_as_str(
                                func,
                                &idx,
                                *v,
                                bb,
                                Some(oi),
                                bb,
                                &empty_exempt,
                            )
                        {
                            ok = false;
                            break 'scan;
                        }
                        stores.push((bb, oi, *v));
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        path,
                        mutable: false,
                    } if *c == cell && path.is_empty() => {
                        if !reachable
                            || !is_plain
                            || claimed_ops.contains(&(bb, oi))
                            || !local_claimed.insert((bb, oi))
                        {
                            ok = false;
                            break 'scan;
                        }
                        let Some(r_val) = op.result else {
                            ok = false;
                            break 'scan;
                        };
                        let r_def = func.values[r_val];
                        let is_ref_str_obj = r_def.carrier == Carrier::Baseline
                            && table.get(r_def.ty).is_some_and(|d| {
                                d.js.transparent.is_none()
                                    && matches!(
                                        d.kind,
                                        TypeKind::Reference {
                                            pointee,
                                            mutable: false
                                        } if pointee == str_obj_ty
                                    )
                            });
                        if !is_ref_str_obj {
                            ok = false;
                            break 'scan;
                        }
                        dead_ref_ops.push((bb, oi));
                        if !audit_ref_string_as_str_uses(
                            func,
                            table,
                            cfg,
                            &idx,
                            &claimed_ops,
                            &mut local_claimed,
                            r_val,
                            r_def.ty,
                            None,
                            &mut spec,
                            &mut dead_ref_ops,
                            &mut as_str_calls,
                        ) {
                            ok = false;
                            break 'scan;
                        }
                    }
                    OpKind::CellLoad(c)
                    | OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::Drop {
                        root: Root::Cell(c),
                        ..
                    } if *c == cell => {
                        ok = false;
                        break 'scan;
                    }
                    _ => {}
                }
            }
        }

        if !ok || stores.is_empty() || as_str_calls.is_empty() {
            continue;
        }
        let Some(spec) = spec else {
            continue;
        };
        claimed_ops.extend(local_claimed);
        plans.push(StringCellPlan {
            cell,
            spec,
            stores,
            as_str_calls,
            dead_ref_ops,
        });
    }

    if plans.is_empty() {
        return false;
    }

    let raw = func.raw_mut();
    let mut per_block_replaces: BTreeMap<RBlockId, Vec<(usize, Vec<Op>)>> = BTreeMap::new();
    for plan in plans {
        raw.cells[plan.cell].ty = plan.spec.str_ty;
        raw.cells[plan.cell].boxed = false;
        for (st_bb, st_oi, v) in plan.stores {
            let origin = raw.blocks[st_bb].plain_ops[st_oi].origin;
            let r_val = raw.push_value(plan.spec.ref_str_obj_ty, Carrier::Baseline, origin);
            let s_val = raw.push_value(plan.spec.str_ty, Carrier::Baseline, origin);
            per_block_replaces.entry(st_bb).or_default().push((
                st_oi,
                vec![
                    Op {
                        result: Some(r_val),
                        origin,
                        kind: OpKind::BorrowView {
                            root: Root::Value(v),
                            path: Vec::new(),
                            mutable: false,
                        },
                    },
                    Op {
                        result: Some(s_val),
                        origin,
                        kind: OpKind::Call {
                            callee: plan.spec.callee,
                            args: vec![r_val],
                            track_caller: CallerLocation::None,
                            semantic: plan.spec.semantic.clone(),
                        },
                    },
                    Op {
                        result: None,
                        origin,
                        kind: OpKind::CellStore {
                            cell: plan.cell,
                            v: s_val,
                        },
                    },
                ],
            ));
        }
        for (s_bb, s_oi, s_res) in plan.as_str_calls {
            let origin = raw.blocks[s_bb].plain_ops[s_oi].origin;
            per_block_replaces.entry(s_bb).or_default().push((
                s_oi,
                vec![Op {
                    result: Some(s_res),
                    origin,
                    kind: OpKind::CellLoad(plan.cell),
                }],
            ));
        }
        for (r_bb, r_oi) in plan.dead_ref_ops {
            let r_origin = raw.blocks[r_bb].plain_ops[r_oi].origin;
            if let Some(r_res) = raw.blocks[r_bb].plain_ops[r_oi].result {
                raw.values[r_res].ty = plan.spec.str_ty;
                per_block_replaces.entry(r_bb).or_default().push((
                    r_oi,
                    vec![Op {
                        result: Some(r_res),
                        origin: r_origin,
                        kind: OpKind::CellLoad(plan.cell),
                    }],
                ));
            } else {
                per_block_replaces
                    .entry(r_bb)
                    .or_default()
                    .push((r_oi, Vec::new()));
            }
        }
    }

    for (bb, mut edits) in per_block_replaces {
        edits.sort_by_key(|a| std::cmp::Reverse(a.0));
        for (oi, ops) in edits {
            raw.blocks[bb].plain_ops.splice(oi..=oi, ops);
        }
    }
    true
}

#[derive(Clone, Copy)]
struct NullNicheOptInfo {
    none_v: u32,
    some_v: u32,
    none_discr: i128,
    some_discr: i128,
    payload_ty: TypeId,
}

fn inspect_null_niche_opt(table: &TypeTable, ty: TypeId) -> Option<NullNicheOptInfo> {
    let desc = table.get(ty)?;
    if desc.js.transparent.is_some() || desc.js.crosses_transparent_union || desc.js.is_indirect {
        return None;
    }
    let Some(EnumRepr::Specialized(SpecializedEnumRepr::NullNiche {
        none_variant,
        some_variant,
    })) = table.enum_repr(ty)
    else {
        return None;
    };
    let variants = table.variants(ty);
    if variants.len() != 2 {
        return None;
    }
    let nv = variants.get(none_variant.as_usize())?;
    let sv = variants.get(some_variant.as_usize())?;
    if !nv.fields.is_empty() || sv.fields.len() != 1 {
        return None;
    }
    let payload_ty = sv.fields.get(FieldIdx(0))?.ty;
    Some(NullNicheOptInfo {
        none_v: none_variant.as_u32(),
        some_v: some_variant.as_u32(),
        none_discr: nv.logical_discr,
        some_discr: sv.logical_discr,
        payload_ty,
    })
}

fn is_null_niche_opt_shared_ref(
    table: &TypeTable,
    ty: TypeId,
) -> Option<(NullNicheOptInfo, TypeId, TypeId)> {
    let info = inspect_null_niche_opt(table, ty)?;
    let ref_ty = info.payload_ty;
    let ref_desc = table.get(ref_ty)?;
    if ref_desc.js.transparent.is_some() || ref_desc.js.crosses_transparent_union {
        return None;
    }
    let TypeKind::Reference {
        pointee: elem_ty,
        mutable: false,
    } = ref_desc.kind
    else {
        return None;
    };
    if table.is_indirect(elem_ty) {
        return None;
    }
    Some((info, ref_ty, elem_ty))
}

/// Fast pre-`Cfg` trigger for [`promote_null_niche_opt_ref_from_elem_load`] and
/// [`promote_null_niche_opt_field_ref`].
fn has_null_niche_opt_ref_merge_candidate(func: &Func, table: &TypeTable) -> bool {
    if func.blocks.len() <= 1 {
        return false;
    }
    func.blocks.iter().skip(1).any(|b| {
        b.params.iter().any(|&p| {
            let def = func.values[p];
            def.carrier == Carrier::Baseline
                && is_null_niche_opt_shared_ref(table, def.ty).is_some()
        })
    })
}

fn peel_value_copy_move(func: &Func, idx: &PtrMergeUseIndex, mut v: ValueId) -> ValueId {
    for _ in 0..8 {
        let Some((bb, oi)) = idx.def_plain[v] else {
            break;
        };
        match func.blocks[bb].plain_ops[oi].kind {
            OpKind::Copy(src) | OpKind::Move(src) => v = src,
            _ => break,
        }
    }
    v
}

fn peel_ref_copy_move_subtype(func: &Func, idx: &PtrMergeUseIndex, mut v: ValueId) -> ValueId {
    for _ in 0..8 {
        let Some((bb, oi)) = idx.def_plain[v] else {
            break;
        };
        match func.blocks[bb].plain_ops[oi].kind {
            OpKind::Copy(src)
            | OpKind::Move(src)
            | OpKind::Cast {
                kind: CastKind::Subtype,
                v: src,
                ..
            } => v = src,
            _ => break,
        }
    }
    v
}

fn peel_slot_ptr_alias_idx(
    func: &Func,
    table: &TypeTable,
    idx: &PtrMergeUseIndex,
    mut v: ValueId,
) -> ValueId {
    for _ in 0..8 {
        let Some((bb, oi)) = idx.def_plain[v] else {
            break;
        };
        match &func.blocks[bb].plain_ops[oi].kind {
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Subtype,
                v: src,
                from,
                to,
            } if table.pointee(*from).is_some() && table.pointee(*from) == table.pointee(*to) => {
                v = *src;
            }
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: src,
                from,
                to,
            } if table.pointer_form(table.peeled(*from)) == Some(PointerForm::Slot)
                && table.pointer_form(table.peeled(*to)) == Some(PointerForm::Slot)
                && table.pointee(table.peeled(*from)).is_some()
                && table.pointee(table.peeled(*from)) == table.pointee(table.peeled(*to)) =>
            {
                v = *src;
            }
            OpKind::BorrowView {
                root: Root::Value(src),
                path,
                mutable: false,
            } if matches!(path.as_slice(), [Proj::Deref]) => v = *src,
            _ => break,
        }
    }
    v
}

/// Returns `Some(is_const)` when `arg` (through `Copy`/`Move` aliases) constructs the `none_v`
/// variant of `enum_ty` with 0 fields.
fn match_opt_none_arg(
    func: &Func,
    idx: &PtrMergeUseIndex,
    arg: ValueId,
    enum_ty: TypeId,
    none_v: u32,
) -> Option<bool> {
    let peeled = peel_value_copy_move(func, idx, arg);
    let (bb, oi) = idx.def_plain[peeled]?;
    match &func.blocks[bb].plain_ops[oi].kind {
        OpKind::Aggregate {
            ty,
            variant,
            active_field: None,
            fields,
        } if *ty == enum_ty && *variant == none_v && fields.is_empty() => Some(false),
        OpKind::Const(ConstTree::Variant { variant, fields })
            if func.values[peeled].ty == enum_ty
                && variant.as_u32() == none_v
                && fields.is_empty() =>
        {
            Some(true)
        }
        _ => None,
    }
}

/// Returns the single payload `ValueId` when `arg` (through `Copy`/`Move` aliases) constructs
/// `Aggregate { ty: enum_ty, variant: some_v, active_field: None, fields: [payload] }`.
fn match_opt_some_arg(
    func: &Func,
    idx: &PtrMergeUseIndex,
    arg: ValueId,
    enum_ty: TypeId,
    some_v: u32,
) -> Option<ValueId> {
    let peeled = peel_value_copy_move(func, idx, arg);
    let (bb, oi) = idx.def_plain[peeled]?;
    match &func.blocks[bb].plain_ops[oi].kind {
        OpKind::Aggregate {
            ty,
            variant,
            active_field: None,
            fields,
        } if *ty == enum_ty && *variant == some_v && fields.len() == 1 => Some(fields[0]),
        _ => None,
    }
}

fn collect_block_edge_targets(
    func: &Func,
    pred_bb: RBlockId,
    target_bb: RBlockId,
    target_pos: usize,
) -> Option<Vec<(usize, ValueId)>> {
    let mut out = Vec::new();
    let mut edge_idx = 0usize;
    let mut ok = true;
    func.blocks[pred_bb].term.for_each_target(|t| {
        if t.block == target_bb {
            if let Some(&arg) = t.args.get(target_pos) {
                out.push((edge_idx, arg));
            } else {
                ok = false;
            }
        }
        edge_idx += 1;
    });
    (ok && !out.is_empty()).then_some(out)
}

fn value_dominates_block_end(
    func: &Func,
    cfg: &Cfg,
    idx: &PtrMergeUseIndex,
    v: ValueId,
    bb: RBlockId,
) -> bool {
    if let Some((def_bb, _)) = idx.param_def[v] {
        return def_bb == bb || cfg.doms.dominates(def_bb, bb);
    }
    if let Some((def_bb, _)) = idx.def_plain[v] {
        return def_bb == bb || cfg.doms.dominates(def_bb, bb);
    }
    if let Some(inv_bb) = idx.def_invoke_bb[v] {
        if let RTerm::Invoke { normal, .. } = &func.blocks[inv_bb].term {
            return normal.block == bb || cfg.doms.dominates(normal.block, bb);
        }
    }
    false
}

/// Generalized dominance-bounded path check: returns `true` iff every CFG path from
/// `(from_bb, from_after_idx)` to `(to_bb, to_before_idx)` stays dominated by `from_bb`, never
/// re-enters `to_bb`, executes no `Invoke` on `from_bb` or intermediate blocks, and satisfies
/// `op_ok` for every op on every such path.
fn no_clobber_between(
    func: &Func,
    cfg: &Cfg,
    from_bb: RBlockId,
    from_after_idx: usize,
    to_bb: RBlockId,
    to_before_idx: usize,
    op_ok: impl Fn(&Op) -> bool,
) -> bool {
    if !cfg.doms.dominates(from_bb, to_bb) {
        return false;
    }
    if from_bb == to_bb {
        if from_after_idx > to_before_idx {
            return false;
        }
        return func.blocks[from_bb].plain_ops[from_after_idx..to_before_idx]
            .iter()
            .all(&op_ok);
    }
    if func.blocks[from_bb].invoke_op().is_some()
        || !func.blocks[from_bb].plain_ops[from_after_idx..]
            .iter()
            .all(&op_ok)
    {
        return false;
    }
    if !func.blocks[to_bb].plain_ops[..to_before_idx]
        .iter()
        .all(&op_ok)
    {
        return false;
    }
    let mut visited: BitSet<RBlockId> = BitSet::with_capacity(func.blocks.len());
    let mut work: Vec<RBlockId> = Vec::new();
    for pred in cfg.reachable_preds(to_bb) {
        if pred == from_bb {
            continue;
        }
        if pred == to_bb || !cfg.doms.dominates(from_bb, pred) {
            return false;
        }
        if visited.insert(pred) {
            work.push(pred);
        }
    }
    while let Some(mid) = work.pop() {
        if func.blocks[mid].invoke_op().is_some() || !func.blocks[mid].plain_ops.iter().all(&op_ok)
        {
            return false;
        }
        for pred in cfg.reachable_preds(mid) {
            if pred == from_bb {
                continue;
            }
            if pred == to_bb || !cfg.doms.dominates(from_bb, pred) {
                return false;
            }
            if visited.insert(pred) {
                work.push(pred);
            }
        }
    }
    true
}

/// Deletes newly dead zero-use pure ops reachable backward from `seeds` and compacts `raw.values`
/// so orphaned `BorrowView`/`Aggregate` defs collapse before downstream sinking passes run.
fn sweep_dead_pure_defs(raw: &mut Func, seeds: &[ValueId]) {
    if seeds.is_empty() {
        return;
    }
    let n_vals = raw.values.len();
    let mut use_count: IndexVec<ValueId, u32> = IndexVec::from_elem(0, n_vals);
    let mut def_plain: IndexVec<ValueId, Option<(RBlockId, usize)>> =
        IndexVec::from_elem(None, n_vals);
    for (bb, block) in raw.blocks.iter_enumerated() {
        for (oi, op) in block.plain_ops.iter().enumerate() {
            if let Some(res) = op.result {
                def_plain[res] = Some((bb, oi));
            }
            op.kind.for_each_use(|u| {
                if let Some(c) = use_count.get_mut(u) {
                    *c = c.saturating_add(1);
                }
            });
        }
        if let Some(inv) = block.invoke_op() {
            inv.kind.for_each_use(|u| {
                if let Some(c) = use_count.get_mut(u) {
                    *c = c.saturating_add(1);
                }
            });
        }
        block.term.for_each_use(|u| {
            if let Some(c) = use_count.get_mut(u) {
                *c = c.saturating_add(1);
            }
        });
    }

    let mut work: Vec<ValueId> = seeds.to_vec();
    let mut dead_ops: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    while let Some(v) = work.pop() {
        if use_count.get(v).copied() != Some(0) {
            continue;
        }
        let Some((bb, oi)) = def_plain.get(v).copied().flatten() else {
            continue;
        };
        let is_pure = matches!(
            raw.blocks[bb].plain_ops[oi].kind,
            OpKind::Aggregate { .. }
                | OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Field { .. }
                | OpKind::Cast {
                    kind: CastKind::Subtype | CastKind::PtrToPtr,
                    ..
                }
                | OpKind::BorrowView { mutable: false, .. }
                | OpKind::RawView { mutable: false, .. }
        );
        if !is_pure || !dead_ops.insert((bb, oi)) {
            continue;
        }
        raw.blocks[bb].plain_ops[oi].kind.for_each_use(|u| {
            if let Some(c) = use_count.get_mut(u) {
                *c = c.saturating_sub(1);
                if *c == 0 {
                    work.push(u);
                }
            }
        });
    }
    if dead_ops.is_empty() {
        return;
    }
    let mut per_block: BTreeMap<RBlockId, Vec<usize>> = BTreeMap::new();
    for (bb, oi) in dead_ops {
        per_block.entry(bb).or_default().push(oi);
    }
    for (bb, mut ois) in per_block {
        ois.sort_unstable_by(|a, b| b.cmp(a));
        for oi in ois {
            raw.blocks[bb].plain_ops.remove(oi);
        }
    }
    crate::opt::dce::cleanup::compact_values(raw);
}

#[derive(Clone, Copy, Eq, PartialEq, Ord, PartialOrd)]
enum ElemLoadPtrKey {
    Val(ValueId),
    Offset(ValueId, ValueId, TypeId),
    IndexView(ValueId, ValueId, TypeId),
    ConstIndexView(ValueId, u64, bool, TypeId),
}

struct ElemLoadCtx<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    interns: Option<&'a Interns>,
    cfg: &'a Cfg,
    idx: PtrMergeUseIndex,
    unaddressed_cells: BitSet<CellId>,
    elem_derefs: BTreeMap<ElemLoadPtrKey, Vec<(ValueId, RBlockId, usize)>>,
}

impl<'a> ElemLoadCtx<'a> {
    fn build(
        func: &'a Func,
        table: &'a TypeTable,
        interns: Option<&'a Interns>,
        cfg: &'a Cfg,
    ) -> Self {
        let idx = PtrMergeUseIndex::build(func);
        let mut unaddressed_cells: BitSet<CellId> = BitSet::with_capacity(func.cells.len());
        for c in func.cells.indices() {
            unaddressed_cells.insert(c);
        }
        for block in &func.blocks {
            for op in block.all_ops() {
                if let OpKind::BorrowView {
                    root: Root::Cell(c),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                } = op.kind
                {
                    unaddressed_cells.remove(c);
                }
            }
        }
        let mut ctx = Self {
            func,
            table,
            interns,
            cfg,
            idx,
            unaddressed_cells,
            elem_derefs: BTreeMap::new(),
        };
        for &bb in &cfg.doms.rpo {
            for (oi, op) in func.blocks[bb].plain_ops.iter().enumerate() {
                if let OpKind::Deref(ptr) = op.kind {
                    if let Some(res) = op.result {
                        let def = func.values[res];
                        if def.carrier == Carrier::Baseline
                            && !ctx.idx.moved.contains(res)
                            && !table.needs_clone(def.ty)
                            && inspect_null_niche_opt(table, def.ty).is_some()
                        {
                            let key = ctx.ptr_key(ptr);
                            ctx.elem_derefs.entry(key).or_default().push((res, bb, oi));
                        }
                    }
                }
            }
        }
        ctx
    }

    fn ptr_key(&self, v: ValueId) -> ElemLoadPtrKey {
        let p = peel_slot_ptr_alias_idx(self.func, self.table, &self.idx, v);
        if let Some((bb, oi)) = self.idx.def_plain[p] {
            let op = &self.func.blocks[bb].plain_ops[oi];
            if let Some((l, r)) = extract_ptr_offset_args(&op.kind, self.interns) {
                let p_ty = self.func.values[p].ty;
                if self.table.pointer_form(self.table.peeled(p_ty)) == Some(PointerForm::Slot) {
                    if let Some(pt) = self.table.pointee(p_ty) {
                        let pl = peel_slot_ptr_alias_idx(self.func, self.table, &self.idx, l);
                        return ElemLoadPtrKey::Offset(pl, r, pt);
                    }
                }
            }
            if let OpKind::BorrowView {
                root: Root::Value(base),
                path,
                mutable: false,
            } = &op.kind
            {
                if let Some(pt) = self.table.pointee(self.func.values[p].ty) {
                    let pb = peel_slot_ptr_alias_idx(self.func, self.table, &self.idx, *base);
                    match path.as_slice() {
                        [Proj::Deref, Proj::Index(i)] => {
                            return ElemLoadPtrKey::IndexView(pb, *i, pt);
                        }
                        [Proj::Deref, Proj::ConstantIndex {
                            offset,
                            from_end,
                            min_length: _,
                        }] => {
                            return ElemLoadPtrKey::ConstIndexView(pb, *offset, *from_end, pt);
                        }
                        _ => {}
                    }
                }
            }
        }
        ElemLoadPtrKey::Val(p)
    }

    fn op_may_clobber(&self, e_val_ty: TypeId, op: &Op) -> bool {
        op_may_clobber_elem_load(
            self.func,
            self.table,
            self.interns,
            &self.idx,
            &self.unaddressed_cells,
            e_val_ty,
            op,
        )
    }
}

fn is_scalar_or_ptr_ty(table: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = peeled_desc(table, ty) else {
        return false;
    };
    !desc.js.crosses_transparent_union
        && matches!(
            desc.kind,
            TypeKind::Integer { .. }
                | TypeKind::Bool
                | TypeKind::Char
                | TypeKind::Float(_)
                | TypeKind::Reference { .. }
                | TypeKind::RawPointer { .. }
        )
}

fn is_disjoint_named_struct_field_path(
    table: &TypeTable,
    interns: Option<&Interns>,
    root_ty: TypeId,
    path: &[Proj],
    e_val_ty: TypeId,
) -> bool {
    let (mut cur_ty, rest) = match path {
        [Proj::Deref, rest @ ..] => {
            let Some(pt) = table.pointee(root_ty) else {
                return false;
            };
            (pt, rest)
        }
        other => (root_ty, other),
    };
    if rest.is_empty() {
        return false;
    }
    let mut saw_named_struct_field = false;
    for proj in rest {
        let Proj::Field { field, ty } = *proj else {
            return false;
        };
        let Some(cur_desc) = table.get(cur_ty) else {
            return false;
        };
        if cur_desc.js.crosses_transparent_union {
            return false;
        }
        if let Some(tf) = cur_desc.js.transparent {
            if tf.field != FieldIdx(field) || tf.ty != ty {
                return false;
            }
            cur_ty = ty;
            continue;
        }
        let TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } = &cur_desc.kind
        else {
            return false;
        };
        let Some(fd) = fields.get(FieldIdx(field)) else {
            return false;
        };
        if fd.ty != ty {
            return false;
        }
        let FieldKey::Name(name_id) = fd.key else {
            return false;
        };
        if interns
            .and_then(|i| i.str(name_id))
            .is_some_and(|s| matches!(s, "__proto__" | "length" | "$b" | "$o" | "$l"))
        {
            return false;
        }
        saw_named_struct_field = true;
        cur_ty = ty;
    }
    saw_named_struct_field
        && table.peeled(cur_ty) != table.peeled(e_val_ty)
        && is_scalar_or_ptr_ty(table, cur_ty)
}

fn op_may_clobber_elem_load(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    idx: &PtrMergeUseIndex,
    unaddressed_cells: &BitSet<CellId>,
    e_val_ty: TypeId,
    op: &Op,
) -> bool {
    match &op.kind {
        OpKind::BorrowView {
            root,
            path,
            mutable: true,
        }
        | OpKind::RawView {
            root,
            path,
            mutable: true,
        } => {
            let root_ty = match *root {
                Root::Value(v) => func.values[v].ty,
                Root::Cell(c) => func.cells[c].ty,
            };
            let touches_union = |ty: TypeId| {
                table.crosses_transparent_union(ty)
                    || matches!(
                        peeled_desc(table, ty).map(|d| &d.kind),
                        Some(
                            TypeKind::Adt {
                                kind: AdtKind::Union { .. } | AdtKind::Opaque,
                                ..
                            } | TypeKind::Opaque
                        )
                    )
            };
            if touches_union(root_ty)
                || table.pointee(root_ty).is_some_and(touches_union)
                || op.result.is_some_and(|r| {
                    let rt = func.values[r].ty;
                    touches_union(rt) || table.pointee(rt).is_some_and(touches_union)
                })
            {
                return true;
            }
            path.iter()
                .any(|p| matches!(p, Proj::Field { ty, .. } if touches_union(*ty)))
        }
        OpKind::CellAlloc(_) => false,
        OpKind::CellStore { cell, .. } => !unaddressed_cells.contains(*cell),
        OpKind::SetField {
            base,
            variant: None,
            field,
            v,
        } => !is_disjoint_named_struct_field_path(
            table,
            interns,
            func.values[*base].ty,
            &[Proj::Field {
                field: *field,
                ty: func.values[*v].ty,
            }],
            e_val_ty,
        ),
        OpKind::StoreThrough { ptr, .. } => {
            let peeled_ptr = peel_ref_copy_move_subtype(func, idx, *ptr);
            let Some((def_bb, def_oi)) = idx.def_plain[peeled_ptr] else {
                return true;
            };
            match &func.blocks[def_bb].plain_ops[def_oi].kind {
                OpKind::BorrowView {
                    root: Root::Value(base),
                    path,
                    mutable: true,
                } => !is_disjoint_named_struct_field_path(
                    table,
                    interns,
                    func.values[*base].ty,
                    path,
                    e_val_ty,
                ),
                _ => true,
            }
        }
        OpKind::Call { args, .. } => {
            if !op.kind.effects().may_mutate_memory() {
                return false;
            }
            if let &[recv] = args.as_slice() {
                if let Some(pt) = table.pointee(func.values[recv].ty) {
                    if is_readonly_rc_or_native_rc_deref(func, table, op, recv, pt) {
                        return false;
                    }
                }
            }
            true
        }
        OpKind::Intrinsic { name, args, .. } => {
            let Some(res) = op.result else {
                return true;
            };
            !is_sinkable_pure_intrinsic(func, table, interns, *name, args, func.values[res].ty)
        }
        _ => op.kind.effects().may_mutate_memory(),
    }
}

struct OptRefFieldUnwrapPlan {
    field_val: ValueId,
    h_base: ValueId,
    f_aliases: Vec<(RBlockId, usize, ValueId, ValueId)>,
    derefs: Vec<(RBlockId, usize, ValueId, ValueId)>,
    borrows: Vec<(RBlockId, usize, ValueId, ValueId, Vec<Proj>)>,
    rc_derefs: Vec<(RBlockId, usize, ValueId, TypeId)>,
    f_dead_drops: Vec<(RBlockId, usize)>,
    clobber_sites: Vec<(RBlockId, usize)>,
}

struct OptRefElemMemberPlan {
    merge_bb: RBlockId,
    orig_param: ValueId,
    h_aliases: Vec<(RBlockId, usize, ValueId, ValueId)>,
    h_dead_drops: Vec<(RBlockId, usize)>,
    field_unwraps: Vec<OptRefFieldUnwrapPlan>,
    internal_edge_src_bbs: Vec<RBlockId>,
}

struct AuditedOptRefElemMember {
    plan: OptRefElemMemberPlan,
    aliases: BTreeSet<ValueId>,
    claimed_ops: Vec<(RBlockId, usize)>,
}

enum OptRefElemEdgePlan {
    None { is_const: bool },
    SomeVal(ValueId),
}

struct OptEdgeRewrite<P> {
    pred_bb: RBlockId,
    target_idx: usize,
    target_bb: RBlockId,
    param_pos: usize,
    orig_arg: ValueId,
    plan: P,
}

struct PlannedOptGroup<G> {
    plan: G,
    params: BTreeSet<(RBlockId, usize)>,
    claimed_ops: BTreeSet<(RBlockId, usize)>,
}

struct OptRefElemGroupPlan {
    e_val_ty: TypeId,
    elem_ty: TypeId,
    none_v: u32,
    some_v: u32,
    members: Vec<OptRefElemMemberPlan>,
    boundary_edges: Vec<OptEdgeRewrite<OptRefElemEdgePlan>>,
}

fn audit_opt_ref_projected_borrow(
    ctx: &ElemLoadCtx<'_>,
    claimed_ops: &BTreeSet<(RBlockId, usize)>,
    bv_res: ValueId,
    elem_ty: TypeId,
    rest: &[Proj],
    clobber_sites: &mut Vec<(RBlockId, usize)>,
) -> bool {
    let bv_def = ctx.func.values[bv_res];
    if bv_def.carrier != Carrier::Baseline || ctx.idx.moved.contains(bv_res) {
        return false;
    }
    if !rest
        .iter()
        .all(|p| matches!(p, Proj::Field { .. } | Proj::Downcast { .. }))
    {
        return false;
    }
    let Some(bv_pointee) = ctx.table.pointee(bv_def.ty) else {
        return false;
    };
    let mut seen: BTreeSet<ValueId> = BTreeSet::new();
    let mut work: Vec<ValueId> = vec![bv_res];
    seen.insert(bv_res);
    let mut has_rc_deref = false;

    while let Some(cur) = work.pop() {
        if ctx.idx.non_edge_term_uses.contains(cur) || !ctx.idx.edge_arg_targets[cur].is_empty() {
            return false;
        }
        for &(u_bb, u_oi) in &ctx.idx.op_uses[cur] {
            if !ctx.cfg.doms.is_reachable(u_bb)
                || u_oi >= ctx.func.blocks[u_bb].plain_ops.len()
                || claimed_ops.contains(&(u_bb, u_oi))
            {
                return false;
            }
            let u_op = &ctx.func.blocks[u_bb].plain_ops[u_oi];
            match &u_op.kind {
                OpKind::Deref(p) if *p == cur => {
                    if u_op.result.is_none() {
                        return false;
                    }
                    clobber_sites.push((u_bb, u_oi));
                }
                _ if is_readonly_rc_or_native_rc_deref(
                    ctx.func, ctx.table, u_op, cur, bv_pointee,
                ) =>
                {
                    has_rc_deref = true;
                    clobber_sites.push((u_bb, u_oi));
                }
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } if *src == cur => {
                    let Some(res) = u_op.result else {
                        return false;
                    };
                    if ctx.func.values[res].carrier != Carrier::Baseline
                        || ctx.table.pointee(ctx.func.values[res].ty) != Some(bv_pointee)
                        || seen.len() >= 16
                    {
                        return false;
                    }
                    if seen.insert(res) {
                        work.push(res);
                    }
                }
                OpKind::Drop {
                    root: Root::Value(r),
                    path,
                    glue: DropGlue::None,
                } if *r == cur && path.is_empty() => {}
                _ => return false,
            }
        }
    }

    !has_rc_deref
        || rest.is_empty()
        || resolve_transparent_field_projs(ctx.table, elem_ty, rest).is_some()
}

fn audit_opt_ref_field_unwrap(
    ctx: &ElemLoadCtx<'_>,
    claimed_ops: &BTreeSet<(RBlockId, usize)>,
    local_claimed: &mut BTreeSet<(RBlockId, usize)>,
    h_base: ValueId,
    field_val: ValueId,
    elem_ty: TypeId,
) -> Option<OptRefFieldUnwrapPlan> {
    let mut plan = OptRefFieldUnwrapPlan {
        field_val,
        h_base,
        f_aliases: Vec::new(),
        derefs: Vec::new(),
        borrows: Vec::new(),
        rc_derefs: Vec::new(),
        f_dead_drops: Vec::new(),
        clobber_sites: Vec::new(),
    };
    let mut seen: BTreeSet<ValueId> = BTreeSet::new();
    let mut work: Vec<ValueId> = vec![field_val];
    seen.insert(field_val);

    while let Some(cur) = work.pop() {
        if ctx.idx.non_edge_term_uses.contains(cur) || !ctx.idx.edge_arg_targets[cur].is_empty() {
            return None;
        }
        let cur_ref_ty = ctx.func.values[cur].ty;
        for &(u_bb, u_oi) in &ctx.idx.op_uses[cur] {
            if !ctx.cfg.doms.is_reachable(u_bb)
                || u_oi >= ctx.func.blocks[u_bb].plain_ops.len()
                || claimed_ops.contains(&(u_bb, u_oi))
                || local_claimed.contains(&(u_bb, u_oi))
            {
                return None;
            }
            let u_op = &ctx.func.blocks[u_bb].plain_ops[u_oi];
            match &u_op.kind {
                OpKind::Deref(p) if *p == cur => {
                    let res = u_op.result?;
                    let r_def = ctx.func.values[res];
                    if r_def.ty != elem_ty || r_def.carrier != Carrier::Baseline {
                        return None;
                    }
                    local_claimed.insert((u_bb, u_oi));
                    plan.derefs.push((u_bb, u_oi, res, cur));
                    plan.clobber_sites.push((u_bb, u_oi));
                }
                OpKind::BorrowView {
                    root: Root::Value(r),
                    path,
                    mutable: false,
                } if *r == cur
                    && !path
                        .iter()
                        .any(|p| matches!(p, Proj::Index(iv) if *iv == cur)) =>
                {
                    let bv_res = u_op.result?;
                    let [Proj::Deref, rest @ ..] = path.as_slice() else {
                        return None;
                    };
                    let mut combined_claimed = claimed_ops.clone();
                    combined_claimed.extend(local_claimed.iter().copied());
                    combined_claimed.insert((u_bb, u_oi));
                    if !audit_opt_ref_projected_borrow(
                        ctx,
                        &combined_claimed,
                        bv_res,
                        elem_ty,
                        rest,
                        &mut plan.clobber_sites,
                    ) {
                        return None;
                    }
                    local_claimed.insert((u_bb, u_oi));
                    plan.borrows.push((u_bb, u_oi, bv_res, cur, rest.to_vec()));
                }
                _ if is_readonly_rc_or_native_rc_deref(ctx.func, ctx.table, u_op, cur, elem_ty) => {
                    local_claimed.insert((u_bb, u_oi));
                    plan.rc_derefs.push((u_bb, u_oi, cur, cur_ref_ty));
                    plan.clobber_sites.push((u_bb, u_oi));
                }
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } if *src == cur => {
                    let res = u_op.result?;
                    let r_def = ctx.func.values[res];
                    if r_def.carrier != Carrier::Baseline
                        || ctx.table.pointee(r_def.ty) != Some(elem_ty)
                    {
                        return None;
                    }
                    local_claimed.insert((u_bb, u_oi));
                    plan.f_aliases.push((u_bb, u_oi, res, cur));
                    if seen.insert(res) {
                        work.push(res);
                    }
                }
                OpKind::Drop {
                    root: Root::Value(v),
                    path,
                    glue: DropGlue::None,
                } if *v == cur && path.is_empty() => {
                    local_claimed.insert((u_bb, u_oi));
                    plan.f_dead_drops.push((u_bb, u_oi));
                }
                _ => return None,
            }
        }
    }
    Some(plan)
}

fn audit_opt_ref_elem_member(
    ctx: &ElemLoadCtx<'_>,
    claimed_ops: &BTreeSet<(RBlockId, usize)>,
    merge_bb: RBlockId,
    p_merge: ValueId,
    e_ref_ty: TypeId,
    opt_info: NullNicheOptInfo,
    allowed_edge_targets: &BTreeSet<(RBlockId, usize)>,
) -> Option<AuditedOptRefElemMember> {
    let ref_ty = opt_info.payload_ty;
    let elem_ty = ctx.table.pointee(ref_ty)?;
    let mut aliases: BTreeSet<ValueId> = BTreeSet::new();
    let mut work: Vec<ValueId> = vec![p_merge];
    aliases.insert(p_merge);
    let mut h_aliases: Vec<(RBlockId, usize, ValueId, ValueId)> = Vec::new();
    let mut h_dead_drops: Vec<(RBlockId, usize)> = Vec::new();
    let mut field_unwraps: Vec<OptRefFieldUnwrapPlan> = Vec::new();
    let mut internal_edge_src_bbs: Vec<RBlockId> = Vec::new();
    let mut local_claimed: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    let mut has_discriminant = false;

    while let Some(cur) = work.pop() {
        if ctx.idx.non_edge_term_uses.contains(cur) {
            return None;
        }
        for &(src_bb, target_bb, target_pos) in &ctx.idx.edge_arg_targets[cur] {
            if !allowed_edge_targets.contains(&(target_bb, target_pos)) {
                return None;
            }
            if !internal_edge_src_bbs.contains(&src_bb) {
                internal_edge_src_bbs.push(src_bb);
            }
        }
        for &(u_bb, u_oi) in &ctx.idx.op_uses[cur] {
            if !ctx.cfg.doms.is_reachable(u_bb)
                || u_oi >= ctx.func.blocks[u_bb].plain_ops.len()
                || claimed_ops.contains(&(u_bb, u_oi))
                || local_claimed.contains(&(u_bb, u_oi))
            {
                return None;
            }
            let u_op = &ctx.func.blocks[u_bb].plain_ops[u_oi];
            match &u_op.kind {
                OpKind::Discriminant(base) if *base == cur => {
                    has_discriminant = true;
                }
                OpKind::Field {
                    base,
                    variant: Some(v_idx),
                    field: 0,
                } if *base == cur && *v_idx == opt_info.some_v => {
                    let f_res = u_op.result?;
                    let f_def = ctx.func.values[f_res];
                    if f_def.ty != ref_ty || f_def.carrier != Carrier::Baseline {
                        return None;
                    }
                    local_claimed.insert((u_bb, u_oi));
                    let fu = audit_opt_ref_field_unwrap(
                        ctx,
                        claimed_ops,
                        &mut local_claimed,
                        cur,
                        f_res,
                        elem_ty,
                    )?;
                    field_unwraps.push(fu);
                }
                OpKind::Copy(src) | OpKind::Move(src) if *src == cur => {
                    let res = u_op.result?;
                    let r_def = ctx.func.values[res];
                    if r_def.ty != e_ref_ty || r_def.carrier != Carrier::Baseline {
                        return None;
                    }
                    local_claimed.insert((u_bb, u_oi));
                    h_aliases.push((u_bb, u_oi, res, cur));
                    if aliases.insert(res) {
                        work.push(res);
                    }
                }
                OpKind::Drop {
                    root: Root::Value(v),
                    path,
                    glue: DropGlue::None,
                } if *v == cur && path.is_empty() => {
                    local_claimed.insert((u_bb, u_oi));
                    h_dead_drops.push((u_bb, u_oi));
                }
                _ => return None,
            }
        }
    }

    if !has_discriminant && field_unwraps.is_empty() && internal_edge_src_bbs.is_empty() {
        return None;
    }
    Some(AuditedOptRefElemMember {
        plan: OptRefElemMemberPlan {
            merge_bb,
            orig_param: p_merge,
            h_aliases,
            h_dead_drops,
            field_unwraps,
            internal_edge_src_bbs,
        },
        aliases,
        claimed_ops: local_claimed.into_iter().collect(),
    })
}

fn match_elem_load_some_edge(
    ctx: &ElemLoadCtx<'_>,
    pred_bb: RBlockId,
    arg: ValueId,
    e_ref_ty: TypeId,
    opt_info: NullNicheOptInfo,
    elem_ty: TypeId,
    expected_e_val: Option<TypeId>,
) -> Option<(ValueId, TypeId)> {
    if ctx.func.blocks[pred_bb].invoke_op().is_some() {
        return None;
    }
    let payload_arg = match_opt_some_arg(ctx.func, &ctx.idx, arg, e_ref_ty, opt_info.some_v)?;
    let r = peel_ref_copy_move_subtype(ctx.func, &ctx.idx, payload_arg);
    let (r_bb, r_oi) = ctx.idx.def_plain[r]?;
    let OpKind::BorrowView {
        root: Root::Value(src),
        path,
        mutable: false,
    } = &ctx.func.blocks[r_bb].plain_ops[r_oi].kind
    else {
        return None;
    };

    let lookup_key = match path.as_slice() {
        [Proj::Deref, Proj::Downcast { variant }, Proj::Field { field: 0, ty }]
            if *variant == opt_info.some_v && *ty == elem_ty =>
        {
            ctx.ptr_key(*src)
        }
        [Proj::Deref, Proj::Index(i), Proj::Downcast { variant }, Proj::Field { field: 0, ty }]
            if *variant == opt_info.some_v && *ty == elem_ty =>
        {
            let e_val = slice_pointee_elem(ctx.table, ctx.func.values[*src].ty)?;
            let pb = peel_slot_ptr_alias_idx(ctx.func, ctx.table, &ctx.idx, *src);
            ElemLoadPtrKey::IndexView(pb, *i, e_val)
        }
        [Proj::Deref, Proj::ConstantIndex {
            offset,
            from_end,
            min_length: _,
        }, Proj::Downcast { variant }, Proj::Field { field: 0, ty }]
            if *variant == opt_info.some_v && *ty == elem_ty =>
        {
            let e_val = slice_pointee_elem(ctx.table, ctx.func.values[*src].ty)?;
            let pb = peel_slot_ptr_alias_idx(ctx.func, ctx.table, &ctx.idx, *src);
            ElemLoadPtrKey::ConstIndexView(pb, *offset, *from_end, e_val)
        }
        _ => return None,
    };

    let cands = ctx.elem_derefs.get(&lookup_key)?;
    for &(u_val, u_bb, u_oi) in cands {
        let u_ty = ctx.func.values[u_val].ty;
        if expected_e_val.is_some_and(|ev| ev != u_ty) {
            continue;
        }
        let Some(u_info) = inspect_null_niche_opt(ctx.table, u_ty) else {
            continue;
        };
        if u_info.none_v != opt_info.none_v
            || u_info.some_v != opt_info.some_v
            || u_info.none_discr != opt_info.none_discr
            || u_info.some_discr != opt_info.some_discr
            || u_info.payload_ty != elem_ty
        {
            continue;
        }
        let dom_r =
            (u_bb == r_bb && u_oi < r_oi) || (u_bb != r_bb && ctx.cfg.doms.dominates(u_bb, r_bb));
        let dom_pred = u_bb == pred_bb || ctx.cfg.doms.dominates(u_bb, pred_bb);
        if !dom_r || !dom_pred {
            continue;
        }
        if no_clobber_between(
            ctx.func,
            ctx.cfg,
            u_bb,
            u_oi + 1,
            pred_bb,
            ctx.func.blocks[pred_bb].plain_ops.len(),
            |op| !ctx.op_may_clobber(u_ty, op),
        ) {
            return Some((u_val, u_ty));
        }
    }
    None
}

#[derive(Clone, Copy)]
struct OptRefRootSeed {
    root_bb: RBlockId,
    root_pos: usize,
    p_root: ValueId,
    e_ref_ty: TypeId,
    opt_info: NullNicheOptInfo,
    payload_pointee: TypeId,
}

#[derive(Clone, Copy, Eq, PartialEq, Ord, PartialOrd)]
struct OptNoneEmitKey {
    pred_bb: RBlockId,
    enum_ty: TypeId,
    none_v: u32,
    is_const: bool,
}

fn emit_or_reuse_opt_none_arg(
    raw: &mut Func,
    none_cache: &mut BTreeMap<OptNoneEmitKey, ValueId>,
    per_block_appends: &mut BTreeMap<RBlockId, Vec<Op>>,
    key: OptNoneEmitKey,
    origin: OriginId,
) -> ValueId {
    if let Some(&cached) = none_cache.get(&key) {
        return cached;
    }
    let v = raw.push_value(key.enum_ty, Carrier::Baseline, origin);
    let kind = if key.is_const {
        OpKind::Const(ConstTree::Variant {
            variant: VariantIdx(key.none_v),
            fields: Vec::new(),
        })
    } else {
        OpKind::Aggregate {
            ty: key.enum_ty,
            variant: key.none_v,
            active_field: None,
            fields: Vec::new(),
        }
    };
    per_block_appends.entry(key.pred_bb).or_default().push(Op {
        result: Some(v),
        origin,
        kind,
    });
    none_cache.insert(key, v);
    v
}

fn rewrite_block_edge_arg(
    raw: &mut Func,
    pred_bb: RBlockId,
    target_idx: usize,
    target_bb: RBlockId,
    param_pos: usize,
    new_val: ValueId,
) {
    let mut edge_idx = 0usize;
    raw.blocks[pred_bb].term.for_each_target_mut(|target| {
        if edge_idx == target_idx && target.block == target_bb {
            if let Some(slot) = target.args.get_mut(param_pos) {
                *slot = new_val;
            }
        }
        edge_idx += 1;
    });
}

/// Promotes `NullNiche` `Option<&T>` merge `BlockParam` groups whose `Some` edges borrow
/// `[Deref, Downcast(Some), Field(0)]` from a slot element already loaded by a dominating
/// `u = Deref(elem_ptr): Option<T>` (`NullNiche`, `!is_indirect`, `!needs_clone`) into direct
/// `Option<T>` parameters when no aliasing write occurs between each load and every payload read.
///
/// Replaces JS-AST `slot_deref.rs` Sub-pass 1F in verified typed SSA for both straight-line
/// `Option::as_ref` (`fuse::try_fold`) and cross-branch merges (`if z == 0 { None } else {
/// slice[h].as_ref() }`).
fn promote_null_niche_opt_ref_from_elem_load(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    interns: Option<&Interns>,
    cfg: &Cfg,
) -> bool {
    let ctx = ElemLoadCtx::build(func, table, interns, cfg);
    if ctx.elem_derefs.is_empty() {
        return false;
    }

    let mut plans: Vec<OptRefElemGroupPlan> = Vec::new();
    let mut claimed_ops: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    let mut claimed_params: BTreeSet<(RBlockId, usize)> = BTreeSet::new();

    for &root_bb in &cfg.doms.rpo {
        if root_bb == FuncBuilder::ENTRY || func.blocks[root_bb].params.is_empty() {
            continue;
        }
        if ctx.idx.all_preds[root_bb].len() < 2
            || ctx.idx.all_preds[root_bb]
                .iter()
                .any(|&p| p == root_bb || !cfg.doms.is_reachable(p))
        {
            continue;
        }
        for (root_pos, &p_root) in func.blocks[root_bb].params.iter().enumerate() {
            if claimed_params.contains(&(root_bb, root_pos)) {
                continue;
            }
            let p_def = func.values[p_root];
            if p_def.carrier != Carrier::Baseline {
                continue;
            }
            let Some((opt_info, _ref_ty, elem_ty)) = is_null_niche_opt_shared_ref(table, p_def.ty)
            else {
                continue;
            };
            if table.needs_clone(elem_ty) {
                continue;
            }
            let seed = OptRefRootSeed {
                root_bb,
                root_pos,
                p_root,
                e_ref_ty: p_def.ty,
                opt_info,
                payload_pointee: elem_ty,
            };
            let Some(planned) = plan_opt_ref_elem_group(&ctx, &claimed_ops, &claimed_params, seed)
            else {
                continue;
            };
            claimed_params.extend(planned.params);
            claimed_ops.extend(planned.claimed_ops);
            plans.push(planned.plan);
        }
    }

    apply_opt_ref_elem_plans(func, plans)
}

fn plan_opt_ref_elem_group(
    ctx: &ElemLoadCtx<'_>,
    claimed_ops: &BTreeSet<(RBlockId, usize)>,
    claimed_params: &BTreeSet<(RBlockId, usize)>,
    seed: OptRefRootSeed,
) -> Option<PlannedOptGroup<OptRefElemGroupPlan>> {
    let OptRefRootSeed {
        root_bb,
        root_pos,
        p_root,
        e_ref_ty,
        opt_info,
        payload_pointee: elem_ty,
    } = seed;
    let empty_targets = BTreeSet::new();
    let root_audited = audit_opt_ref_elem_member(
        ctx,
        claimed_ops,
        root_bb,
        p_root,
        e_ref_ty,
        opt_info,
        &empty_targets,
    )?;

    let mut group_members: Vec<OptRefElemMemberPlan> = vec![root_audited.plan];
    let mut group_param_set: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    group_param_set.insert((root_bb, root_pos));
    let mut group_aliases: BTreeSet<ValueId> = root_audited.aliases;
    let mut group_claimed_ops: BTreeSet<(RBlockId, usize)> =
        root_audited.claimed_ops.into_iter().collect();
    let mut boundary_edges: Vec<OptEdgeRewrite<OptRefElemEdgePlan>> = Vec::new();
    let mut agreed_e_val: Option<TypeId> = None;
    let mut queue: VecDeque<(RBlockId, usize)> = VecDeque::new();
    queue.push_back((root_bb, root_pos));

    while let Some((cur_bb, cur_pos)) = queue.pop_front() {
        let mut unique_preds: Vec<RBlockId> = ctx.idx.all_preds[cur_bb].clone();
        unique_preds.sort_unstable();
        unique_preds.dedup();

        for pred_bb in unique_preds {
            let targets = collect_block_edge_targets(ctx.func, pred_bb, cur_bb, cur_pos)?;
            for (target_idx, arg) in targets {
                if ctx.idx.def_invoke_bb[arg] == Some(pred_bb) {
                    return None;
                }
                let peeled_arg = peel_value_copy_move(ctx.func, &ctx.idx, arg);
                if group_aliases.contains(&arg) || group_aliases.contains(&peeled_arg) {
                    let (inner_bb, _) = ctx.idx.param_def[peeled_arg]?;
                    if ctx.cfg.doms.dominates(cur_bb, inner_bb)
                        || !ctx.cfg.doms.dominates(inner_bb, pred_bb)
                    {
                        return None;
                    }
                    continue;
                }
                if let Some(is_const) =
                    match_opt_none_arg(ctx.func, &ctx.idx, arg, e_ref_ty, opt_info.none_v)
                {
                    boundary_edges.push(OptEdgeRewrite {
                        pred_bb,
                        target_idx,
                        target_bb: cur_bb,
                        param_pos: cur_pos,
                        orig_arg: arg,
                        plan: OptRefElemEdgePlan::None { is_const },
                    });
                    continue;
                }
                if let Some((u_val, u_ty)) = match_elem_load_some_edge(
                    ctx,
                    pred_bb,
                    arg,
                    e_ref_ty,
                    opt_info,
                    elem_ty,
                    agreed_e_val,
                ) {
                    agreed_e_val = Some(u_ty);
                    boundary_edges.push(OptEdgeRewrite {
                        pred_bb,
                        target_idx,
                        target_bb: cur_bb,
                        param_pos: cur_pos,
                        orig_arg: arg,
                        plan: OptRefElemEdgePlan::SomeVal(u_val),
                    });
                    continue;
                }
                let (inner_bb, inner_pos) = ctx.idx.param_def[peeled_arg]?;
                if group_members.len() >= 8
                    || inner_bb == FuncBuilder::ENTRY
                    || claimed_params.contains(&(inner_bb, inner_pos))
                    || group_param_set.contains(&(inner_bb, inner_pos))
                    || !ctx.cfg.doms.dominates(inner_bb, pred_bb)
                    || ctx.idx.all_preds[inner_bb].len() < 2
                    || ctx.idx.all_preds[inner_bb]
                        .iter()
                        .any(|&p| p == inner_bb || !ctx.cfg.doms.is_reachable(p))
                    || group_members
                        .iter()
                        .any(|m| ctx.cfg.doms.dominates(m.merge_bb, inner_bb))
                {
                    return None;
                }
                let inner_def = ctx.func.values[peeled_arg];
                if inner_def.carrier != Carrier::Baseline || inner_def.ty != e_ref_ty {
                    return None;
                }
                let mut combined_claimed = claimed_ops.clone();
                combined_claimed.extend(group_claimed_ops.iter().copied());
                let inner_audited = audit_opt_ref_elem_member(
                    ctx,
                    &combined_claimed,
                    inner_bb,
                    peeled_arg,
                    e_ref_ty,
                    opt_info,
                    &group_param_set,
                )?;
                group_param_set.insert((inner_bb, inner_pos));
                group_aliases.extend(inner_audited.aliases);
                group_claimed_ops.extend(inner_audited.claimed_ops);
                group_members.push(inner_audited.plan);
                queue.push_back((inner_bb, inner_pos));
            }
        }
    }

    let e_val_ty = agreed_e_val?;
    for member in &group_members {
        for &src_bb in &member.internal_edge_src_bbs {
            if ctx.func.blocks[src_bb].invoke_op().is_some()
                || !no_clobber_between(
                    ctx.func,
                    ctx.cfg,
                    member.merge_bb,
                    0,
                    src_bb,
                    ctx.func.blocks[src_bb].plain_ops.len(),
                    |op| !ctx.op_may_clobber(e_val_ty, op),
                )
            {
                return None;
            }
        }
        for fu in &member.field_unwraps {
            for &(c_bb, c_oi) in &fu.clobber_sites {
                if !no_clobber_between(ctx.func, ctx.cfg, member.merge_bb, 0, c_bb, c_oi, |op| {
                    !ctx.op_may_clobber(e_val_ty, op)
                }) {
                    return None;
                }
            }
        }
    }

    Some(PlannedOptGroup {
        plan: OptRefElemGroupPlan {
            e_val_ty,
            elem_ty,
            none_v: opt_info.none_v,
            some_v: opt_info.some_v,
            members: group_members,
            boundary_edges,
        },
        params: group_param_set,
        claimed_ops: group_claimed_ops,
    })
}

fn apply_opt_ref_elem_plans(func: &mut FuncMut<'_>, plans: Vec<OptRefElemGroupPlan>) -> bool {
    if plans.is_empty() {
        return false;
    }
    enum Edit {
        Replace(usize, Op),
        Remove(usize),
        WrapRcDeref {
            oi: usize,
            old_recv: ValueId,
            h_base: ValueId,
            some_v: u32,
            elem_ty: TypeId,
            ref_ty: TypeId,
        },
    }
    impl Edit {
        fn oi(&self) -> usize {
            match self {
                Self::Replace(oi, _) | Self::Remove(oi) | Self::WrapRcDeref { oi, .. } => *oi,
            }
        }
    }

    let raw = func.raw_mut();
    let mut per_block_edits: BTreeMap<RBlockId, Vec<Edit>> = BTreeMap::new();
    let mut per_block_appends: BTreeMap<RBlockId, Vec<Op>> = BTreeMap::new();
    let mut none_cache: BTreeMap<OptNoneEmitKey, ValueId> = BTreeMap::new();
    let mut dead_seeds: Vec<ValueId> = Vec::new();

    for plan in plans {
        for member in plan.members {
            raw.values[member.orig_param].ty = plan.e_val_ty;
            for (a_bb, a_oi, a_res, a_src) in member.h_aliases {
                let origin = raw.blocks[a_bb].plain_ops[a_oi].origin;
                raw.values[a_res].ty = plan.e_val_ty;
                per_block_edits.entry(a_bb).or_default().push(Edit::Replace(
                    a_oi,
                    Op {
                        result: Some(a_res),
                        origin,
                        kind: OpKind::Copy(a_src),
                    },
                ));
            }
            for (d_bb, d_oi) in member.h_dead_drops {
                per_block_edits
                    .entry(d_bb)
                    .or_default()
                    .push(Edit::Remove(d_oi));
            }
            for fu in member.field_unwraps {
                raw.values[fu.field_val].ty = plan.elem_ty;
                dead_seeds.push(fu.field_val);
                for (a_bb, a_oi, a_res, a_src) in fu.f_aliases {
                    let origin = raw.blocks[a_bb].plain_ops[a_oi].origin;
                    raw.values[a_res].ty = plan.elem_ty;
                    dead_seeds.push(a_res);
                    per_block_edits.entry(a_bb).or_default().push(Edit::Replace(
                        a_oi,
                        Op {
                            result: Some(a_res),
                            origin,
                            kind: OpKind::Copy(a_src),
                        },
                    ));
                }
                for (d_bb, d_oi, d_res, ptr_arg) in fu.derefs {
                    let origin = raw.blocks[d_bb].plain_ops[d_oi].origin;
                    per_block_edits.entry(d_bb).or_default().push(Edit::Replace(
                        d_oi,
                        Op {
                            result: Some(d_res),
                            origin,
                            kind: OpKind::Copy(ptr_arg),
                        },
                    ));
                }
                for (bv_bb, bv_oi, bv_res, ptr_arg, rest) in fu.borrows {
                    let origin = raw.blocks[bv_bb].plain_ops[bv_oi].origin;
                    let kind = if rest.is_empty() {
                        OpKind::BorrowView {
                            root: Root::Value(fu.h_base),
                            path: vec![
                                Proj::Downcast {
                                    variant: plan.some_v,
                                },
                                Proj::Field {
                                    field: 0,
                                    ty: plan.elem_ty,
                                },
                            ],
                            mutable: false,
                        }
                    } else {
                        OpKind::BorrowView {
                            root: Root::Value(ptr_arg),
                            path: rest,
                            mutable: false,
                        }
                    };
                    per_block_edits
                        .entry(bv_bb)
                        .or_default()
                        .push(Edit::Replace(
                            bv_oi,
                            Op {
                                result: Some(bv_res),
                                origin,
                                kind,
                            },
                        ));
                }
                for (rc_bb, rc_oi, ptr_arg, ref_ty) in fu.rc_derefs {
                    per_block_edits
                        .entry(rc_bb)
                        .or_default()
                        .push(Edit::WrapRcDeref {
                            oi: rc_oi,
                            old_recv: ptr_arg,
                            h_base: fu.h_base,
                            some_v: plan.some_v,
                            elem_ty: plan.elem_ty,
                            ref_ty,
                        });
                }
                for (dr_bb, dr_oi) in fu.f_dead_drops {
                    per_block_edits
                        .entry(dr_bb)
                        .or_default()
                        .push(Edit::Remove(dr_oi));
                }
            }
        }

        for edge in plan.boundary_edges {
            dead_seeds.push(edge.orig_arg);
            let origin = raw.values[raw.blocks[edge.target_bb].params[edge.param_pos]].origin;
            let new_val = match edge.plan {
                OptRefElemEdgePlan::None { is_const } => emit_or_reuse_opt_none_arg(
                    raw,
                    &mut none_cache,
                    &mut per_block_appends,
                    OptNoneEmitKey {
                        pred_bb: edge.pred_bb,
                        enum_ty: plan.e_val_ty,
                        none_v: plan.none_v,
                        is_const,
                    },
                    origin,
                ),
                OptRefElemEdgePlan::SomeVal(u_val) => u_val,
            };
            rewrite_block_edge_arg(
                raw,
                edge.pred_bb,
                edge.target_idx,
                edge.target_bb,
                edge.param_pos,
                new_val,
            );
        }
    }

    for (bb, mut edits) in per_block_edits {
        edits.sort_by_key(|e| std::cmp::Reverse(e.oi()));
        for edit in edits {
            match edit {
                Edit::Replace(oi, op) => {
                    raw.blocks[bb].plain_ops[oi] = op;
                }
                Edit::Remove(oi) => {
                    raw.blocks[bb].plain_ops.remove(oi);
                }
                Edit::WrapRcDeref {
                    oi,
                    old_recv,
                    h_base,
                    some_v,
                    elem_ty,
                    ref_ty,
                } => {
                    let origin = raw.blocks[bb].plain_ops[oi].origin;
                    let bv = raw.push_value(ref_ty, Carrier::Baseline, origin);
                    if let Some(recv) =
                        readonly_rc_deref_recv_mut(&mut raw.blocks[bb].plain_ops[oi].kind, old_recv)
                    {
                        *recv = bv;
                    } else {
                        unreachable!("invariant: audited RcDeref op kind changed");
                    }
                    raw.blocks[bb].plain_ops.insert(
                        oi,
                        Op {
                            result: Some(bv),
                            origin,
                            kind: OpKind::BorrowView {
                                root: Root::Value(h_base),
                                path: vec![
                                    Proj::Downcast { variant: some_v },
                                    Proj::Field {
                                        field: 0,
                                        ty: elem_ty,
                                    },
                                ],
                                mutable: false,
                            },
                        },
                    );
                }
            }
        }
    }
    for (bb, ops) in per_block_appends {
        raw.blocks[bb].plain_ops.extend(ops);
    }
    sweep_dead_pure_defs(raw, &dead_seeds);
    true
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct FieldRefTargetSpec {
    e_parent_ty: TypeId,
    parent_ty: TypeId,
    struct_ty: TypeId,
    field_idx: u32,
    needs_deref: bool,
}

struct FieldRefCtx<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    interns: Option<&'a Interns>,
    cfg: &'a Cfg,
    idx: PtrMergeUseIndex,
    mutated_base: BitSet<ValueId>,
}

impl<'a> FieldRefCtx<'a> {
    fn build(
        func: &'a Func,
        table: &'a TypeTable,
        interns: Option<&'a Interns>,
        cfg: &'a Cfg,
    ) -> Self {
        let idx = PtrMergeUseIndex::build(func);
        let mut mutated_base: BitSet<ValueId> = BitSet::with_capacity(func.values.len());
        for block in &func.blocks {
            for op in block.all_ops() {
                if let OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } =
                    op.kind
                {
                    if func.values.get(base).is_some() {
                        mutated_base.insert(base);
                    }
                }
            }
        }
        Self {
            func,
            table,
            interns,
            cfg,
            idx,
            mutated_base,
        }
    }
}

struct OptFieldRefMemberPlan {
    merge_bb: RBlockId,
    orig_param: ValueId,
    h_aliases: Vec<(RBlockId, usize, ValueId, ValueId)>,
    h_dead_drops: Vec<(RBlockId, usize)>,
    field_vals: Vec<ValueId>,
    f_aliases: Vec<(RBlockId, usize, ValueId, ValueId)>,
    derefs: Vec<(RBlockId, usize, ValueId, ValueId)>,
    f_dead_drops: Vec<(RBlockId, usize)>,
}

struct AuditedOptFieldRefMember {
    plan: OptFieldRefMemberPlan,
    aliases: BTreeSet<ValueId>,
    claimed_ops: Vec<(RBlockId, usize)>,
}

enum OptFieldRefEdgePlan {
    None { is_const: bool },
    ParentOpt(ValueId),
}

struct OptFieldRefGroupPlan {
    spec: FieldRefTargetSpec,
    none_v: u32,
    members: Vec<OptFieldRefMemberPlan>,
    boundary_edges: Vec<OptEdgeRewrite<OptFieldRefEdgePlan>>,
}

fn validate_field_ref_parent(
    ctx: &FieldRefCtx<'_>,
    parent_opt: ValueId,
    pred_bb: RBlockId,
    opt_info: NullNicheOptInfo,
    field_ty: TypeId,
    field_idx: u32,
    via_deref: bool,
) -> Option<FieldRefTargetSpec> {
    if ctx.func.values[parent_opt].carrier != Carrier::Baseline
        || ctx.idx.moved.contains(parent_opt)
        || ctx.mutated_base.contains(parent_opt)
        || !value_dominates_block_end(ctx.func, ctx.cfg, &ctx.idx, parent_opt, pred_bb)
    {
        return None;
    }
    let e_parent_ty = ctx.func.values[parent_opt].ty;
    if ctx.table.needs_clone(e_parent_ty) {
        return None;
    }
    let p_info = inspect_null_niche_opt(ctx.table, e_parent_ty)?;
    if p_info.none_v != opt_info.none_v
        || p_info.some_v != opt_info.some_v
        || p_info.none_discr != opt_info.none_discr
        || p_info.some_discr != opt_info.some_discr
    {
        return None;
    }
    let parent_ty = p_info.payload_ty;
    let parent_desc = ctx.table.get(parent_ty)?;
    if parent_desc.js.transparent.is_some() || parent_desc.js.crosses_transparent_union {
        return None;
    }
    let (struct_ty, needs_deref) = if !via_deref {
        if !parent_desc.js.is_indirect || parent_desc.js.needs_clone {
            return None;
        }
        (parent_ty, false)
    } else {
        let TypeKind::Reference {
            pointee,
            mutable: false,
        } = parent_desc.kind
        else {
            return None;
        };
        if parent_desc.js.pointer_form() != Some(PointerForm::Thin) {
            return None;
        }
        (pointee, true)
    };
    let struct_desc = ctx.table.get(struct_ty)?;
    if !struct_desc.js.is_indirect
        || struct_desc.js.transparent.is_some()
        || struct_desc.js.crosses_transparent_union
        || struct_desc.js.unsized_tail().is_some()
        || !struct_desc.layout.is_sized()
        || struct_desc.layout.is_zst()
        || struct_desc.boundary() != PinnedBoundary::None
        || struct_desc.candidate() != RepresentationCandidate::None
    {
        return None;
    }
    let TypeKind::Adt {
        kind: AdtKind::Struct { fields, .. },
        ..
    } = &struct_desc.kind
    else {
        return None;
    };
    let fd = fields.get(FieldIdx(field_idx))?;
    if fd.ty != field_ty {
        return None;
    }
    let FieldKey::Name(name_id) = fd.key else {
        return None;
    };
    if ctx.interns.and_then(|i| i.str(name_id)) == Some("__proto__") {
        return None;
    }
    Some(FieldRefTargetSpec {
        e_parent_ty,
        parent_ty,
        struct_ty,
        field_idx,
        needs_deref,
    })
}

fn match_field_ref_some_edge(
    ctx: &FieldRefCtx<'_>,
    pred_bb: RBlockId,
    arg: ValueId,
    e_field_ref_ty: TypeId,
    opt_info: NullNicheOptInfo,
    field_ty: TypeId,
    expected_spec: Option<FieldRefTargetSpec>,
) -> Option<(ValueId, FieldRefTargetSpec)> {
    let payload_arg = match_opt_some_arg(ctx.func, &ctx.idx, arg, e_field_ref_ty, opt_info.some_v)?;
    let r = peel_ref_copy_move_subtype(ctx.func, &ctx.idx, payload_arg);
    let (r_bb, r_oi) = ctx.idx.def_plain[r]?;
    let OpKind::BorrowView {
        root: Root::Value(src),
        path,
        mutable: false,
    } = &ctx.func.blocks[r_bb].plain_ops[r_oi].kind
    else {
        return None;
    };

    let (parent_opt, proj_parent_ty, field_idx, proj_field_ty, via_deref) = match path.as_slice() {
        [Proj::Downcast { variant }, Proj::Field { field: 0, ty: p_ty }, Proj::Field { field, ty }]
            if *variant == opt_info.some_v =>
        {
            (*src, *p_ty, *field, *ty, false)
        }
        [Proj::Downcast { variant }, Proj::Field { field: 0, ty: p_ty }, Proj::Deref, Proj::Field { field, ty }]
            if *variant == opt_info.some_v =>
        {
            (*src, *p_ty, *field, *ty, true)
        }
        [Proj::Field { field, ty }] => {
            let peeled_src = peel_ref_copy_move_subtype(ctx.func, &ctx.idx, *src);
            let (s_bb, s_oi) = ctx.idx.def_plain[peeled_src]?;
            let OpKind::Field {
                base,
                variant: Some(v_idx),
                field: 0,
            } = ctx.func.blocks[s_bb].plain_ops[s_oi].kind
            else {
                return None;
            };
            if v_idx != opt_info.some_v {
                return None;
            }
            (base, ctx.func.values[peeled_src].ty, *field, *ty, false)
        }
        [Proj::Deref, Proj::Field { field, ty }] => {
            let peeled_src = peel_ref_copy_move_subtype(ctx.func, &ctx.idx, *src);
            let (s_bb, s_oi) = ctx.idx.def_plain[peeled_src]?;
            let OpKind::Field {
                base,
                variant: Some(v_idx),
                field: 0,
            } = ctx.func.blocks[s_bb].plain_ops[s_oi].kind
            else {
                return None;
            };
            if v_idx != opt_info.some_v {
                return None;
            }
            (base, ctx.func.values[peeled_src].ty, *field, *ty, true)
        }
        _ => return None,
    };

    if proj_field_ty != field_ty {
        return None;
    }
    let spec = validate_field_ref_parent(
        ctx, parent_opt, pred_bb, opt_info, field_ty, field_idx, via_deref,
    )?;
    if proj_parent_ty != spec.parent_ty || expected_spec.is_some_and(|exp| exp != spec) {
        return None;
    }
    Some((parent_opt, spec))
}

fn audit_opt_field_ref_member(
    ctx: &FieldRefCtx<'_>,
    claimed_ops: &BTreeSet<(RBlockId, usize)>,
    merge_bb: RBlockId,
    p_merge: ValueId,
    e_field_ref_ty: TypeId,
    opt_info: NullNicheOptInfo,
    allowed_edge_targets: &BTreeSet<(RBlockId, usize)>,
) -> Option<AuditedOptFieldRefMember> {
    let ref_ty = opt_info.payload_ty;
    let field_ty = ctx.table.pointee(ref_ty)?;
    let mut aliases: BTreeSet<ValueId> = BTreeSet::new();
    let mut work: Vec<ValueId> = vec![p_merge];
    aliases.insert(p_merge);
    let mut h_aliases: Vec<(RBlockId, usize, ValueId, ValueId)> = Vec::new();
    let mut h_dead_drops: Vec<(RBlockId, usize)> = Vec::new();
    let mut field_vals: Vec<ValueId> = Vec::new();
    let mut f_aliases: Vec<(RBlockId, usize, ValueId, ValueId)> = Vec::new();
    let mut derefs: Vec<(RBlockId, usize, ValueId, ValueId)> = Vec::new();
    let mut f_dead_drops: Vec<(RBlockId, usize)> = Vec::new();
    let mut local_claimed: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    let mut any_allowed_edge = false;

    while let Some(cur) = work.pop() {
        if ctx.idx.non_edge_term_uses.contains(cur) {
            return None;
        }
        for &(_, target_bb, target_pos) in &ctx.idx.edge_arg_targets[cur] {
            if !allowed_edge_targets.contains(&(target_bb, target_pos)) {
                return None;
            }
            any_allowed_edge = true;
        }
        for &(u_bb, u_oi) in &ctx.idx.op_uses[cur] {
            if !ctx.cfg.doms.is_reachable(u_bb)
                || u_oi >= ctx.func.blocks[u_bb].plain_ops.len()
                || claimed_ops.contains(&(u_bb, u_oi))
                || local_claimed.contains(&(u_bb, u_oi))
            {
                return None;
            }
            let u_op = &ctx.func.blocks[u_bb].plain_ops[u_oi];
            match &u_op.kind {
                OpKind::Discriminant(base) if *base == cur => {}
                OpKind::Field {
                    base,
                    variant: Some(v_idx),
                    field: 0,
                } if *base == cur && *v_idx == opt_info.some_v => {
                    let f_res = u_op.result?;
                    let f_def = ctx.func.values[f_res];
                    if f_def.ty != ref_ty || f_def.carrier != Carrier::Baseline {
                        return None;
                    }
                    local_claimed.insert((u_bb, u_oi));
                    field_vals.push(f_res);
                    let mut f_seen: BTreeSet<ValueId> = BTreeSet::new();
                    let mut f_work: Vec<ValueId> = vec![f_res];
                    f_seen.insert(f_res);
                    while let Some(f_cur) = f_work.pop() {
                        if ctx.idx.non_edge_term_uses.contains(f_cur)
                            || !ctx.idx.edge_arg_targets[f_cur].is_empty()
                        {
                            return None;
                        }
                        for &(fu_bb, fu_oi) in &ctx.idx.op_uses[f_cur] {
                            if !ctx.cfg.doms.is_reachable(fu_bb)
                                || fu_oi >= ctx.func.blocks[fu_bb].plain_ops.len()
                                || claimed_ops.contains(&(fu_bb, fu_oi))
                                || local_claimed.contains(&(fu_bb, fu_oi))
                            {
                                return None;
                            }
                            let fu_op = &ctx.func.blocks[fu_bb].plain_ops[fu_oi];
                            match &fu_op.kind {
                                OpKind::Deref(p) if *p == f_cur => {
                                    let d_res = fu_op.result?;
                                    let d_def = ctx.func.values[d_res];
                                    if d_def.ty != field_ty || d_def.carrier != Carrier::Baseline {
                                        return None;
                                    }
                                    local_claimed.insert((fu_bb, fu_oi));
                                    derefs.push((fu_bb, fu_oi, d_res, f_cur));
                                }
                                OpKind::Copy(src)
                                | OpKind::Move(src)
                                | OpKind::Cast {
                                    kind: CastKind::Subtype,
                                    v: src,
                                    ..
                                } if *src == f_cur => {
                                    let res = fu_op.result?;
                                    let r_def = ctx.func.values[res];
                                    if r_def.carrier != Carrier::Baseline
                                        || ctx.table.pointee(r_def.ty) != Some(field_ty)
                                    {
                                        return None;
                                    }
                                    local_claimed.insert((fu_bb, fu_oi));
                                    f_aliases.push((fu_bb, fu_oi, res, f_cur));
                                    if f_seen.insert(res) {
                                        f_work.push(res);
                                    }
                                }
                                OpKind::Drop {
                                    root: Root::Value(v),
                                    path,
                                    glue: DropGlue::None,
                                } if *v == f_cur && path.is_empty() => {
                                    local_claimed.insert((fu_bb, fu_oi));
                                    f_dead_drops.push((fu_bb, fu_oi));
                                }
                                _ => return None,
                            }
                        }
                    }
                }
                OpKind::Copy(src) | OpKind::Move(src) if *src == cur => {
                    let res = u_op.result?;
                    let r_def = ctx.func.values[res];
                    if r_def.ty != e_field_ref_ty || r_def.carrier != Carrier::Baseline {
                        return None;
                    }
                    local_claimed.insert((u_bb, u_oi));
                    h_aliases.push((u_bb, u_oi, res, cur));
                    if aliases.insert(res) {
                        work.push(res);
                    }
                }
                OpKind::Drop {
                    root: Root::Value(v),
                    path,
                    glue: DropGlue::None,
                } if *v == cur && path.is_empty() => {
                    local_claimed.insert((u_bb, u_oi));
                    h_dead_drops.push((u_bb, u_oi));
                }
                _ => return None,
            }
        }
    }

    if derefs.is_empty() && !any_allowed_edge {
        return None;
    }
    Some(AuditedOptFieldRefMember {
        plan: OptFieldRefMemberPlan {
            merge_bb,
            orig_param: p_merge,
            h_aliases,
            h_dead_drops,
            field_vals,
            f_aliases,
            derefs,
            f_dead_drops,
        },
        aliases,
        claimed_ops: local_claimed.into_iter().collect(),
    })
}

/// Promotes `NullNiche` `Option<&Field>` (`PointerForm::Slot`) merge `BlockParam` groups whose
/// `Some` edges project the exact same named non-transparent struct field off an `Option<Parent>`
/// or `Option<&Parent>` (`NullNiche`, indirect `Parent` / `Thin` `&Parent`) into `Option<Parent>`
/// or `Option<&Parent>`, rewriting read-only `Deref(f)` directly into `Field(f, field_idx)` (or
/// `Field(Deref(f), field_idx)`) at the exact original deref site.
///
/// Replaces JS-AST `slot_deref.rs` Pass 2 (`fuse_nullable_field_ref_slots`) in verified typed SSA.
fn promote_null_niche_opt_field_ref(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    interns: Option<&Interns>,
    cfg: &Cfg,
) -> bool {
    let ctx = FieldRefCtx::build(func, table, interns, cfg);
    let mut plans: Vec<OptFieldRefGroupPlan> = Vec::new();
    let mut claimed_ops: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    let mut claimed_params: BTreeSet<(RBlockId, usize)> = BTreeSet::new();

    for &root_bb in &cfg.doms.rpo {
        if root_bb == FuncBuilder::ENTRY || func.blocks[root_bb].params.is_empty() {
            continue;
        }
        if ctx.idx.all_preds[root_bb].len() < 2
            || ctx.idx.all_preds[root_bb]
                .iter()
                .any(|&p| p == root_bb || !cfg.doms.is_reachable(p))
        {
            continue;
        }
        for (root_pos, &p_root) in func.blocks[root_bb].params.iter().enumerate() {
            if claimed_params.contains(&(root_bb, root_pos)) {
                continue;
            }
            let p_def = func.values[p_root];
            if p_def.carrier != Carrier::Baseline {
                continue;
            }
            let Some((opt_info, ref_ty, field_ty)) = is_null_niche_opt_shared_ref(table, p_def.ty)
            else {
                continue;
            };
            if table.pointer_form(ref_ty) != Some(PointerForm::Slot) {
                continue;
            }
            let seed = OptRefRootSeed {
                root_bb,
                root_pos,
                p_root,
                e_ref_ty: p_def.ty,
                opt_info,
                payload_pointee: field_ty,
            };
            let Some(planned) = plan_opt_field_ref_group(&ctx, &claimed_ops, &claimed_params, seed)
            else {
                continue;
            };
            claimed_params.extend(planned.params);
            claimed_ops.extend(planned.claimed_ops);
            plans.push(planned.plan);
        }
    }

    apply_opt_field_ref_plans(func, plans)
}

fn plan_opt_field_ref_group(
    ctx: &FieldRefCtx<'_>,
    claimed_ops: &BTreeSet<(RBlockId, usize)>,
    claimed_params: &BTreeSet<(RBlockId, usize)>,
    seed: OptRefRootSeed,
) -> Option<PlannedOptGroup<OptFieldRefGroupPlan>> {
    let OptRefRootSeed {
        root_bb,
        root_pos,
        p_root,
        e_ref_ty: e_field_ref_ty,
        opt_info,
        payload_pointee: field_ty,
    } = seed;
    let empty_targets = BTreeSet::new();
    let root_audited = audit_opt_field_ref_member(
        ctx,
        claimed_ops,
        root_bb,
        p_root,
        e_field_ref_ty,
        opt_info,
        &empty_targets,
    )?;

    let mut group_members: Vec<OptFieldRefMemberPlan> = vec![root_audited.plan];
    let mut group_param_set: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    group_param_set.insert((root_bb, root_pos));
    let mut group_aliases: BTreeSet<ValueId> = root_audited.aliases;
    let mut group_claimed_ops: BTreeSet<(RBlockId, usize)> =
        root_audited.claimed_ops.into_iter().collect();
    let mut boundary_edges: Vec<OptEdgeRewrite<OptFieldRefEdgePlan>> = Vec::new();
    let mut agreed_spec: Option<FieldRefTargetSpec> = None;
    let mut queue: VecDeque<(RBlockId, usize)> = VecDeque::new();
    queue.push_back((root_bb, root_pos));

    while let Some((cur_bb, cur_pos)) = queue.pop_front() {
        let mut unique_preds: Vec<RBlockId> = ctx.idx.all_preds[cur_bb].clone();
        unique_preds.sort_unstable();
        unique_preds.dedup();

        for pred_bb in unique_preds {
            let targets = collect_block_edge_targets(ctx.func, pred_bb, cur_bb, cur_pos)?;
            for (target_idx, arg) in targets {
                if ctx.idx.def_invoke_bb[arg] == Some(pred_bb) {
                    return None;
                }
                let peeled_arg = peel_value_copy_move(ctx.func, &ctx.idx, arg);
                if group_aliases.contains(&arg) || group_aliases.contains(&peeled_arg) {
                    let (inner_bb, _) = ctx.idx.param_def[peeled_arg]?;
                    if ctx.cfg.doms.dominates(cur_bb, inner_bb)
                        || !ctx.cfg.doms.dominates(inner_bb, pred_bb)
                    {
                        return None;
                    }
                    continue;
                }
                if let Some(is_const) =
                    match_opt_none_arg(ctx.func, &ctx.idx, arg, e_field_ref_ty, opt_info.none_v)
                {
                    boundary_edges.push(OptEdgeRewrite {
                        pred_bb,
                        target_idx,
                        target_bb: cur_bb,
                        param_pos: cur_pos,
                        orig_arg: arg,
                        plan: OptFieldRefEdgePlan::None { is_const },
                    });
                    continue;
                }
                if let Some((parent_opt, spec)) = match_field_ref_some_edge(
                    ctx,
                    pred_bb,
                    arg,
                    e_field_ref_ty,
                    opt_info,
                    field_ty,
                    agreed_spec,
                ) {
                    agreed_spec = Some(spec);
                    boundary_edges.push(OptEdgeRewrite {
                        pred_bb,
                        target_idx,
                        target_bb: cur_bb,
                        param_pos: cur_pos,
                        orig_arg: arg,
                        plan: OptFieldRefEdgePlan::ParentOpt(parent_opt),
                    });
                    continue;
                }
                let (inner_bb, inner_pos) = ctx.idx.param_def[peeled_arg]?;
                if group_members.len() >= 8
                    || inner_bb == FuncBuilder::ENTRY
                    || claimed_params.contains(&(inner_bb, inner_pos))
                    || group_param_set.contains(&(inner_bb, inner_pos))
                    || !ctx.cfg.doms.dominates(inner_bb, pred_bb)
                    || ctx.idx.all_preds[inner_bb].len() < 2
                    || ctx.idx.all_preds[inner_bb]
                        .iter()
                        .any(|&p| p == inner_bb || !ctx.cfg.doms.is_reachable(p))
                    || group_members
                        .iter()
                        .any(|m| ctx.cfg.doms.dominates(m.merge_bb, inner_bb))
                {
                    return None;
                }
                let inner_def = ctx.func.values[peeled_arg];
                if inner_def.carrier != Carrier::Baseline || inner_def.ty != e_field_ref_ty {
                    return None;
                }
                let mut combined_claimed = claimed_ops.clone();
                combined_claimed.extend(group_claimed_ops.iter().copied());
                let inner_audited = audit_opt_field_ref_member(
                    ctx,
                    &combined_claimed,
                    inner_bb,
                    peeled_arg,
                    e_field_ref_ty,
                    opt_info,
                    &group_param_set,
                )?;
                group_param_set.insert((inner_bb, inner_pos));
                group_aliases.extend(inner_audited.aliases);
                group_claimed_ops.extend(inner_audited.claimed_ops);
                group_members.push(inner_audited.plan);
                queue.push_back((inner_bb, inner_pos));
            }
        }
    }

    let spec = agreed_spec?;
    if !group_members.iter().any(|m| !m.derefs.is_empty()) {
        return None;
    }
    Some(PlannedOptGroup {
        plan: OptFieldRefGroupPlan {
            spec,
            none_v: opt_info.none_v,
            members: group_members,
            boundary_edges,
        },
        params: group_param_set,
        claimed_ops: group_claimed_ops,
    })
}

fn apply_opt_field_ref_plans(func: &mut FuncMut<'_>, plans: Vec<OptFieldRefGroupPlan>) -> bool {
    if plans.is_empty() {
        return false;
    }
    let raw = func.raw_mut();
    let mut per_block_replaces: BTreeMap<RBlockId, Vec<(usize, Vec<Op>)>> = BTreeMap::new();
    let mut per_block_appends: BTreeMap<RBlockId, Vec<Op>> = BTreeMap::new();
    let mut none_cache: BTreeMap<OptNoneEmitKey, ValueId> = BTreeMap::new();
    let mut dead_seeds: Vec<ValueId> = Vec::new();

    for plan in plans {
        let spec = plan.spec;
        for member in plan.members {
            raw.values[member.orig_param].ty = spec.e_parent_ty;
            for (a_bb, a_oi, a_res, a_src) in member.h_aliases {
                let origin = raw.blocks[a_bb].plain_ops[a_oi].origin;
                raw.values[a_res].ty = spec.e_parent_ty;
                per_block_replaces.entry(a_bb).or_default().push((
                    a_oi,
                    vec![Op {
                        result: Some(a_res),
                        origin,
                        kind: OpKind::Copy(a_src),
                    }],
                ));
            }
            for (d_bb, d_oi) in member.h_dead_drops {
                per_block_replaces
                    .entry(d_bb)
                    .or_default()
                    .push((d_oi, Vec::new()));
            }
            for f_val in member.field_vals {
                raw.values[f_val].ty = spec.parent_ty;
            }
            for (a_bb, a_oi, a_res, a_src) in member.f_aliases {
                let origin = raw.blocks[a_bb].plain_ops[a_oi].origin;
                raw.values[a_res].ty = spec.parent_ty;
                per_block_replaces.entry(a_bb).or_default().push((
                    a_oi,
                    vec![Op {
                        result: Some(a_res),
                        origin,
                        kind: OpKind::Copy(a_src),
                    }],
                ));
            }
            for (d_bb, d_oi, d_res, f_cur) in member.derefs {
                let origin = raw.blocks[d_bb].plain_ops[d_oi].origin;
                let ops = if spec.needs_deref {
                    let p_val = raw.push_value(spec.struct_ty, Carrier::Baseline, origin);
                    vec![
                        Op {
                            result: Some(p_val),
                            origin,
                            kind: OpKind::Deref(f_cur),
                        },
                        Op {
                            result: Some(d_res),
                            origin,
                            kind: OpKind::Field {
                                base: p_val,
                                variant: None,
                                field: spec.field_idx,
                            },
                        },
                    ]
                } else {
                    vec![Op {
                        result: Some(d_res),
                        origin,
                        kind: OpKind::Field {
                            base: f_cur,
                            variant: None,
                            field: spec.field_idx,
                        },
                    }]
                };
                per_block_replaces
                    .entry(d_bb)
                    .or_default()
                    .push((d_oi, ops));
            }
            for (dr_bb, dr_oi) in member.f_dead_drops {
                per_block_replaces
                    .entry(dr_bb)
                    .or_default()
                    .push((dr_oi, Vec::new()));
            }
        }

        for edge in plan.boundary_edges {
            dead_seeds.push(edge.orig_arg);
            let origin = raw.values[raw.blocks[edge.target_bb].params[edge.param_pos]].origin;
            let new_val = match edge.plan {
                OptFieldRefEdgePlan::None { is_const } => emit_or_reuse_opt_none_arg(
                    raw,
                    &mut none_cache,
                    &mut per_block_appends,
                    OptNoneEmitKey {
                        pred_bb: edge.pred_bb,
                        enum_ty: spec.e_parent_ty,
                        none_v: plan.none_v,
                        is_const,
                    },
                    origin,
                ),
                OptFieldRefEdgePlan::ParentOpt(parent_opt) => parent_opt,
            };
            rewrite_block_edge_arg(
                raw,
                edge.pred_bb,
                edge.target_idx,
                edge.target_bb,
                edge.param_pos,
                new_val,
            );
        }
    }

    for (bb, mut edits) in per_block_replaces {
        edits.sort_by_key(|a| std::cmp::Reverse(a.0));
        for (oi, ops) in edits {
            raw.blocks[bb].plain_ops.splice(oi..=oi, ops);
        }
    }
    for (bb, ops) in per_block_appends {
        raw.blocks[bb].plain_ops.extend(ops);
    }
    sweep_dead_pure_defs(raw, &dead_seeds);
    true
}

fn has_slot_offset_candidate(func: &Func, table: &TypeTable, interns: Option<&Interns>) -> bool {
    func.blocks.iter().any(|block| {
        block.plain_ops.iter().any(|op| {
            extract_ptr_offset_args(&op.kind, interns).is_some()
                && op.result.is_some_and(|r| {
                    func.values.get(r).is_some_and(|d| {
                        d.carrier == Carrier::Baseline
                            && peeled_desc(table, d.ty).and_then(|td| td.js.pointer_form())
                                == Some(PointerForm::Slot)
                    })
                })
        })
    })
}

/// Forwards `BorrowView { root: Value(slot_ptr), path: [Deref, ...identity], mutable: false }`
/// whose sole consumers are read-only `RcDeref`/`NativeRcDeref` calls (and no-op `Drop`s) to
/// borrow directly from an already-loaded `u = Deref(slot_ptr)` when `u` dominates the view and
/// every `RcDeref`/`NativeRcDeref` consumer with zero intervening memory barriers.
///
/// Rewrites `BorrowView(Value(slot_ptr), [Deref, Downcast(Some), Field(0)])` ->
/// `BorrowView(Value(u), [Downcast(Some), Field(0)])` so `slot_ptr` (e.g. a per-iteration
/// `slice::Iter` `Offset` `{ $b, $o }` in `Flatten`/`Fuse::try_fold`) loses its secondary use
/// and fuses into a single direct element load without allocating `{ $b, $o }`.
fn forward_dominated_slot_rc_derefs(func: &mut FuncMut<'_>, table: &TypeTable, cfg: &Cfg) -> bool {
    let n_vals = func.values.len();
    let mut def_plain: IndexVec<ValueId, Option<(RBlockId, usize)>> =
        IndexVec::from_elem(None, n_vals);
    let mut moved: BitSet<ValueId> = BitSet::with_capacity(n_vals);
    let mut plain_uses: IndexVec<ValueId, Vec<(RBlockId, usize)>> =
        IndexVec::from_elem(Vec::new(), n_vals);
    let mut non_plain_use: BitSet<ValueId> = BitSet::with_capacity(n_vals);
    let mut derefs_by_ptr: BTreeMap<ValueId, Vec<(ValueId, RBlockId, usize)>> = BTreeMap::new();

    for (bb, block) in func.blocks.iter_enumerated() {
        let reachable = cfg.doms.is_reachable(bb);
        for (oi, op) in block.plain_ops.iter().enumerate() {
            if let Some(m) = op.kind.moved() {
                if func.values.get(m).is_some() {
                    moved.insert(m);
                }
            }
            if let Some(res) = op.result {
                def_plain[res] = Some((bb, oi));
                if reachable {
                    if let OpKind::Deref(ptr) = op.kind {
                        if func.values[res].carrier == Carrier::Baseline {
                            derefs_by_ptr.entry(ptr).or_default().push((res, bb, oi));
                        }
                    }
                }
            }
            op.kind.for_each_use(|v| {
                if func.values.get(v).is_none() {
                    return;
                }
                if !reachable {
                    non_plain_use.insert(v);
                } else {
                    let list = &mut plain_uses[v];
                    if list.last().copied() != Some((bb, oi)) {
                        list.push((bb, oi));
                    }
                }
            });
        }
        if let Some(inv) = block.invoke_op() {
            inv.kind.for_each_use(|v| {
                if func.values.get(v).is_some() {
                    non_plain_use.insert(v);
                }
            });
        }
        block.term.for_each_use(|v| {
            if func.values.get(v).is_some() {
                non_plain_use.insert(v);
            }
        });
    }
    if derefs_by_ptr.is_empty() {
        return false;
    }

    let peel_ptr_alias = |mut v: ValueId| -> ValueId {
        for _ in 0..8 {
            let Some((bb, oi)) = def_plain[v] else {
                break;
            };
            match &func.blocks[bb].plain_ops[oi].kind {
                OpKind::Copy(src) | OpKind::Move(src) => v = *src,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr | CastKind::Subtype,
                    v: src,
                    from,
                    to,
                } if table.pointee(*from).is_some()
                    && table.pointee(*from) == table.pointee(*to) =>
                {
                    v = *src;
                }
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: src,
                    from,
                    to,
                } if table.pointer_form(table.peeled(*from)) == Some(PointerForm::Slot)
                    && table.pointer_form(table.peeled(*to)) == Some(PointerForm::Slot)
                    && table.pointee(table.peeled(*from)).is_some()
                    && table.pointee(table.peeled(*from)) == table.pointee(table.peeled(*to)) =>
                {
                    v = *src;
                }
                OpKind::BorrowView {
                    root: Root::Value(src),
                    path,
                    mutable: false,
                } if matches!(path.as_slice(), [Proj::Deref]) => v = *src,
                _ => break,
            }
        }
        v
    };

    #[derive(Clone, Copy, Eq, PartialEq, Ord, PartialOrd)]
    enum SlotPtrKey {
        Val(ValueId),
        Offset(ValueId, ValueId, TypeId),
    }

    let slot_ptr_key = |v: ValueId| -> SlotPtrKey {
        let p = peel_ptr_alias(v);
        if let Some((bb, oi)) = def_plain[p] {
            if let OpKind::Binary {
                op: BinaryOp::Offset,
                l,
                r,
                ty,
            } = func.blocks[bb].plain_ops[oi].kind
            {
                if table.pointer_form(table.peeled(ty)) == Some(PointerForm::Slot) {
                    return SlotPtrKey::Offset(peel_ptr_alias(l), r, ty);
                }
            }
        }
        SlotPtrKey::Val(p)
    };

    // Re-index `derefs_by_ptr` under peeled pointer roots (including structurally identical
    // `Slot` `Offset(base, idx)` pairs) so aliases match cleanly.
    let mut peeled_derefs: BTreeMap<SlotPtrKey, Vec<(ValueId, RBlockId, usize)>> = BTreeMap::new();
    for (ptr, entries) in derefs_by_ptr {
        peeled_derefs
            .entry(slot_ptr_key(ptr))
            .or_default()
            .extend(entries);
    }

    let mut rewrites: Vec<(RBlockId, usize, ValueId, Vec<Proj>)> = Vec::new();
    for &bv_bb in &cfg.doms.rpo {
        for (bv_oi, op) in func.blocks[bv_bb].plain_ops.iter().enumerate() {
            let Some(bv_res) = op.result else {
                continue;
            };
            let OpKind::BorrowView {
                root: Root::Value(src_ptr),
                path,
                mutable: false,
            } = &op.kind
            else {
                continue;
            };
            let [Proj::Deref, tail @ ..] = path.as_slice() else {
                continue;
            };
            if non_plain_use.contains(bv_res)
                || moved.contains(bv_res)
                || plain_uses[bv_res].is_empty()
                || func.values[bv_res].carrier != Carrier::Baseline
            {
                continue;
            }
            let Some(rc_ty) = table.pointee(func.values[bv_res].ty) else {
                continue;
            };
            // Every use of `bv_res` must be a read-only `RcDeref`/`NativeRcDeref` or no-op `Drop`.
            let mut rc_call_sites: Vec<(RBlockId, usize)> = Vec::new();
            let mut all_rc_deref = true;
            for &(u_bb, u_oi) in &plain_uses[bv_res] {
                let u_op = &func.blocks[u_bb].plain_ops[u_oi];
                if matches!(
                    &u_op.kind,
                    OpKind::Drop {
                        root: Root::Value(p),
                        path,
                        glue: DropGlue::None,
                    } if *p == bv_res && path.is_empty()
                ) {
                    continue;
                }
                if is_readonly_rc_or_native_rc_deref(func, table, u_op, bv_res, rc_ty) {
                    rc_call_sites.push((u_bb, u_oi));
                } else {
                    all_rc_deref = false;
                    break;
                }
            }
            if !all_rc_deref || rc_call_sites.is_empty() {
                continue;
            }
            // Only forward when `tail` is empty or a single `NullNiche`/`SentinelNiche`
            // `[Downcast(some_v), Field(some_f)]` or transparent `Field` projection so the
            // resulting `BorrowView(Value(u), tail)` stays a pure direct-value borrow with zero
            // wrapper allocation.
            let Some(cands) = peeled_derefs.get(&slot_ptr_key(*src_ptr)) else {
                continue;
            };
            let matched = cands.iter().copied().find(|&(u_val, u_bb, u_oi)| {
                if moved.contains(u_val) {
                    return false;
                }
                let u_ty = func.values[u_val].ty;
                let Some(u_desc) = table.get(u_ty) else {
                    return false;
                };
                if u_desc.js.is_indirect || u_desc.js.needs_clone {
                    return false;
                }
                let tail_ok = match tail {
                    [] => table.peeled(u_ty) == table.peeled(rc_ty),
                    [Proj::Field { field, ty }] => u_desc.js.transparent.is_some_and(|tf| {
                        tf.field.as_u32() == *field
                            && tf.ty == *ty
                            && table.peeled(*ty) == table.peeled(rc_ty)
                    }),
                    [Proj::Downcast { variant }, Proj::Field { field, ty }] => {
                        let peeled_u = table.peeled(u_ty);
                        matches!(
                            table.enum_repr(peeled_u),
                            Some(EnumRepr::Specialized(
                                SpecializedEnumRepr::NullNiche { some_variant, .. }
                                    | SpecializedEnumRepr::SentinelNiche { some_variant, .. }
                            )) if some_variant.as_u32() == *variant
                        ) && table.peeled(*ty) == table.peeled(rc_ty)
                            && table
                                .variants(peeled_u)
                                .get(*variant as usize)
                                .and_then(|v| v.fields.get(FieldIdx(*field)))
                                .is_some_and(|f| f.ty == *ty)
                    }
                    _ => false,
                };
                if !tail_ok {
                    return false;
                }
                let dom_bv = (u_bb == bv_bb && u_oi < bv_oi)
                    || (u_bb != bv_bb && cfg.doms.dominates(u_bb, bv_bb));
                if !dom_bv {
                    return false;
                }
                no_mem_barrier_between(func, cfg, u_bb, u_oi + 1, bv_bb, bv_oi)
                    && rc_call_sites.iter().all(|&(c_bb, c_oi)| {
                        no_mem_barrier_between(func, cfg, u_bb, u_oi + 1, c_bb, c_oi)
                    })
            });
            if let Some((u_val, _, _)) = matched {
                rewrites.push((bv_bb, bv_oi, u_val, tail.to_vec()));
            }
        }
    }

    if rewrites.is_empty() {
        return false;
    }
    let raw = func.raw_mut();
    for (bb, oi, u_val, new_path) in rewrites {
        if let OpKind::BorrowView { root, path, .. } = &mut raw.blocks[bb].plain_ops[oi].kind {
            *root = Root::Value(u_val);
            *path = new_path;
        }
    }
    true
}

/// Moves or rematerializes `PointerForm::Slot` pointer-offset ops (`BinaryOp::Offset` or
/// `Intrinsic("offset" | "arith_offset")`, plus up to 4 pure `Slot -> Slot` chain hops:
/// `Copy`, `Move`, same-pointee `Cast(PtrToPtr | Subtype | Transmute)`, or `[Proj::Deref]`
/// `BorrowView` / `RawView`) in two modes:
///
/// 1. **All-non-escaping (`escape_bbs.is_empty()`):** moves/rematerializes (`1..=6` uses, never
///    into a deeper loop) immediately adjacent to every `Deref` / `StoreThrough` / `[Proj::Deref,
///    ..]` view use (even across intra-block calls) so JS expression fusion folds `p.$b[p.$o + i]`
///    with zero `{ $b, $o }` object allocations.
/// 2. **Mixed hot read + cold escape (`!escape_bbs.is_empty()`, immutable chain):** when every
///    escaping use (`Call`, `Invoke`, `Aggregate`, `Return`, edge arg) is dominated by a strictly
///    deeper block `target_bb != def_bb` (clamped outside deeper loops), clones the offset chain
///    immediately before its (`1..=4`) hot non-escaping `Deref` / immutable `[Proj::Deref, ..]`
///    uses outside `dom(target_bb)`, leaving the original offset chain in `def_bb` so
///    [`sink_pure_ops_checked`] immediately sinks it past the guard/filter branch into `target_bb`.
#[expect(
    clippy::too_many_lines,
    reason = "audits single/multi-use and mixed hot-read/cold-escape Slot Offset chains and applies non-overlapping per-block splices"
)]
fn rematerialize_non_escaping_slot_offsets(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    interns: Option<&Interns>,
    cfg: &Cfg,
    loop_info: &crate::analysis::graph::LoopInfo,
    loop_members: &[BitSet<RBlockId>],
) -> bool {
    const MAX_OFFSET_REMAT_USES: usize = 6;
    const MAX_HOT_SPLIT_USES: usize = 4;
    const MAX_CHAIN_HOPS: usize = 4;

    let n_vals = func.values.len();
    let mut moved: BitSet<ValueId> = BitSet::with_capacity(n_vals);
    let mut mutated: BitSet<ValueId> = BitSet::with_capacity(n_vals);
    let mut plain_uses: IndexVec<ValueId, Vec<(RBlockId, usize)>> =
        IndexVec::from_elem(Vec::new(), n_vals);
    let mut non_plain_bbs: IndexVec<ValueId, Vec<RBlockId>> =
        IndexVec::from_elem(Vec::new(), n_vals);
    let mut used_in_unreach: BitSet<ValueId> = BitSet::with_capacity(n_vals);

    for (bb, block) in func.blocks.iter_enumerated() {
        let reachable = cfg.doms.is_reachable(bb);
        for (oi, op) in block.plain_ops.iter().enumerate() {
            if let Some(m) = op.kind.moved() {
                if func.values.get(m).is_some() {
                    moved.insert(m);
                }
            }
            match &op.kind {
                OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                    if func.values.get(*base).is_some() {
                        mutated.insert(*base);
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(v),
                    mutable: true,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(v),
                    mutable: true,
                    ..
                } if func.values.get(*v).is_some() => {
                    mutated.insert(*v);
                }
                _ => {}
            }
            op.kind.for_each_use(|v| {
                if func.values.get(v).is_none() {
                    return;
                }
                if !reachable {
                    used_in_unreach.insert(v);
                } else {
                    let list = &mut plain_uses[v];
                    if list.last().copied() != Some((bb, oi)) {
                        list.push((bb, oi));
                    }
                }
            });
        }
        if let Some(inv) = block.invoke_op() {
            if let Some(m) = inv.kind.moved() {
                if func.values.get(m).is_some() {
                    moved.insert(m);
                }
            }
            inv.kind.for_each_use(|v| {
                if func.values.get(v).is_none() {
                    return;
                }
                if !reachable {
                    used_in_unreach.insert(v);
                } else if non_plain_bbs[v].last().copied() != Some(bb) {
                    non_plain_bbs[v].push(bb);
                }
            });
        }
        block.term.for_each_use(|v| {
            if func.values.get(v).is_none() {
                return;
            }
            if !reachable {
                used_in_unreach.insert(v);
            } else if non_plain_bbs[v].last().copied() != Some(bb) {
                non_plain_bbs[v].push(bb);
            }
        });
    }

    #[derive(Clone, Copy)]
    enum SlotHopKind {
        Copy,
        Cast {
            kind: CastKind,
            from: TypeId,
            to: TypeId,
        },
        Reborrow {
            is_raw: bool,
            mutable: bool,
        },
    }

    #[derive(Clone, Copy)]
    struct SlotHopSpec {
        bb: RBlockId,
        oi: usize,
        orig_val: ValueId,
        ty: TypeId,
        origin: OriginId,
        kind: SlotHopKind,
    }

    struct RematOffsetEdit {
        use_oi: usize,
        old_ptr: ValueId,
        offset_kind: OpKind,
        offset_val_ty: TypeId,
        offset_origin: OriginId,
        hops: Vec<SlotHopSpec>,
        reuse_orig_ids: bool,
        orig_off_val: ValueId,
    }

    enum OffsetEdit {
        Remove(usize),
        RematBeforeUse(Box<RematOffsetEdit>),
    }
    impl OffsetEdit {
        fn oi(&self) -> usize {
            match self {
                Self::Remove(oi) => *oi,
                Self::RematBeforeUse(remat) => remat.use_oi,
            }
        }
    }

    let mut per_block_edits: BTreeMap<RBlockId, Vec<OffsetEdit>> = BTreeMap::new();
    let mut claimed_ops: BTreeSet<(RBlockId, usize)> = BTreeSet::new();

    for &def_bb in &cfg.doms.rpo {
        for (def_oi, op) in func.blocks[def_bb].plain_ops.iter().enumerate() {
            let Some(off_val) = op.result else {
                continue;
            };
            let Some((l, r)) = extract_ptr_offset_args(&op.kind, interns) else {
                continue;
            };
            if claimed_ops.contains(&(def_bb, def_oi))
                || used_in_unreach.contains(off_val)
                || moved.contains(l)
                || moved.contains(r)
                || mutated.contains(l)
                || mutated.contains(r)
            {
                continue;
            }
            let off_moved = moved.contains(off_val);
            let off_def = func.values[off_val];
            if off_def.carrier != Carrier::Baseline
                || peeled_desc(table, off_def.ty).and_then(|d| d.js.pointer_form())
                    != Some(PointerForm::Slot)
            {
                continue;
            }

            // Peel up to `MAX_CHAIN_HOPS` single-use `Slot -> Slot` pure hops (`Copy`, `Move`,
            // `Cast(PtrToPtr | Subtype | Transmute)`, `[Proj::Deref]` `BorrowView` / `RawView`),
            // ignoring no-op `Drop`s and dead 0-use `Copy`s along the chain. `Move` hops are only
            // permitted for Mode B (where fresh cloned chains use `Copy` and never delete the
            // original ops).
            let mut root_val = off_val;
            let mut hops: Vec<SlotHopSpec> = Vec::new();
            let mut chain_noop_drops: Vec<(RBlockId, usize)> = Vec::new();
            let mut chain_dead_copies: Vec<(RBlockId, usize)> = Vec::new();
            let mut any_mut_borrow = false;
            let mut any_hop_moved = off_moved;
            let is_dead_copy = |u_op: &Op, target: ValueId| -> bool {
                matches!(u_op.kind, OpKind::Copy(p) if p == target)
                    && u_op.result.is_some_and(|r| {
                        plain_uses[r].is_empty()
                            && non_plain_bbs[r].is_empty()
                            && !used_in_unreach.contains(r)
                    })
            };
            while hops.len() < MAX_CHAIN_HOPS {
                if !non_plain_bbs[root_val].is_empty() {
                    break;
                }
                let mut real_uses = Vec::new();
                let mut step_drops = Vec::new();
                let mut step_dead_copies = Vec::new();
                for &(u_bb, u_oi) in &plain_uses[root_val] {
                    let u_op = &func.blocks[u_bb].plain_ops[u_oi];
                    if matches!(
                        &u_op.kind,
                        OpKind::Drop {
                            root: Root::Value(p),
                            path,
                            glue: DropGlue::None,
                        } if *p == root_val && path.is_empty()
                    ) {
                        step_drops.push((u_bb, u_oi));
                    } else if is_dead_copy(u_op, root_val) {
                        step_dead_copies.push((u_bb, u_oi));
                    } else {
                        real_uses.push((u_bb, u_oi));
                    }
                }
                let [(h_bb, h_oi)] = real_uses.as_slice() else {
                    break;
                };
                if claimed_ops.contains(&(*h_bb, *h_oi)) {
                    break;
                }
                let h_op = &func.blocks[*h_bb].plain_ops[*h_oi];
                let Some(h_val) = h_op.result else {
                    break;
                };
                let h_def = func.values[h_val];
                if used_in_unreach.contains(h_val)
                    || h_def.carrier != Carrier::Baseline
                    || peeled_desc(table, h_def.ty).and_then(|d| d.js.pointer_form())
                        != Some(PointerForm::Slot)
                {
                    break;
                }
                let hop_kind = match &h_op.kind {
                    OpKind::Copy(p) if *p == root_val => SlotHopKind::Copy,
                    OpKind::Move(p) if *p == root_val => {
                        any_hop_moved = true;
                        SlotHopKind::Copy
                    }
                    OpKind::Cast {
                        kind: kind @ (CastKind::PtrToPtr | CastKind::Subtype),
                        v: p,
                        from,
                        to,
                    } if *p == root_val
                        && table.pointee(*from).is_some()
                        && table.pointee(*from) == table.pointee(*to) =>
                    {
                        if matches!(
                            peeled_desc(table, *to).map(|d| &d.kind),
                            Some(TypeKind::Reference { mutable: true, .. })
                        ) {
                            any_mut_borrow = true;
                        }
                        SlotHopKind::Cast {
                            kind: *kind,
                            from: *from,
                            to: *to,
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: p,
                        from,
                        to,
                    } if *p == root_val => {
                        let Some(to_is_mut_ref) = is_pure_slot_ptr_transmute(table, *from, *to)
                        else {
                            break;
                        };
                        if to_is_mut_ref {
                            any_mut_borrow = true;
                        }
                        SlotHopKind::Cast {
                            kind: CastKind::Transmute,
                            from: *from,
                            to: *to,
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(p),
                        path,
                        mutable,
                    } if *p == root_val && matches!(path.as_slice(), [Proj::Deref]) => {
                        if *mutable {
                            any_mut_borrow = true;
                        }
                        SlotHopKind::Reborrow {
                            is_raw: false,
                            mutable: *mutable,
                        }
                    }
                    OpKind::RawView {
                        root: Root::Value(p),
                        path,
                        mutable,
                    } if *p == root_val && matches!(path.as_slice(), [Proj::Deref]) => {
                        if *mutable {
                            any_mut_borrow = true;
                        }
                        SlotHopKind::Reborrow {
                            is_raw: true,
                            mutable: *mutable,
                        }
                    }
                    _ => break,
                };
                if hops.iter().any(|h| h.bb == *h_bb && h.oi == *h_oi) {
                    break;
                }
                chain_noop_drops.extend(step_drops);
                chain_dead_copies.extend(step_dead_copies);
                hops.push(SlotHopSpec {
                    bb: *h_bb,
                    oi: *h_oi,
                    orig_val: h_val,
                    ty: h_def.ty,
                    origin: h_op.origin,
                    kind: hop_kind,
                });
                root_val = h_val;
            }

            if used_in_unreach.contains(root_val) {
                continue;
            }

            let mut non_esc_uses: Vec<(RBlockId, usize, bool)> = Vec::new();
            let mut root_noop_drops: Vec<(RBlockId, usize)> = Vec::new();
            let mut root_dead_copies: Vec<(RBlockId, usize)> = Vec::new();
            let mut escape_bbs: Vec<RBlockId> = non_plain_bbs[root_val].clone();

            for &(u_bb, u_oi) in &plain_uses[root_val] {
                if claimed_ops.contains(&(u_bb, u_oi))
                    || (u_bb == def_bb && u_oi == def_oi)
                    || hops.iter().any(|h| h.bb == u_bb && h.oi == u_oi)
                {
                    if !escape_bbs.contains(&u_bb) {
                        escape_bbs.push(u_bb);
                    }
                    continue;
                }
                let u_op = &func.blocks[u_bb].plain_ops[u_oi];
                if is_dead_copy(u_op, root_val) {
                    root_dead_copies.push((u_bb, u_oi));
                    continue;
                }
                match &u_op.kind {
                    OpKind::Deref(p) if *p == root_val => {
                        non_esc_uses.push((u_bb, u_oi, true));
                    }
                    _ if table.pointee(func.values[root_val].ty).is_some_and(|pt| {
                        is_readonly_rc_or_native_rc_deref(func, table, u_op, root_val, pt)
                    }) =>
                    {
                        non_esc_uses.push((u_bb, u_oi, true));
                    }
                    OpKind::StoreThrough { ptr, v } if *ptr == root_val && *v != root_val => {
                        non_esc_uses.push((u_bb, u_oi, false));
                    }
                    OpKind::BorrowView {
                        root: Root::Value(p),
                        path,
                        mutable,
                    }
                    | OpKind::RawView {
                        root: Root::Value(p),
                        path,
                        mutable,
                    } if *p == root_val
                        && matches!(path.first(), Some(Proj::Deref))
                        && !path
                            .iter()
                            .any(|proj| matches!(proj, Proj::Index(idx) if *idx == root_val)) =>
                    {
                        non_esc_uses.push((u_bb, u_oi, !*mutable));
                    }
                    OpKind::Drop {
                        root: Root::Value(p),
                        path,
                        glue: DropGlue::None,
                    } if *p == root_val && path.is_empty() => {
                        root_noop_drops.push((u_bb, u_oi));
                    }
                    _ => {
                        if !escape_bbs.contains(&u_bb) {
                            escape_bbs.push(u_bb);
                        }
                    }
                }
            }

            if non_esc_uses.is_empty()
                && chain_dead_copies.is_empty()
                && root_dead_copies.is_empty()
            {
                continue;
            }

            if escape_bbs.is_empty() {
                if non_esc_uses.is_empty() {
                    continue;
                }
                // Mode A: all uses are non-escaping; move/rematerialize adjacent to every use.
                if any_hop_moved
                    || moved.contains(root_val)
                    || non_esc_uses.len() > MAX_OFFSET_REMAT_USES
                {
                    continue;
                }
                if non_esc_uses.len() == 1
                    && chain_noop_drops.is_empty()
                    && root_noop_drops.is_empty()
                    && chain_dead_copies.is_empty()
                    && root_dead_copies.is_empty()
                {
                    let (u_bb, u_oi, _) = non_esc_uses[0];
                    let mut prev_bb = def_bb;
                    let mut prev_oi = def_oi;
                    let mut consecutive = true;
                    for hop in &hops {
                        if hop.bb != prev_bb || hop.oi != prev_oi + 1 {
                            consecutive = false;
                            break;
                        }
                        prev_bb = hop.bb;
                        prev_oi = hop.oi;
                    }
                    if consecutive && u_bb == prev_bb && u_oi == prev_oi + 1 {
                        continue;
                    }
                }
                let loops_ok = non_esc_uses.iter().all(|&(u_bb, _, _)| {
                    loop_members
                        .iter()
                        .all(|m| !m.contains(u_bb) || m.contains(def_bb))
                });
                if !loops_ok {
                    continue;
                }
                let mut local_claim: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
                let mut clash = !local_claim.insert((def_bb, def_oi));
                for hop in &hops {
                    if claimed_ops.contains(&(hop.bb, hop.oi))
                        || !local_claim.insert((hop.bb, hop.oi))
                    {
                        clash = true;
                        break;
                    }
                }
                for &(dr_bb, dr_oi) in chain_noop_drops
                    .iter()
                    .chain(root_noop_drops.iter())
                    .chain(chain_dead_copies.iter())
                    .chain(root_dead_copies.iter())
                {
                    if claimed_ops.contains(&(dr_bb, dr_oi)) || !local_claim.insert((dr_bb, dr_oi))
                    {
                        clash = true;
                        break;
                    }
                }
                for &(u_bb, u_oi, _) in &non_esc_uses {
                    if claimed_ops.contains(&(u_bb, u_oi)) || !local_claim.insert((u_bb, u_oi)) {
                        clash = true;
                        break;
                    }
                }
                if clash {
                    continue;
                }

                claimed_ops.extend(local_claim);
                per_block_edits
                    .entry(def_bb)
                    .or_default()
                    .push(OffsetEdit::Remove(def_oi));
                for hop in &hops {
                    per_block_edits
                        .entry(hop.bb)
                        .or_default()
                        .push(OffsetEdit::Remove(hop.oi));
                }
                for (dr_bb, dr_oi) in chain_noop_drops
                    .into_iter()
                    .chain(root_noop_drops)
                    .chain(chain_dead_copies)
                    .chain(root_dead_copies)
                {
                    per_block_edits
                        .entry(dr_bb)
                        .or_default()
                        .push(OffsetEdit::Remove(dr_oi));
                }
                for (use_idx, &(u_bb, u_oi, _)) in non_esc_uses.iter().enumerate() {
                    per_block_edits
                        .entry(u_bb)
                        .or_default()
                        .push(OffsetEdit::RematBeforeUse(Box::new(RematOffsetEdit {
                            use_oi: u_oi,
                            old_ptr: root_val,
                            offset_kind: op.kind.clone(),
                            offset_val_ty: off_def.ty,
                            offset_origin: op.origin,
                            hops: hops.clone(),
                            reuse_orig_ids: use_idx == 0,
                            orig_off_val: off_val,
                        })));
                }
            } else {
                // Mode B: mixed hot non-escaping read + cold escaping/mutating use; clone fresh
                // offset chains before hot reads outside `dom(target_bb)` and remove dead 0-use
                // copies so `sink_pure_ops_checked` can sink the original offset chain past
                // guards into `target_bb`. For mutable chains, ONLY strictly read-only
                // `OpKind::Deref(root_val)` uses may lie outside `dom(target_bb)`.
                let is_mut_chain = any_mut_borrow
                    || table
                        .ptr_info(func.values[root_val].ty)
                        .is_some_and(|(_, is_mut, _)| is_mut);
                let mut_chain_ok = !is_mut_chain
                    || table.pointee(func.values[root_val].ty).is_some_and(|pt| {
                        !table.is_indirect(pt)
                            && !table.crosses_transparent_union(pt)
                            && !matches!(
                                peeled_desc(table, pt).map(|d| &d.kind),
                                Some(
                                    TypeKind::Str
                                        | TypeKind::Adt {
                                            kind: AdtKind::Union { .. },
                                            ..
                                        }
                                )
                            )
                    });
                let root_bb = hops.last().map_or(def_bb, |h| h.bb);
                let same_loops = |b: RBlockId| {
                    loop_members
                        .iter()
                        .all(|m| m.contains(b) == m.contains(def_bb))
                };
                if !(mut_chain_ok
                    && cfg.doms.dominates(def_bb, root_bb)
                    && same_loops(root_bb)
                    && hops.iter().all(|h| {
                        cfg.doms.dominates(def_bb, h.bb)
                            && cfg.doms.dominates(h.bb, root_bb)
                            && same_loops(h.bb)
                    }))
                {
                    continue;
                }
                let mut anchor_bbs: Vec<RBlockId> = escape_bbs;
                for &(u_bb, u_oi, is_ro_hot) in &non_esc_uses {
                    let allowed_hot = if is_mut_chain {
                        matches!(
                            func.blocks[u_bb].plain_ops[u_oi].kind,
                            OpKind::Deref(p) if p == root_val
                        )
                    } else {
                        is_ro_hot
                    };
                    if !allowed_hot && !anchor_bbs.contains(&u_bb) {
                        anchor_bbs.push(u_bb);
                    }
                }
                let mut lca = anchor_bbs[0];
                let mut lca_ok = true;
                for &eb in &anchor_bbs[1..] {
                    match cfg.dom_lca(lca, eb) {
                        Some(next) => lca = next,
                        None => {
                            lca_ok = false;
                            break;
                        }
                    }
                }
                if !lca_ok {
                    continue;
                }
                let target_bb =
                    clamp_sink_target_outside_loops(cfg, loop_info, loop_members, root_bb, lca);
                if target_bb == root_bb || !cfg.doms.dominates(root_bb, target_bb) {
                    continue;
                }
                let hot_uses: Vec<(RBlockId, usize)> = non_esc_uses
                    .iter()
                    .filter_map(|&(u_bb, u_oi, is_ro_hot)| {
                        let u_op = &func.blocks[u_bb].plain_ops[u_oi];
                        let is_hot_read = if is_mut_chain {
                            matches!(u_op.kind, OpKind::Deref(p) if p == root_val)
                        } else {
                            is_ro_hot
                        };
                        if !is_hot_read
                            || cfg.doms.dominates(target_bb, u_bb)
                            || !loop_members
                                .iter()
                                .all(|m| !m.contains(u_bb) || m.contains(def_bb))
                        {
                            return None;
                        }
                        // Skip a pure `BorrowView`/`RawView` whose uses are all already inside
                        // `dom(target_bb)` — let `sink_pure_ops_checked` sink it with `root_val`
                        // instead of duplicating an offset chain in `def_bb`.
                        if !is_mut_chain
                            && matches!(
                                u_op.kind,
                                OpKind::BorrowView { mutable: false, .. }
                                    | OpKind::RawView { mutable: false, .. }
                            )
                        {
                            if let Some(bv_res) = u_op.result {
                                let has_any = !plain_uses[bv_res].is_empty()
                                    || !non_plain_bbs[bv_res].is_empty();
                                let all_in_target = has_any
                                    && !used_in_unreach.contains(bv_res)
                                    && plain_uses[bv_res]
                                        .iter()
                                        .all(|&(b, _)| cfg.doms.dominates(target_bb, b))
                                    && non_plain_bbs[bv_res]
                                        .iter()
                                        .all(|&b| cfg.doms.dominates(target_bb, b));
                                if all_in_target {
                                    return None;
                                }
                            }
                        }
                        Some((u_bb, u_oi))
                    })
                    .collect();
                let outside_noop_drops: Vec<(RBlockId, usize)> = chain_noop_drops
                    .into_iter()
                    .chain(root_noop_drops)
                    .filter(|&(bb, _)| !cfg.doms.dominates(target_bb, bb))
                    .collect();
                if (hot_uses.is_empty()
                    && chain_dead_copies.is_empty()
                    && root_dead_copies.is_empty()
                    && outside_noop_drops.is_empty())
                    || hot_uses.len() > MAX_HOT_SPLIT_USES
                {
                    continue;
                }
                let mut local_claim: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
                let mut clash = !local_claim.insert((def_bb, def_oi));
                for hop in &hops {
                    if claimed_ops.contains(&(hop.bb, hop.oi))
                        || !local_claim.insert((hop.bb, hop.oi))
                    {
                        clash = true;
                        break;
                    }
                }
                for &(dc_bb, dc_oi) in chain_dead_copies
                    .iter()
                    .chain(root_dead_copies.iter())
                    .chain(outside_noop_drops.iter())
                {
                    if claimed_ops.contains(&(dc_bb, dc_oi)) || !local_claim.insert((dc_bb, dc_oi))
                    {
                        clash = true;
                        break;
                    }
                }
                for &(u_bb, u_oi) in &hot_uses {
                    if claimed_ops.contains(&(u_bb, u_oi)) || !local_claim.insert((u_bb, u_oi)) {
                        clash = true;
                        break;
                    }
                }
                if clash {
                    continue;
                }

                claimed_ops.extend(local_claim);
                for (dc_bb, dc_oi) in chain_dead_copies
                    .into_iter()
                    .chain(root_dead_copies)
                    .chain(outside_noop_drops)
                {
                    per_block_edits
                        .entry(dc_bb)
                        .or_default()
                        .push(OffsetEdit::Remove(dc_oi));
                }
                for (u_bb, u_oi) in hot_uses {
                    per_block_edits
                        .entry(u_bb)
                        .or_default()
                        .push(OffsetEdit::RematBeforeUse(Box::new(RematOffsetEdit {
                            use_oi: u_oi,
                            old_ptr: root_val,
                            offset_kind: op.kind.clone(),
                            offset_val_ty: off_def.ty,
                            offset_origin: op.origin,
                            hops: hops.clone(),
                            reuse_orig_ids: false,
                            orig_off_val: off_val,
                        })));
                }
            }
        }
    }

    if per_block_edits.is_empty() {
        return false;
    }

    let mut removed_val = false;
    let raw = func.raw_mut();
    for (bb, mut edits) in per_block_edits {
        edits.sort_by_key(|e| std::cmp::Reverse(e.oi()));
        for edit in edits {
            match edit {
                OffsetEdit::Remove(oi) => {
                    if raw.blocks[bb].plain_ops.remove(oi).result.is_some() {
                        removed_val = true;
                    }
                }
                OffsetEdit::RematBeforeUse(remat) => {
                    let RematOffsetEdit {
                        use_oi,
                        old_ptr,
                        offset_kind,
                        offset_val_ty,
                        offset_origin,
                        hops,
                        reuse_orig_ids,
                        orig_off_val,
                    } = *remat;
                    let fresh_off = if reuse_orig_ids {
                        orig_off_val
                    } else {
                        raw.push_value(offset_val_ty, Carrier::Baseline, offset_origin)
                    };
                    let mut prefix = Vec::with_capacity(1 + hops.len());
                    prefix.push(Op {
                        result: Some(fresh_off),
                        origin: offset_origin,
                        kind: offset_kind,
                    });
                    let mut cur_ptr = fresh_off;
                    for hop in hops {
                        let next_val = if reuse_orig_ids {
                            hop.orig_val
                        } else {
                            raw.push_value(hop.ty, Carrier::Baseline, hop.origin)
                        };
                        let kind = match hop.kind {
                            SlotHopKind::Copy => OpKind::Copy(cur_ptr),
                            SlotHopKind::Cast { kind, from, to } => OpKind::Cast {
                                kind,
                                v: cur_ptr,
                                from,
                                to,
                            },
                            SlotHopKind::Reborrow { is_raw, mutable } => {
                                if is_raw {
                                    OpKind::RawView {
                                        root: Root::Value(cur_ptr),
                                        path: vec![Proj::Deref],
                                        mutable,
                                    }
                                } else {
                                    OpKind::BorrowView {
                                        root: Root::Value(cur_ptr),
                                        path: vec![Proj::Deref],
                                        mutable,
                                    }
                                }
                            }
                        };
                        prefix.push(Op {
                            result: Some(next_val),
                            origin: hop.origin,
                            kind,
                        });
                        cur_ptr = next_val;
                    }
                    let use_kind = &mut raw.blocks[bb].plain_ops[use_oi].kind;
                    if let Some(recv) = readonly_rc_deref_recv_mut(use_kind, old_ptr) {
                        *recv = cur_ptr;
                    } else {
                        match use_kind {
                            OpKind::Deref(p) if *p == old_ptr => *p = cur_ptr,
                            OpKind::StoreThrough { ptr, .. } if *ptr == old_ptr => {
                                *ptr = cur_ptr;
                            }
                            OpKind::BorrowView {
                                root: Root::Value(p),
                                ..
                            }
                            | OpKind::RawView {
                                root: Root::Value(p),
                                ..
                            } if *p == old_ptr => *p = cur_ptr,
                            _ => unreachable!("invariant: audited Offset use op kind changed"),
                        }
                    }
                    raw.blocks[bb].plain_ops.splice(use_oi..use_oi, prefix);
                }
            }
        }
    }
    if removed_val {
        crate::opt::dce::cleanup::compact_values(raw);
    }
    true
}

struct SinkingTriggers {
    pre_sinkable: Option<SinkCandidates>,
    flags: u8,
}

impl SinkingTriggers {
    const CELLS: u8 = 1 << 0;
    const CELL_ALLOCS: u8 = 1 << 1;
    const PTR_MERGE: u8 = 1 << 2;
    const REMAT: u8 = 1 << 3;
    const STRING_AS_STR_MERGE: u8 = 1 << 4;
    const SLOT_OFFSET: u8 = 1 << 5;
    const NULL_NICHE_OPT_REF_MERGE: u8 = 1 << 6;

    #[inline]
    const fn has(&self, flag: u8) -> bool {
        (self.flags & flag) != 0
    }

    fn detect(func: &Func, table: &TypeTable, interns: Option<&Interns>) -> Option<Self> {
        let pre_sinkable = find_cross_block_sinkable(func, table, interns);
        let mut flags = 0u8;
        if has_boxed_cell_sink_candidate(func, table) {
            flags |= Self::CELLS;
        }
        if has_cell_alloc_sink_candidate(func) {
            flags |= Self::CELL_ALLOCS;
        }
        if has_ptr_merge_deref_candidate(func, table) {
            flags |= Self::PTR_MERGE;
        }
        if has_null_niche_opt_ref_merge_candidate(func, table) {
            flags |= Self::NULL_NICHE_OPT_REF_MERGE;
        }
        if has_remat_view_candidate(func, table) {
            flags |= Self::REMAT;
        }
        if has_string_as_str_candidate(func, table) {
            flags |= Self::STRING_AS_STR_MERGE;
        }
        if has_slot_offset_candidate(func, table, interns) {
            flags |= Self::SLOT_OFFSET;
        }
        if pre_sinkable.is_none() && flags == 0 {
            return None;
        }
        Some(Self {
            pre_sinkable,
            flags,
        })
    }
}

/// Interns-aware standalone entry point for [`sink_pure_ops`].
pub(super) fn sink_pure_ops_standalone_with_interns(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    interns: Option<&Interns>,
) -> bool {
    let array_changed = super::array_sroa::run(func, table, interns);
    if array_changed {
        super::sweep_dead_cell_views(func, table);
    }
    let Some(triggers) = SinkingTriggers::detect(func, table, interns) else {
        return array_changed;
    };
    let cfg = Cfg::of(func);
    array_changed | run_sinking_suite(func, table, interns, &cfg, triggers)
}

/// Sinks pure, memory-independent ops, cold single-store boxed cells, cold `CellAlloc`s, and
/// non-escaping view derefs down the dominator tree to the LCA of their uses, clamped outside any
/// natural loop or cycle that does not contain the original defining block.
pub(super) fn sink_pure_ops(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    interns: Option<&Interns>,
    cfg: &Cfg,
) -> bool {
    let Some(triggers) = SinkingTriggers::detect(func, table, interns) else {
        return false;
    };
    run_sinking_suite(func, table, interns, cfg, triggers)
}

fn run_sinking_suite(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    interns: Option<&Interns>,
    cfg: &Cfg,
    triggers: SinkingTriggers,
) -> bool {
    let n_blocks = func.blocks.len();
    let loop_info = natural_loops(n_blocks, &cfg.doms);
    let loop_members: Vec<BitSet<RBlockId>> = loop_info
        .loops
        .values()
        .map(|blocks| {
            let mut set = BitSet::with_capacity(n_blocks);
            set.extend(blocks.iter().copied());
            set
        })
        .collect();

    let mut changed = false;
    if triggers.has(SinkingTriggers::CELLS) {
        changed |= sink_cold_single_store_cells(func, table, cfg, &loop_info, &loop_members);
    }
    if triggers.has(SinkingTriggers::CELL_ALLOCS) || changed {
        changed |= sink_cold_cell_allocs(func, cfg, &loop_info, &loop_members);
    }
    if triggers.has(SinkingTriggers::PTR_MERGE) {
        changed |= promote_deref_only_ptr_block_params(func, table, interns, cfg);
        changed |= forward_post_merge_direct_view_derefs(func, table, interns, cfg);
    }
    if triggers.has(SinkingTriggers::NULL_NICHE_OPT_REF_MERGE) || changed {
        changed |= promote_null_niche_opt_ref_from_elem_load(func, table, interns, cfg);
        changed |= promote_null_niche_opt_field_ref(func, table, interns, cfg);
    }
    if triggers.has(SinkingTriggers::STRING_AS_STR_MERGE) {
        changed |= promote_as_str_only_string_block_params(func, table, cfg);
        changed |= promote_as_str_only_string_cells(func, table, cfg);
    }
    if triggers.has(SinkingTriggers::REMAT) || changed {
        changed |=
            rematerialize_non_escaping_view_derefs(func, table, cfg, &loop_info, &loop_members);
    }
    let has_slot_offset = triggers.has(SinkingTriggers::SLOT_OFFSET);
    if has_slot_offset || changed {
        changed |= forward_dominated_slot_rc_derefs(func, table, cfg);
        changed |= rematerialize_non_escaping_slot_offsets(
            func,
            table,
            interns,
            cfg,
            &loop_info,
            &loop_members,
        );
    }
    let sinkable = if changed {
        find_cross_block_sinkable(func, table, interns)
    } else {
        triggers.pre_sinkable
    };
    let sunk = if let Some(candidates) = sinkable {
        sink_pure_ops_checked(func, cfg, &loop_info, &loop_members, &candidates)
    } else {
        false
    };
    changed |= sunk;
    if sunk && (has_slot_offset || changed) {
        let post_remat = rematerialize_non_escaping_slot_offsets(
            func,
            table,
            interns,
            cfg,
            &loop_info,
            &loop_members,
        );
        if post_remat {
            changed = true;
            if let Some(candidates_post) = find_cross_block_sinkable(func, table, interns) {
                let _ =
                    sink_pure_ops_checked(func, cfg, &loop_info, &loop_members, &candidates_post);
            }
        }
    }
    changed
}

/// Reusable scratch buffers for [`MemPathScratch::path_has_no_mem_write`].
#[derive(Default)]
struct MemPathScratch {
    visited: Vec<RBlockId>,
    work: VecDeque<RBlockId>,
}

impl MemPathScratch {
    /// Fail-closed upper bound on intermediate blocks scanned between `def_bb` and `target_bb`.
    const MAX_MID_BLOCKS: usize = 32;

    /// Returns `true` iff every reachable CFG path from `(def_bb, def_oi)` to the entry of
    /// `target_bb` (where `cfg.doms.dominates(def_bb, target_bb)` and `def_bb != target_bb`)
    /// executes zero operations with `OpEffects::may_mutate_memory()` and zero `RTerm::Invoke`
    /// terminators. Fails closed if more than [`Self::MAX_MID_BLOCKS`] intermediate blocks sit
    /// between `def_bb` and `target_bb` or if `target_bb` can reach itself without `def_bb`.
    fn path_has_no_mem_write(
        &mut self,
        func: &Func,
        cfg: &Cfg,
        def_bb: RBlockId,
        def_oi: usize,
        target_bb: RBlockId,
    ) -> bool {
        let def_block = &func.blocks[def_bb];
        if def_block.invoke_op().is_some() {
            return false;
        }
        if def_block
            .plain_ops
            .get(def_oi + 1..)
            .is_none_or(|tail| tail.iter().any(|op| op.kind.effects().may_mutate_memory()))
        {
            return false;
        }

        // Fast path: when `def_bb` is the sole reachable predecessor of `target_bb`, no
        // intermediate blocks exist between them.
        if cfg.reachable_preds(target_bb).all(|pred| pred == def_bb) {
            return true;
        }

        // Bounded backward BFS from `target_bb`'s reachable predecessors stopping at `def_bb`.
        // Because `def_bb` strictly dominates `target_bb`, every reachable ancestor encountered
        // before hitting `def_bb` lies strictly between `def_bb` and `target_bb`.
        self.visited.clear();
        self.work.clear();
        for pred in cfg.reachable_preds(target_bb) {
            if pred == def_bb {
                continue;
            }
            if pred == target_bb {
                return false;
            }
            if !self.visited.contains(&pred) {
                if self.visited.len() >= Self::MAX_MID_BLOCKS {
                    return false;
                }
                self.visited.push(pred);
                self.work.push_back(pred);
            }
        }
        while let Some(mid_bb) = self.work.pop_front() {
            let block = &func.blocks[mid_bb];
            if block.invoke_op().is_some() {
                return false;
            }
            if block
                .plain_ops
                .iter()
                .any(|op| op.kind.effects().may_mutate_memory())
            {
                return false;
            }
            for pred in cfg.reachable_preds(mid_bb) {
                if pred == def_bb {
                    continue;
                }
                if pred == target_bb {
                    return false;
                }
                if !self.visited.contains(&pred) {
                    if self.visited.len() >= Self::MAX_MID_BLOCKS {
                        return false;
                    }
                    self.visited.push(pred);
                    self.work.push_back(pred);
                }
            }
        }
        true
    }
}

fn sink_pure_ops_checked(
    func: &mut FuncMut<'_>,
    cfg: &Cfg,
    loop_info: &crate::analysis::graph::LoopInfo,
    loop_members: &[BitSet<RBlockId>],
    candidates: &SinkCandidates,
) -> bool {
    let is_sinkable = &candidates.sinkable;
    // Map each sinkable ValueId -> all blocks where it has a real use (excluding empty-path
    // plain-op `DropGlue::None`, which is a pure no-op and stripped if the value sinks past it).
    let n_vals = func.values.len();
    let mut use_bbs: IndexVec<ValueId, Vec<RBlockId>> = IndexVec::from_elem(Vec::new(), n_vals);
    let mut used_in_unreachable: BitSet<ValueId> = BitSet::with_capacity(n_vals);
    let mut has_noop_drop: BitSet<ValueId> = BitSet::with_capacity(n_vals);
    for (bb, block) in func.blocks.iter_enumerated() {
        let reachable = cfg.doms.is_reachable(bb);
        let mut record = |v: ValueId| {
            if !is_sinkable.contains(v) {
                return;
            }
            if !reachable {
                used_in_unreachable.insert(v);
                return;
            }
            let list = &mut use_bbs[v];
            if list.last().copied() != Some(bb) {
                list.push(bb);
            }
        };
        for op in &block.plain_ops {
            if let OpKind::Drop {
                root: Root::Value(v),
                path,
                glue: DropGlue::None,
            } = &op.kind
            {
                if path.is_empty() {
                    if is_sinkable.contains(*v) {
                        has_noop_drop.insert(*v);
                    }
                    continue;
                }
            }
            op.kind.for_each_use(&mut record);
        }
        if let Some(inv_op) = block.invoke_op() {
            inv_op.kind.for_each_use(&mut record);
        }
        block.term.for_each_use(&mut record);
    }

    let mut moved_any = false;
    let mut operands: Vec<ValueId> = Vec::new();
    let mut mem_scratch = MemPathScratch::default();
    // Traverse in reverse RPO and reverse op order so consumer chains sink before producers,
    // inserting sunk ops at index 0 of `target.plain_ops` to preserve SSA def-before-use order.
    for &def_bb in cfg.doms.rpo.iter().rev() {
        let mut op_idx = func.blocks[def_bb].plain_ops.len();
        while op_idx > 0 {
            op_idx -= 1;
            let op = &func.blocks[def_bb].plain_ops[op_idx];
            let Some(val) = op.result else {
                continue;
            };
            if !is_sinkable.contains(val) || used_in_unreachable.contains(val) {
                continue;
            }
            let uses = &use_bbs[val];
            if uses.is_empty() {
                continue;
            }
            let mut lca = uses[0];
            let mut ok = true;
            for &u_bb in &uses[1..] {
                match cfg.dom_lca(lca, u_bb) {
                    Some(next) => lca = next,
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok || lca == def_bb || !cfg.doms.dominates(def_bb, lca) {
                continue;
            }

            // Clamp `target` outside every natural loop that does not contain `def_bb`, and
            // never sink to a strictly deeper natural-loop nesting depth.
            let target = clamp_sink_target_outside_loops(cfg, loop_info, loop_members, def_bb, lca);
            if target == def_bb || !cfg.doms.dominates(def_bb, target) {
                continue;
            }
            // Allocating and memory-reading ops must never sink into an irreducible subcycle
            // relative to `def_bb`, and `MemRead` ops must never cross intervening memory writes.
            let is_mem_read = candidates.mem_read.contains(val);
            if (is_mem_read
                || matches!(
                    op.kind,
                    OpKind::Aggregate { .. }
                        | OpKind::Cast {
                            kind: CastKind::PointerCoercion | CastKind::DynUpcast { .. },
                            ..
                        }
                        | OpKind::Call { .. }
                        | OpKind::BorrowView { mutable: true, .. }
                        | OpKind::RawView { mutable: true, .. }
                        | OpKind::NativeVec(_)
                        | OpKind::SoaVec(_)
                ))
                && can_reenter_without(func, target, def_bb)
            {
                continue;
            }
            if is_mem_read && !mem_scratch.path_has_no_mem_write(func, cfg, def_bb, op_idx, target)
            {
                continue;
            }

            // Move the op from `def_bb` to the start of `target`, stripping any non-dominated
            // empty-path no-op `DropGlue::None` on `val` so SSA dominance stays exact.
            let op = func.plain_ops_mut(def_bb).remove(op_idx);
            if has_noop_drop.contains(val) {
                let raw = func.raw_mut();
                for (bb, block) in raw.blocks.iter_enumerated_mut() {
                    if cfg.doms.dominates(target, bb) {
                        continue;
                    }
                    if bb == def_bb {
                        let mut removed_before = 0usize;
                        let mut cur_idx = 0usize;
                        block.plain_ops.retain(|drop_op| {
                            let idx = cur_idx;
                            cur_idx += 1;
                            let drop_it = matches!(
                                &drop_op.kind,
                                OpKind::Drop {
                                    root: Root::Value(r),
                                    path,
                                    glue: DropGlue::None,
                                } if *r == val && path.is_empty()
                            );
                            if drop_it && idx < op_idx {
                                removed_before += 1;
                            }
                            !drop_it
                        });
                        op_idx -= removed_before;
                    } else {
                        block.plain_ops.retain(|drop_op| {
                            !matches!(
                                &drop_op.kind,
                                OpKind::Drop {
                                    root: Root::Value(r),
                                    path,
                                    glue: DropGlue::None,
                                } if *r == val && path.is_empty()
                            )
                        });
                    }
                }
            }
            // Update `use_bbs` for every sinkable operand of `op` so earlier producers in `def_bb`
            // (or dominating blocks) see the op's new home in `target` on this exact pass!
            operands.clear();
            op.kind.for_each_use(|u| {
                if is_sinkable.contains(u) {
                    operands.push(u);
                }
            });
            func.plain_ops_mut(target).insert(0, op);
            moved_any = true;

            for &u in &operands {
                // Recompute `use_bbs[u]` cleanly only for `def_bb` and `target`.
                let still_in_def = {
                    let mut found = false;
                    for def_op in &func.blocks[def_bb].plain_ops {
                        if matches!(
                            &def_op.kind,
                            OpKind::Drop {
                                root: Root::Value(r),
                                path,
                                glue: DropGlue::None,
                            } if *r == u && path.is_empty()
                        ) {
                            continue;
                        }
                        def_op.kind.for_each_use(|v| {
                            if v == u {
                                found = true;
                            }
                        });
                    }
                    if let Some(inv_op) = func.blocks[def_bb].invoke_op() {
                        inv_op.kind.for_each_use(|v| {
                            if v == u {
                                found = true;
                            }
                        });
                    }
                    func.blocks[def_bb].term.for_each_use(|v| {
                        if v == u {
                            found = true;
                        }
                    });
                    found
                };
                if let Some(list) = use_bbs.get_mut(u) {
                    if !still_in_def {
                        list.retain(|&b| b != def_bb);
                    }
                    if !list.contains(&target) {
                        list.push(target);
                    }
                }
            }
        }
    }

    moved_any
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use super::{fold_immutable_aggregate_fields, sink_pure_ops_standalone, Cfg, DefUseCache};
    use crate::jir::interns::Interns;
    use crate::jir::origin::{CallerLocation, OriginId};
    use crate::jir::repr::{
        BlockTarget, FuncBuilder, FuncMut, OpKind, Proj, RCallee, RTerm, Root, SwitchCase,
    };
    use crate::jir::semantic::{
        AbiSignature, BinaryOp, CallSemantic, CastKind, ConstTree, DefinitionId, ItemId, Signature,
        TypeId,
    };
    use crate::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, PointerForm,
        TypeDescriptor, TypeKind,
    };

    const O: OriginId = OriginId(0);
    const UNIT: TypeId = TypeId(0);
    const BOOL: TypeId = TypeId(1);
    const U8: TypeId = TypeId(2);
    const U16: TypeId = TypeId(3);
    const U32: TypeId = TypeId(4);
    const USIZE: TypeId = TypeId(5);
    const ARR_U8_4: TypeId = TypeId(6);
    const ARR_U8_2: TypeId = TypeId(7);
    const REF_ARR4: TypeId = TypeId(8);
    const REF_ARR2: TypeId = TypeId(9);
    const SLICE_U8: TypeId = TypeId(10);
    const REF_SLICE_U8: TypeId = TypeId(11);
    const PTR_CONST_U8: TypeId = TypeId(12);
    const PTR_MUT_U8: TypeId = TypeId(13);
    const MUT_REF_ARR4: TypeId = TypeId(14);

    fn item(n: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: n,
            },
            instantiation: 0,
        }
    }

    fn js_facts(peeled: TypeId) -> JsFacts {
        JsFacts::plain(peeled)
    }

    fn mk_world() -> Interns {
        let mut interns = Interns::new();
        interns.intern_type(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: js_facts(UNIT),
        });
        interns.intern_type(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: js_facts(BOOL),
        });
        let mk_int = |id: TypeId, signed: bool, width: IntWidth, bytes: u64| TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer { signed, width },
            layout: LayoutFacts::sized(bytes, NonZeroU64::new(bytes).unwrap()),
            js: JsFacts {
                shape: JsShape::Int(IntFacts { signed, width }),
                ..js_facts(id)
            },
        };
        interns.intern_type(mk_int(U8, false, IntWidth::W8, 1));
        interns.intern_type(mk_int(U16, false, IntWidth::W16, 2));
        interns.intern_type(mk_int(U32, false, IntWidth::W32, 4));
        interns.intern_type(mk_int(USIZE, false, IntWidth::W32, 4));

        let mk_arr = |id: TypeId, len: u64| TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Array {
                element: U8,
                length: len,
            },
            layout: LayoutFacts::sized(len, NonZeroU64::MIN),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::PositionalFields(mires_object::index_vec::IndexVec::from(
                    (0..len as u32)
                        .map(|i| FieldDescriptor {
                            key: FieldKey::Index(i),
                            ty: U8,
                            offset: u64::from(i),
                        })
                        .collect::<Vec<_>>(),
                )),
                ..js_facts(id)
            },
        };
        interns.intern_type(mk_arr(ARR_U8_4, 4));
        interns.intern_type(mk_arr(ARR_U8_2, 2));

        let mk_ref = |id: TypeId, pointee: TypeId, mutable: bool, form: PointerForm, bytes: u64| {
            TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference { pointee, mutable },
                layout: LayoutFacts::sized(bytes, NonZeroU64::new(4).unwrap()),
                js: JsFacts {
                    shape: JsShape::Pointer(form),
                    ..js_facts(id)
                },
            }
        };
        let mk_ptr = |id: TypeId, pointee: TypeId, mutable: bool, form: PointerForm, bytes: u64| {
            TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::RawPointer { pointee, mutable },
                layout: LayoutFacts::sized(bytes, NonZeroU64::new(4).unwrap()),
                js: JsFacts {
                    shape: JsShape::Pointer(form),
                    ..js_facts(id)
                },
            }
        };
        interns.intern_type(mk_ref(REF_ARR4, ARR_U8_4, false, PointerForm::Thin, 4));
        interns.intern_type(mk_ref(REF_ARR2, ARR_U8_2, false, PointerForm::Thin, 4));
        interns.intern_type(TypeDescriptor {
            id: SLICE_U8,
            name: None,
            kind: TypeKind::Slice(U8),
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::MIN),
            js: JsFacts {
                is_indirect: true,
                ..js_facts(SLICE_U8)
            },
        });
        interns.intern_type(mk_ref(
            REF_SLICE_U8,
            SLICE_U8,
            false,
            PointerForm::FatSlice,
            8,
        ));
        interns.intern_type(mk_ptr(PTR_CONST_U8, U8, false, PointerForm::Slot, 4));
        interns.intern_type(mk_ptr(PTR_MUT_U8, U8, true, PointerForm::Slot, 4));
        interns.intern_type(mk_ref(MUT_REF_ARR4, ARR_U8_4, true, PointerForm::Thin, 4));
        interns
    }

    #[test]
    fn sinks_scalar_byte_aggregate_and_immutable_view_across_reserve_branch() {
        let mut interns = mk_world();
        let grow_sym = interns.intern_str("grow");
        let copy_sym = interns.intern_str("copy_nonoverlapping");
        let sig = Signature {
            arguments: vec![PTR_MUT_U8, U32, BOOL],
            result: UNIT,
            abi: AbiSignature {
                parameters: 3,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(item(100), sig);
        let entry = FuncBuilder::ENTRY;
        let dst = b.param(PTR_MUT_U8, O);
        let n = b.param(U32, O);
        let has_cap = b.param(BOOL, O);
        let grow_bb = b.block();
        let copy_bb = b.block();

        let c24 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 24,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let c16 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 16,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let c8 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 8,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let s3 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Shr,
                l: n,
                r: c24,
                ty: U32,
            },
            U32,
            O,
        );
        let s2 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Shr,
                l: n,
                r: c16,
                ty: U32,
            },
            U32,
            O,
        );
        let s1 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Shr,
                l: n,
                r: c8,
                ty: U32,
            },
            U32,
            O,
        );
        let b0 = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: s3,
                from: U32,
                to: U8,
            },
            U8,
            O,
        );
        let b1 = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: s2,
                from: U32,
                to: U8,
            },
            U8,
            O,
        );
        let b2 = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: s1,
                from: U32,
                to: U8,
            },
            U8,
            O,
        );
        let b3 = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: n,
                from: U32,
                to: U8,
            },
            U8,
            O,
        );
        let arr = b.op(
            entry,
            OpKind::Aggregate {
                ty: ARR_U8_4,
                variant: 0,
                active_field: None,
                fields: vec![b0, b1, b2, b3],
            },
            ARR_U8_4,
            O,
        );
        let arr_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(arr),
                path: Vec::new(),
                mutable: false,
            },
            REF_ARR4,
            O,
        );
        let slice_ref = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: arr_ref,
                from: REF_ARR4,
                to: REF_SLICE_U8,
            },
            REF_SLICE_U8,
            O,
        );
        let src_ptr = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: slice_ref,
                from: REF_SLICE_U8,
                to: PTR_CONST_U8,
            },
            PTR_CONST_U8,
            O,
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: has_cap,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, grow_bb)],
                default: BlockTarget::bare(copy_bb),
            },
        );

        let _ = b.op(
            grow_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(101),
                    link_name: grow_sym,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            UNIT,
            O,
        );
        b.terminate(grow_bb, RTerm::Goto(BlockTarget::bare(copy_bb)));

        let cnt = b.op(
            copy_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 4,
                width: IntWidth::W32,
            }),
            USIZE,
            O,
        );
        b.effect(
            copy_bb,
            OpKind::Intrinsic {
                name: copy_sym,
                types: vec![U8],
                fallback: None,
                args: vec![src_ptr, dst, cnt],
                track_caller: CallerLocation::None,
            },
            O,
        );
        b.terminate(copy_bb, RTerm::Return(None));

        let mut func = b.finish();
        func.verify(&interns.types).expect("pre-sink verify");
        assert!(sink_pure_ops_standalone(&mut func, &interns.types));
        func.verify(&interns.types).expect("post-sink verify");

        // Aggregate + immutable BorrowView + casts + shift/trunc chain must all sink into copy_bb.
        assert!(
            !func.blocks[entry].plain_ops.iter().any(|op| matches!(
                op.kind,
                OpKind::Aggregate { .. } | OpKind::BorrowView { .. }
            )),
            "aggregate and immutable BorrowView must sink out of entry block"
        );
        assert!(
            func.blocks[copy_bb]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(arr)),
            "aggregate must land in post-merge copy_bb"
        );
        assert!(
            func.blocks[copy_bb]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(arr_ref)),
            "immutable BorrowView must land in post-merge copy_bb"
        );
    }

    #[test]
    fn sinks_scalar_int_to_byte_array_transmute_and_view_across_branch() {
        let mut interns = mk_world();
        let grow_sym = interns.intern_str("grow");
        let copy_sym = interns.intern_str("copy_nonoverlapping");
        let sig = Signature {
            arguments: vec![PTR_MUT_U8, U16, BOOL],
            result: UNIT,
            abi: AbiSignature {
                parameters: 3,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(item(102), sig);
        let entry = FuncBuilder::ENTRY;
        let dst = b.param(PTR_MUT_U8, O);
        let n = b.param(U16, O);
        let has_cap = b.param(BOOL, O);
        let grow_bb = b.block();
        let copy_bb = b.block();

        let arr = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: n,
                from: U16,
                to: ARR_U8_2,
            },
            ARR_U8_2,
            O,
        );
        let arr_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(arr),
                path: Vec::new(),
                mutable: false,
            },
            REF_ARR2,
            O,
        );
        let slice_ref = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: arr_ref,
                from: REF_ARR2,
                to: REF_SLICE_U8,
            },
            REF_SLICE_U8,
            O,
        );
        let src_ptr = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: slice_ref,
                from: REF_SLICE_U8,
                to: PTR_CONST_U8,
            },
            PTR_CONST_U8,
            O,
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: has_cap,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, grow_bb)],
                default: BlockTarget::bare(copy_bb),
            },
        );
        let _ = b.op(
            grow_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(103),
                    link_name: grow_sym,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            UNIT,
            O,
        );
        b.terminate(grow_bb, RTerm::Goto(BlockTarget::bare(copy_bb)));

        let cnt = b.op(
            copy_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W32,
            }),
            USIZE,
            O,
        );
        b.effect(
            copy_bb,
            OpKind::Intrinsic {
                name: copy_sym,
                types: vec![U8],
                fallback: None,
                args: vec![src_ptr, dst, cnt],
                track_caller: CallerLocation::None,
            },
            O,
        );
        b.terminate(copy_bb, RTerm::Return(None));

        let mut func = b.finish();
        func.verify(&interns.types).expect("pre-sink verify");
        assert!(sink_pure_ops_standalone(&mut func, &interns.types));
        func.verify(&interns.types).expect("post-sink verify");

        assert!(func.blocks[entry].plain_ops.is_empty());
        assert!(func.blocks[copy_bb]
            .plain_ops
            .iter()
            .any(|op| op.result == Some(arr)));
        assert!(func.blocks[copy_bb]
            .plain_ops
            .iter()
            .any(|op| op.result == Some(arr_ref)));
    }

    #[test]
    fn refuses_to_sink_mutated_byte_array_set_field() {
        let mut interns = mk_world();
        let copy_sym = interns.intern_str("copy_nonoverlapping");
        let grow_sym = interns.intern_str("grow");
        let sig = Signature {
            arguments: vec![PTR_MUT_U8, U8, BOOL],
            result: UNIT,
            abi: AbiSignature {
                parameters: 3,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(item(104), sig);
        let entry = FuncBuilder::ENTRY;
        let dst = b.param(PTR_MUT_U8, O);
        let x = b.param(U8, O);
        let cond = b.param(BOOL, O);
        let grow_bb = b.block();
        let copy_bb = b.block();

        let arr = b.op(
            entry,
            OpKind::Aggregate {
                ty: ARR_U8_4,
                variant: 0,
                active_field: None,
                fields: vec![x, x, x, x],
            },
            ARR_U8_4,
            O,
        );
        let arr_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(arr),
                path: Vec::new(),
                mutable: false,
            },
            REF_ARR4,
            O,
        );
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            }),
            U8,
            O,
        );
        b.effect(
            entry,
            OpKind::SetField {
                base: arr,
                variant: None,
                field: 0,
                v: zero,
            },
            O,
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, grow_bb)],
                default: BlockTarget::bare(copy_bb),
            },
        );
        let _ = b.op(
            grow_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(105),
                    link_name: grow_sym,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            UNIT,
            O,
        );
        b.terminate(grow_bb, RTerm::Goto(BlockTarget::bare(copy_bb)));

        let slice_ref = b.op(
            copy_bb,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: arr_ref,
                from: REF_ARR4,
                to: REF_SLICE_U8,
            },
            REF_SLICE_U8,
            O,
        );
        let src_ptr = b.op(
            copy_bb,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: slice_ref,
                from: REF_SLICE_U8,
                to: PTR_CONST_U8,
            },
            PTR_CONST_U8,
            O,
        );
        let cnt = b.op(
            copy_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 4,
                width: IntWidth::W32,
            }),
            USIZE,
            O,
        );
        b.effect(
            copy_bb,
            OpKind::Intrinsic {
                name: copy_sym,
                types: vec![U8],
                fallback: None,
                args: vec![src_ptr, dst, cnt],
                track_caller: CallerLocation::None,
            },
            O,
        );
        b.terminate(copy_bb, RTerm::Return(None));

        let mut func = b.finish();
        func.verify(&interns.types).expect("pre-mut verify");
        assert!(!sink_pure_ops_standalone(&mut func, &interns.types));
        func.verify(&interns.types).expect("post-mut verify");
        assert!(func.blocks[entry]
            .plain_ops
            .iter()
            .any(|op| op.result == Some(arr)));
        assert!(func.blocks[entry]
            .plain_ops
            .iter()
            .any(|op| op.result == Some(arr_ref)));
    }

    #[test]
    fn refuses_to_sink_mutably_borrowed_byte_array() {
        let mut interns = mk_world();
        let consume_sym = interns.intern_str("consume");
        let sig = Signature {
            arguments: vec![U8, BOOL],
            result: UNIT,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(item(106), sig);
        let entry = FuncBuilder::ENTRY;
        let x = b.param(U8, O);
        let cond = b.param(BOOL, O);
        let bb1 = b.block();
        let bb2 = b.block();

        let arr = b.op(
            entry,
            OpKind::Aggregate {
                ty: ARR_U8_4,
                variant: 0,
                active_field: None,
                fields: vec![x, x, x, x],
            },
            ARR_U8_4,
            O,
        );
        let mut_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(arr),
                path: Vec::new(),
                mutable: true,
            },
            MUT_REF_ARR4,
            O,
        );
        let imm_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(arr),
                path: Vec::new(),
                mutable: false,
            },
            REF_ARR4,
            O,
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, bb1)],
                default: BlockTarget::bare(bb2),
            },
        );
        let _ = b.op(
            bb1,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(107),
                    link_name: consume_sym,
                },
                args: vec![mut_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            UNIT,
            O,
        );
        b.terminate(bb1, RTerm::Goto(BlockTarget::bare(bb2)));
        let _ = b.op(
            bb2,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(108),
                    link_name: consume_sym,
                },
                args: vec![imm_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            UNIT,
            O,
        );
        b.terminate(bb2, RTerm::Return(None));

        let mut func = b.finish();
        func.verify(&interns.types).expect("pre-mutref verify");
        assert!(!sink_pure_ops_standalone(&mut func, &interns.types));
        func.verify(&interns.types).expect("post-mutref verify");
        assert!(func.blocks[entry]
            .plain_ops
            .iter()
            .any(|op| op.result == Some(imm_ref)));
    }

    #[test]
    fn refuses_to_sink_borrow_view_past_move_of_array() {
        let mut interns = mk_world();
        let consume_sym = interns.intern_str("consume");
        let sig = Signature {
            arguments: vec![U8, BOOL],
            result: ARR_U8_4,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(item(109), sig);
        let entry = FuncBuilder::ENTRY;
        let x = b.param(U8, O);
        let cond = b.param(BOOL, O);
        let bb1 = b.block();
        let bb2 = b.block();

        let arr = b.op(
            entry,
            OpKind::Aggregate {
                ty: ARR_U8_4,
                variant: 0,
                active_field: None,
                fields: vec![x, x, x, x],
            },
            ARR_U8_4,
            O,
        );
        let imm_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(arr),
                path: Vec::new(),
                mutable: false,
            },
            REF_ARR4,
            O,
        );
        let moved_arr = b.op(entry, OpKind::Move(arr), ARR_U8_4, O);
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, bb1)],
                default: BlockTarget::bare(bb2),
            },
        );
        b.terminate(bb1, RTerm::Goto(BlockTarget::bare(bb2)));
        let _ = b.op(
            bb2,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(110),
                    link_name: consume_sym,
                },
                args: vec![imm_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            UNIT,
            O,
        );
        b.terminate(bb2, RTerm::Return(Some(moved_arr)));

        let mut func = b.finish();
        func.verify(&interns.types).expect("pre-move verify");
        assert!(!sink_pure_ops_standalone(&mut func, &interns.types));
        func.verify(&interns.types).expect("post-move verify");
        assert!(func.blocks[entry]
            .plain_ops
            .iter()
            .any(|op| op.result == Some(imm_ref)));
    }

    #[test]
    fn refuses_to_sink_byte_array_into_deeper_loop() {
        let mut interns = mk_world();
        let consume_sym = interns.intern_str("consume");
        let sig = Signature {
            arguments: vec![U8, BOOL],
            result: UNIT,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(item(111), sig);
        let entry = FuncBuilder::ENTRY;
        let x = b.param(U8, O);
        let cond = b.param(BOOL, O);
        let loop_hdr = b.block();
        let exit_bb = b.block();

        let arr = b.op(
            entry,
            OpKind::Aggregate {
                ty: ARR_U8_4,
                variant: 0,
                active_field: None,
                fields: vec![x, x, x, x],
            },
            ARR_U8_4,
            O,
        );
        let imm_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(arr),
                path: Vec::new(),
                mutable: false,
            },
            REF_ARR4,
            O,
        );
        b.terminate(entry, RTerm::Goto(BlockTarget::bare(loop_hdr)));

        let _ = b.op(
            loop_hdr,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(112),
                    link_name: consume_sym,
                },
                args: vec![imm_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            UNIT,
            O,
        );
        b.terminate(
            loop_hdr,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit_bb)],
                default: BlockTarget::bare(loop_hdr),
            },
        );
        b.terminate(exit_bb, RTerm::Return(None));

        let mut func = b.finish();
        func.verify(&interns.types).expect("pre-loop verify");
        assert!(!sink_pure_ops_standalone(&mut func, &interns.types));
        func.verify(&interns.types).expect("post-loop verify");
        assert!(func.blocks[entry]
            .plain_ops
            .iter()
            .any(|op| op.result == Some(arr)));
    }

    #[test]
    fn fold_immutable_aggregate_fields_preserves_move_invariants() {
        let mut interns = mk_world();
        let consume_sym = interns.intern_str("consume");
        let tuple_ty = TypeId(200);
        interns.intern_type(TypeDescriptor {
            id: tuple_ty,
            name: None,
            kind: TypeKind::Tuple(vec![BOOL, ARR_U8_2]),
            layout: LayoutFacts::sized(3, NonZeroU64::MIN),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::PositionalFields(mires_object::index_vec::IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: BOOL,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: ARR_U8_2,
                        offset: 1,
                    },
                ])),
                ..js_facts(tuple_ty)
            },
        });

        // Case 1 (exact `sqlparser` `-Zmir-opt-level=0` pattern):
        // `f1 = Field(agg, 1)` is consumed by `Move(f1)` in `move_bb`, while `merge_bb` reads a
        // sibling `f2 = Field(agg, 1)`. Forwarding `f1 -> val` and `f2 -> val` would turn
        // `Move(f1)` into `Move(val)` followed by a use of `val` in `merge_bb` (`UseAfterMove`).
        let sig = Signature {
            arguments: vec![BOOL, ARR_U8_2],
            result: U8,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(item(113), sig.clone());
        let entry = FuncBuilder::ENTRY;
        let cond = b.param(BOOL, O);
        let val = b.param(ARR_U8_2, O);
        let move_bb = b.block();
        let merge_bb = b.block();

        let agg = b.op(
            entry,
            OpKind::Aggregate {
                ty: tuple_ty,
                variant: 0,
                active_field: None,
                fields: vec![cond, val],
            },
            tuple_ty,
            O,
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, move_bb)],
                default: BlockTarget::bare(merge_bb),
            },
        );
        let f1 = b.op(
            move_bb,
            OpKind::Field {
                base: agg,
                variant: None,
                field: 1,
            },
            ARR_U8_2,
            O,
        );
        let moved_f1 = b.op(move_bb, OpKind::Move(f1), ARR_U8_2, O);
        let _ = b.op(
            move_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(114),
                    link_name: consume_sym,
                },
                args: vec![moved_f1],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            UNIT,
            O,
        );
        b.terminate(move_bb, RTerm::Goto(BlockTarget::bare(merge_bb)));

        let f2 = b.op(
            merge_bb,
            OpKind::Field {
                base: agg,
                variant: None,
                field: 1,
            },
            ARR_U8_2,
            O,
        );
        let elem = b.op(
            merge_bb,
            OpKind::Field {
                base: f2,
                variant: None,
                field: 0,
            },
            U8,
            O,
        );
        b.terminate(merge_bb, RTerm::Return(Some(elem)));

        let mut func = b.finish();
        func.verify(&interns.types).expect("case1 pre verify");
        let cfg = Cfg::of(&func);
        let mut du_cache = DefUseCache::new();
        let _ = FuncMut::track(&mut func, |fm| {
            fold_immutable_aggregate_fields(fm, &interns.types, &cfg, &mut du_cache)
        });
        func.verify(&interns.types).expect("case1 post verify");
        assert!(
            func.blocks[move_bb]
                .plain_ops
                .iter()
                .any(|op| op.kind == OpKind::Move(f1)),
            "must not rewrite Move(f1) into Move(val)"
        );

        // Case 2 (adjacent form): `val` itself is moved in `move_bb`, so `f2 = Field(agg, 1)` in
        // `merge_bb` must not forward to the already-moved `val`.
        let mut b2 = FuncBuilder::new(item(115), sig);
        let entry2 = FuncBuilder::ENTRY;
        let cond2 = b2.param(BOOL, O);
        let val2 = b2.param(ARR_U8_2, O);
        let move_bb2 = b2.block();
        let merge_bb2 = b2.block();

        let agg2 = b2.op(
            entry2,
            OpKind::Aggregate {
                ty: tuple_ty,
                variant: 0,
                active_field: None,
                fields: vec![cond2, val2],
            },
            tuple_ty,
            O,
        );
        b2.terminate(
            entry2,
            RTerm::Switch {
                scrut: cond2,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, move_bb2)],
                default: BlockTarget::bare(merge_bb2),
            },
        );
        let moved_val2 = b2.op(move_bb2, OpKind::Move(val2), ARR_U8_2, O);
        let _ = b2.op(
            move_bb2,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(116),
                    link_name: consume_sym,
                },
                args: vec![moved_val2],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            UNIT,
            O,
        );
        b2.terminate(move_bb2, RTerm::Goto(BlockTarget::bare(merge_bb2)));

        let f2_b = b2.op(
            merge_bb2,
            OpKind::Field {
                base: agg2,
                variant: None,
                field: 1,
            },
            ARR_U8_2,
            O,
        );
        let elem2 = b2.op(
            merge_bb2,
            OpKind::Field {
                base: f2_b,
                variant: None,
                field: 0,
            },
            U8,
            O,
        );
        b2.terminate(merge_bb2, RTerm::Return(Some(elem2)));

        let mut func2 = b2.finish();
        func2.verify(&interns.types).expect("case2 pre verify");
        let cfg2 = Cfg::of(&func2);
        let mut du_cache2 = DefUseCache::new();
        assert!(
            !FuncMut::track(&mut func2, |fm| {
                fold_immutable_aggregate_fields(fm, &interns.types, &cfg2, &mut du_cache2)
            })
            .0
        );
        func2.verify(&interns.types).expect("case2 post verify");
    }

    #[test]
    fn forward_and_sink_aggregate_raw_ptr_slice_views() {
        use super::{forward_slice_views_with_interns, sink_pure_ops_standalone_with_interns};
        let mut interns = mk_world();
        let s_agg = interns.intern_str("aggregate_raw_ptr");
        let s_off = interns.intern_str("offset");
        let s_sub = interns.intern_str("unchecked_sub");
        let s_read = interns.intern_str("read_via_copy");
        let cold_fn = interns.intern_str("cold_use");

        const RAW_SLICE_U8: TypeId = TypeId(210);
        const REF_U8: TypeId = TypeId(211);
        interns.intern_type(TypeDescriptor {
            id: RAW_SLICE_U8,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: SLICE_U8,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..js_facts(RAW_SLICE_U8)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: REF_U8,
            name: None,
            kind: TypeKind::Reference {
                pointee: U8,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..js_facts(REF_U8)
            },
        });

        let sig = Signature {
            arguments: vec![REF_SLICE_U8, USIZE, BOOL],
            result: U8,
            abi: AbiSignature {
                parameters: 3,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(item(120), sig);
        let entry = FuncBuilder::ENTRY;
        let bytes = b.param(REF_SLICE_U8, O);
        let idx = b.param(USIZE, O);
        let take_cold = b.param(BOOL, O);
        let len = b.op(
            entry,
            OpKind::Unary {
                op: crate::jir::semantic::UnaryOp::PtrMetadata,
                v: bytes,
                ty: REF_SLICE_U8,
            },
            USIZE,
            O,
        );
        let base_ptr = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: bytes,
                from: REF_SLICE_U8,
                to: PTR_CONST_U8,
            },
            PTR_CONST_U8,
            O,
        );
        let off_ptr = b.op(
            entry,
            OpKind::Intrinsic {
                name: s_off,
                args: vec![base_ptr, idx],
                types: vec![PTR_CONST_U8],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            PTR_CONST_U8,
            O,
        );
        let rem = b.op(
            entry,
            OpKind::Intrinsic {
                name: s_sub,
                args: vec![len, idx],
                types: vec![USIZE],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            USIZE,
            O,
        );
        let rest_raw = b.op(
            entry,
            OpKind::Intrinsic {
                name: s_agg,
                args: vec![off_ptr, rem],
                types: vec![RAW_SLICE_U8],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            RAW_SLICE_U8,
            O,
        );
        let rest_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(rest_raw),
                path: vec![crate::jir::repr::Proj::Deref],
                mutable: false,
            },
            REF_SLICE_U8,
            O,
        );
        let rest_meta = b.op(
            entry,
            OpKind::Unary {
                op: crate::jir::semantic::UnaryOp::PtrMetadata,
                v: rest_ref,
                ty: REF_SLICE_U8,
            },
            USIZE,
            O,
        );
        let elem_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(rest_ref),
                path: vec![
                    crate::jir::repr::Proj::Deref,
                    crate::jir::repr::Proj::ConstantIndex {
                        offset: 0,
                        min_length: 1,
                        from_end: false,
                    },
                ],
                mutable: false,
            },
            REF_U8,
            O,
        );
        let byte = b.op(entry, OpKind::Deref(elem_ref), U8, O);
        let pinned_read = b.op(
            entry,
            OpKind::Intrinsic {
                name: s_read,
                args: vec![base_ptr],
                types: vec![U8],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            U8,
            O,
        );
        let cold_bb = b.block();
        let hot_bb = b.block();
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: take_cold,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, hot_bb)],
                default: BlockTarget::bare(cold_bb),
            },
        );
        let _ = b.op(
            cold_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(121),
                    link_name: cold_fn,
                },
                args: vec![rest_ref, rest_meta, pinned_read],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            UNIT,
            O,
        );
        b.terminate(cold_bb, RTerm::Return(Some(byte)));
        b.terminate(hot_bb, RTerm::Return(Some(byte)));

        let mut func = b.finish();
        func.verify(&interns.types).expect("pre verify");
        let cfg = Cfg::of(&func);
        assert!(forward_slice_views_with_interns(
            &mut func,
            &interns.types,
            Some(&interns),
            &cfg,
            false,
        ));
        // Rewrite 1 forwarded `rest_meta` -> `Copy(rem)`, Rewrite 2 forwarded `elem_ref` -> `bytes[idx]`.
        assert!(func.blocks[entry].plain_ops.iter().any(
            |op| op.result == Some(rest_meta) && matches!(op.kind, OpKind::Copy(v) if v == rem)
        ));
        assert!(func.blocks[entry].plain_ops.iter().any(|op| {
            op.result == Some(elem_ref)
                && matches!(
                    &op.kind,
                    OpKind::BorrowView {
                        root: Root::Value(r),
                        path,
                        mutable: false,
                    } if *r == bytes && path.as_slice() == [crate::jir::repr::Proj::Deref, crate::jir::repr::Proj::Index(idx)]
                )
        }));
        assert!(
            FuncMut::track(&mut func, |fm| {
                sink_pure_ops_standalone_with_interns(fm, &interns.types, Some(&interns))
            })
            .0
        );
        func.verify(&interns.types).expect("post verify");
        // `rest_raw` (`aggregate_raw_ptr`), `off_ptr` (`offset`), and `rem` (`unchecked_sub`)
        // all sank into `cold_bb`, while `read_via_copy` (`pinned_read`) remained in `entry`!
        assert!(func.blocks[cold_bb]
            .plain_ops
            .iter()
            .any(|op| op.result == Some(rest_raw)));
        assert!(func.blocks[cold_bb]
            .plain_ops
            .iter()
            .any(|op| op.result == Some(off_ptr)));
        assert!(func.blocks[cold_bb]
            .plain_ops
            .iter()
            .any(|op| op.result == Some(rem)));
        assert!(
            func.blocks[entry]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(pinned_read)),
            "impure read_via_copy intrinsic must never sink across branches"
        );
    }

    #[test]
    fn sinks_cold_single_store_cell_alloc_and_forwards_hot_loads() {
        let mut interns = mk_world();
        let drop_sym = interns.intern_str("cold_drop");
        let sig = Signature {
            arguments: vec![U32, BOOL],
            result: U32,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(item(201), sig);
        let entry = FuncBuilder::ENTRY;
        let param_n = b.param(U32, O);
        let cond = b.param(BOOL, O);
        let hot_bb = b.block();
        let cold_bb = b.block();

        let cell = b.cell(U32, true, O);
        b.effect(entry, OpKind::CellAlloc(cell), O);
        b.effect(entry, OpKind::CellStore { cell, v: param_n }, O);
        let pre_load = b.op(entry, OpKind::CellLoad(cell), U32, O);
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, hot_bb)],
                default: BlockTarget::bare(cold_bb),
            },
        );

        let hot_load = b.op(hot_bb, OpKind::CellLoad(cell), U32, O);
        let sum = b.op(
            hot_bb,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: pre_load,
                r: hot_load,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(hot_bb, RTerm::Return(Some(sum)));

        let cell_ref = b.op(
            cold_bb,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: false,
            },
            PTR_CONST_U8,
            O,
        );
        b.effect(
            cold_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(202),
                    link_name: drop_sym,
                },
                args: vec![cell_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        let cold_zero = b.op(
            cold_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        b.terminate(cold_bb, RTerm::Return(Some(cold_zero)));

        let mut func = b.finish();
        func.verify(&interns.types).expect("pre verify");
        assert!(sink_pure_ops_standalone(&mut func, &interns.types));
        func.verify(&interns.types).expect("post verify");

        // CellAlloc and CellStore must move out of entry into cold_bb.
        assert!(!func.blocks[entry]
            .plain_ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::CellAlloc(_) | OpKind::CellStore { .. })));
        assert!(matches!(
            func.blocks[cold_bb].plain_ops[0].kind,
            OpKind::CellAlloc(c) if c == cell
        ));
        assert!(matches!(
            func.blocks[cold_bb].plain_ops[1].kind,
            OpKind::CellStore { cell: c, v } if c == cell && v == param_n
        ));
        // Both hot CellLoads must forward to OpKind::Copy(param_n) (and may be sunk into hot_bb).
        assert!(!func.blocks[entry]
            .plain_ops
            .iter()
            .chain(func.blocks[hot_bb].plain_ops.iter())
            .any(|op| matches!(op.kind, OpKind::CellLoad(c) if c == cell)));
        assert!(func.blocks[entry]
            .plain_ops
            .iter()
            .chain(func.blocks[hot_bb].plain_ops.iter())
            .any(|op| op.result == Some(pre_load)
                && matches!(op.kind, OpKind::Copy(v) if v == param_n)));
        assert!(func.blocks[hot_bb]
            .plain_ops
            .iter()
            .any(|op| op.result == Some(hot_load)
                && matches!(op.kind, OpKind::Copy(v) if v == param_n)));
    }

    #[test]
    fn refuses_cell_sink_when_merge_block_loads_after_cold_branch() {
        let mut interns = mk_world();
        let mut_sym = interns.intern_str("mutate_cell");
        let sig = Signature {
            arguments: vec![U32, BOOL],
            result: U32,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(item(203), sig);
        let entry = FuncBuilder::ENTRY;
        let param_n = b.param(U32, O);
        let cond = b.param(BOOL, O);
        let cold_bb = b.block();
        let merge_bb = b.block();

        let cell = b.cell(U32, true, O);
        b.effect(entry, OpKind::CellAlloc(cell), O);
        b.effect(entry, OpKind::CellStore { cell, v: param_n }, O);
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, cold_bb)],
                default: BlockTarget::bare(merge_bb),
            },
        );
        let cell_ref = b.op(
            cold_bb,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: true,
            },
            PTR_MUT_U8,
            O,
        );
        b.effect(
            cold_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(204),
                    link_name: mut_sym,
                },
                args: vec![cell_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        b.terminate(cold_bb, RTerm::Goto(BlockTarget::bare(merge_bb)));

        // Load in `merge_bb` is reachable from `cold_bb` (where `cell` may have been mutated!).
        let merged_load = b.op(merge_bb, OpKind::CellLoad(cell), U32, O);
        b.terminate(merge_bb, RTerm::Return(Some(merged_load)));

        let mut func = b.finish();
        func.verify(&interns.types).expect("pre verify");
        assert!(
            !sink_pure_ops_standalone(&mut func, &interns.types),
            "cell mutated in cold_bb and loaded at merge_bb must not sink"
        );
        func.verify(&interns.types).expect("post verify");
    }

    #[test]
    fn rematerializes_hot_derefs_and_sinks_escaping_borrow_view_into_cold_branch() {
        let mut interns = mk_world();
        let init_sym = interns.intern_str("cold_try_insert");
        let ref_u8 = TypeId(40);
        interns.intern_type(TypeDescriptor {
            id: ref_u8,
            name: None,
            kind: TypeKind::Reference {
                pointee: U8,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..js_facts(ref_u8)
            },
        });
        let sig = Signature {
            arguments: vec![REF_SLICE_U8, USIZE],
            result: U8,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(item(205), sig);
        let entry = FuncBuilder::ENTRY;
        let sl = b.param(REF_SLICE_U8, O);
        let idx = b.param(USIZE, O);
        let cold_bb = b.block();
        let hot_bb = b.block();

        let elem_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(sl),
                path: vec![
                    crate::jir::repr::Proj::Deref,
                    crate::jir::repr::Proj::Index(idx),
                ],
                mutable: false,
            },
            ref_u8,
            O,
        );
        let v0 = b.op(entry, OpKind::Deref(elem_ref), U8, O);
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            }),
            U8,
            O,
        );
        let is_zero = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: v0,
                r: zero,
                ty: U8,
            },
            BOOL,
            O,
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: is_zero,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, cold_bb)],
                default: BlockTarget::bare(hot_bb),
            },
        );

        let cold_val = b.op(
            cold_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(206),
                    link_name: init_sym,
                },
                args: vec![elem_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U8,
            O,
        );
        b.terminate(cold_bb, RTerm::Return(Some(cold_val)));

        let hot_val = b.op(hot_bb, OpKind::Deref(elem_ref), U8, O);
        b.terminate(hot_bb, RTerm::Return(Some(hot_val)));

        let mut func = b.finish();
        func.verify(&interns.types).expect("pre verify");
        assert!(sink_pure_ops_standalone(&mut func, &interns.types));
        func.verify(&interns.types).expect("post verify");

        // Original `elem_ref` must now live ONLY in `cold_bb` (sunk past entry/hot_bb)!
        assert!(
            func.blocks[cold_bb]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(elem_ref)),
            "escaping BorrowView must sink into cold_bb"
        );
        assert!(
            !func.blocks[entry]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(elem_ref)),
            "original BorrowView must leave entry"
        );
        // Entry and hot_bb Deref ops now read fresh single-use BorrowViews directly before them.
        assert!(func.blocks[hot_bb]
            .plain_ops
            .iter()
            .any(|op| op.result == Some(hot_val)
                && !matches!(op.kind, OpKind::Deref(p) if p == elem_ref)));
    }

    #[test]
    fn sinks_cold_cell_alloc_to_dominator_lca_for_multi_store_and_strips_noop_drop() {
        use crate::jir::semantic::DropGlue;

        let mut interns = mk_world();
        let mut_sym = interns.intern_str("use_cold_cell");
        let sig = Signature {
            arguments: vec![U32, BOOL],
            result: U32,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(item(207), sig);
        let entry = FuncBuilder::ENTRY;
        let x = b.param(U32, O);
        let cond = b.param(BOOL, O);
        let hot_bb = b.block();
        let cold_bb = b.block();
        let cold_tail = b.block();

        // Multi-store boxed cell allocated at entry, only ever used inside `cold_bb` / `cold_tail`,
        // with a non-dominated no-op `DropGlue::None` in `hot_bb`.
        let cell = b.cell(U32, true, O);
        b.effect(entry, OpKind::CellAlloc(cell), O);
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, cold_bb)],
                default: BlockTarget::bare(hot_bb),
            },
        );

        b.effect(
            hot_bb,
            OpKind::Drop {
                root: Root::Cell(cell),
                path: Vec::new(),
                glue: DropGlue::None,
            },
            O,
        );
        b.terminate(hot_bb, RTerm::Return(Some(x)));

        // Two stores + BorrowView in `cold_bb`, load in `cold_tail` (dominated by `cold_bb`).
        b.effect(cold_bb, OpKind::CellStore { cell, v: x }, O);
        let one = b.op(
            cold_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        b.effect(cold_bb, OpKind::CellStore { cell, v: one }, O);
        let r = b.op(
            cold_bb,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: false,
            },
            PTR_MUT_U8,
            O,
        );
        b.effect(
            cold_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(208),
                    link_name: mut_sym,
                },
                args: vec![r],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        b.terminate(cold_bb, RTerm::Goto(BlockTarget::bare(cold_tail)));

        let loaded = b.op(cold_tail, OpKind::CellLoad(cell), U32, O);
        b.terminate(cold_tail, RTerm::Return(Some(loaded)));

        let mut func = b.finish();
        func.verify(&interns.types).expect("pre verify");
        assert!(sink_pure_ops_standalone(&mut func, &interns.types));
        func.verify(&interns.types).expect("post verify");

        assert!(
            !func.blocks[entry]
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::CellAlloc(_))),
            "CellAlloc must sink out of entry"
        );
        assert!(
            matches!(func.blocks[cold_bb].plain_ops[0].kind, OpKind::CellAlloc(c) if c == cell),
            "CellAlloc must land at index 0 of cold_bb"
        );
        assert!(
            !func.blocks[hot_bb]
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::Drop { .. })),
            "non-dominated no-op Drop must be removed"
        );
    }

    #[test]
    fn refuses_cold_cell_alloc_sink_into_deeper_loop_and_allows_same_loop_cold_branch() {
        let interns = mk_world();
        let sig = Signature {
            arguments: vec![U32, BOOL],
            result: U32,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        };

        // 1. Negative (fail-closed): `CellAlloc` in ENTRY (depth 0), all uses inside `loop_bb` (depth 1).
        {
            let mut b = FuncBuilder::new(item(209), sig.clone());
            let entry = FuncBuilder::ENTRY;
            let x = b.param(U32, O);
            let cond = b.param(BOOL, O);
            let loop_bb = b.block();
            let exit_bb = b.block();

            let cell = b.cell(U32, true, O);
            b.effect(entry, OpKind::CellAlloc(cell), O);
            b.terminate(entry, RTerm::Goto(BlockTarget::bare(loop_bb)));

            b.effect(loop_bb, OpKind::CellStore { cell, v: x }, O);
            let loaded = b.op(loop_bb, OpKind::CellLoad(cell), U32, O);
            b.terminate(
                loop_bb,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, loop_bb)],
                    default: BlockTarget::new(exit_bb, vec![loaded]),
                },
            );
            let out = b.block_param(exit_bb, U32, O);
            b.terminate(exit_bb, RTerm::Return(Some(out)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify depth 0->1");
            assert!(
                !sink_pure_ops_standalone(&mut func, &interns.types),
                "CellAlloc at depth 0 must NEVER sink into a depth-1 loop"
            );
            assert!(func.blocks[entry]
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::CellAlloc(c) if c == cell)));
            func.verify(&interns.types).expect("post verify depth 0->1");
        }

        // 2. Positive: `CellAlloc` in `loop_hdr` (depth 1), all uses in `cold_bb` inside the SAME loop (depth 1).
        {
            let mut b = FuncBuilder::new(item(210), sig);
            let entry = FuncBuilder::ENTRY;
            let x = b.param(U32, O);
            let cond = b.param(BOOL, O);
            let loop_hdr = b.block();
            let cold_bb = b.block();
            let hot_bb = b.block();
            let exit_bb = b.block();

            let cell = b.cell(U32, true, O);
            b.terminate(entry, RTerm::Goto(BlockTarget::bare(loop_hdr)));

            b.effect(loop_hdr, OpKind::CellAlloc(cell), O);
            b.terminate(
                loop_hdr,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, cold_bb)],
                    default: BlockTarget::bare(hot_bb),
                },
            );

            b.effect(cold_bb, OpKind::CellStore { cell, v: x }, O);
            let _v = b.op(cold_bb, OpKind::CellLoad(cell), U32, O);
            b.terminate(cold_bb, RTerm::Goto(BlockTarget::bare(loop_hdr)));

            b.terminate(
                hot_bb,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, exit_bb)],
                    default: BlockTarget::bare(loop_hdr),
                },
            );
            b.terminate(exit_bb, RTerm::Return(Some(x)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify depth 1->1");
            assert!(
                sink_pure_ops_standalone(&mut func, &interns.types),
                "CellAlloc in loop header must sink into same-loop cold branch"
            );
            func.verify(&interns.types).expect("post verify depth 1->1");
            assert!(!func.blocks[loop_hdr]
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::CellAlloc(_))));
            assert!(matches!(
                func.blocks[cold_bb].plain_ops[0].kind,
                OpKind::CellAlloc(c) if c == cell
            ));
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests OnceCell merge forwarding, direct post-merge view forwarding, closure sinking, and memory-barrier fail-closed behavior"
    )]
    fn forwards_once_cell_merge_hot_load_and_sinks_cold_view_and_closure() {
        use crate::jir::repr::Proj;
        use mires_object::index_vec::IndexVec;

        const SLICE_U32: TypeId = TypeId(40);
        const REF_SLICE_U32: TypeId = TypeId(41);
        const REF_U32: TypeId = TypeId(42);
        const CL2: TypeId = TypeId(50);

        let mut interns = mk_world();
        interns.intern_type(TypeDescriptor {
            id: SLICE_U32,
            name: None,
            kind: TypeKind::Slice(U32),
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..js_facts(SLICE_U32)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: REF_SLICE_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: SLICE_U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..js_facts(REF_SLICE_U32)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: REF_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..js_facts(REF_U32)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: CL2,
            name: None,
            kind: TypeKind::Closure {
                def: item(500).definition,
                upvars: vec![U32, U32],
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::PositionalFields(IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: U32,
                        offset: 4,
                    },
                ])),
                ..js_facts(CL2)
            },
        });
        let init_sym = interns.intern_str("once_init_slow");
        let cl_sym = interns.intern_str("consume_cl2");
        let tbl = &interns.types;

        // 1. Positive (Case 1 — `OnceCell::get_or_init` BlockParam merge diamond):
        //    `d = BorrowView(slice_ref, [Deref, Index(idx)])`, `v0 = Deref(d)`,
        //    cold branch calls `d_cold = init(d)` and jumps to `merge(d_cold)`,
        //    hot edge jumps to `merge(d)`, `merge(p_merge)` does `v_out = Deref(p_merge)`.
        //    Must promote `p_merge` to a value param (passing `v0` on hot edge, `Deref(d_cold)` on
        //    cold edge) AND sink `d` exclusively into `cold_bb`!
        {
            let sig = Signature {
                arguments: vec![REF_SLICE_U32, USIZE, U32],
                result: U32,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(item(220), sig);
            let entry = FuncBuilder::ENTRY;
            let s = b.param(REF_SLICE_U32, O);
            let idx = b.param(USIZE, O);
            let sentinel = b.param(U32, O);
            let cold_bb = b.block();
            let merge_bb = b.block();

            let d = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(s),
                    path: vec![Proj::Deref, Proj::Index(idx)],
                    mutable: false,
                },
                REF_U32,
                O,
            );
            let v0 = b.op(entry, OpKind::Deref(d), U32, O);
            let is_miss = b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: v0,
                    r: sentinel,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: is_miss,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, cold_bb)],
                    default: BlockTarget::new(merge_bb, vec![d]),
                },
            );

            let d_cold = b.op(
                cold_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(221),
                        link_name: init_sym,
                    },
                    args: vec![d],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                REF_U32,
                O,
            );
            b.terminate(
                cold_bb,
                RTerm::Goto(BlockTarget::new(merge_bb, vec![d_cold])),
            );

            let p_merge = b.block_param(merge_bb, REF_U32, O);
            let v_out = b.op(merge_bb, OpKind::Deref(p_merge), U32, O);
            b.terminate(merge_bb, RTerm::Return(Some(v_out)));

            let mut func = b.finish();
            func.verify(tbl).expect("pre verify once_cell merge");
            assert!(sink_pure_ops_standalone(&mut func, tbl));
            func.verify(tbl).expect("post verify once_cell merge");

            assert_eq!(
                func.values[func.blocks[merge_bb].params[0]].ty, U32,
                "merge_bb param must be promoted from &u32 to u32"
            );
            assert!(
                !func.blocks[merge_bb]
                    .plain_ops
                    .iter()
                    .any(|op| matches!(op.kind, OpKind::Deref(_))),
                "merge_bb must have ZERO second Deref on hot path"
            );
            assert!(
                func.blocks[cold_bb]
                    .plain_ops
                    .iter()
                    .any(|op| matches!(op.kind, OpKind::BorrowView { .. })),
                "escaping BorrowView must sink into cold_bb"
            );
        }

        // 2. Positive (Case 2 — direct post-merge `Deref(d)` without BlockParam):
        //    `d = BorrowView(...)`, `v0 = Deref(d)`, `if (miss) { init(d); }`, `merge: v1 = Deref(d)`.
        {
            let sig = Signature {
                arguments: vec![REF_SLICE_U32, USIZE, BOOL],
                result: U32,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(item(222), sig);
            let entry = FuncBuilder::ENTRY;
            let s = b.param(REF_SLICE_U32, O);
            let idx = b.param(USIZE, O);
            let miss = b.param(BOOL, O);
            let cold_bb = b.block();
            let merge_bb = b.block();

            let d = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(s),
                    path: vec![Proj::Deref, Proj::Index(idx)],
                    mutable: false,
                },
                REF_U32,
                O,
            );
            let _v0 = b.op(entry, OpKind::Deref(d), U32, O);
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: miss,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, cold_bb)],
                    default: BlockTarget::bare(merge_bb),
                },
            );

            b.effect(
                cold_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(223),
                        link_name: init_sym,
                    },
                    args: vec![d],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            b.terminate(cold_bb, RTerm::Goto(BlockTarget::bare(merge_bb)));

            let v1 = b.op(merge_bb, OpKind::Deref(d), U32, O);
            b.terminate(merge_bb, RTerm::Return(Some(v1)));

            let mut func = b.finish();
            func.verify(tbl).expect("pre verify direct merge");
            assert!(sink_pure_ops_standalone(&mut func, tbl));
            func.verify(tbl).expect("post verify direct merge");
            assert!(
                !func.blocks[merge_bb]
                    .plain_ops
                    .iter()
                    .any(|op| matches!(op.kind, OpKind::Deref(_))),
                "post-merge Deref(d) must be promoted to value BlockParam"
            );
            assert!(
                func.blocks[cold_bb]
                    .plain_ops
                    .iter()
                    .any(|op| matches!(op.kind, OpKind::BorrowView { .. })),
                "original BorrowView must sink into cold_bb"
            );
        }

        // 3. Positive: pure 2-upvar closure `Aggregate` built in ENTRY and only used in `cold_bb`
        //    must sink out of ENTRY into `cold_bb`.
        {
            let sig = Signature {
                arguments: vec![BOOL, U32, U32],
                result: U32,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(item(224), sig);
            let entry = FuncBuilder::ENTRY;
            let cond = b.param(BOOL, O);
            let a = b.param(U32, O);
            let c = b.param(U32, O);
            let cold_bb = b.block();
            let hot_bb = b.block();

            let cl = b.op(
                entry,
                OpKind::Aggregate {
                    ty: CL2,
                    variant: 0,
                    active_field: None,
                    fields: vec![a, c],
                },
                CL2,
                O,
            );
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, cold_bb)],
                    default: BlockTarget::bare(hot_bb),
                },
            );
            b.terminate(hot_bb, RTerm::Return(Some(a)));

            let r = b.op(
                cold_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(225),
                        link_name: cl_sym,
                    },
                    args: vec![cl],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                O,
            );
            b.terminate(cold_bb, RTerm::Return(Some(r)));

            let mut func = b.finish();
            func.verify(tbl).expect("pre verify sink cl2");
            assert!(sink_pure_ops_standalone(&mut func, tbl));
            func.verify(tbl).expect("post verify sink cl2");
            assert!(
                !func.blocks[entry]
                    .plain_ops
                    .iter()
                    .any(|op| matches!(op.kind, OpKind::Aggregate { .. })),
                "2-upvar closure must sink out of ENTRY"
            );
            assert!(
                func.blocks[cold_bb]
                    .plain_ops
                    .iter()
                    .any(|op| matches!(op.kind, OpKind::Aggregate { ty, .. } if ty == CL2)),
                "2-upvar closure must land in cold_bb"
            );
        }

        // 4. Negative: Intervening `Call` between `v0 = Deref(d)` and hot edge MUST fail closed
        //    (never reuse potentially stale `v0` across a memory barrier).
        {
            let sig = Signature {
                arguments: vec![REF_SLICE_U32, USIZE, BOOL],
                result: U32,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(item(226), sig);
            let entry = FuncBuilder::ENTRY;
            let s = b.param(REF_SLICE_U32, O);
            let idx = b.param(USIZE, O);
            let cond = b.param(BOOL, O);
            let cold_bb = b.block();
            let hot_bb = b.block();
            let merge_bb = b.block();

            let d = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(s),
                    path: vec![Proj::Deref, Proj::Index(idx)],
                    mutable: false,
                },
                REF_U32,
                O,
            );
            let _v0 = b.op(entry, OpKind::Deref(d), U32, O);
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, cold_bb)],
                    default: BlockTarget::bare(hot_bb),
                },
            );

            // Hot branch has an opaque call that could mutate memory behind `d`!
            b.effect(
                hot_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(227),
                        link_name: cl_sym,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            b.terminate(hot_bb, RTerm::Goto(BlockTarget::new(merge_bb, vec![d])));

            let d_cold = b.op(
                cold_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(228),
                        link_name: init_sym,
                    },
                    args: vec![d],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                REF_U32,
                O,
            );
            b.terminate(
                cold_bb,
                RTerm::Goto(BlockTarget::new(merge_bb, vec![d_cold])),
            );

            let p_merge = b.block_param(merge_bb, REF_U32, O);
            let v_out = b.op(merge_bb, OpKind::Deref(p_merge), U32, O);
            b.terminate(merge_bb, RTerm::Return(Some(v_out)));

            let mut func = b.finish();
            func.verify(tbl).expect("pre verify barrier merge");
            let _ = sink_pure_ops_standalone(&mut func, tbl);
            func.verify(tbl).expect("post verify barrier merge");
            assert_eq!(
                func.values[func.blocks[merge_bb].params[0]].ty, REF_U32,
                "intervening Call on hot edge must prevent unsafe load reuse"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests chained OnceCell<Value> diamonds, transparent RawView/Cast rematerialization, projected Deref/RcDeref borrows, and non-freeze UnsafeCell soundness"
    )]
    fn chained_once_cell_diamond_forwards_hot_value_sinks_view_and_guards_unsafe_cell() {
        use crate::jir::repr::{Func, Proj};
        use crate::jir::semantic::StandardOperation;
        use crate::jir::types::{
            AdtKind, EnumMeta, EnumTagLayout, FieldIdx, HeapAllocator, NominalAbi, PinnedBoundary,
            StructCandidate, StructMeta, TransparentField, VariantDescriptor, WireEnumRepr,
        };
        use mires_object::index_vec::IndexVec;

        // Types modeling `OnceCell<Value>` where `Value` is an enum `{ Undef, Text(Rc<str>), Num(u32) }`.
        const RC_STR: TypeId = TypeId(70);
        const REF_RC_STR: TypeId = TypeId(71);
        const VALUE: TypeId = TypeId(72);
        const REF_VALUE: TypeId = TypeId(73);
        const OPT_VALUE: TypeId = TypeId(74);
        const RAW_OPT_VALUE: TypeId = TypeId(75);
        const UNSAFE_CELL_OPT: TypeId = TypeId(76);
        const RAW_UNSAFE_CELL_OPT: TypeId = TypeId(77);
        const ONCE_CELL: TypeId = TypeId(78);
        const REF_ONCE_CELL: TypeId = TypeId(79);
        const SLICE_ONCE_CELL: TypeId = TypeId(80);
        const REF_SLICE_ONCE_CELL: TypeId = TypeId(81);
        const UNSAFE_CELL_U32: TypeId = TypeId(82);
        const REF_UNSAFE_CELL_U32: TypeId = TypeId(83);
        const SLICE_UC_U32: TypeId = TypeId(84);
        const REF_SLICE_UC_U32: TypeId = TypeId(85);
        const STR_REF: TypeId = TypeId(86);

        let mut interns = mk_world();
        let uc_name = interns.intern_str("core::cell::UnsafeCell");
        let uc_short = interns.intern_str("UnsafeCell");
        let oc_name = interns.intern_str("core::cell::OnceCell");
        let oc_short = interns.intern_str("OnceCell");
        let val_name = interns.intern_str("Value");
        let opt_name = interns.intern_str("core::option::Option");
        let rc_name = interns.intern_str("alloc::rc::Rc");
        let rc_short = interns.intern_str("Rc");
        let v_undef = interns.intern_str("Undef");
        let v_text = interns.intern_str("Text");
        let v_num_name = interns.intern_str("Num");
        let v_none = interns.intern_str("None");
        let v_some = interns.intern_str("Some");
        let try_insert_sym = interns.intern_str("once_cell_try_insert");
        let group_get_sym = interns.intern_str("group_get_value");
        let rc_deref_sym = interns.intern_str("rc_deref");
        let side_effect_sym = interns.intern_str("mutate_cell");

        interns.intern_type(TypeDescriptor {
            id: STR_REF,
            name: None,
            kind: TypeKind::Reference {
                pointee: U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..js_facts(STR_REF)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: RC_STR,
            name: Some(rc_name),
            kind: TypeKind::Adt {
                def: item(600).definition,
                args: vec![U32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: rc_short,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                ..js_facts(RC_STR)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: REF_RC_STR,
            name: None,
            kind: TypeKind::Reference {
                pointee: RC_STR,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..js_facts(REF_RC_STR)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: VALUE,
            name: Some(val_name),
            kind: TypeKind::Adt {
                def: item(601).definition,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: v_undef,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: v_text,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: RC_STR,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                        VariantDescriptor {
                            name: v_num_name,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: U32,
                                offset: 0,
                            }]),
                            logical_discr: 2,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W32),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..js_facts(VALUE)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: REF_VALUE,
            name: None,
            kind: TypeKind::Reference {
                pointee: VALUE,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..js_facts(REF_VALUE)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: OPT_VALUE,
            name: Some(opt_name),
            kind: TypeKind::Adt {
                def: item(602).definition,
                args: vec![VALUE],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: v_none,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: v_some,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: VALUE,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W32),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..js_facts(OPT_VALUE)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: RAW_OPT_VALUE,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: OPT_VALUE,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..js_facts(RAW_OPT_VALUE)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: UNSAFE_CELL_OPT,
            name: Some(uc_name),
            kind: TypeKind::Adt {
                def: item(603).definition,
                args: vec![OPT_VALUE],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: uc_short,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: OPT_VALUE,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                peeled: OPT_VALUE,
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: OPT_VALUE,
                }),
                is_indirect: false,
                needs_clone: false,
                ..js_facts(UNSAFE_CELL_OPT)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: RAW_UNSAFE_CELL_OPT,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: UNSAFE_CELL_OPT,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..js_facts(RAW_UNSAFE_CELL_OPT)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: ONCE_CELL,
            name: Some(oc_name),
            kind: TypeKind::Adt {
                def: item(604).definition,
                args: vec![VALUE],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: oc_short,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: UNSAFE_CELL_OPT,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                peeled: OPT_VALUE,
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: UNSAFE_CELL_OPT,
                }),
                is_indirect: false,
                needs_clone: false,
                ..js_facts(ONCE_CELL)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: REF_ONCE_CELL,
            name: None,
            kind: TypeKind::Reference {
                pointee: ONCE_CELL,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..js_facts(REF_ONCE_CELL)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: SLICE_ONCE_CELL,
            name: None,
            kind: TypeKind::Slice(ONCE_CELL),
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..js_facts(SLICE_ONCE_CELL)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: REF_SLICE_ONCE_CELL,
            name: None,
            kind: TypeKind::Reference {
                pointee: SLICE_ONCE_CELL,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..js_facts(REF_SLICE_ONCE_CELL)
            },
        });
        // Non-freeze `UnsafeCell<u32>` for soundness tests.
        interns.intern_type(TypeDescriptor {
            id: UNSAFE_CELL_U32,
            name: Some(uc_name),
            kind: TypeKind::Adt {
                def: item(605).definition,
                args: vec![U32],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: uc_short,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: U32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                peeled: U32,
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: U32,
                }),
                is_indirect: false,
                needs_clone: false,
                ..js_facts(UNSAFE_CELL_U32)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: REF_UNSAFE_CELL_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: UNSAFE_CELL_U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..js_facts(REF_UNSAFE_CELL_U32)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: SLICE_UC_U32,
            name: None,
            kind: TypeKind::Slice(UNSAFE_CELL_U32),
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..js_facts(SLICE_UC_U32)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: REF_SLICE_UC_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: SLICE_UC_U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..js_facts(REF_SLICE_UC_U32)
            },
        });
        assert!(
            !super::ty_is_freeze(&interns.types, Some(&interns), UNSAFE_CELL_U32),
            "test fixture UnsafeCell<u32> must be non-Freeze"
        );
        assert!(
            !super::ty_is_freeze(&interns.types, Some(&interns), ONCE_CELL),
            "test fixture OnceCell<Value> must be non-Freeze"
        );

        let run_sink = |func: &mut Func| -> bool {
            let (changed, _) = FuncMut::track(func, |fm| {
                super::sink_pure_ops_standalone_with_interns(fm, &interns.types, Some(&interns))
            });
            changed
        };

        // 1. Positive: Two-level chained OnceCell<Value> diamond (`inner_merge -> outer_merge`)
        //    with transparent `RawView(v_cell, [Deref, Field(0)]) -> Cast(PtrToPtr) -> Deref` AND
        //    projected `BorrowView` field deref (`&u32`) + direct `RcDeref` (`&Rc<str>`) uses!
        {
            let sig = Signature {
                arguments: vec![BOOL, REF_SLICE_ONCE_CELL, USIZE],
                result: U32,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(item(610), sig);
            let entry = FuncBuilder::ENTRY;
            let has_group = b.param(BOOL, O);
            let slice = b.param(REF_SLICE_ONCE_CELL, O);
            let idx = b.param(USIZE, O);
            let group_bb = b.block();
            let once_bb = b.block();
            let miss_bb = b.block();
            let hit_bb = b.block();
            let inner_merge = b.block();
            let outer_merge = b.block();
            let text_bb = b.block();
            let num_bb = b.block();

            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: has_group,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, group_bb)],
                    default: BlockTarget::bare(once_bb),
                },
            );

            let v_group = b.op(
                group_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(611),
                        link_name: group_get_sym,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                REF_VALUE,
                O,
            );
            b.terminate(
                group_bb,
                RTerm::Goto(BlockTarget::new(outer_merge, vec![v_group])),
            );

            // `once_bb`: `v_cell -> v_uc -> v_opt -> v_loaded = Deref(v_opt)`.
            let v_cell = b.op(
                once_bb,
                OpKind::BorrowView {
                    root: Root::Value(slice),
                    path: vec![Proj::Deref, Proj::Index(idx)],
                    mutable: false,
                },
                REF_ONCE_CELL,
                O,
            );
            let v_uc = b.op(
                once_bb,
                OpKind::RawView {
                    root: Root::Value(v_cell),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: UNSAFE_CELL_OPT,
                        },
                    ],
                    mutable: false,
                },
                RAW_UNSAFE_CELL_OPT,
                O,
            );
            let v_opt = b.op(
                once_bb,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: v_uc,
                    from: RAW_UNSAFE_CELL_OPT,
                    to: RAW_OPT_VALUE,
                },
                RAW_OPT_VALUE,
                O,
            );
            let v_loaded = b.op(once_bb, OpKind::Deref(v_opt), OPT_VALUE, O);
            let disc = b.op(once_bb, OpKind::Discriminant(v_loaded), U32, O);
            b.terminate(
                once_bb,
                RTerm::Switch {
                    scrut: disc,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(0, miss_bb)],
                    default: BlockTarget::bare(hit_bb),
                },
            );

            // Cold miss branch calls `try_insert(v_cell)` returning `&Value`.
            let v_miss = b.op(
                miss_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(612),
                        link_name: try_insert_sym,
                    },
                    args: vec![v_cell],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                REF_VALUE,
                O,
            );
            b.terminate(
                miss_bb,
                RTerm::Goto(BlockTarget::new(inner_merge, vec![v_miss])),
            );

            // Hot hit branch borrows `&(*v_opt as Some).0`.
            let v_hit = b.op(
                hit_bb,
                OpKind::BorrowView {
                    root: Root::Value(v_opt),
                    path: vec![
                        Proj::Deref,
                        Proj::Downcast { variant: 1 },
                        Proj::Field {
                            field: 0,
                            ty: VALUE,
                        },
                    ],
                    mutable: false,
                },
                REF_VALUE,
                O,
            );
            b.terminate(
                hit_bb,
                RTerm::Goto(BlockTarget::new(inner_merge, vec![v_hit])),
            );

            let p_inner = b.block_param(inner_merge, REF_VALUE, O);
            b.terminate(
                inner_merge,
                RTerm::Goto(BlockTarget::new(outer_merge, vec![p_inner])),
            );

            // Outer merge uses `p_outer` via direct `Deref`, projected `&Rc<str>` -> `RcDeref`,
            // and projected `&u32` -> `Deref`.
            let p_outer = b.block_param(outer_merge, REF_VALUE, O);
            let v_val = b.op(outer_merge, OpKind::Deref(p_outer), VALUE, O);
            let v_disc = b.op(outer_merge, OpKind::Discriminant(v_val), U32, O);
            b.terminate(
                outer_merge,
                RTerm::Switch {
                    scrut: v_disc,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(1, text_bb)],
                    default: BlockTarget::bare(num_bb),
                },
            );

            let v_rc_ref = b.op(
                text_bb,
                OpKind::BorrowView {
                    root: Root::Value(p_outer),
                    path: vec![
                        Proj::Deref,
                        Proj::Downcast { variant: 1 },
                        Proj::Field {
                            field: 0,
                            ty: RC_STR,
                        },
                    ],
                    mutable: false,
                },
                REF_RC_STR,
                O,
            );
            let _s = b.op(
                text_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(613),
                        link_name: rc_deref_sym,
                    },
                    args: vec![v_rc_ref],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcDeref),
                },
                STR_REF,
                O,
            );
            let c1 = b.op(
                text_bb,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            b.terminate(text_bb, RTerm::Return(Some(c1)));

            let v_num_ref = b.op(
                num_bb,
                OpKind::BorrowView {
                    root: Root::Value(p_outer),
                    path: vec![
                        Proj::Deref,
                        Proj::Downcast { variant: 2 },
                        Proj::Field { field: 0, ty: U32 },
                    ],
                    mutable: false,
                },
                STR_REF,
                O,
            );
            let v_num = b.op(num_bb, OpKind::Deref(v_num_ref), U32, O);
            b.terminate(num_bb, RTerm::Return(Some(v_num)));
            let mut func = b.finish();

            func.verify(&interns.types)
                .expect("pre verify chained OnceCell");
            assert!(
                run_sink(&mut func),
                "chained OnceCell diamond must promote & sink"
            );
            func.verify(&interns.types)
                .expect("post verify chained OnceCell");

            // Both `inner_merge` and `outer_merge` must be promoted to `VALUE`!
            assert_eq!(func.values[func.blocks[inner_merge].params[0]].ty, VALUE);
            assert_eq!(func.values[func.blocks[outer_merge].params[0]].ty, VALUE);
            // `outer_merge` and `num_bb` must have ZERO `OpKind::Deref`!
            assert!(!func.blocks[outer_merge]
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::Deref(_))));
            assert!(!func.blocks[num_bb]
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::Deref(_))));
            // `v_cell` (`BorrowView(slice, [Deref, Index(idx)])`) must have sunk into `miss_bb`!
            assert!(
                func.blocks[miss_bb]
                    .plain_ops
                    .iter()
                    .any(|op| matches!(op.kind, OpKind::BorrowView { .. })),
                "escaping &OnceCell BorrowView must sink into cold miss_bb"
            );
            // `once_bb` must have ZERO escaping `BorrowView` left, only the composed single-use
            // `RawView(slice, [Deref, Index(idx), Field(0), Field(0)])` right before `Deref`!
            assert!(
                !func.blocks[once_bb]
                    .plain_ops
                    .iter()
                    .any(|op| matches!(op.kind, OpKind::BorrowView { .. })),
                "hot once_bb must not keep escaping BorrowView"
            );
            assert!(
                func.blocks[once_bb].plain_ops.iter().any(|op| matches!(
                    &op.kind,
                    OpKind::RawView { path, .. } if path.len() == 4
                )),
                "hot once_bb must have composed 4-step RawView for zero-alloc Deref"
            );
            // `text_bb` must have boxed the direct Rc<str> field into a local cell for direct_rc.
            assert!(
                func.blocks[text_bb]
                    .plain_ops
                    .iter()
                    .any(|op| matches!(op.kind, OpKind::CellAlloc(_))),
                "text_bb must wrap projected direct Rc field in a direct_rc-elidable cell"
            );
        }

        // 2. Positive & Negative (Non-freeze `UnsafeCell<u32>`):
        //    - With ZERO intervening memory barrier between `Deref(d)` -> `inner` -> `outer` -> `Deref(p_outer)`,
        //      promotion MUST SUCCEED even though `ty_is_freeze(UnsafeCell<u32>) == false`.
        //    - With a mutating `Call` between `outer` entry and `Deref(p_outer)`, promotion MUST FAIL CLOSED!
        for inject_post_merge_call in [false, true] {
            let sig = Signature {
                arguments: vec![BOOL, REF_SLICE_UC_U32, USIZE],
                result: UNSAFE_CELL_U32,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(item(620 + u64::from(inject_post_merge_call)), sig);
            let entry = FuncBuilder::ENTRY;
            let miss = b.param(BOOL, O);
            let slice = b.param(REF_SLICE_UC_U32, O);
            let idx = b.param(USIZE, O);
            let miss_bb = b.block();
            let hit_bb = b.block();
            let merge_bb = b.block();

            let d = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(slice),
                    path: vec![Proj::Deref, Proj::Index(idx)],
                    mutable: false,
                },
                REF_UNSAFE_CELL_U32,
                O,
            );
            let _v0 = b.op(entry, OpKind::Deref(d), UNSAFE_CELL_U32, O);
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: miss,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, miss_bb)],
                    default: BlockTarget::bare(hit_bb),
                },
            );
            let d_miss = b.op(
                miss_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(622),
                        link_name: try_insert_sym,
                    },
                    args: vec![d],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                REF_UNSAFE_CELL_U32,
                O,
            );
            b.terminate(
                miss_bb,
                RTerm::Goto(BlockTarget::new(merge_bb, vec![d_miss])),
            );
            b.terminate(hit_bb, RTerm::Goto(BlockTarget::new(merge_bb, vec![d])));

            let p_merge = b.block_param(merge_bb, REF_UNSAFE_CELL_U32, O);
            if inject_post_merge_call {
                b.effect(
                    merge_bb,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: item(623),
                            link_name: side_effect_sym,
                        },
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    O,
                );
            }
            let out = b.op(merge_bb, OpKind::Deref(p_merge), UNSAFE_CELL_U32, O);
            b.terminate(merge_bb, RTerm::Return(Some(out)));

            let mut func = b.finish();
            func.verify(&interns.types)
                .expect("pre verify UnsafeCell merge");
            let changed = run_sink(&mut func);
            func.verify(&interns.types)
                .expect("post verify UnsafeCell merge");
            if inject_post_merge_call {
                assert_eq!(
                    func.values[func.blocks[merge_bb].params[0]].ty,
                    REF_UNSAFE_CELL_U32,
                    "intervening Call before post-merge Deref on non-Freeze UnsafeCell must fail closed"
                );
            } else {
                assert!(changed);
                assert_eq!(
                    func.values[func.blocks[merge_bb].params[0]].ty, UNSAFE_CELL_U32,
                    "zero-barrier hot edge on UnsafeCell must promote cleanly"
                );
            }
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests chained String BlockParam promotion, Cell<String> promotion, and fail-closed guards"
    )]
    fn promotes_chained_as_str_only_string_merges_and_cells_and_fails_closed() {
        use crate::jir::repr::Func;
        use crate::jir::semantic::{DropGlue, StandardOperation};
        use crate::jir::types::{AdtKind, NominalAbi, PinnedBoundary, StructCandidate, StructMeta};
        use mires_object::index_vec::IndexVec;

        let mut interns = mk_world();
        const STR_DST: TypeId = TypeId(700);
        const REF_STR: TypeId = TypeId(701);
        const STRING_TY: TypeId = TypeId(702);
        const REF_STRING: TypeId = TypeId(703);
        const REF_MUT_STRING: TypeId = TypeId(704);

        let str_name = interns.intern_str("alloc::string::String");
        let str_short = interns.intern_str("String");
        let as_str_sym = interns.intern_str("native_str_as_str");
        let new_str_sym = interns.intern_str("native_str_new");
        let lower_sym = interns.intern_str("str_to_lowercase");
        let fmt_write_sym = interns.intern_str("fmt_write");
        let side_effect_sym = interns.intern_str("side_effect");
        let escape_sym = interns.intern_str("escape_ref");

        interns.intern_type(TypeDescriptor {
            id: STR_DST,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap()),
            js: js_facts(STR_DST),
        });
        interns.intern_type(TypeDescriptor {
            id: REF_STR,
            name: None,
            kind: TypeKind::Reference {
                pointee: STR_DST,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..js_facts(REF_STR)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: STRING_TY,
            name: Some(str_name),
            kind: TypeKind::Adt {
                def: item(700).definition,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: str_short,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::String,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: false,
                ..js_facts(STRING_TY)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: REF_STRING,
            name: None,
            kind: TypeKind::Reference {
                pointee: STRING_TY,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..js_facts(REF_STRING)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: REF_MUT_STRING,
            name: None,
            kind: TypeKind::Reference {
                pointee: STRING_TY,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..js_facts(REF_MUT_STRING)
            },
        });

        let run_sink = |func: &mut Func| -> bool {
            let (changed, _) = FuncMut::track(func, |fm| {
                super::sink_pure_ops_standalone_with_interns(fm, &interns.types, Some(&interns))
            });
            changed
        };

        // 1. Positive A: Chained `inner_merge -> outer_merge` drop-free `String` merge (including
        //    formatted `&mut String` cell branch and intervening call in `outer_merge` before
        //    `NativeStrAsStr`).
        {
            let sig = Signature {
                arguments: vec![U32, REF_STR],
                result: REF_STR,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(item(710), sig);
            let entry = FuncBuilder::ENTRY;
            let tag = b.param(U32, O);
            let input_str = b.param(REF_STR, O);
            let text_bb = b.block();
            let null_bb = b.block();
            let fmt_bb = b.block();
            let ok_bb = b.block();
            let num_bb = b.block();
            let inner_merge = b.block();
            let outer_merge = b.block();

            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: tag,
                    scrut_ty: U32,
                    cases: vec![
                        SwitchCase::bare(0, text_bb),
                        SwitchCase::bare(1, null_bb),
                        SwitchCase::bare(2, fmt_bb),
                    ],
                    default: BlockTarget::bare(num_bb),
                },
            );

            let s_txt = b.op(
                text_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(711),
                        link_name: lower_sym,
                    },
                    args: vec![input_str],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::StrToLowercase),
                },
                STRING_TY,
                O,
            );
            b.terminate(
                text_bb,
                RTerm::Goto(BlockTarget::new(outer_merge, vec![s_txt])),
            );

            let s_empty = b.op(
                null_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(712),
                        link_name: new_str_sym,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeStrNew),
                },
                STRING_TY,
                O,
            );
            b.terminate(
                null_bb,
                RTerm::Goto(BlockTarget::new(outer_merge, vec![s_empty])),
            );

            // `fmt_bb`: allocate local cell for `String`, format via `&mut String`, load `f`,
            // branch through `ok_bb` into `inner_merge`.
            let fmt_cell = b.cell(STRING_TY, true, O);
            b.effect(fmt_bb, OpKind::CellAlloc(fmt_cell), O);
            let f0 = b.op(
                fmt_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(712),
                        link_name: new_str_sym,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeStrNew),
                },
                STRING_TY,
                O,
            );
            b.effect(
                fmt_bb,
                OpKind::CellStore {
                    cell: fmt_cell,
                    v: f0,
                },
                O,
            );
            let f_mut = b.op(
                fmt_bb,
                OpKind::BorrowView {
                    root: Root::Cell(fmt_cell),
                    path: Vec::new(),
                    mutable: true,
                },
                REF_MUT_STRING,
                O,
            );
            b.effect(
                fmt_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(713),
                        link_name: fmt_write_sym,
                    },
                    args: vec![f_mut],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            let f_loaded = b.op(fmt_bb, OpKind::CellLoad(fmt_cell), STRING_TY, O);
            b.terminate(fmt_bb, RTerm::Goto(BlockTarget::bare(ok_bb)));
            b.terminate(
                ok_bb,
                RTerm::Goto(BlockTarget::new(inner_merge, vec![f_loaded])),
            );

            let s_num = b.op(
                num_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(711),
                        link_name: lower_sym,
                    },
                    args: vec![input_str],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::StrToLowercase),
                },
                STRING_TY,
                O,
            );
            b.terminate(
                num_bb,
                RTerm::Goto(BlockTarget::new(inner_merge, vec![s_num])),
            );

            let p_inner = b.block_param(inner_merge, STRING_TY, O);
            b.terminate(
                inner_merge,
                RTerm::Goto(BlockTarget::new(outer_merge, vec![p_inner])),
            );

            let p_outer = b.block_param(outer_merge, STRING_TY, O);
            b.effect(
                outer_merge,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(714),
                        link_name: side_effect_sym,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            let r_outer = b.op(
                outer_merge,
                OpKind::BorrowView {
                    root: Root::Value(p_outer),
                    path: Vec::new(),
                    mutable: false,
                },
                REF_STRING,
                O,
            );
            let s_outer = b.op(
                outer_merge,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(715),
                        link_name: as_str_sym,
                    },
                    args: vec![r_outer],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeStrAsStr),
                },
                REF_STR,
                O,
            );
            b.terminate(outer_merge, RTerm::Return(Some(s_outer)));

            let mut func = b.finish();
            func.verify(&interns.types)
                .expect("pre verify chained String merge");
            assert!(
                run_sink(&mut func),
                "chained as_str-only String merge must promote to &str"
            );
            func.verify(&interns.types)
                .expect("post verify chained String merge");
            assert_eq!(func.values[func.blocks[inner_merge].params[0]].ty, REF_STR);
            assert_eq!(func.values[func.blocks[outer_merge].params[0]].ty, REF_STR);
            assert!(
                !func.blocks[outer_merge].plain_ops.iter().any(|op| matches!(
                    op.kind,
                    OpKind::Call {
                        semantic: CallSemantic::Standard(StandardOperation::NativeStrAsStr),
                        ..
                    }
                )),
                "outer_merge must no longer call NativeStrAsStr after promotion"
            );
            for pred_bb in [text_bb, null_bb, ok_bb, num_bb] {
                assert!(
                    func.blocks[pred_bb].plain_ops.iter().any(|op| matches!(
                        op.kind,
                        OpKind::Call {
                            semantic: CallSemantic::Standard(StandardOperation::NativeStrAsStr),
                            ..
                        }
                    )),
                    "each boundary predecessor must extract &str before merging"
                );
            }
            assert!(
                !run_sink(&mut func),
                "String merge promotion must be idempotent"
            );
        }

        // 2. Positive B: Cell-backed drop-free `String` read only via `StringAsStr`.
        {
            let sig = Signature {
                arguments: vec![BOOL, REF_STR],
                result: REF_STR,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(item(720), sig);
            let entry = FuncBuilder::ENTRY;
            let cond = b.param(BOOL, O);
            let input_str = b.param(REF_STR, O);
            let then_bb = b.block();
            let else_bb = b.block();
            let merge_bb = b.block();

            let str_cell = b.cell(STRING_TY, true, O);
            b.effect(entry, OpKind::CellAlloc(str_cell), O);
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, then_bb)],
                    default: BlockTarget::bare(else_bb),
                },
            );

            let s1 = b.op(
                then_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(711),
                        link_name: lower_sym,
                    },
                    args: vec![input_str],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::StrToLowercase),
                },
                STRING_TY,
                O,
            );
            b.effect(
                then_bb,
                OpKind::CellStore {
                    cell: str_cell,
                    v: s1,
                },
                O,
            );
            b.terminate(then_bb, RTerm::Goto(BlockTarget::bare(merge_bb)));

            let s2 = b.op(
                else_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(712),
                        link_name: new_str_sym,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeStrNew),
                },
                STRING_TY,
                O,
            );
            b.effect(
                else_bb,
                OpKind::CellStore {
                    cell: str_cell,
                    v: s2,
                },
                O,
            );
            b.terminate(else_bb, RTerm::Goto(BlockTarget::bare(merge_bb)));

            b.effect(
                merge_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(714),
                        link_name: side_effect_sym,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            let r_cell = b.op(
                merge_bb,
                OpKind::BorrowView {
                    root: Root::Cell(str_cell),
                    path: Vec::new(),
                    mutable: false,
                },
                REF_STRING,
                O,
            );
            let s_res = b.op(
                merge_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(715),
                        link_name: as_str_sym,
                    },
                    args: vec![r_cell],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::StringAsStr),
                },
                REF_STR,
                O,
            );
            b.terminate(merge_bb, RTerm::Return(Some(s_res)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify String cell");
            assert!(run_sink(&mut func), "as_str-only String cell must promote");
            func.verify(&interns.types)
                .expect("post verify String cell");
            assert_eq!(func.cells[str_cell].ty, REF_STR);
            assert!(!func.cells[str_cell].boxed);
            assert!(
                func.blocks[merge_bb]
                    .plain_ops
                    .iter()
                    .any(|op| matches!(op.kind, OpKind::CellLoad(c) if c == str_cell)),
                "merge_bb must read promoted &str cell via CellLoad"
            );
            assert!(
                !run_sink(&mut func),
                "String cell promotion must be idempotent"
            );
        }

        // 3. Negative fail-closed suite for `BlockParam` and `Cell` promotion.
        #[derive(Clone, Copy)]
        enum NegCase {
            HasDrop,
            NonAsStrUse,
            BoundaryRawView,
            BoundaryPostMergeUse,
            LoopBackEdge,
            CellHasDrop,
        }

        for (ci, case) in [
            NegCase::HasDrop,
            NegCase::NonAsStrUse,
            NegCase::BoundaryRawView,
            NegCase::BoundaryPostMergeUse,
            NegCase::LoopBackEdge,
            NegCase::CellHasDrop,
        ]
        .into_iter()
        .enumerate()
        {
            let sig = Signature {
                arguments: vec![BOOL, REF_STR],
                result: REF_STR,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(item(730 + ci as u64), sig);
            let entry = FuncBuilder::ENTRY;
            let cond = b.param(BOOL, O);
            let input_str = b.param(REF_STR, O);
            let then_bb = b.block();
            let else_bb = b.block();
            let merge_bb = b.block();

            if matches!(case, NegCase::CellHasDrop) {
                let c = b.cell(STRING_TY, true, O);
                b.effect(entry, OpKind::CellAlloc(c), O);
                b.terminate(
                    entry,
                    RTerm::Switch {
                        scrut: cond,
                        scrut_ty: BOOL,
                        cases: vec![SwitchCase::bare(1, then_bb)],
                        default: BlockTarget::bare(else_bb),
                    },
                );
                let s1 = b.op(
                    then_bb,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: item(712),
                            link_name: new_str_sym,
                        },
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::NativeStrNew),
                    },
                    STRING_TY,
                    O,
                );
                b.effect(then_bb, OpKind::CellStore { cell: c, v: s1 }, O);
                b.terminate(then_bb, RTerm::Goto(BlockTarget::bare(merge_bb)));
                let s2 = b.op(
                    else_bb,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: item(711),
                            link_name: lower_sym,
                        },
                        args: vec![input_str],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::StrToLowercase),
                    },
                    STRING_TY,
                    O,
                );
                b.effect(else_bb, OpKind::CellStore { cell: c, v: s2 }, O);
                b.terminate(else_bb, RTerm::Goto(BlockTarget::bare(merge_bb)));

                let r_c = b.op(
                    merge_bb,
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        path: Vec::new(),
                        mutable: false,
                    },
                    REF_STRING,
                    O,
                );
                let res = b.op(
                    merge_bb,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: item(715),
                            link_name: as_str_sym,
                        },
                        args: vec![r_c],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::StringAsStr),
                    },
                    REF_STR,
                    O,
                );
                b.effect(
                    merge_bb,
                    OpKind::Drop {
                        root: Root::Cell(c),
                        path: Vec::new(),
                        glue: DropGlue::None,
                    },
                    O,
                );
                b.terminate(merge_bb, RTerm::Return(Some(res)));

                let mut func = b.finish();
                func.verify(&interns.types).expect("pre verify CellHasDrop");
                let _ = run_sink(&mut func);
                func.verify(&interns.types)
                    .expect("post verify CellHasDrop");
                assert_eq!(
                    func.cells[c].ty, STRING_TY,
                    "String cell with Drop must fail closed"
                );
                continue;
            }

            let outer_cell = b.cell(STRING_TY, true, O);
            let outer_str = if matches!(case, NegCase::BoundaryPostMergeUse) {
                Some(b.op(
                    entry,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: item(712),
                            link_name: new_str_sym,
                        },
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::NativeStrNew),
                    },
                    STRING_TY,
                    O,
                ))
            } else {
                None
            };
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, then_bb)],
                    default: BlockTarget::bare(else_bb),
                },
            );

            let s1 = if let Some(os) = outer_str {
                os
            } else if matches!(case, NegCase::BoundaryRawView) {
                b.effect(then_bb, OpKind::CellAlloc(outer_cell), O);
                let tmp = b.op(
                    then_bb,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: item(712),
                            link_name: new_str_sym,
                        },
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::NativeStrNew),
                    },
                    STRING_TY,
                    O,
                );
                b.effect(
                    then_bb,
                    OpKind::CellStore {
                        cell: outer_cell,
                        v: tmp,
                    },
                    O,
                );
                let _raw = b.op(
                    then_bb,
                    OpKind::RawView {
                        root: Root::Cell(outer_cell),
                        path: Vec::new(),
                        mutable: true,
                    },
                    REF_MUT_STRING,
                    O,
                );
                b.op(then_bb, OpKind::CellLoad(outer_cell), STRING_TY, O)
            } else {
                b.op(
                    then_bb,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: item(712),
                            link_name: new_str_sym,
                        },
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::NativeStrNew),
                    },
                    STRING_TY,
                    O,
                )
            };

            b.terminate(then_bb, RTerm::Goto(BlockTarget::new(merge_bb, vec![s1])));

            let s2 = b.op(
                else_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(711),
                        link_name: lower_sym,
                    },
                    args: vec![input_str],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::StrToLowercase),
                },
                STRING_TY,
                O,
            );
            b.terminate(else_bb, RTerm::Goto(BlockTarget::new(merge_bb, vec![s2])));

            let p_merge = b.block_param(merge_bb, STRING_TY, O);
            let r_merge = b.op(
                merge_bb,
                OpKind::BorrowView {
                    root: Root::Value(p_merge),
                    path: Vec::new(),
                    mutable: false,
                },
                REF_STRING,
                O,
            );
            let s_res = b.op(
                merge_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(715),
                        link_name: as_str_sym,
                    },
                    args: vec![r_merge],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeStrAsStr),
                },
                REF_STR,
                O,
            );
            match case {
                NegCase::HasDrop => {
                    b.effect(
                        merge_bb,
                        OpKind::Drop {
                            root: Root::Value(p_merge),
                            path: Vec::new(),
                            glue: DropGlue::None,
                        },
                        O,
                    );
                }
                NegCase::NonAsStrUse => {
                    b.effect(
                        merge_bb,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: item(716),
                                link_name: escape_sym,
                            },
                            args: vec![r_merge],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        O,
                    );
                }
                NegCase::BoundaryPostMergeUse => {
                    let r_os = b.op(
                        merge_bb,
                        OpKind::BorrowView {
                            root: Root::Value(outer_str.unwrap()),
                            path: Vec::new(),
                            mutable: true,
                        },
                        REF_MUT_STRING,
                        O,
                    );
                    b.effect(
                        merge_bb,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: item(713),
                                link_name: fmt_write_sym,
                            },
                            args: vec![r_os],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        O,
                    );
                }
                NegCase::BoundaryRawView | NegCase::LoopBackEdge | NegCase::CellHasDrop => {}
            }
            if matches!(case, NegCase::LoopBackEdge) {
                let back_bb = b.block();
                let exit_bb = b.block();
                b.terminate(
                    merge_bb,
                    RTerm::Switch {
                        scrut: cond,
                        scrut_ty: BOOL,
                        cases: vec![SwitchCase::bare(1, back_bb)],
                        default: BlockTarget::bare(exit_bb),
                    },
                );
                let s_back = b.op(
                    back_bb,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: item(712),
                            link_name: new_str_sym,
                        },
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::NativeStrNew),
                    },
                    STRING_TY,
                    O,
                );
                b.terminate(
                    back_bb,
                    RTerm::Goto(BlockTarget::new(merge_bb, vec![s_back])),
                );
                b.terminate(exit_bb, RTerm::Return(Some(s_res)));
            } else {
                b.terminate(merge_bb, RTerm::Return(Some(s_res)));
            }

            let mut func = b.finish();
            func.verify(&interns.types)
                .expect("pre verify String negative case");
            let _ = run_sink(&mut func);
            func.verify(&interns.types)
                .expect("post verify String negative case");
            assert_eq!(
                func.values[func.blocks[merge_bb].params[0]].ty, STRING_TY,
                "negative case {ci} must fail closed and keep String BlockParam"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests single-use Slot Offset + mutable reborrow sinking, multi-use Intrinsic offset remat, and fail-closed guards"
    )]
    fn rematerializes_non_escaping_slot_offsets_and_fails_closed() {
        use crate::jir::repr::{Func, Proj};
        use crate::jir::types::{AdtKind, NominalAbi, PinnedBoundary, StructMeta};
        use mires_object::index_vec::IndexVec;

        let mut interns = mk_world();
        const PAIR: TypeId = TypeId(800);
        const PTR_PAIR: TypeId = TypeId(801);
        const REF_MUT_PAIR: TypeId = TypeId(802);
        const REF_U32: TypeId = TypeId(803);
        const PTR_PTR_PAIR: TypeId = TypeId(804);
        const THIN_PAIR: TypeId = TypeId(805);

        let pair_name = interns.intern_str("Pair");
        let off_sym = interns.intern_str("offset");
        let side_effect_sym = interns.intern_str("side_effect");
        let escape_ptr_sym = interns.intern_str("escape_ptr");

        interns.intern_type(TypeDescriptor {
            id: PAIR,
            name: Some(pair_name),
            kind: TypeKind::Adt {
                def: item(800).definition,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: pair_name,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: U32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Index(1),
                            ty: U32,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                ..js_facts(PAIR)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: PTR_PAIR,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: PAIR,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..js_facts(PTR_PAIR)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: REF_MUT_PAIR,
            name: None,
            kind: TypeKind::Reference {
                pointee: PAIR,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..js_facts(REF_MUT_PAIR)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: REF_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..js_facts(REF_U32)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: PTR_PTR_PAIR,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: PTR_PAIR,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..js_facts(PTR_PTR_PAIR)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: THIN_PAIR,
            name: None,
            kind: TypeKind::Reference {
                pointee: PAIR,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..js_facts(THIN_PAIR)
            },
        });

        let run_sink = |func: &mut Func| -> bool {
            let (changed, _) = FuncMut::track(func, |fm| {
                super::sink_pure_ops_standalone_with_interns(fm, &interns.types, Some(&interns))
            });
            changed
        };

        // 1. Positive A: Single-use `BinaryOp::Offset` + 1-hop mutable `Slot -> Slot` `[Proj::Deref]`
        //    reborrow separated from `StoreThrough` by an intra-block `Call`.
        {
            let sig = Signature {
                arguments: vec![PTR_PAIR, USIZE, PAIR],
                result: U32,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(item(810), sig);
            let entry = FuncBuilder::ENTRY;
            let base = b.param(PTR_PAIR, O);
            let idx = b.param(USIZE, O);
            let val = b.param(PAIR, O);

            let off = b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: base,
                    r: idx,
                    ty: PTR_PAIR,
                },
                PTR_PAIR,
                O,
            );
            let rb = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(off),
                    path: vec![Proj::Deref],
                    mutable: true,
                },
                REF_MUT_PAIR,
                O,
            );
            let ret = b.op(
                entry,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(811),
                        link_name: side_effect_sym,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                O,
            );
            b.effect(entry, OpKind::StoreThrough { ptr: rb, v: val }, O);
            b.terminate(entry, RTerm::Return(Some(ret)));

            let mut func = b.finish();
            func.verify(&interns.types)
                .expect("pre verify single-use Slot Offset");
            assert!(
                run_sink(&mut func),
                "single-use Slot Offset + mutable reborrow must sink past intra-block Call"
            );
            func.verify(&interns.types)
                .expect("post verify single-use Slot Offset");

            let ops = &func.blocks[entry].plain_ops;
            assert_eq!(ops.len(), 4);
            assert!(matches!(ops[0].kind, OpKind::Call { .. }));
            assert!(matches!(
                ops[1].kind,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    ..
                }
            ));
            assert!(matches!(
                ops[2].kind,
                OpKind::BorrowView { mutable: true, .. }
            ));
            assert!(matches!(ops[3].kind, OpKind::StoreThrough { .. }));
            assert!(
                !run_sink(&mut func),
                "single-use Slot Offset sinking must be idempotent"
            );
        }

        // 2. Positive B: Multi-use `Intrinsic("offset")` feeding 3 `[Proj::Deref, ..]` / `Deref`
        //    uses in the same natural loop.
        {
            let sig = Signature {
                arguments: vec![PTR_PAIR, USIZE, BOOL],
                result: U32,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(item(820), sig);
            let entry = FuncBuilder::ENTRY;
            let base = b.param(PTR_PAIR, O);
            let idx = b.param(USIZE, O);
            let keep_going = b.param(BOOL, O);
            let loop_bb = b.block();
            let exit_bb = b.block();

            b.terminate(entry, RTerm::Goto(BlockTarget::bare(loop_bb)));
            let off = b.op(
                loop_bb,
                OpKind::Intrinsic {
                    name: off_sym,
                    types: vec![PTR_PAIR, USIZE],
                    fallback: None,
                    args: vec![base, idx],
                    track_caller: CallerLocation::None,
                },
                PTR_PAIR,
                O,
            );
            b.effect(
                loop_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(811),
                        link_name: side_effect_sym,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            let f0_ref = b.op(
                loop_bb,
                OpKind::BorrowView {
                    root: Root::Value(off),
                    path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
                    mutable: false,
                },
                REF_U32,
                O,
            );
            let f0 = b.op(loop_bb, OpKind::Deref(f0_ref), U32, O);
            let f1_ref = b.op(
                loop_bb,
                OpKind::BorrowView {
                    root: Root::Value(off),
                    path: vec![Proj::Deref, Proj::Field { field: 1, ty: U32 }],
                    mutable: false,
                },
                REF_U32,
                O,
            );
            let f1 = b.op(loop_bb, OpKind::Deref(f1_ref), U32, O);
            let _whole = b.op(loop_bb, OpKind::Deref(off), PAIR, O);
            let sum = b.op(
                loop_bb,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: f0,
                    r: f1,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(
                loop_bb,
                RTerm::Switch {
                    scrut: keep_going,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, loop_bb)],
                    default: BlockTarget::new(exit_bb, vec![sum]),
                },
            );
            let out = b.block_param(exit_bb, U32, O);
            b.terminate(exit_bb, RTerm::Return(Some(out)));

            let mut func = b.finish();
            func.verify(&interns.types)
                .expect("pre verify multi-use Intrinsic offset");
            assert!(
                run_sink(&mut func),
                "multi-use Intrinsic(\"offset\") must rematerialize immediately before each use"
            );
            func.verify(&interns.types)
                .expect("post verify multi-use Intrinsic offset");
            let off_positions: Vec<usize> = func.blocks[loop_bb]
                .plain_ops
                .iter()
                .enumerate()
                .filter_map(|(i, op)| {
                    matches!(op.kind, OpKind::Intrinsic { name, .. } if name == off_sym)
                        .then_some(i)
                })
                .collect();
            assert_eq!(
                off_positions.len(),
                3,
                "each of the 3 non-escaping uses must have its own adjacent Intrinsic(\"offset\")"
            );
            for pos in off_positions {
                let next_op = &func.blocks[loop_bb].plain_ops[pos + 1];
                assert!(
                    matches!(next_op.kind, OpKind::BorrowView { .. } | OpKind::Deref(_)),
                    "each rematerialized offset must be immediately adjacent to its consumer"
                );
            }
            assert!(
                !run_sink(&mut func),
                "multi-use Intrinsic offset rematerialization must be idempotent"
            );
        }

        // 3. Negative A: Escaping `Call` use MUST NOT rematerialize.
        {
            let sig = Signature {
                arguments: vec![PTR_PAIR, USIZE],
                result: U32,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(item(830), sig);
            let entry = FuncBuilder::ENTRY;
            let base = b.param(PTR_PAIR, O);
            let idx = b.param(USIZE, O);
            let off = b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: base,
                    r: idx,
                    ty: PTR_PAIR,
                },
                PTR_PAIR,
                O,
            );
            b.effect(
                entry,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(812),
                        link_name: escape_ptr_sym,
                    },
                    args: vec![off],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            let _v = b.op(entry, OpKind::Deref(off), PAIR, O);
            let c0 = b.op(
                entry,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            b.terminate(entry, RTerm::Return(Some(c0)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify escaping");
            assert!(
                !run_sink(&mut func),
                "escaping Offset used by Call must fail closed"
            );
        }

        // 4. Negative B: Offset defined outside a loop MUST NOT sink into a deeper natural loop.
        {
            let sig = Signature {
                arguments: vec![PTR_PAIR, USIZE, BOOL],
                result: PAIR,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(item(831), sig);
            let entry = FuncBuilder::ENTRY;
            let base = b.param(PTR_PAIR, O);
            let idx = b.param(USIZE, O);
            let keep_going = b.param(BOOL, O);
            let loop_bb = b.block();
            let exit_bb = b.block();

            let off = b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: base,
                    r: idx,
                    ty: PTR_PAIR,
                },
                PTR_PAIR,
                O,
            );
            b.terminate(entry, RTerm::Goto(BlockTarget::bare(loop_bb)));
            let loaded = b.op(loop_bb, OpKind::Deref(off), PAIR, O);
            b.terminate(
                loop_bb,
                RTerm::Switch {
                    scrut: keep_going,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, loop_bb)],
                    default: BlockTarget::new(exit_bb, vec![loaded]),
                },
            );
            let out = b.block_param(exit_bb, PAIR, O);
            b.terminate(exit_bb, RTerm::Return(Some(out)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify loop guard");
            let _ = run_sink(&mut func);
            func.verify(&interns.types).expect("post verify loop guard");
            assert!(
                func.blocks[entry].plain_ops.iter().any(|op| matches!(
                    op.kind,
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        ..
                    }
                )),
                "loop-invariant Offset must stay outside the deeper natural loop"
            );
        }

        // 5. Negative C: Offset stored as the value operand of `StoreThrough` MUST NOT rematerialize.
        {
            let sig = Signature {
                arguments: vec![PTR_PAIR, USIZE, PTR_PTR_PAIR],
                result: U32,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(item(832), sig);
            let entry = FuncBuilder::ENTRY;
            let base = b.param(PTR_PAIR, O);
            let idx = b.param(USIZE, O);
            let dst = b.param(PTR_PTR_PAIR, O);

            let off = b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: base,
                    r: idx,
                    ty: PTR_PAIR,
                },
                PTR_PAIR,
                O,
            );
            let ret = b.op(
                entry,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(811),
                        link_name: side_effect_sym,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                O,
            );
            b.effect(entry, OpKind::StoreThrough { ptr: dst, v: off }, O);
            b.terminate(entry, RTerm::Return(Some(ret)));

            let mut func = b.finish();
            func.verify(&interns.types)
                .expect("pre verify StoreThrough value escape");
            assert!(
                !run_sink(&mut func),
                "Offset stored as StoreThrough value operand escapes and must fail closed"
            );
        }

        // 6. Negative D: 1-hop `[Proj::Deref]` `BorrowView` producing `PointerForm::Thin`
        //    (memory-reading) MUST NOT be treated as a pure `Slot -> Slot` reborrow and cloned
        //    across calls.
        {
            let sig = Signature {
                arguments: vec![PTR_PAIR, USIZE],
                result: PAIR,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(item(833), sig);
            let entry = FuncBuilder::ENTRY;
            let base = b.param(PTR_PAIR, O);
            let idx = b.param(USIZE, O);

            let off = b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: base,
                    r: idx,
                    ty: PTR_PAIR,
                },
                PTR_PAIR,
                O,
            );
            let thin_rb = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(off),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                THIN_PAIR,
                O,
            );
            b.effect(
                entry,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(811),
                        link_name: side_effect_sym,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            let out = b.op(entry, OpKind::Deref(thin_rb), PAIR, O);
            b.terminate(entry, RTerm::Return(Some(out)));

            let mut func = b.finish();
            func.verify(&interns.types)
                .expect("pre verify Thin reborrow guard");
            let _ = run_sink(&mut func);
            func.verify(&interns.types)
                .expect("post verify Thin reborrow guard");
            let call_idx = func.blocks[entry]
                .plain_ops
                .iter()
                .position(|op| matches!(op.kind, OpKind::Call { .. }))
                .expect("call present");
            let thin_idx = func.blocks[entry]
                .plain_ops
                .iter()
                .position(|op| matches!(op.kind, OpKind::BorrowView { .. }))
                .expect("thin view present");
            assert!(
                thin_idx < call_idx,
                "PointerForm::Thin [Proj::Deref] view must NOT sink across intervening Call"
            );
        }
    }

    #[test]
    fn mixed_hot_deref_and_cold_escape_slot_offset_splits_and_sinks_past_guard() {
        let mut interns = mk_world();
        let consume_sym = interns.intern_str("consume_ref");
        const REF_U8: TypeId = TypeId(40);
        interns.intern_type(TypeDescriptor {
            id: REF_U8,
            name: None,
            kind: TypeKind::Reference {
                pointee: U8,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..js_facts(REF_U8)
            },
        });

        let sig = Signature {
            arguments: vec![PTR_CONST_U8, USIZE, U8],
            result: U8,
            abi: AbiSignature {
                parameters: 3,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(item(840), sig);
        let entry = FuncBuilder::ENTRY;
        let cold_bb = b.block();
        let skip_bb = b.block();
        let base = b.param(PTR_CONST_U8, O);
        let idx = b.param(USIZE, O);
        let thresh = b.param(U8, O);

        // Hot block computes `off = Offset(base, idx)` + `rb = BorrowView(off, [Deref])`,
        // checks `byte = Deref(rb) > thresh`, and ONLY calls `consume_ref(rb)` in `cold_bb`!
        let off = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: base,
                r: idx,
                ty: PTR_CONST_U8,
            },
            PTR_CONST_U8,
            O,
        );
        let rb = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(off),
                path: vec![Proj::Deref],
                mutable: false,
            },
            REF_U8,
            O,
        );
        let byte = b.op(entry, OpKind::Deref(rb), U8, O);
        let cond = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Gt,
                l: byte,
                r: thresh,
                ty: U8,
            },
            BOOL,
            O,
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, cold_bb)],
                default: BlockTarget::bare(skip_bb),
            },
        );
        let call_res = b.op(
            cold_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(841),
                    link_name: consume_sym,
                },
                args: vec![rb],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U8,
            O,
        );
        b.terminate(cold_bb, RTerm::Return(Some(call_res)));
        b.terminate(skip_bb, RTerm::Return(Some(byte)));

        let mut func = b.finish();
        func.verify(&interns.types).expect("pre verify");
        let changed = super::sink_pure_ops_standalone(&mut func, &interns.types);
        assert!(
            changed,
            "mixed hot Deref + cold escape Offset must split and sink"
        );
        func.verify(&interns.types).expect("post verify");

        // Original `off` and `rb` must have sunk into `cold_bb` (past the filter branch),
        // while `entry` has ONLY the hot fused `[Offset, BorrowView, Deref]` immediately adjacent!
        assert!(
            func.blocks[cold_bb]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(off)),
            "escaping Offset must sink into cold_bb"
        );
        assert!(
            func.blocks[cold_bb]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(rb)),
            "escaping BorrowView must sink into cold_bb"
        );
        let entry_deref_pos = func.blocks[entry]
            .plain_ops
            .iter()
            .position(|op| matches!(op.kind, OpKind::Deref(_)))
            .expect("entry Deref present");
        assert!(
            entry_deref_pos >= 2
                && matches!(
                    func.blocks[entry].plain_ops[entry_deref_pos - 2].kind,
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        ..
                    }
                )
                && matches!(
                    func.blocks[entry].plain_ops[entry_deref_pos - 1].kind,
                    OpKind::BorrowView { .. }
                ),
            "entry Deref must be immediately preceded by fused [Offset, BorrowView]"
        );

        // Idempotency: a second pass makes zero changes!
        assert!(
            !super::sink_pure_ops_standalone(&mut func, &interns.types),
            "mixed hot/cold split must be idempotent"
        );
    }

    #[test]
    fn non_escaping_slot_index_view_with_multiple_derefs_rematerializes_for_fusion() {
        let mut interns = mk_world();
        const REF_U8: TypeId = TypeId(41);
        interns.intern_type(TypeDescriptor {
            id: REF_U8,
            name: None,
            kind: TypeKind::Reference {
                pointee: U8,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..js_facts(REF_U8)
            },
        });
        let sig = Signature {
            arguments: vec![REF_SLICE_U8, USIZE],
            result: U8,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(item(842), sig);
        let entry = FuncBuilder::ENTRY;
        let slice = b.param(REF_SLICE_U8, O);
        let idx = b.param(USIZE, O);
        let item_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(slice),
                path: vec![Proj::Deref, Proj::Index(idx)],
                mutable: false,
            },
            REF_U8,
            O,
        );
        let a = b.op(entry, OpKind::Deref(item_ref), U8, O);
        let b_val = b.op(entry, OpKind::Deref(item_ref), U8, O);
        let sum = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: a,
                r: b_val,
                ty: U8,
            },
            U8,
            O,
        );
        b.terminate(entry, RTerm::Return(Some(sum)));

        let mut func = b.finish();
        func.verify(&interns.types).expect("pre verify");
        assert!(
            super::sink_pure_ops_standalone(&mut func, &interns.types),
            "2-use non-escaping Slot BorrowView([Deref, Index]) must rematerialize before each Deref"
        );
        func.verify(&interns.types).expect("post verify");
        let deref_positions: Vec<usize> = func.blocks[entry]
            .plain_ops
            .iter()
            .enumerate()
            .filter_map(|(i, op)| matches!(op.kind, OpKind::Deref(_)).then_some(i))
            .collect();
        assert_eq!(deref_positions.len(), 2);
        for pos in deref_positions {
            assert!(
                pos >= 1
                    && matches!(
                        func.blocks[entry].plain_ops[pos - 1].kind,
                        OpKind::BorrowView { .. }
                    ),
                "each Deref must be immediately preceded by its own fused BorrowView"
            );
        }
        assert!(
            !super::sink_pure_ops_standalone(&mut func, &interns.types),
            "rematerialized Slot views must be idempotent"
        );
    }

    #[test]
    fn sinks_cold_rc_new_zst_pointer_coercion_and_aggregate_into_guard_and_fails_closed() {
        use mires_object::jir::semantic::StandardOperation;
        use mires_object::jir::types::{
            AdtKind, DropKind, HeapAllocator, NominalAbi, PinnedBoundary, StructCandidate,
            StructMeta,
        };

        const RC_UNIT: TypeId = TypeId(50);
        const RC_DYN: TypeId = TypeId(51);
        const HOOK: TypeId = TypeId(52);

        let mut interns = mk_world();
        let align8 = NonZeroU64::new(8).unwrap();
        let rc_sym = interns.intern_str("rc_new");
        let consume_sym = interns.intern_str("consume_hook");
        let rc_name = interns.intern_str("Rc");
        let hook_name = interns.intern_str("Hook");
        let mut rc_layout = LayoutFacts::sized(8, align8);
        rc_layout.drop = DropKind::Own;

        for (id, hash) in [(RC_UNIT, 501u64), (RC_DYN, 502u64)] {
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 7,
                        local_hash: hash,
                    },
                    args: vec![UNIT],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: rc_name,
                        fields: mires_object::index_vec::IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::Rc(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: rc_layout,
                js: js_facts(id),
            });
        }
        let mut hook_layout = LayoutFacts::sized(8, align8);
        hook_layout.drop = DropKind::Structural;
        interns.intern_type(TypeDescriptor {
            id: HOOK,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 503,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: hook_name,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: RC_DYN,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: hook_layout,
            js: JsFacts {
                is_indirect: true,
                ..js_facts(HOOK)
            },
        });

        let build = |use_in_both: bool| {
            let mut b = FuncBuilder::new(
                item(850 + u64::from(use_in_both)),
                Signature {
                    arguments: vec![BOOL],
                    result: U32,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let entry = FuncBuilder::ENTRY;
            let is_null = b.param(BOOL, O);
            let zst = b.op(entry, OpKind::Const(ConstTree::Unit), UNIT, O);
            let rc_val = b.op(
                entry,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(855),
                        link_name: rc_sym,
                    },
                    args: vec![zst],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcNew),
                },
                RC_UNIT,
                O,
            );
            let fat_rc = b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: rc_val,
                    from: RC_UNIT,
                    to: RC_DYN,
                },
                RC_DYN,
                O,
            );
            let hook = b.op(
                entry,
                OpKind::Aggregate {
                    ty: HOOK,
                    variant: 0,
                    active_field: None,
                    fields: vec![fat_rc],
                },
                HOOK,
                O,
            );
            let cold_bb = b.block();
            let hot_bb = b.block();
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: is_null,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, cold_bb)],
                    default: BlockTarget::bare(hot_bb),
                },
            );
            let r_cold = b.op(
                cold_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(856),
                        link_name: consume_sym,
                    },
                    args: vec![hook],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                O,
            );
            b.terminate(cold_bb, RTerm::Return(Some(r_cold)));
            if use_in_both {
                let r_hot = b.op(
                    hot_bb,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: item(856),
                            link_name: consume_sym,
                        },
                        args: vec![hook],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    U32,
                    O,
                );
                b.terminate(hot_bb, RTerm::Return(Some(r_hot)));
            } else {
                let z = b.op(
                    hot_bb,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W32,
                    }),
                    U32,
                    O,
                );
                b.terminate(hot_bb, RTerm::Return(Some(z)));
            }
            (b.finish(), entry, cold_bb, rc_val, fat_rc, hook)
        };

        // 1. Positive: cold-only RcNew(ZST) + PointerCoercion + Aggregate all sink into `cold_bb`.
        {
            let (mut func, entry, cold_bb, rc_val, fat_rc, hook) = build(false);
            func.verify(&interns.types).expect("pre verify");
            assert!(
                sink_pure_ops_standalone(&mut func, &interns.types),
                "cold RcNew(ZST) + PointerCoercion + Aggregate must sink into cold_bb"
            );
            func.verify(&interns.types).expect("post verify");
            for v in [rc_val, fat_rc, hook] {
                assert!(
                    func.blocks[cold_bb]
                        .plain_ops
                        .iter()
                        .any(|op| op.result == Some(v)),
                    "{v:?} must sink into cold_bb"
                );
                assert!(
                    !func.blocks[entry]
                        .plain_ops
                        .iter()
                        .any(|op| op.result == Some(v)),
                    "{v:?} must leave entry"
                );
            }
        }

        // 2. Negative: used in both branches -> fails closed, nothing sinks out of `entry`.
        {
            let (mut func, entry, _cold_bb, rc_val, fat_rc, hook) = build(true);
            func.verify(&interns.types).expect("pre verify neg");
            assert!(
                !sink_pure_ops_standalone(&mut func, &interns.types),
                "shared RcNew/PointerCoercion/Aggregate must NOT sink"
            );
            for v in [rc_val, fat_rc, hook] {
                assert!(
                    func.blocks[entry]
                        .plain_ops
                        .iter()
                        .any(|op| op.result == Some(v)),
                    "{v:?} must stay in entry"
                );
            }
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "positive direct RcDeref and fail-closed indirect Rc test sharing type-table setup"
    )]
    fn rematerializes_slot_view_for_readonly_direct_rc_deref_and_fails_closed_on_indirect() {
        use mires_object::jir::semantic::StandardOperation;
        use mires_object::jir::types::{
            AdtKind, DropKind, HeapAllocator, NominalAbi, PinnedBoundary, StructCandidate,
            StructMeta,
        };

        const NODE: TypeId = TypeId(60);
        const RC_NODE: TypeId = TypeId(61);
        const SLICE_RC: TypeId = TypeId(62);
        const REF_SLICE_RC: TypeId = TypeId(63);
        const REF_RC: TypeId = TypeId(64);
        const REF_NODE: TypeId = TypeId(65);

        let build_and_run = |rc_is_indirect: bool| {
            let mut interns = mk_world();
            let align8 = NonZeroU64::new(8).unwrap();
            let rc_deref_sym = interns.intern_str("rc_deref");
            let cold_sym = interns.intern_str("cold_use");
            let node_name = interns.intern_str("Node");
            let rc_name = interns.intern_str("Rc");

            interns.intern_type(TypeDescriptor {
                id: NODE,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 7,
                        local_hash: 600,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: node_name,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: U32,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                js: JsFacts {
                    is_indirect: true,
                    ..js_facts(NODE)
                },
            });
            let mut rc_layout = LayoutFacts::sized(8, align8);
            rc_layout.drop = DropKind::Own;
            interns.intern_type(TypeDescriptor {
                id: RC_NODE,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 7,
                        local_hash: 601,
                    },
                    args: vec![NODE],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: rc_name,
                        fields: mires_object::index_vec::IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::Rc(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: rc_layout,
                js: JsFacts {
                    is_indirect: rc_is_indirect,
                    ..js_facts(RC_NODE)
                },
            });
            interns.intern_type(TypeDescriptor {
                id: SLICE_RC,
                name: None,
                kind: TypeKind::Slice(RC_NODE),
                layout: LayoutFacts::default(),
                js: js_facts(SLICE_RC),
            });
            interns.intern_type(TypeDescriptor {
                id: REF_SLICE_RC,
                name: None,
                kind: TypeKind::Reference {
                    pointee: SLICE_RC,
                    mutable: false,
                },
                layout: LayoutFacts::sized(16, align8),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::FatSlice),
                    ..js_facts(REF_SLICE_RC)
                },
            });
            interns.intern_type(TypeDescriptor {
                id: REF_RC,
                name: None,
                kind: TypeKind::Reference {
                    pointee: RC_NODE,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, align8),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Slot),
                    ..js_facts(REF_RC)
                },
            });
            interns.intern_type(TypeDescriptor {
                id: REF_NODE,
                name: None,
                kind: TypeKind::Reference {
                    pointee: NODE,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, align8),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Thin),
                    ..js_facts(REF_NODE)
                },
            });

            let mut b = FuncBuilder::new(
                item(860 + u64::from(rc_is_indirect)),
                Signature {
                    arguments: vec![REF_SLICE_RC, USIZE, U32],
                    result: U32,
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                },
            );
            let entry = FuncBuilder::ENTRY;
            let slice = b.param(REF_SLICE_RC, O);
            let idx = b.param(USIZE, O);
            let limit = b.param(U32, O);
            let slot_view = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(slice),
                    path: vec![Proj::Deref, Proj::Index(idx)],
                    mutable: false,
                },
                REF_RC,
                O,
            );
            let node_ref = b.op(
                entry,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(865),
                        link_name: rc_deref_sym,
                    },
                    args: vec![slot_view],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcDeref),
                },
                REF_NODE,
                O,
            );
            let node_val = b.op(entry, OpKind::Deref(node_ref), NODE, O);
            let size = b.op(
                entry,
                OpKind::Field {
                    base: node_val,
                    variant: None,
                    field: 0,
                },
                U32,
                O,
            );
            let cond = b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: size,
                    r: limit,
                    ty: U32,
                },
                BOOL,
                O,
            );
            let cold_bb = b.block();
            let skip_bb = b.block();
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, cold_bb)],
                    default: BlockTarget::bare(skip_bb),
                },
            );
            let cold_res = b.op(
                cold_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(866),
                        link_name: cold_sym,
                    },
                    args: vec![slot_view],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                O,
            );
            b.terminate(cold_bb, RTerm::Return(Some(cold_res)));
            b.terminate(skip_bb, RTerm::Return(Some(size)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify rc_deref");
            let changed = sink_pure_ops_standalone(&mut func, &interns.types);
            func.verify(&interns.types).expect("post verify rc_deref");
            (func, changed, entry, cold_bb, slot_view)
        };

        // 1. Positive: direct (`!is_indirect`) `Rc` splits hot `RcDeref` and sinks `slot_view` into `cold_bb`.
        let (func, changed, entry, cold_bb, slot_view) = build_and_run(false);
        assert!(
            changed,
            "direct RcDeref must split and sink escaping slot_view"
        );
        assert!(
            func.blocks[cold_bb]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(slot_view)),
            "escaping slot_view must sink into cold_bb"
        );
        let rc_pos = func.blocks[entry]
            .plain_ops
            .iter()
            .position(|op| {
                matches!(
                    op.kind,
                    OpKind::Call {
                        semantic: CallSemantic::Standard(StandardOperation::RcDeref),
                        ..
                    }
                )
            })
            .expect("entry RcDeref present");
        assert!(
            rc_pos >= 1
                && matches!(
                    func.blocks[entry].plain_ops[rc_pos - 1].kind,
                    OpKind::BorrowView { .. }
                ),
            "entry RcDeref must be preceded by its own rematerialized BorrowView"
        );

        // 2. Negative: indirect (non-rcfree) `Rc` MUST fail closed!
        let (func_neg, changed_neg, entry_neg, cold_neg, slot_neg) = build_and_run(true);
        assert!(
            !changed_neg,
            "indirect non-rcfree Rc must fail closed in view rematerialization"
        );
        assert!(
            func_neg.blocks[entry_neg]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(slot_neg))
                && !func_neg.blocks[cold_neg]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(slot_neg)),
            "indirect Rc slot_view must remain pinned in entry"
        );
    }

    #[test]
    fn sinks_cold_single_store_cell_across_readonly_borrow_views_and_fails_closed() {
        use mires_object::jir::types::{AdtKind, NominalAbi, PinnedBoundary, StructMeta};

        const STATE: TypeId = TypeId(70);
        const REF_STATE: TypeId = TypeId(71);
        const MUT_REF_STATE: TypeId = TypeId(72);
        const REF_U32_T: TypeId = TypeId(73);
        const RAW_STATE: TypeId = TypeId(74);

        enum Mode {
            ReadOnlyDerefAndField,
            MutBorrow,
            NonFreezeCell,
            RawView,
        }

        let run_case = |mode: Mode| {
            let mut interns = mk_world();
            let align4 = NonZeroU64::new(4).unwrap();
            let align8 = NonZeroU64::new(8).unwrap();
            let escape_sym = interns.intern_str("escape_cell");
            let state_name = interns.intern_str("State");

            let is_freeze = !matches!(mode, Mode::NonFreezeCell);
            interns.intern_type(TypeDescriptor {
                id: STATE,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 7,
                        local_hash: 700,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: state_name,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: U32,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(4, align4),
                js: JsFacts {
                    is_indirect: true,
                    is_freeze,
                    ..js_facts(STATE)
                },
            });
            for (id, pointee, mutable, is_raw) in [
                (REF_STATE, STATE, false, false),
                (MUT_REF_STATE, STATE, true, false),
                (REF_U32_T, U32, false, false),
                (RAW_STATE, STATE, false, true),
            ] {
                interns.intern_type(TypeDescriptor {
                    id,
                    name: None,
                    kind: if is_raw {
                        TypeKind::RawPointer { pointee, mutable }
                    } else {
                        TypeKind::Reference { pointee, mutable }
                    },
                    layout: LayoutFacts::sized(8, align8),
                    js: JsFacts {
                        shape: JsShape::Pointer(PointerForm::Thin),
                        is_freeze: true,
                        ..js_facts(id)
                    },
                });
            }

            let mut b = FuncBuilder::new(
                item(870),
                Signature {
                    arguments: vec![STATE, BOOL],
                    result: U32,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let entry = FuncBuilder::ENTRY;
            let init = b.param(STATE, O);
            let err_flag = b.param(BOOL, O);
            let cell = b.cell(STATE, true, O);
            b.effect(entry, OpKind::CellAlloc(cell), O);
            b.effect(entry, OpKind::CellStore { cell, v: init }, O);

            let hot_val = match mode {
                Mode::ReadOnlyDerefAndField | Mode::NonFreezeCell => {
                    let bv = b.op(
                        entry,
                        OpKind::BorrowView {
                            root: Root::Cell(cell),
                            path: vec![Proj::Field { field: 0, ty: U32 }],
                            mutable: false,
                        },
                        REF_U32_T,
                        O,
                    );
                    b.op(entry, OpKind::Deref(bv), U32, O)
                }
                Mode::MutBorrow => {
                    let bv = b.op(
                        entry,
                        OpKind::BorrowView {
                            root: Root::Cell(cell),
                            path: Vec::new(),
                            mutable: true,
                        },
                        MUT_REF_STATE,
                        O,
                    );
                    let st = b.op(entry, OpKind::Deref(bv), STATE, O);
                    b.op(
                        entry,
                        OpKind::Field {
                            base: st,
                            variant: None,
                            field: 0,
                        },
                        U32,
                        O,
                    )
                }
                Mode::RawView => {
                    let rv = b.op(
                        entry,
                        OpKind::RawView {
                            root: Root::Cell(cell),
                            path: Vec::new(),
                            mutable: false,
                        },
                        RAW_STATE,
                        O,
                    );
                    let st = b.op(entry, OpKind::Deref(rv), STATE, O);
                    b.op(
                        entry,
                        OpKind::Field {
                            base: st,
                            variant: None,
                            field: 0,
                        },
                        U32,
                        O,
                    )
                }
            };
            let cold_err = b.block();
            let hot_ok = b.block();
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: err_flag,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, cold_err)],
                    default: BlockTarget::bare(hot_ok),
                },
            );
            let esc_ptr = b.op(
                cold_err,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: true,
                },
                MUT_REF_STATE,
                O,
            );
            let esc_res = b.op(
                cold_err,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(871),
                        link_name: escape_sym,
                    },
                    args: vec![esc_ptr],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                O,
            );
            b.terminate(cold_err, RTerm::Return(Some(esc_res)));
            b.terminate(hot_ok, RTerm::Return(Some(hot_val)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify cell sink");
            let changed = sink_pure_ops_standalone(&mut func, &interns.types);
            func.verify(&interns.types).expect("post verify cell sink");
            (func, changed, entry, cold_err)
        };

        // 1. Positive: read-only Freeze `BorrowView(Cell, [Field(0)], false) -> Deref` forwards
        //    to `Field(init, 0)` and sinks `CellStore` into `cold_err`.
        {
            let (func, changed, entry, cold_err) = run_case(Mode::ReadOnlyDerefAndField);
            assert!(
                changed,
                "read-only BorrowView on single-store Freeze cell must sink CellStore"
            );
            assert!(
                !func.blocks[entry]
                    .plain_ops
                    .iter()
                    .any(|op| matches!(op.kind, OpKind::CellStore { .. })),
                "CellStore must leave entry"
            );
            assert!(
                func.blocks[cold_err]
                    .plain_ops
                    .iter()
                    .any(|op| matches!(op.kind, OpKind::CellStore { .. })),
                "CellStore must sink into cold_err"
            );
        }

        // 2-4. Negatives: `&mut` borrow, non-Freeze `UnsafeCell`, and `RawView` MUST fail closed
        //      on cold `CellStore` sinking and read-only `Deref` forwarding (even if a downstream
        //      pure/read-only `Field(st, 0)` projection sinks into `hot_ok`).
        for (label, mode) in [
            ("mutable BorrowView", Mode::MutBorrow),
            ("non-Freeze UnsafeCell", Mode::NonFreezeCell),
            ("RawView", Mode::RawView),
        ] {
            let expect_no_change = matches!(mode, Mode::NonFreezeCell);
            let (func, changed, entry, cold_err) = run_case(mode);
            if expect_no_change {
                assert!(!changed, "{label} must fail closed");
            }
            assert!(
                func.blocks[entry]
                    .plain_ops
                    .iter()
                    .any(|op| matches!(op.kind, OpKind::CellStore { .. }))
                    && func.blocks[entry]
                        .plain_ops
                        .iter()
                        .any(|op| matches!(op.kind, OpKind::Deref(_)))
                    && !func.blocks[cold_err]
                        .plain_ops
                        .iter()
                        .any(|op| matches!(op.kind, OpKind::CellStore { .. })),
                "{label} must keep CellStore and Deref in entry"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies Binary::Offset + Transmute chain Mode B splitting for nodes_between and fail-closed mutable/mismatched negatives"
    )]
    fn rematerializes_and_sinks_binary_offset_transmute_chain_and_fails_closed() {
        use crate::jir::semantic::StandardOperation;
        use mires_object::jir::types::{
            AdtKind, FieldIdx, HeapAllocator, NominalAbi, PinnedBoundary, StructCandidate,
            StructMeta, TransparentField,
        };

        const RC_CONTENT: TypeId = TypeId(80);
        const NODE: TypeId = TypeId(81);
        const PTR_CONST_NODE: TypeId = TypeId(82);
        const NONNULL_NODE: TypeId = TypeId(83);
        const REF_NODE: TypeId = TypeId(84);
        const MUT_REF_NODE: TypeId = TypeId(85);
        const REF_RC: TypeId = TypeId(86);
        const REF_U32_THIN: TypeId = TypeId(87);
        const REF_U32_SLOT: TypeId = TypeId(88);

        enum Case {
            ImmutableNodesBetween,
            MutableRefTarget,
            MismatchedPointeeTransmute,
        }

        let run_case = |case: Case| {
            let mut interns = mk_world();
            let align8 = NonZeroU64::new(8).unwrap();
            let cb_sym = interns.intern_str("callback");
            let rc_deref_sym = interns.intern_str("rc_deref");
            let rc_name = interns.intern_str("RcContent");
            let node_name = interns.intern_str("Node");
            let nonnull_name = interns.intern_str("NonNullNode");

            interns.intern_type(TypeDescriptor {
                id: RC_CONTENT,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 7,
                        local_hash: 800,
                    },
                    args: vec![U32],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: rc_name,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: U32,
                            offset: 0,
                        }]),
                        meta: StructMeta {
                            candidate: StructCandidate::Rc(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(8, align8),
                js: JsFacts {
                    is_indirect: false,
                    needs_clone: false,
                    ..js_facts(RC_CONTENT)
                },
            });
            interns.intern_type(TypeDescriptor {
                id: NODE,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 7,
                        local_hash: 810,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: node_name,
                        fields: mires_object::index_vec::IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: RC_CONTENT,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Index(1),
                                ty: U32,
                                offset: 8,
                            },
                        ]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(16, align8),
                js: JsFacts {
                    is_indirect: true,
                    needs_clone: true,
                    ..js_facts(NODE)
                },
            });
            interns.intern_type(TypeDescriptor {
                id: PTR_CONST_NODE,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: NODE,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, align8),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Slot),
                    ..js_facts(PTR_CONST_NODE)
                },
            });
            interns.intern_type(TypeDescriptor {
                id: NONNULL_NODE,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 7,
                        local_hash: 830,
                    },
                    args: vec![NODE],
                    abi: NominalAbi::Transparent,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: nonnull_name,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: PTR_CONST_NODE,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(8, align8),
                js: JsFacts {
                    shape: JsShape::Pointer(PointerForm::Slot),
                    transparent: Some(TransparentField {
                        field: FieldIdx(0),
                        ty: PTR_CONST_NODE,
                    }),
                    peeled: PTR_CONST_NODE,
                    ..js_facts(NONNULL_NODE)
                },
            });
            for (id, pointee, mutable, form) in [
                (REF_NODE, NODE, false, PointerForm::Slot),
                (MUT_REF_NODE, NODE, true, PointerForm::Slot),
                (REF_RC, RC_CONTENT, false, PointerForm::Thin),
                (REF_U32_THIN, U32, false, PointerForm::Thin),
                (REF_U32_SLOT, U32, false, PointerForm::Slot),
            ] {
                interns.intern_type(TypeDescriptor {
                    id,
                    name: None,
                    kind: TypeKind::Reference { pointee, mutable },
                    layout: LayoutFacts::sized(8, align8),
                    js: JsFacts {
                        shape: JsShape::Pointer(form),
                        ..js_facts(id)
                    },
                });
            }

            let target_ref_ty = match case {
                Case::ImmutableNodesBetween => REF_NODE,
                Case::MutableRefTarget => MUT_REF_NODE,
                Case::MismatchedPointeeTransmute => REF_U32_SLOT,
            };

            let mut b = FuncBuilder::new(
                item(880),
                Signature {
                    arguments: vec![NONNULL_NODE, USIZE, U32],
                    result: U32,
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                },
            );
            let entry = FuncBuilder::ENTRY;
            let v15 = b.param(NONNULL_NODE, O);
            let v18 = b.param(USIZE, O);
            let limit = b.param(U32, O);
            let v22 = b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: v15,
                    from: NONNULL_NODE,
                    to: PTR_CONST_NODE,
                },
                PTR_CONST_NODE,
                O,
            );
            let v23 = b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: v22,
                    r: v18,
                    ty: PTR_CONST_NODE,
                },
                PTR_CONST_NODE,
                O,
            );
            let v24 = b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: v23,
                    from: PTR_CONST_NODE,
                    to: NONNULL_NODE,
                },
                NONNULL_NODE,
                O,
            );
            let v25 = b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: v24,
                    from: NONNULL_NODE,
                    to: target_ref_ty,
                },
                target_ref_ty,
                O,
            );

            let hot_size = match case {
                Case::ImmutableNodesBetween | Case::MutableRefTarget => {
                    let rc_ptr = b.op(
                        entry,
                        OpKind::BorrowView {
                            root: Root::Value(v25),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 0,
                                    ty: RC_CONTENT,
                                },
                            ],
                            mutable: false,
                        },
                        REF_RC,
                        O,
                    );
                    let _rc_inner = b.op(
                        entry,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: item(881),
                                link_name: rc_deref_sym,
                            },
                            args: vec![rc_ptr],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Standard(StandardOperation::RcDeref),
                        },
                        REF_U32_THIN,
                        O,
                    );
                    let sz_ptr = b.op(
                        entry,
                        OpKind::BorrowView {
                            root: Root::Value(v25),
                            path: vec![Proj::Deref, Proj::Field { field: 1, ty: U32 }],
                            mutable: false,
                        },
                        REF_U32_THIN,
                        O,
                    );
                    b.op(entry, OpKind::Deref(sz_ptr), U32, O)
                }
                Case::MismatchedPointeeTransmute => b.op(entry, OpKind::Deref(v25), U32, O),
            };
            let cond = b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: hot_size,
                    r: limit,
                    ty: U32,
                },
                BOOL,
                O,
            );
            let cold_bb = b.block();
            let skip_bb = b.block();
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, cold_bb)],
                    default: BlockTarget::bare(skip_bb),
                },
            );
            let moved_arg = b.op(cold_bb, OpKind::Move(v25), target_ref_ty, O);
            let cb_res = b.op(
                cold_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(882),
                        link_name: cb_sym,
                    },
                    args: vec![moved_arg],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                O,
            );
            b.terminate(cold_bb, RTerm::Return(Some(cb_res)));
            b.terminate(skip_bb, RTerm::Return(Some(hot_size)));

            let mut func = b.finish();
            func.verify(&interns.types)
                .expect("pre verify offset chain");
            let changed = sink_pure_ops_standalone(&mut func, &interns.types);
            func.verify(&interns.types)
                .expect("post verify offset chain");
            (func, changed, entry, cold_bb, v23, v24, v25)
        };

        // 1. Positive (`nodes_between`): immutable `Offset -> Transmute -> Transmute` splits hot
        //    `BorrowView([Deref, Field])` reads and sinks the escaping `v23, v24, v25` chain strictly
        //    inside `cold_bb`.
        let (func, changed, entry, cold_bb, v23, v24, v25) = run_case(Case::ImmutableNodesBetween);
        assert!(
            changed,
            "immutable Offset+Transmute chain must split and sink"
        );
        for sunk_v in [v23, v24, v25] {
            assert!(
                func.blocks[cold_bb]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(sunk_v)),
                "escaping offset-chain value {sunk_v:?} must sink into cold_bb"
            );
            assert!(
                !func.blocks[entry]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(sunk_v)),
                "escaping offset-chain value {sunk_v:?} must leave entry"
            );
        }

        // 2-3. Negatives: `&mut` target and mismatched-pointee `Transmute` MUST fail closed!
        for (label, case) in [
            ("mutable &mut Node", Case::MutableRefTarget),
            (
                "mismatched pointee Transmute",
                Case::MismatchedPointeeTransmute,
            ),
        ] {
            let (func_neg, _changed_neg, entry_neg, cold_neg, v23_neg, _, v25_neg) = run_case(case);
            assert!(
                func_neg.blocks[entry_neg]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(v23_neg))
                    && !func_neg.blocks[cold_neg]
                        .plain_ops
                        .iter()
                        .any(|op| op.result == Some(v25_neg)),
                "{label} must fail closed and keep offset chain in entry"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests positive Mode B rematerialization with cold Move/mixed RcDeref and fail-closed negatives"
    )]
    fn rematerializes_indexed_slice_view_with_cold_move_and_mixed_rc_deref_subtree() {
        use mires_object::jir::semantic::StandardOperation;
        use mires_object::jir::types::{
            AdtKind, FieldIdx, NominalAbi, PinnedBoundary, StructCandidate, StructMeta,
            TransparentField,
        };

        const RC_INNER: TypeId = TypeId(70);
        const NODE_WRAP: TypeId = TypeId(71);
        const SLICE_NODE: TypeId = TypeId(72);
        const REF_SLICE_NODE: TypeId = TypeId(73);
        const REF_NODE: TypeId = TypeId(74);
        const REF_RC: TypeId = TypeId(75);
        const REF_INNER: TypeId = TypeId(76);
        const MUT_REF_NODE: TypeId = TypeId(77);

        let align8 = NonZeroU64::new(8).unwrap();
        let align4 = NonZeroU64::new(4).unwrap();
        let mut interns = Interns::default();
        let rc_name = interns.intern_str("Rc");
        let node_name = interns.intern_str("Node");
        let rc_deref_sym = interns.intern_str("rc_deref");
        let visit_sym = interns.intern_str("visit");

        for (id, kind, size, align) in [
            (UNIT, TypeKind::Tuple(Vec::new()), 0, NonZeroU64::MIN),
            (BOOL, TypeKind::Bool, 1, NonZeroU64::MIN),
            (
                U32,
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                4,
                align4,
            ),
            (
                USIZE,
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                4,
                align4,
            ),
        ] {
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind,
                layout: if size == 0 {
                    LayoutFacts::zst()
                } else {
                    LayoutFacts::sized(size, align)
                },
                js: js_facts(id),
            });
        }
        interns.intern_type(TypeDescriptor {
            id: RC_INNER,
            name: Some(rc_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 70,
                },
                args: vec![U32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: rc_name,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(
                            mires_object::jir::types::HeapAllocator::Global,
                        ),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(8, align8),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                ..js_facts(RC_INNER)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: NODE_WRAP,
            name: Some(node_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 71,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: node_name,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: RC_INNER,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, align8),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                peeled: RC_INNER,
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: RC_INNER,
                }),
                ..js_facts(NODE_WRAP)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: SLICE_NODE,
            name: None,
            kind: TypeKind::Slice(NODE_WRAP),
            layout: LayoutFacts::unsized_layout(0, align8),
            js: js_facts(SLICE_NODE),
        });
        interns.intern_type(TypeDescriptor {
            id: REF_SLICE_NODE,
            name: None,
            kind: TypeKind::Reference {
                pointee: SLICE_NODE,
                mutable: false,
            },
            layout: LayoutFacts::sized(16, align8),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..js_facts(REF_SLICE_NODE)
            },
        });
        for (id, pointee, mutable, form) in [
            (REF_NODE, NODE_WRAP, false, PointerForm::Slot),
            (MUT_REF_NODE, NODE_WRAP, true, PointerForm::Slot),
            (REF_RC, RC_INNER, false, PointerForm::Slot),
            (REF_INNER, U32, false, PointerForm::Thin),
        ] {
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference { pointee, mutable },
                layout: LayoutFacts::sized(8, align8),
                js: JsFacts {
                    shape: JsShape::Pointer(form),
                    ..js_facts(id)
                },
            });
        }

        #[derive(Clone, Copy)]
        enum Mode {
            PositiveColdMoveAndSharedSubtree,
            NegativeMovedIndex,
            NegativeMutableView,
        }

        let run_case = |mode: Mode| {
            let mut b = FuncBuilder::new(
                item(890),
                Signature {
                    arguments: vec![REF_SLICE_NODE, USIZE, BOOL],
                    result: U32,
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                },
            );
            let entry = FuncBuilder::ENTRY;
            let cold = b.block();
            let skip = b.block();
            let slice = b.param(REF_SLICE_NODE, O);
            let idx = b.param(USIZE, O);
            let flag = b.param(BOOL, O);

            let is_mut = matches!(mode, Mode::NegativeMutableView);
            let h_ty = if is_mut { MUT_REF_NODE } else { REF_NODE };
            let h = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(slice),
                    path: vec![Proj::Deref, Proj::Index(idx)],
                    mutable: is_mut,
                },
                h_ty,
                O,
            );
            let h0 = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(h),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: RC_INNER,
                        },
                    ],
                    mutable: false,
                },
                REF_RC,
                O,
            );
            let hot_ref = b.op(
                entry,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(891),
                        link_name: rc_deref_sym,
                    },
                    args: vec![h0],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcDeref),
                },
                REF_INNER,
                O,
            );
            let hot_val = b.op(entry, OpKind::Deref(hot_ref), U32, O);
            if matches!(mode, Mode::NegativeMovedIndex) {
                let _moved_idx = b.op(entry, OpKind::Move(idx), USIZE, O);
            }
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: flag,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, cold)],
                    default: BlockTarget::bare(skip),
                },
            );

            // Cold branch reuses shared `h0` for a second `RcDeref` AND moves `h` into a call!
            let cold_ref = b.op(
                cold,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(891),
                        link_name: rc_deref_sym,
                    },
                    args: vec![h0],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcDeref),
                },
                REF_INNER,
                O,
            );
            let cold_val = b.op(cold, OpKind::Deref(cold_ref), U32, O);
            let h_moved = b.op(cold, OpKind::Move(h), h_ty, O);
            let visited = b.op(
                cold,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(892),
                        link_name: visit_sym,
                    },
                    args: vec![h_moved, cold_val],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                O,
            );
            b.terminate(cold, RTerm::Return(Some(visited)));
            b.terminate(skip, RTerm::Return(Some(hot_val)));

            let mut func = b.finish();
            func.verify(&interns.types)
                .expect("pre verify indexed slice remat");
            let changed = sink_pure_ops_standalone(&mut func, &interns.types);
            func.verify(&interns.types)
                .expect("post verify indexed slice remat");
            (func, changed, entry, cold, h, h0)
        };

        // Positive: `h` and shared transparent `h0` both sink into `cold`, while hot `RcDeref`
        // rematerializes its own adjacent `[Deref, Index(idx), Field(0)]` view in `entry`.
        let (func, changed, entry, cold, h, h0) = run_case(Mode::PositiveColdMoveAndSharedSubtree);
        assert!(
            changed,
            "indexed slice view with cold Move + mixed RcDeref subtree must remat & sink"
        );
        for sunk in [h, h0] {
            assert!(
                func.blocks[cold]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(sunk))
                    && !func.blocks[entry]
                        .plain_ops
                        .iter()
                        .any(|op| op.result == Some(sunk)),
                "escaping view {sunk:?} must sink strictly into cold block"
            );
        }

        // Negatives: moved index or mutable BorrowView MUST fail closed and keep `h` in `entry`.
        for (label, mode) in [
            ("moved index", Mode::NegativeMovedIndex),
            ("mutable BorrowView", Mode::NegativeMutableView),
        ] {
            let (func_neg, _, entry_neg, cold_neg, h_neg, _) = run_case(mode);
            assert!(
                func_neg.blocks[entry_neg]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(h_neg))
                    && !func_neg.blocks[cold_neg]
                        .plain_ops
                        .iter()
                        .any(|op| op.result == Some(h_neg)),
                "{label} must fail closed and keep h in entry"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests Wave 6 dead-Copy remat unlock, live-Copy fail-closed, and dominated slot NativeRcDeref forwarding"
    )]
    fn wave6_dead_copy_remat_and_dominated_slot_rc_deref_forwarding() {
        use mires_object::jir::semantic::StandardOperation;
        use mires_object::jir::types::{
            AdtKind, EnumMeta, EnumTagLayout, FieldIdx, HeapAllocator, NominalAbi, PinnedBoundary,
            SpecializedEnumRepr, StructCandidate, StructMeta, TransparentField, VariantDescriptor,
            VariantIdx, WireEnumRepr,
        };

        const RC_INNER: TypeId = TypeId(80);
        const OPT_RC: TypeId = TypeId(81);
        const SLICE_RC: TypeId = TypeId(82);
        const REF_SLICE_RC: TypeId = TypeId(83);
        const REF_RC: TypeId = TypeId(84);
        const RAW_OPT_RC: TypeId = TypeId(85);
        const REF_INNER: TypeId = TypeId(86);

        let align8 = NonZeroU64::new(8).unwrap();
        let align4 = NonZeroU64::new(4).unwrap();
        let mut interns = Interns::default();
        let rc_name = interns.intern_str("Rc");
        let opt_name = interns.intern_str("Option");
        let none_name = interns.intern_str("None");
        let some_name = interns.intern_str("Some");
        let rc_deref_sym = interns.intern_str("rc_deref");
        let visit_sym = interns.intern_str("visit");
        let offset_sym = interns.intern_str("offset");

        for (id, kind, size, align) in [
            (UNIT, TypeKind::Tuple(Vec::new()), 0, NonZeroU64::MIN),
            (BOOL, TypeKind::Bool, 1, NonZeroU64::MIN),
            (
                U32,
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                4,
                align4,
            ),
            (
                USIZE,
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                },
                4,
                align4,
            ),
        ] {
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind,
                layout: if size == 0 {
                    LayoutFacts::zst()
                } else {
                    LayoutFacts::sized(size, align)
                },
                js: js_facts(id),
            });
        }
        interns.intern_type(TypeDescriptor {
            id: RC_INNER,
            name: Some(rc_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 80,
                },
                args: vec![U32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: rc_name,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(8, align8),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                ..js_facts(RC_INNER)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: OPT_RC,
            name: Some(opt_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 81,
                },
                args: vec![RC_INNER],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: mires_object::index_vec::IndexVec::from(vec![
                        VariantDescriptor {
                            name: none_name,
                            logical_discr: 0,
                            fields: mires_object::index_vec::IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: some_name,
                            logical_discr: 1,
                            fields: mires_object::index_vec::IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Index(0),
                                    ty: RC_INNER,
                                    offset: 0,
                                },
                            ]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, align8),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..js_facts(OPT_RC)
            },
        });
        interns.types.set_specialized_enum_repr(
            OPT_RC,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );
        interns.intern_type(TypeDescriptor {
            id: SLICE_RC,
            name: None,
            kind: TypeKind::Slice(RC_INNER),
            layout: LayoutFacts::unsized_layout(0, align8),
            js: js_facts(SLICE_RC),
        });
        interns.intern_type(TypeDescriptor {
            id: REF_SLICE_RC,
            name: None,
            kind: TypeKind::Reference {
                pointee: SLICE_RC,
                mutable: false,
            },
            layout: LayoutFacts::sized(16, align8),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..js_facts(REF_SLICE_RC)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: REF_RC,
            name: None,
            kind: TypeKind::Reference {
                pointee: RC_INNER,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, align8),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..js_facts(REF_RC)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: RAW_OPT_RC,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: OPT_RC,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, align8),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..js_facts(RAW_OPT_RC)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: REF_INNER,
            name: None,
            kind: TypeKind::Reference {
                pointee: U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, align8),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..js_facts(REF_INNER)
            },
        });
        let _ = (
            FieldIdx(0),
            TransparentField {
                field: FieldIdx(0),
                ty: RC_INNER,
            },
        );

        // 1. Positive + Negative (`Fragment::nodes_between` Task 2):
        //    Dead 0-use `Copy(h)` in `entry` must NOT block Mode B sinking of `h` into `cold`,
        //    whereas a LIVE `Copy(h)` passed to a call in `entry` MUST fail closed!
        for copy_is_live in [false, true] {
            let mut b = FuncBuilder::new(
                item(895),
                Signature {
                    arguments: vec![REF_SLICE_RC, USIZE, BOOL],
                    result: U32,
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                },
            );
            let entry = FuncBuilder::ENTRY;
            let cold = b.block();
            let skip = b.block();
            let slice = b.param(REF_SLICE_RC, O);
            let idx = b.param(USIZE, O);
            let flag = b.param(BOOL, O);

            let h = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(slice),
                    path: vec![Proj::Deref, Proj::Index(idx)],
                    mutable: false,
                },
                REF_RC,
                O,
            );
            let copy_h = b.op(entry, OpKind::Copy(h), REF_RC, O);
            let hot_ref = b.op(
                entry,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(896),
                        link_name: rc_deref_sym,
                    },
                    args: vec![h],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RcDeref),
                },
                REF_INNER,
                O,
            );
            let hot_val = b.op(entry, OpKind::Deref(hot_ref), U32, O);
            if copy_is_live {
                let _ = b.op(
                    entry,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: item(897),
                            link_name: visit_sym,
                        },
                        args: vec![copy_h, hot_val],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    U32,
                    O,
                );
            }
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: flag,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, cold)],
                    default: BlockTarget::bare(skip),
                },
            );
            let h_moved = b.op(cold, OpKind::Move(h), REF_RC, O);
            let visited = b.op(
                cold,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(897),
                        link_name: visit_sym,
                    },
                    args: vec![h_moved, hot_val],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                O,
            );
            b.terminate(cold, RTerm::Return(Some(visited)));
            b.terminate(skip, RTerm::Return(Some(hot_val)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify copy remat");
            let changed = sink_pure_ops_standalone(&mut func, &interns.types);
            func.verify(&interns.types).expect("post verify copy remat");
            if !copy_is_live {
                assert!(
                    changed,
                    "dead 0-use Copy(h) in entry must not block Mode B remat & sinking of h"
                );
                assert!(
                    func.blocks[cold]
                        .plain_ops
                        .iter()
                        .any(|op| op.result == Some(h))
                        && !func.blocks[entry]
                            .plain_ops
                            .iter()
                            .any(|op| op.result == Some(h)),
                    "h must sink strictly into cold once dead 0-use Copy(h) is stripped"
                );
            } else {
                assert!(
                    func.blocks[entry]
                        .plain_ops
                        .iter()
                        .any(|op| op.result == Some(h))
                        && !func.blocks[cold]
                            .plain_ops
                            .iter()
                            .any(|op| op.result == Some(h)),
                    "SOUNDNESS: live Copy(h) used in entry MUST fail closed and keep h in entry"
                );
            }
        }

        // 2. Positive + Negative (`fuse::try_fold` Task 5a):
        //    `u = Deref(off)` dominating `bv = BorrowView(Value(off), [Deref, Downcast(Some), Field(0)])`
        //    feeding `NativeRcDeref` rewrites `bv` to `Root::Value(u)` when no memory barrier
        //    intervenes, and fails closed when an ordinary Call intervenes!
        for has_barrier in [false, true] {
            let mut b = FuncBuilder::new(
                item(898),
                Signature {
                    arguments: vec![RAW_OPT_RC, USIZE],
                    result: U32,
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                },
            );
            let entry = FuncBuilder::ENTRY;
            let some_bb = b.block();
            let none_bb = b.block();
            let ptr = b.param(RAW_OPT_RC, O);
            let idx = b.param(USIZE, O);
            let off = b.op(
                entry,
                OpKind::Intrinsic {
                    name: offset_sym,
                    types: vec![RAW_OPT_RC],
                    args: vec![ptr, idx],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                RAW_OPT_RC,
                O,
            );
            let u = b.op(entry, OpKind::Deref(off), OPT_RC, O);
            let discr = b.op(entry, OpKind::Discriminant(u), U32, O);
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: discr,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(1, some_bb)],
                    default: BlockTarget::bare(none_bb),
                },
            );
            if has_barrier {
                b.effect(
                    some_bb,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: item(899),
                            link_name: visit_sym,
                        },
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    O,
                );
            }
            let bv = b.op(
                some_bb,
                OpKind::BorrowView {
                    root: Root::Value(off),
                    path: vec![
                        Proj::Deref,
                        Proj::Downcast { variant: 1 },
                        Proj::Field {
                            field: 0,
                            ty: RC_INNER,
                        },
                    ],
                    mutable: false,
                },
                REF_RC,
                O,
            );
            let r = b.op(
                some_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(896),
                        link_name: rc_deref_sym,
                    },
                    args: vec![bv],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcDeref),
                },
                REF_INNER,
                O,
            );
            let val = b.op(some_bb, OpKind::Deref(r), U32, O);
            b.terminate(some_bb, RTerm::Return(Some(val)));
            let c0 = b.op(
                none_bb,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            b.terminate(none_bb, RTerm::Return(Some(c0)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify slot rc fwd");
            let changed = FuncMut::track(&mut func, |fm| {
                let cfg = Cfg::of(fm);
                super::sink_pure_ops(fm, &interns.types, Some(&interns), &cfg)
            })
            .0;
            func.verify(&interns.types)
                .expect("post verify slot rc fwd");
            let bv_op = func.blocks[some_bb]
                .plain_ops
                .iter()
                .find(|op| op.result == Some(bv))
                .expect("bv op survives");
            if !has_barrier {
                assert!(
                    changed,
                    "dominated Deref(off) must forward into NativeRcDeref BorrowView"
                );
                assert!(
                    matches!(
                        &bv_op.kind,
                        OpKind::BorrowView {
                            root: Root::Value(rv),
                            path,
                            mutable: false,
                        } if *rv == u && path.len() == 2 && !matches!(path[0], Proj::Deref)
                    ),
                    "bv must now be rooted at Deref result `u` without Proj::Deref: {:?}",
                    bv_op.kind
                );
            } else {
                assert!(
                    matches!(
                        &bv_op.kind,
                        OpKind::BorrowView {
                            root: Root::Value(rv),
                            path,
                            ..
                        } if *rv != u && matches!(path.first(), Some(Proj::Deref))
                    ),
                    "SOUNDNESS: intervening Call memory barrier MUST NOT forward bv to pre-barrier Deref `u`: {:?}",
                    bv_op.kind
                );
            }
        }
    }

    #[test]
    fn refuses_to_sink_thin_ref_raw_view_ref_to_raw_cast_and_pointer_eq_across_drop() {
        const ARR_I32_3: TypeId = TypeId(70);
        const REF_ARR_I32_3: TypeId = TypeId(71);
        const PTR_ARR_I32_3: TypeId = TypeId(72);

        let mut interns = mk_world();
        interns.intern_type(TypeDescriptor {
            id: ARR_I32_3,
            name: None,
            kind: TypeKind::Array {
                element: U32,
                length: 3,
            },
            layout: LayoutFacts::sized(12, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..js_facts(ARR_I32_3)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: REF_ARR_I32_3,
            name: None,
            kind: TypeKind::Reference {
                pointee: ARR_I32_3,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..js_facts(REF_ARR_I32_3)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: PTR_ARR_I32_3,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: ARR_I32_3,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..js_facts(PTR_ARR_I32_3)
            },
        });
        let drop_sym = interns.intern_str("rc_drop_or_detach");
        let sig = Signature {
            arguments: vec![REF_ARR_I32_3, PTR_ARR_I32_3, BOOL],
            result: BOOL,
            abi: AbiSignature {
                parameters: 3,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(item(910), sig);
        let entry = FuncBuilder::ENTRY;
        let r_ref = b.param(REF_ARR_I32_3, O);
        let rc_as_ptr = b.param(PTR_ARR_I32_3, O);
        let cond = b.param(BOOL, O);
        let drop_bb = b.block();
        let ret_bb = b.block();

        let raw_view = b.op(
            entry,
            OpKind::RawView {
                root: Root::Value(r_ref),
                path: vec![Proj::Deref],
                mutable: false,
            },
            PTR_ARR_I32_3,
            O,
        );
        let raw_cast = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: r_ref,
                from: REF_ARR_I32_3,
                to: PTR_ARR_I32_3,
            },
            PTR_ARR_I32_3,
            O,
        );
        let eq1 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: rc_as_ptr,
                r: raw_view,
                ty: PTR_ARR_I32_3,
            },
            BOOL,
            O,
        );
        let eq2 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: rc_as_ptr,
                r: raw_cast,
                ty: PTR_ARR_I32_3,
            },
            BOOL,
            O,
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, drop_bb)],
                default: BlockTarget::bare(ret_bb),
            },
        );
        let _ = b.op(
            drop_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(911),
                    link_name: drop_sym,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            UNIT,
            O,
        );
        b.terminate(drop_bb, RTerm::Goto(BlockTarget::bare(ret_bb)));

        let both = b.op(
            ret_bb,
            OpKind::Binary {
                op: BinaryOp::BitAnd,
                l: eq1,
                r: eq2,
                ty: BOOL,
            },
            BOOL,
            O,
        );
        b.terminate(ret_bb, RTerm::Return(Some(both)));

        let mut func = b.finish();
        func.verify(&interns.types).expect("pre verify");
        assert!(
            !sink_pure_ops_standalone(&mut func, &interns.types),
            "SOUNDNESS: thin-ref RawView, thin-ref-to-raw PtrToPtr, and pointer Eq must NEVER sink past drop/detach"
        );
        func.verify(&interns.types).expect("post verify");
        for pinned in [raw_view, raw_cast, eq1, eq2] {
            assert!(
                func.blocks[entry]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(pinned)),
                "op {pinned:?} must remain in entry block before drop_bb"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end SSA fixture exercising erased NativeRcDeref rematerialization and noop-drop-stripped slot sinking"
    )]
    fn sinks_slot_borrow_view_past_guard_when_hot_read_is_native_rc_deref_with_join_noop_drop() {
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::semantic::{DropGlue, StandardOperation};
        use mires_object::jir::types::{
            AdtKind, FieldIdx, HeapAllocator, NominalAbi, PinnedBoundary, StructCandidate,
            StructMeta, TransparentField,
        };

        const NODE_INNER: TypeId = TypeId(20);
        const REF_INNER: TypeId = TypeId(21);
        const RC_INNER: TypeId = TypeId(22);
        const NODE_WRAP: TypeId = TypeId(23);
        const REF_NODE_SLOT: TypeId = TypeId(24);
        const SLICE_NODE: TypeId = TypeId(25);
        const REF_SLICE_NODE: TypeId = TypeId(26);

        let align4 = NonZeroU64::new(4).unwrap();
        let mut interns = Interns::new();
        let s_size = interns.intern_str("size");
        let s_rc = interns.intern_str("Rc");
        let s_node = interns.intern_str("Node");
        let s_rc_deref = interns.intern_str("rc_deref");
        let s_cb = interns.intern_str("cb");

        interns.types.insert(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(UNIT),
        });
        let mut bool_js = JsFacts::plain(BOOL);
        bool_js.is_freeze = true;
        interns.types.insert(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::new(1).unwrap()),
            js: bool_js,
        });
        let mut usize_js = JsFacts::plain(USIZE);
        usize_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        usize_js.is_freeze = true;
        interns.types.insert(TypeDescriptor {
            id: USIZE,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: usize_js,
        });
        let mut inner_js = JsFacts::plain(NODE_INNER);
        inner_js.is_indirect = true;
        inner_js.needs_clone = true;
        interns.types.insert(TypeDescriptor {
            id: NODE_INNER,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 601,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_node,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_size),
                        ty: USIZE,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, align4),
            js: inner_js,
        });
        let mut ref_inner_js = JsFacts::plain(REF_INNER);
        ref_inner_js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.types.insert(TypeDescriptor {
            id: REF_INNER,
            name: None,
            kind: TypeKind::Reference {
                pointee: NODE_INNER,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, align4),
            js: ref_inner_js,
        });
        let mut rc_js = JsFacts::plain(RC_INNER);
        rc_js.is_indirect = false;
        rc_js.needs_clone = false;
        interns.types.insert(TypeDescriptor {
            id: RC_INNER,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 602,
                },
                args: vec![NODE_INNER],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, align4),
            js: rc_js,
        });
        // Link-time erased newtype `struct Node(Rc<NodeInner>)`.
        let mut node_js = JsFacts::plain(NODE_WRAP);
        node_js.peeled = RC_INNER;
        node_js.is_indirect = false;
        node_js.needs_clone = false;
        node_js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: RC_INNER,
        });
        interns.types.insert(TypeDescriptor {
            id: NODE_WRAP,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 603,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_node,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: RC_INNER,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, align4),
            js: node_js,
        });
        let mut ref_node_js = JsFacts::plain(REF_NODE_SLOT);
        ref_node_js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(TypeDescriptor {
            id: REF_NODE_SLOT,
            name: None,
            kind: TypeKind::Reference {
                pointee: NODE_WRAP,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, align4),
            js: ref_node_js,
        });
        interns.types.insert(TypeDescriptor {
            id: SLICE_NODE,
            name: None,
            kind: TypeKind::Slice(NODE_WRAP),
            layout: LayoutFacts::unsized_layout(0, align4),
            js: JsFacts::plain(SLICE_NODE),
        });
        let mut ref_slice_js = JsFacts::plain(REF_SLICE_NODE);
        ref_slice_js.shape = JsShape::Pointer(PointerForm::FatSlice);
        interns.types.insert(TypeDescriptor {
            id: REF_SLICE_NODE,
            name: None,
            kind: TypeKind::Reference {
                pointee: SLICE_NODE,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, align4),
            js: ref_slice_js,
        });

        let item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: h,
            },
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(
            item(950),
            Signature {
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
                arguments: vec![REF_SLICE_NODE, USIZE, USIZE],
                result: USIZE,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let then_bb = b.block();
        let join_bb = b.block();
        let slice = b.param(REF_SLICE_NODE, O);
        let idx = b.param(USIZE, O);
        let from = b.param(USIZE, O);

        // Speculative slot view `{ $b: U, $o: m }` before `if (size > from)`.
        let child_slot = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(slice),
                path: vec![Proj::Deref, Proj::Index(idx)],
                mutable: false,
            },
            REF_NODE_SLOT,
            O,
        );
        let inner_ref = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(951),
                    link_name: s_rc_deref,
                },
                args: vec![child_slot],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeRcDeref),
            },
            REF_INNER,
            O,
        );
        let inner_val = b.op(entry, OpKind::Deref(inner_ref), NODE_INNER, O);
        let sz = b.op(
            entry,
            OpKind::Field {
                base: inner_val,
                variant: None,
                field: 0,
            },
            USIZE,
            O,
        );
        // Speculative indirect aggregate in `entry` that only escapes in `then_bb` and has a dead
        // empty-path `DropGlue::None` in `join_bb` (must not pin it in `entry`!).
        let cold_agg = b.op(
            entry,
            OpKind::Aggregate {
                ty: NODE_INNER,
                variant: 0,
                active_field: None,
                fields: vec![sz],
            },
            NODE_INNER,
            O,
        );
        let cond = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Gt,
                l: sz,
                r: from,
                ty: USIZE,
            },
            BOOL,
            O,
        );
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, then_bb)],
                default: BlockTarget::bare(join_bb),
            },
        );

        // Escaping callback use strictly inside `then_bb`.
        let _ = b.op(
            then_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(952),
                    link_name: s_cb,
                },
                args: vec![child_slot, cold_agg],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            UNIT,
            O,
        );
        b.terminate(then_bb, RTerm::Goto(BlockTarget::bare(join_bb)));

        // Dead empty-path `DropGlue::None` in `join_bb` (must not pin `cold_agg` in `entry`!).
        b.effect(
            join_bb,
            OpKind::Drop {
                root: Root::Value(cold_agg),
                path: Vec::new(),
                glue: DropGlue::None,
            },
            O,
        );
        b.terminate(join_bb, RTerm::Return(Some(sz)));

        let mut func = b.finish();
        func.verify(&interns.types).expect("pre verify");
        assert!(
            sink_pure_ops_standalone(&mut func, &interns.types),
            "expected NativeRcDeref rematerialization + slot BorrowView & cold_agg sink past guard"
        );
        func.verify(&interns.types).expect("post verify");
        assert!(
            func.blocks[then_bb]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(child_slot)
                    && matches!(op.kind, OpKind::BorrowView { .. })),
            "escaping child_slot BorrowView must sink into guarded then_bb"
        );
        assert!(
            !func.blocks[entry]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(child_slot) || op.result == Some(cold_agg)),
            "escaping child_slot and cold_agg must no longer reside in entry before the guard"
        );
        assert!(
            func.blocks[then_bb]
                .plain_ops
                .iter()
                .any(|op| op.result == Some(cold_agg)),
            "cold_agg must sink into guarded then_bb and strip join_bb DropGlue::None"
        );
        assert!(
            func.blocks[join_bb].plain_ops.is_empty(),
            "dead empty-path DropGlue::None in join_bb must be stripped when cold_agg sinks"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "regression test pinning OpKind::NativeRc(NativeRcAction::Deref) rematerialization in Mode A, direct Mode B, and transparent-derived Mode B"
    )]
    fn rematerializes_view_derefs_for_lowered_native_rc_deref_op() {
        use mires_jir_ssa::repr::{
            Carrier, CarrierPolicy, NativeRcAction, NativeRcMeta, NativeRcOp, NativeRcPointeeShape,
            NativeRcTier, ValueId,
        };
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::types::{
            AdtKind, FieldIdx, HeapAllocator, NominalAbi, PinnedBoundary, StructCandidate,
            StructMeta, TransparentField,
        };

        const NODE_INNER: TypeId = TypeId(30);
        const REF_INNER: TypeId = TypeId(31);
        const RC_INNER: TypeId = TypeId(32);
        const NODE_WRAP: TypeId = TypeId(33);
        const REF_NODE_SLOT: TypeId = TypeId(34);
        const REF_RC_SLOT: TypeId = TypeId(35);
        const SLICE_NODE: TypeId = TypeId(36);
        const REF_SLICE_NODE: TypeId = TypeId(37);

        let align4 = NonZeroU64::new(4).unwrap();
        let mut interns = Interns::new();
        let s_size = interns.intern_str("size");
        let s_rc = interns.intern_str("Rc");
        let s_node = interns.intern_str("Node");
        let s_cb = interns.intern_str("cb");
        let s_other = interns.intern_str("other");

        interns.types.insert(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(UNIT),
        });
        let mut bool_js = JsFacts::plain(BOOL);
        bool_js.is_freeze = true;
        interns.types.insert(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::new(1).unwrap()),
            js: bool_js,
        });
        let mut usize_js = JsFacts::plain(USIZE);
        usize_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        usize_js.is_freeze = true;
        interns.types.insert(TypeDescriptor {
            id: USIZE,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: usize_js,
        });
        let mut inner_js = JsFacts::plain(NODE_INNER);
        inner_js.is_indirect = true;
        inner_js.needs_clone = true;
        interns.types.insert(TypeDescriptor {
            id: NODE_INNER,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 701,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_node,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_size),
                        ty: USIZE,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, align4),
            js: inner_js,
        });
        let mut ref_inner_js = JsFacts::plain(REF_INNER);
        ref_inner_js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.types.insert(TypeDescriptor {
            id: REF_INNER,
            name: None,
            kind: TypeKind::Reference {
                pointee: NODE_INNER,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, align4),
            js: ref_inner_js,
        });
        let mut rc_js = JsFacts::plain(RC_INNER);
        rc_js.is_indirect = false;
        rc_js.needs_clone = false;
        interns.types.insert(TypeDescriptor {
            id: RC_INNER,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 702,
                },
                args: vec![NODE_INNER],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, align4),
            js: rc_js,
        });
        let mut node_js = JsFacts::plain(NODE_WRAP);
        node_js.peeled = RC_INNER;
        node_js.is_indirect = false;
        node_js.needs_clone = false;
        node_js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: RC_INNER,
        });
        interns.types.insert(TypeDescriptor {
            id: NODE_WRAP,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 703,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_node,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: RC_INNER,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, align4),
            js: node_js,
        });
        let mut ref_node_js = JsFacts::plain(REF_NODE_SLOT);
        ref_node_js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(TypeDescriptor {
            id: REF_NODE_SLOT,
            name: None,
            kind: TypeKind::Reference {
                pointee: NODE_WRAP,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, align4),
            js: ref_node_js,
        });
        let mut ref_rc_js = JsFacts::plain(REF_RC_SLOT);
        ref_rc_js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(TypeDescriptor {
            id: REF_RC_SLOT,
            name: None,
            kind: TypeKind::Reference {
                pointee: RC_INNER,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, align4),
            js: ref_rc_js,
        });
        interns.types.insert(TypeDescriptor {
            id: SLICE_NODE,
            name: None,
            kind: TypeKind::Slice(NODE_WRAP),
            layout: LayoutFacts::unsized_layout(0, align4),
            js: JsFacts::plain(SLICE_NODE),
        });
        let mut ref_slice_js = JsFacts::plain(REF_SLICE_NODE);
        ref_slice_js.shape = JsShape::Pointer(PointerForm::FatSlice);
        interns.types.insert(TypeDescriptor {
            id: REF_SLICE_NODE,
            name: None,
            kind: TypeKind::Reference {
                pointee: SLICE_NODE,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, align4),
            js: ref_slice_js,
        });

        let item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: h,
            },
            instantiation: 0,
        };
        let rc_policy = CarrierPolicy::BASELINE.with(Carrier::NativeRc);
        let native_rc_deref = |recv: ValueId| {
            OpKind::NativeRc(Box::new(NativeRcOp {
                meta: NativeRcMeta {
                    handle_ty: Some(RC_INNER),
                    pointee_ty: NODE_INNER,
                    pointee: NativeRcPointeeShape::Sized,
                    tier: NativeRcTier::Counted {
                        needs_raw_map: false,
                        count_observed: false,
                    },
                    drop_is_noop: false,
                    ephemeral_weak: false,
                },
                action: NativeRcAction::Deref { recv },
            }))
        };

        // 1. Mode B (direct leaf): hot lowered `OpKind::NativeRc(NativeRcAction::Deref)` in
        //    `entry`, escaping `&Node` slot view only in guarded `then_bb`.
        {
            let mut b = FuncBuilder::new(
                item(960),
                Signature {
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                    arguments: vec![REF_SLICE_NODE, USIZE, USIZE],
                    result: USIZE,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let then_bb = b.block();
            let join_bb = b.block();
            let slice = b.param(REF_SLICE_NODE, O);
            let idx = b.param(USIZE, O);
            let from = b.param(USIZE, O);

            let child_slot = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(slice),
                    path: vec![Proj::Deref, Proj::Index(idx)],
                    mutable: false,
                },
                REF_NODE_SLOT,
                O,
            );
            let inner_ref = b.op(entry, native_rc_deref(child_slot), REF_INNER, O);
            let inner_val = b.op(entry, OpKind::Deref(inner_ref), NODE_INNER, O);
            let sz = b.op(
                entry,
                OpKind::Field {
                    base: inner_val,
                    variant: None,
                    field: 0,
                },
                USIZE,
                O,
            );
            let cond = b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Gt,
                    l: sz,
                    r: from,
                    ty: USIZE,
                },
                BOOL,
                O,
            );
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, then_bb)],
                    default: BlockTarget::bare(join_bb),
                },
            );
            let _ = b.op(
                then_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(961),
                        link_name: s_cb,
                    },
                    args: vec![child_slot],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                UNIT,
                O,
            );
            b.terminate(then_bb, RTerm::Goto(BlockTarget::bare(join_bb)));
            b.terminate(join_bb, RTerm::Return(Some(sz)));

            let mut func = b.finish();
            func.verify_carriers(&interns.types, rc_policy)
                .expect("pre verify");
            assert!(
                sink_pure_ops_standalone(&mut func, &interns.types),
                "Mode B direct OpKind::NativeRc(Deref) must remat BorrowView and sink original"
            );
            func.verify_carriers(&interns.types, rc_policy)
                .expect("post verify");
            let deref_pos = func.blocks[entry]
                .plain_ops
                .iter()
                .position(|op| {
                    matches!(
                        &op.kind,
                        OpKind::NativeRc(rc)
                            if matches!(rc.action, NativeRcAction::Deref { .. })
                    )
                })
                .expect("NativeRc::Deref stays in entry");
            let OpKind::NativeRc(rc) = &func.blocks[entry].plain_ops[deref_pos].kind else {
                unreachable!();
            };
            let NativeRcAction::Deref { recv } = rc.action else {
                unreachable!();
            };
            assert_ne!(
                recv, child_slot,
                "NativeRc::Deref receiver must be rewritten to fresh rematerialized BorrowView"
            );
            assert!(
                deref_pos > 0
                    && func.blocks[entry].plain_ops[deref_pos - 1].result == Some(recv)
                    && matches!(
                        func.blocks[entry].plain_ops[deref_pos - 1].kind,
                        OpKind::BorrowView { .. }
                    ),
                "rematerialized BorrowView must immediately precede NativeRc::Deref"
            );
            assert!(
                func.blocks[then_bb]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(child_slot)
                        && matches!(op.kind, OpKind::BorrowView { .. })),
                "original escaping child_slot BorrowView must sink into guarded then_bb"
            );
        }

        // 2. Mode B (transparent-derived leaf): `&Node` -> `&Rc<NodeInner>` transparent
        //    `BorrowView` -> `OpKind::NativeRc(Deref)` in `entry`, escaping `&Node` in `then_bb`.
        {
            let mut b = FuncBuilder::new(
                item(962),
                Signature {
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                    arguments: vec![REF_SLICE_NODE, USIZE, USIZE],
                    result: USIZE,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let then_bb = b.block();
            let join_bb = b.block();
            let slice = b.param(REF_SLICE_NODE, O);
            let idx = b.param(USIZE, O);
            let from = b.param(USIZE, O);

            let child_slot = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(slice),
                    path: vec![Proj::Deref, Proj::Index(idx)],
                    mutable: false,
                },
                REF_NODE_SLOT,
                O,
            );
            let rc_ref = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(child_slot),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: RC_INNER,
                        },
                    ],
                    mutable: false,
                },
                REF_RC_SLOT,
                O,
            );
            let inner_ref = b.op(entry, native_rc_deref(rc_ref), REF_INNER, O);
            let inner_val = b.op(entry, OpKind::Deref(inner_ref), NODE_INNER, O);
            let sz = b.op(
                entry,
                OpKind::Field {
                    base: inner_val,
                    variant: None,
                    field: 0,
                },
                USIZE,
                O,
            );
            let cond = b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Gt,
                    l: sz,
                    r: from,
                    ty: USIZE,
                },
                BOOL,
                O,
            );
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, then_bb)],
                    default: BlockTarget::bare(join_bb),
                },
            );
            let _ = b.op(
                then_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(963),
                        link_name: s_cb,
                    },
                    args: vec![child_slot],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                UNIT,
                O,
            );
            b.terminate(then_bb, RTerm::Goto(BlockTarget::bare(join_bb)));
            b.terminate(join_bb, RTerm::Return(Some(sz)));

            let mut func = b.finish();
            func.verify_carriers(&interns.types, rc_policy)
                .expect("pre verify");
            assert!(
                sink_pure_ops_standalone(&mut func, &interns.types),
                "Mode B transparent-derived OpKind::NativeRc(Deref) must remat and sink"
            );
            func.verify_carriers(&interns.types, rc_policy)
                .expect("post verify");
            let deref_pos = func.blocks[entry]
                .plain_ops
                .iter()
                .position(|op| {
                    matches!(
                        &op.kind,
                        OpKind::NativeRc(rc)
                            if matches!(rc.action, NativeRcAction::Deref { .. })
                    )
                })
                .expect("NativeRc::Deref stays in entry");
            let OpKind::NativeRc(rc) = &func.blocks[entry].plain_ops[deref_pos].kind else {
                unreachable!();
            };
            let NativeRcAction::Deref { recv } = rc.action else {
                unreachable!();
            };
            assert_ne!(
                recv, rc_ref,
                "derived NativeRc::Deref receiver must point to rematerialized combined BorrowView"
            );
            assert!(
                deref_pos > 0
                    && func.blocks[entry].plain_ops[deref_pos - 1].result == Some(recv)
                    && matches!(
                        &func.blocks[entry].plain_ops[deref_pos - 1].kind,
                        OpKind::BorrowView {
                            root: Root::Value(r),
                            path,
                            mutable: false,
                        } if *r == slice && path.len() == 3
                    ),
                "rematerialized BorrowView must fold transparent field projection directly onto slice"
            );
            assert!(
                func.blocks[then_bb]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(child_slot)
                        && matches!(op.kind, OpKind::BorrowView { .. })),
                "original escaping child_slot BorrowView must sink into guarded then_bb"
            );
        }

        // 3. Mode A (purely non-escaping Slot view): separated from its `OpKind::NativeRc(Deref)`
        //    by an intervening call, so fast-fuse moves/splices `BorrowView` right before the leaf.
        {
            let mut b = FuncBuilder::new(
                item(964),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![REF_SLICE_NODE, USIZE],
                    result: USIZE,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let slice = b.param(REF_SLICE_NODE, O);
            let idx = b.param(USIZE, O);

            let child_slot = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(slice),
                    path: vec![Proj::Deref, Proj::Index(idx)],
                    mutable: false,
                },
                REF_NODE_SLOT,
                O,
            );
            let _ = b.op(
                entry,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(965),
                        link_name: s_other,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                UNIT,
                O,
            );
            let inner_ref = b.op(entry, native_rc_deref(child_slot), REF_INNER, O);
            let inner_val = b.op(entry, OpKind::Deref(inner_ref), NODE_INNER, O);
            let sz = b.op(
                entry,
                OpKind::Field {
                    base: inner_val,
                    variant: None,
                    field: 0,
                },
                USIZE,
                O,
            );
            b.terminate(entry, RTerm::Return(Some(sz)));

            let mut func = b.finish();
            func.verify_carriers(&interns.types, rc_policy)
                .expect("pre verify");
            assert!(
                sink_pure_ops_standalone(&mut func, &interns.types),
                "Mode A non-escaping Slot BorrowView must fast-fuse adjacent to NativeRc::Deref"
            );
            func.verify_carriers(&interns.types, rc_policy)
                .expect("post verify");
            let deref_pos = func.blocks[entry]
                .plain_ops
                .iter()
                .position(|op| {
                    matches!(
                        &op.kind,
                        OpKind::NativeRc(rc)
                            if matches!(rc.action, NativeRcAction::Deref { .. })
                    )
                })
                .expect("NativeRc::Deref present");
            assert!(
                deref_pos >= 2
                    && matches!(
                        func.blocks[entry].plain_ops[deref_pos - 1].kind,
                        OpKind::BorrowView { .. }
                    )
                    && matches!(func.blocks[entry].plain_ops[0].kind, OpKind::Call { .. }),
                "Slot BorrowView must move past intervening call right before NativeRc::Deref"
            );
        }
    }

    fn run_sink_with_interns(func: &mut crate::jir::repr::Func, interns: &Interns) -> bool {
        let (changed, _) = FuncMut::track(func, |fm| {
            super::sink_pure_ops_standalone_with_interns(fm, &interns.types, Some(interns))
        });
        changed
    }

    fn intern_null_niche_opt(
        interns: &mut Interns,
        id: TypeId,
        payload: TypeId,
        local_hash: u64,
        needs_clone: bool,
    ) {
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::types::{
            AdtKind, EnumMeta, EnumTagLayout, NominalAbi, PinnedBoundary, SpecializedEnumRepr,
            VariantDescriptor, VariantIdx, WireEnumRepr,
        };

        let align4 = NonZeroU64::new(4).unwrap();
        let s_opt = interns.intern_str("Option");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        interns.intern_type(TypeDescriptor {
            id,
            name: Some(s_opt),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash,
                },
                args: vec![payload],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: s_some,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: payload,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, align4),
            js: JsFacts {
                is_indirect: false,
                needs_clone,
                is_freeze: true,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..js_facts(id)
            },
        });
        interns.types.set_specialized_enum_repr(
            id,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );
    }

    fn intern_ptr_ty(
        interns: &mut Interns,
        id: TypeId,
        kind: TypeKind,
        form: PointerForm,
        bytes: u64,
    ) {
        let align4 = NonZeroU64::new(4).unwrap();
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(bytes, align4),
            js: JsFacts {
                shape: JsShape::Pointer(form),
                ..js_facts(id)
            },
        });
    }

    /// Builds a reusable `Interns` fixture for Pass 2A (`Option<&Rc<Node>>` / `Option<&CloneVal>`
    /// -> `Option<Rc<Node>>`) tests.
    fn mk_opt_ref_elem_world() -> (Interns, OptRefElemWorldIds) {
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::types::{
            AdtKind, HeapAllocator, NominalAbi, PinnedBoundary, StructCandidate, StructMeta,
        };

        let ids = OptRefElemWorldIds {
            node_inner: TypeId(40),
            ref_inner: TypeId(41),
            rc_ty: TypeId(42),
            ref_rc_slot: TypeId(43),
            opt_rc: TypeId(44),
            opt_ref_rc: TypeId(45),
            raw_opt_rc: TypeId(46),
            ref_opt_rc: TypeId(56),
            mut_opt_rc: TypeId(47),
            slice_opt_rc: TypeId(48),
            ref_slice_opt_rc: TypeId(49),
            fuse_state: TypeId(50),
            clone_val: TypeId(51),
            ref_clone_slot: TypeId(52),
            opt_clone: TypeId(53),
            opt_ref_clone: TypeId(54),
            raw_opt_clone: TypeId(55),
        };
        let align4 = NonZeroU64::new(4).unwrap();
        let mut interns = mk_world();
        let s_size = interns.intern_str("size");
        let s_rc = interns.intern_str("Rc");
        let s_node = interns.intern_str("NodeInner");
        let s_fuse = interns.intern_str("Fuse");
        let s_pos = interns.intern_str("pos");
        let s_clone = interns.intern_str("CloneVal");

        let mk_struct = |interns: &mut Interns,
                         id: TypeId,
                         name: crate::jir::interns::StrId,
                         field_name: crate::jir::interns::StrId,
                         local_hash: u64,
                         is_indirect: bool,
                         needs_clone: bool| {
            interns.intern_type(TypeDescriptor {
                id,
                name: Some(name),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(field_name),
                            ty: USIZE,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(4, align4),
                js: JsFacts {
                    is_indirect,
                    needs_clone,
                    ..js_facts(id)
                },
            });
        };

        mk_struct(
            &mut interns,
            ids.node_inner,
            s_node,
            s_size,
            801,
            true,
            true,
        );
        intern_ptr_ty(
            &mut interns,
            ids.ref_inner,
            TypeKind::Reference {
                pointee: ids.node_inner,
                mutable: false,
            },
            PointerForm::Thin,
            4,
        );
        interns.intern_type(TypeDescriptor {
            id: ids.rc_ty,
            name: Some(s_rc),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 802,
                },
                args: vec![ids.node_inner],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, align4),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                is_freeze: true,
                ..js_facts(ids.rc_ty)
            },
        });
        intern_ptr_ty(
            &mut interns,
            ids.ref_rc_slot,
            TypeKind::Reference {
                pointee: ids.rc_ty,
                mutable: false,
            },
            PointerForm::Slot,
            4,
        );
        intern_null_niche_opt(&mut interns, ids.opt_rc, ids.rc_ty, 803, false);
        intern_null_niche_opt(&mut interns, ids.opt_ref_rc, ids.ref_rc_slot, 804, false);
        intern_ptr_ty(
            &mut interns,
            ids.raw_opt_rc,
            TypeKind::RawPointer {
                pointee: ids.opt_rc,
                mutable: false,
            },
            PointerForm::Slot,
            4,
        );
        intern_ptr_ty(
            &mut interns,
            ids.ref_opt_rc,
            TypeKind::Reference {
                pointee: ids.opt_rc,
                mutable: false,
            },
            PointerForm::Slot,
            4,
        );
        intern_ptr_ty(
            &mut interns,
            ids.mut_opt_rc,
            TypeKind::Reference {
                pointee: ids.opt_rc,
                mutable: true,
            },
            PointerForm::Slot,
            4,
        );
        interns.intern_type(TypeDescriptor {
            id: ids.slice_opt_rc,
            name: None,
            kind: TypeKind::Slice(ids.opt_rc),
            layout: LayoutFacts::unsized_layout(0, align4),
            js: js_facts(ids.slice_opt_rc),
        });
        intern_ptr_ty(
            &mut interns,
            ids.ref_slice_opt_rc,
            TypeKind::Reference {
                pointee: ids.slice_opt_rc,
                mutable: false,
            },
            PointerForm::FatSlice,
            8,
        );
        mk_struct(
            &mut interns,
            ids.fuse_state,
            s_fuse,
            s_pos,
            805,
            true,
            false,
        );
        mk_struct(
            &mut interns,
            ids.clone_val,
            s_clone,
            s_pos,
            806,
            false,
            true,
        );
        intern_ptr_ty(
            &mut interns,
            ids.ref_clone_slot,
            TypeKind::Reference {
                pointee: ids.clone_val,
                mutable: false,
            },
            PointerForm::Slot,
            4,
        );
        intern_null_niche_opt(&mut interns, ids.opt_clone, ids.clone_val, 807, false);
        intern_null_niche_opt(
            &mut interns,
            ids.opt_ref_clone,
            ids.ref_clone_slot,
            808,
            false,
        );
        intern_ptr_ty(
            &mut interns,
            ids.raw_opt_clone,
            TypeKind::RawPointer {
                pointee: ids.opt_clone,
                mutable: false,
            },
            PointerForm::Slot,
            4,
        );

        (interns, ids)
    }

    struct OptRefElemWorldIds {
        node_inner: TypeId,
        ref_inner: TypeId,
        rc_ty: TypeId,
        ref_rc_slot: TypeId,
        opt_rc: TypeId,
        opt_ref_rc: TypeId,
        raw_opt_rc: TypeId,
        ref_opt_rc: TypeId,
        mut_opt_rc: TypeId,
        slice_opt_rc: TypeId,
        ref_slice_opt_rc: TypeId,
        fuse_state: TypeId,
        clone_val: TypeId,
        ref_clone_slot: TypeId,
        opt_clone: TypeId,
        opt_ref_clone: TypeId,
        raw_opt_clone: TypeId,
    }

    #[test]
    fn pass_2a_promotes_straight_line_opt_ref_rc_across_disjoint_writes() {
        use mires_jir_ssa::repr::{
            Carrier, CarrierPolicy, NativeRcAction, NativeRcMeta, NativeRcOp, NativeRcPointeeShape,
            NativeRcTier,
        };

        let (interns, ids) = mk_opt_ref_elem_world();
        let rc_policy = CarrierPolicy::BASELINE.with(Carrier::NativeRc);
        let mut b = FuncBuilder::new(
            item(970),
            Signature {
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
                arguments: vec![ids.raw_opt_rc, USIZE, ids.fuse_state],
                result: USIZE,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let none_bb = b.block();
        let some_bb = b.block();
        let merge_bb = b.block();
        let use_bb = b.block();
        let exit_bb = b.block();

        let base_ptr = b.param(ids.raw_opt_rc, O);
        let idx = b.param(USIZE, O);
        let fuse = b.param(ids.fuse_state, O);
        let local_cell = b.cell(USIZE, false, O);
        b.effect(entry, OpKind::CellAlloc(local_cell), O);

        let elem_ptr = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: base_ptr,
                r: idx,
                ty: ids.raw_opt_rc,
            },
            ids.raw_opt_rc,
            O,
        );
        let u = b.op(entry, OpKind::Deref(elem_ptr), ids.opt_rc, O);
        let d_u = b.op(entry, OpKind::Discriminant(u), USIZE, O);
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: d_u,
                scrut_ty: USIZE,
                cases: vec![SwitchCase::bare(0, none_bb)],
                default: BlockTarget::bare(some_bb),
            },
        );

        let v_none = b.op(
            none_bb,
            OpKind::Aggregate {
                ty: ids.opt_ref_rc,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            ids.opt_ref_rc,
            O,
        );
        b.terminate(
            none_bb,
            RTerm::Goto(BlockTarget {
                block: merge_bb,
                args: vec![v_none],
            }),
        );

        let r = b.op(
            some_bb,
            OpKind::BorrowView {
                root: Root::Value(elem_ptr),
                path: vec![
                    Proj::Deref,
                    Proj::Downcast { variant: 1 },
                    Proj::Field {
                        field: 0,
                        ty: ids.rc_ty,
                    },
                ],
                mutable: false,
            },
            ids.ref_rc_slot,
            O,
        );
        let v_some = b.op(
            some_bb,
            OpKind::Aggregate {
                ty: ids.opt_ref_rc,
                variant: 1,
                active_field: None,
                fields: vec![r],
            },
            ids.opt_ref_rc,
            O,
        );
        b.terminate(
            some_bb,
            RTerm::Goto(BlockTarget {
                block: merge_bb,
                args: vec![v_some],
            }),
        );

        let h = b.block_param(merge_bb, ids.opt_ref_rc, O);
        // Disjoint writes (`f.pos = d` and unaddressed local `CellStore`) must not block promotion.
        b.effect(
            merge_bb,
            OpKind::SetField {
                base: fuse,
                variant: None,
                field: 0,
                v: idx,
            },
            O,
        );
        b.effect(
            merge_bb,
            OpKind::CellStore {
                cell: local_cell,
                v: idx,
            },
            O,
        );
        let d_h = b.op(merge_bb, OpKind::Discriminant(h), USIZE, O);
        b.terminate(
            merge_bb,
            RTerm::Switch {
                scrut: d_h,
                scrut_ty: USIZE,
                cases: vec![SwitchCase::bare(1, use_bb)],
                default: BlockTarget::bare(exit_bb),
            },
        );

        let f = b.op(
            use_bb,
            OpKind::Field {
                base: h,
                variant: Some(1),
                field: 0,
            },
            ids.ref_rc_slot,
            O,
        );
        let inner_ref = b.op(
            use_bb,
            OpKind::NativeRc(Box::new(NativeRcOp {
                meta: NativeRcMeta {
                    handle_ty: Some(ids.rc_ty),
                    pointee_ty: ids.node_inner,
                    pointee: NativeRcPointeeShape::Sized,
                    tier: NativeRcTier::Counted {
                        needs_raw_map: false,
                        count_observed: false,
                    },
                    drop_is_noop: false,
                    ephemeral_weak: false,
                },
                action: NativeRcAction::Deref { recv: f },
            })),
            ids.ref_inner,
            O,
        );
        let inner_val = b.op(use_bb, OpKind::Deref(inner_ref), ids.node_inner, O);
        let sz = b.op(
            use_bb,
            OpKind::Field {
                base: inner_val,
                variant: None,
                field: 0,
            },
            USIZE,
            O,
        );
        b.terminate(use_bb, RTerm::Return(Some(sz)));

        let zero = b.op(
            exit_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            USIZE,
            O,
        );
        b.terminate(exit_bb, RTerm::Return(Some(zero)));

        let mut func = b.finish();
        func.verify_carriers(&interns.types, rc_policy)
            .expect("pre verify");
        assert!(
            run_sink_with_interns(&mut func, &interns),
            "Pass 2A must promote Option<&Rc<T>> to Option<Rc<T>> across disjoint writes"
        );
        func.verify_carriers(&interns.types, rc_policy)
            .expect("post verify");
        let h_after = func.blocks[merge_bb].params[0];
        assert_eq!(
            func.values[h_after].ty, ids.opt_rc,
            "merge param must be promoted from Option<&Rc<T>> to Option<Rc<T>>"
        );
        assert!(
            func.blocks[some_bb].plain_ops.is_empty(),
            "dead BorrowView and Aggregate in some_bb must be swept cleanly"
        );
        assert!(
            func.blocks[use_bb].plain_ops.iter().any(|op| matches!(
                &op.kind,
                OpKind::BorrowView {
                    root: Root::Value(base),
                    path,
                    mutable: false,
                } if *base == h_after
                    && matches!(
                        path.as_slice(),
                        [Proj::Downcast { variant: 1 }, Proj::Field { field: 0, .. }]
                    )
            )),
            "NativeRcDeref must borrow [Downcast(1), Field(0)] directly from promoted Option<Rc<T>>"
        );
    }

    #[test]
    fn pass_2a_promotes_cross_branch_nested_opt_ref_merge() {
        let (interns, ids) = mk_opt_ref_elem_world();
        let mut b = FuncBuilder::new(
            item(971),
            Signature {
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
                arguments: vec![ids.ref_slice_opt_rc, USIZE, BOOL],
                result: ids.opt_rc,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let outer_none = b.block();
        let load_bb = b.block();
        let inner_none = b.block();
        let inner_some = b.block();
        let inner_merge = b.block();
        let outer_merge = b.block();
        let use_bb = b.block();
        let exit_bb = b.block();

        let slice = b.param(ids.ref_slice_opt_rc, O);
        let idx = b.param(USIZE, O);
        let is_zero = b.param(BOOL, O);

        b.terminate(
            entry,
            RTerm::Switch {
                scrut: is_zero,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, outer_none)],
                default: BlockTarget::bare(load_bb),
            },
        );

        let v_none_outer = b.op(
            outer_none,
            OpKind::Aggregate {
                ty: ids.opt_ref_rc,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            ids.opt_ref_rc,
            O,
        );
        b.terminate(
            outer_none,
            RTerm::Goto(BlockTarget {
                block: outer_merge,
                args: vec![v_none_outer],
            }),
        );

        let elem_ptr = b.op(
            load_bb,
            OpKind::BorrowView {
                root: Root::Value(slice),
                path: vec![Proj::Deref, Proj::Index(idx)],
                mutable: false,
            },
            ids.ref_opt_rc,
            O,
        );
        let u = b.op(load_bb, OpKind::Deref(elem_ptr), ids.opt_rc, O);
        let d_u = b.op(load_bb, OpKind::Discriminant(u), USIZE, O);
        b.terminate(
            load_bb,
            RTerm::Switch {
                scrut: d_u,
                scrut_ty: USIZE,
                cases: vec![SwitchCase::bare(0, inner_none)],
                default: BlockTarget::bare(inner_some),
            },
        );

        let v_none_inner = b.op(
            inner_none,
            OpKind::Aggregate {
                ty: ids.opt_ref_rc,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            ids.opt_ref_rc,
            O,
        );
        b.terminate(
            inner_none,
            RTerm::Goto(BlockTarget {
                block: inner_merge,
                args: vec![v_none_inner],
            }),
        );

        let r = b.op(
            inner_some,
            OpKind::BorrowView {
                root: Root::Value(elem_ptr),
                path: vec![
                    Proj::Deref,
                    Proj::Downcast { variant: 1 },
                    Proj::Field {
                        field: 0,
                        ty: ids.rc_ty,
                    },
                ],
                mutable: false,
            },
            ids.ref_rc_slot,
            O,
        );
        let v_some_inner = b.op(
            inner_some,
            OpKind::Aggregate {
                ty: ids.opt_ref_rc,
                variant: 1,
                active_field: None,
                fields: vec![r],
            },
            ids.opt_ref_rc,
            O,
        );
        b.terminate(
            inner_some,
            RTerm::Goto(BlockTarget {
                block: inner_merge,
                args: vec![v_some_inner],
            }),
        );

        let h_inner = b.block_param(inner_merge, ids.opt_ref_rc, O);
        b.terminate(
            inner_merge,
            RTerm::Goto(BlockTarget {
                block: outer_merge,
                args: vec![h_inner],
            }),
        );

        let h_outer = b.block_param(outer_merge, ids.opt_ref_rc, O);
        let d_h = b.op(outer_merge, OpKind::Discriminant(h_outer), USIZE, O);
        b.terminate(
            outer_merge,
            RTerm::Switch {
                scrut: d_h,
                scrut_ty: USIZE,
                cases: vec![SwitchCase::bare(1, use_bb)],
                default: BlockTarget::bare(exit_bb),
            },
        );

        let f = b.op(
            use_bb,
            OpKind::Field {
                base: h_outer,
                variant: Some(1),
                field: 0,
            },
            ids.ref_rc_slot,
            O,
        );
        let rc_loaded = b.op(use_bb, OpKind::Deref(f), ids.rc_ty, O);
        let ret_some = b.op(
            use_bb,
            OpKind::Aggregate {
                ty: ids.opt_rc,
                variant: 1,
                active_field: None,
                fields: vec![rc_loaded],
            },
            ids.opt_rc,
            O,
        );
        b.terminate(use_bb, RTerm::Return(Some(ret_some)));

        let ret_none = b.op(
            exit_bb,
            OpKind::Aggregate {
                ty: ids.opt_rc,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            ids.opt_rc,
            O,
        );
        b.terminate(exit_bb, RTerm::Return(Some(ret_none)));

        let mut func = b.finish();
        func.verify(&interns.types).expect("pre verify");
        assert!(
            run_sink_with_interns(&mut func, &interns),
            "Pass 2A must promote nested cross-branch Option<&Rc<T>> merge group"
        );
        func.verify(&interns.types).expect("post verify");
        assert_eq!(
            func.values[func.blocks[inner_merge].params[0]].ty,
            ids.opt_rc
        );
        assert_eq!(
            func.values[func.blocks[outer_merge].params[0]].ty,
            ids.opt_rc
        );
        assert!(
            func.blocks[use_bb]
                .plain_ops
                .iter()
                .all(|op| !matches!(op.kind, OpKind::Deref(_))),
            "Deref(f) must rewrite to Copy(f)"
        );
        assert!(
            func.blocks[inner_some].plain_ops.is_empty(),
            "dead BorrowView and Aggregate in inner_some must be eliminated"
        );
    }

    #[test]
    fn pass_2a_fails_closed_on_clobbers_needs_clone_and_escapes() {
        let (mut interns, ids) = mk_opt_ref_elem_world();
        let s_unknown = interns.intern_str("unknown_callee");
        let s_escape = interns.intern_str("escape_opt");

        #[derive(Clone, Copy)]
        enum NegCase {
            UnknownCall,
            AliasingStore,
            NeedsClonePayload,
            EscapingOptRef,
        }

        for case in [
            NegCase::UnknownCall,
            NegCase::AliasingStore,
            NegCase::NeedsClonePayload,
            NegCase::EscapingOptRef,
        ] {
            let (raw_ty, opt_val_ty, opt_ref_ty, val_ty, ref_slot_ty) = match case {
                NegCase::NeedsClonePayload => (
                    ids.raw_opt_clone,
                    ids.opt_clone,
                    ids.opt_ref_clone,
                    ids.clone_val,
                    ids.ref_clone_slot,
                ),
                _ => (
                    ids.raw_opt_rc,
                    ids.opt_rc,
                    ids.opt_ref_rc,
                    ids.rc_ty,
                    ids.ref_rc_slot,
                ),
            };
            let mut b = FuncBuilder::new(
                item(972),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![raw_ty, ids.mut_opt_rc],
                    result: UNIT,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let none_bb = b.block();
            let some_bb = b.block();
            let merge_bb = b.block();
            let use_bb = b.block();
            let exit_bb = b.block();

            let elem_ptr = b.param(raw_ty, O);
            let alias_mut = b.param(ids.mut_opt_rc, O);
            let u = b.op(entry, OpKind::Deref(elem_ptr), opt_val_ty, O);
            let d_u = b.op(entry, OpKind::Discriminant(u), USIZE, O);
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: d_u,
                    scrut_ty: USIZE,
                    cases: vec![SwitchCase::bare(0, none_bb)],
                    default: BlockTarget::bare(some_bb),
                },
            );

            let v_none = b.op(
                none_bb,
                OpKind::Aggregate {
                    ty: opt_ref_ty,
                    variant: 0,
                    active_field: None,
                    fields: Vec::new(),
                },
                opt_ref_ty,
                O,
            );
            b.terminate(
                none_bb,
                RTerm::Goto(BlockTarget {
                    block: merge_bb,
                    args: vec![v_none],
                }),
            );

            let r = b.op(
                some_bb,
                OpKind::BorrowView {
                    root: Root::Value(elem_ptr),
                    path: vec![
                        Proj::Deref,
                        Proj::Downcast { variant: 1 },
                        Proj::Field {
                            field: 0,
                            ty: val_ty,
                        },
                    ],
                    mutable: false,
                },
                ref_slot_ty,
                O,
            );
            let v_some = b.op(
                some_bb,
                OpKind::Aggregate {
                    ty: opt_ref_ty,
                    variant: 1,
                    active_field: None,
                    fields: vec![r],
                },
                opt_ref_ty,
                O,
            );
            b.terminate(
                some_bb,
                RTerm::Goto(BlockTarget {
                    block: merge_bb,
                    args: vec![v_some],
                }),
            );

            let h = b.block_param(merge_bb, opt_ref_ty, O);
            match case {
                NegCase::UnknownCall => {
                    let _ = b.op(
                        merge_bb,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: item(973),
                                link_name: s_unknown,
                            },
                            args: Vec::new(),
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        UNIT,
                        O,
                    );
                }
                NegCase::AliasingStore => {
                    let fresh_none = b.op(
                        merge_bb,
                        OpKind::Aggregate {
                            ty: ids.opt_rc,
                            variant: 0,
                            active_field: None,
                            fields: Vec::new(),
                        },
                        ids.opt_rc,
                        O,
                    );
                    b.effect(
                        merge_bb,
                        OpKind::StoreThrough {
                            ptr: alias_mut,
                            v: fresh_none,
                        },
                        O,
                    );
                }
                NegCase::EscapingOptRef => {
                    let _ = b.op(
                        merge_bb,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: item(974),
                                link_name: s_escape,
                            },
                            args: vec![h],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        UNIT,
                        O,
                    );
                }
                NegCase::NeedsClonePayload => {}
            }
            let d_h = b.op(merge_bb, OpKind::Discriminant(h), USIZE, O);
            b.terminate(
                merge_bb,
                RTerm::Switch {
                    scrut: d_h,
                    scrut_ty: USIZE,
                    cases: vec![SwitchCase::bare(1, use_bb)],
                    default: BlockTarget::bare(exit_bb),
                },
            );

            let f = b.op(
                use_bb,
                OpKind::Field {
                    base: h,
                    variant: Some(1),
                    field: 0,
                },
                ref_slot_ty,
                O,
            );
            let _ = b.op(use_bb, OpKind::Deref(f), val_ty, O);
            b.terminate(use_bb, RTerm::Return(None));
            b.terminate(exit_bb, RTerm::Return(None));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify");
            let _ = run_sink_with_interns(&mut func, &interns);
            func.verify(&interns.types).expect("post verify");
            assert_eq!(
                func.values[func.blocks[merge_bb].params[0]].ty, opt_ref_ty,
                "Pass 2A must fail closed and preserve Option<&T> param"
            );
        }
    }

    struct OptFieldRefWorldIds {
        entry_ty: TypeId,
        ref_entry_thin: TypeId,
        opt_entry: TypeId,
        opt_ref_entry: TypeId,
        ref_u32_slot: TypeId,
        opt_ref_u32: TypeId,
        proto_struct: TypeId,
        opt_proto: TypeId,
        s_esc: crate::jir::interns::StrId,
    }

    fn mk_opt_field_ref_world() -> (Interns, OptFieldRefWorldIds) {
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::types::{AdtKind, NominalAbi, PinnedBoundary, StructMeta};

        let align4 = NonZeroU64::new(4).unwrap();
        let mut interns = mk_world();
        let s_entry = interns.intern_str("Entry");
        let s_key = interns.intern_str("key");
        let s_value = interns.intern_str("value");
        let s_proto = interns.intern_str("__proto__");
        let s_esc = interns.intern_str("escape_ref");
        let ids = OptFieldRefWorldIds {
            entry_ty: TypeId(60),
            ref_entry_thin: TypeId(61),
            opt_entry: TypeId(62),
            opt_ref_entry: TypeId(63),
            ref_u32_slot: TypeId(64),
            opt_ref_u32: TypeId(65),
            proto_struct: TypeId(66),
            opt_proto: TypeId(67),
            s_esc,
        };
        interns.intern_type(TypeDescriptor {
            id: ids.entry_ty,
            name: Some(s_entry),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 820,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_entry,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_key),
                            ty: U32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_value),
                            ty: U32,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, align4),
            js: JsFacts {
                is_indirect: true,
                needs_clone: false,
                ..js_facts(ids.entry_ty)
            },
        });
        intern_ptr_ty(
            &mut interns,
            ids.ref_entry_thin,
            TypeKind::Reference {
                pointee: ids.entry_ty,
                mutable: false,
            },
            PointerForm::Thin,
            4,
        );
        intern_ptr_ty(
            &mut interns,
            ids.ref_u32_slot,
            TypeKind::Reference {
                pointee: U32,
                mutable: false,
            },
            PointerForm::Slot,
            4,
        );
        interns.intern_type(TypeDescriptor {
            id: ids.proto_struct,
            name: Some(s_entry),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 821,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_entry,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_proto),
                        ty: U32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, align4),
            js: JsFacts {
                is_indirect: true,
                needs_clone: false,
                ..js_facts(ids.proto_struct)
            },
        });
        intern_null_niche_opt(&mut interns, ids.opt_entry, ids.entry_ty, 822, false);
        intern_null_niche_opt(
            &mut interns,
            ids.opt_ref_entry,
            ids.ref_entry_thin,
            823,
            false,
        );
        intern_null_niche_opt(&mut interns, ids.opt_ref_u32, ids.ref_u32_slot, 824, false);
        intern_null_niche_opt(&mut interns, ids.opt_proto, ids.proto_struct, 825, false);
        (interns, ids)
    }

    struct OptFieldRefCase {
        parent_opt_ty: TypeId,
        parent_payload_ty: TypeId,
        via_deref: bool,
        field_idx: u32,
        second_some_field: Option<u32>,
        escape_f: bool,
    }

    fn build_opt_field_ref_case(
        ids: &OptFieldRefWorldIds,
        cfg: OptFieldRefCase,
    ) -> (
        crate::jir::repr::Func,
        crate::jir::repr::RBlockId,
        crate::jir::repr::RBlockId,
    ) {
        let mut b = FuncBuilder::new(
            item(975),
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![cfg.parent_opt_ty, BOOL],
                result: U32,
            },
        );
        let entry = FuncBuilder::ENTRY;
        let none_bb = b.block();
        let some_a = b.block();
        let some_b = b.block();
        let merge_bb = b.block();
        let use_bb = b.block();
        let exit_bb = b.block();

        let opt_p = b.param(cfg.parent_opt_ty, O);
        let pick_b = b.param(BOOL, O);
        let d_p = b.op(entry, OpKind::Discriminant(opt_p), USIZE, O);
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: d_p,
                scrut_ty: USIZE,
                cases: vec![SwitchCase::bare(0, none_bb)],
                default: BlockTarget::bare(some_a),
            },
        );

        let v_none = b.op(
            none_bb,
            OpKind::Aggregate {
                ty: ids.opt_ref_u32,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            ids.opt_ref_u32,
            O,
        );
        b.terminate(
            none_bb,
            RTerm::Goto(BlockTarget {
                block: merge_bb,
                args: vec![v_none],
            }),
        );

        let emit_some = |b: &mut FuncBuilder, bb: crate::jir::repr::RBlockId, f_idx: u32| {
            let e = b.op(
                bb,
                OpKind::Field {
                    base: opt_p,
                    variant: Some(1),
                    field: 0,
                },
                cfg.parent_payload_ty,
                O,
            );
            let path = if cfg.via_deref {
                vec![
                    Proj::Deref,
                    Proj::Field {
                        field: f_idx,
                        ty: U32,
                    },
                ]
            } else {
                vec![Proj::Field {
                    field: f_idx,
                    ty: U32,
                }]
            };
            let r = b.op(
                bb,
                OpKind::BorrowView {
                    root: Root::Value(e),
                    path,
                    mutable: false,
                },
                ids.ref_u32_slot,
                O,
            );
            b.op(
                bb,
                OpKind::Aggregate {
                    ty: ids.opt_ref_u32,
                    variant: 1,
                    active_field: None,
                    fields: vec![r],
                },
                ids.opt_ref_u32,
                O,
            )
        };

        let v_some_a = emit_some(&mut b, some_a, cfg.field_idx);
        if let Some(other_f) = cfg.second_some_field {
            b.terminate(
                some_a,
                RTerm::Switch {
                    scrut: pick_b,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, some_b)],
                    default: BlockTarget {
                        block: merge_bb,
                        args: vec![v_some_a],
                    },
                },
            );
            let v_some_b = emit_some(&mut b, some_b, other_f);
            b.terminate(
                some_b,
                RTerm::Goto(BlockTarget {
                    block: merge_bb,
                    args: vec![v_some_b],
                }),
            );
        } else {
            b.terminate(
                some_a,
                RTerm::Goto(BlockTarget {
                    block: merge_bb,
                    args: vec![v_some_a],
                }),
            );
            b.terminate(some_b, RTerm::Unreachable);
        }

        let h = b.block_param(merge_bb, ids.opt_ref_u32, O);
        let d_h = b.op(merge_bb, OpKind::Discriminant(h), USIZE, O);
        b.terminate(
            merge_bb,
            RTerm::Switch {
                scrut: d_h,
                scrut_ty: USIZE,
                cases: vec![SwitchCase::bare(1, use_bb)],
                default: BlockTarget::bare(exit_bb),
            },
        );

        let f = b.op(
            use_bb,
            OpKind::Field {
                base: h,
                variant: Some(1),
                field: 0,
            },
            ids.ref_u32_slot,
            O,
        );
        if cfg.escape_f {
            let _ = b.op(
                use_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(976),
                        link_name: ids.s_esc,
                    },
                    args: vec![f],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                UNIT,
                O,
            );
        }
        let val = b.op(use_bb, OpKind::Deref(f), U32, O);
        b.terminate(use_bb, RTerm::Return(Some(val)));

        let zero = b.op(
            exit_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        b.terminate(exit_bb, RTerm::Return(Some(zero)));
        (b.finish(), merge_bb, use_bb)
    }

    #[test]
    fn pass_2b_promotes_opt_field_ref_indirect_and_thin_parent() {
        let (interns, ids) = mk_opt_field_ref_world();

        // Positive 1: `Option<Parent>` (indirect `Parent`) -> direct `Field(f, 1)`.
        {
            let (mut func, merge_bb, use_bb) = build_opt_field_ref_case(
                &ids,
                OptFieldRefCase {
                    parent_opt_ty: ids.opt_entry,
                    parent_payload_ty: ids.entry_ty,
                    via_deref: false,
                    field_idx: 1,
                    second_some_field: None,
                    escape_f: false,
                },
            );
            func.verify(&interns.types).expect("pre verify");
            assert!(run_sink_with_interns(&mut func, &interns));
            func.verify(&interns.types).expect("post verify");
            assert_eq!(
                func.values[func.blocks[merge_bb].params[0]].ty,
                ids.opt_entry
            );
            assert!(func.blocks[use_bb].plain_ops.iter().any(|op| matches!(
                op.kind,
                OpKind::Field {
                    variant: None,
                    field: 1,
                    ..
                }
            )));
        }

        // Positive 2: `Option<&Parent>` (thin `&Parent`) -> `Deref(f)` + `Field(p, 1)`.
        {
            let (mut func, merge_bb, use_bb) = build_opt_field_ref_case(
                &ids,
                OptFieldRefCase {
                    parent_opt_ty: ids.opt_ref_entry,
                    parent_payload_ty: ids.ref_entry_thin,
                    via_deref: true,
                    field_idx: 1,
                    second_some_field: None,
                    escape_f: false,
                },
            );
            func.verify(&interns.types).expect("pre verify");
            assert!(run_sink_with_interns(&mut func, &interns));
            func.verify(&interns.types).expect("post verify");
            assert_eq!(
                func.values[func.blocks[merge_bb].params[0]].ty,
                ids.opt_ref_entry
            );
            assert!(func.blocks[use_bb].plain_ops.iter().any(|op| matches!(
                op.kind,
                OpKind::Field {
                    variant: None,
                    field: 1,
                    ..
                }
            )));
        }
    }

    #[test]
    fn pass_2b_fails_closed_on_mismatched_escaping_and_proto() {
        let (interns, ids) = mk_opt_field_ref_world();

        let neg_cases = [
            OptFieldRefCase {
                parent_opt_ty: ids.opt_entry,
                parent_payload_ty: ids.entry_ty,
                via_deref: false,
                field_idx: 1,
                second_some_field: Some(0),
                escape_f: false,
            },
            OptFieldRefCase {
                parent_opt_ty: ids.opt_entry,
                parent_payload_ty: ids.entry_ty,
                via_deref: false,
                field_idx: 1,
                second_some_field: None,
                escape_f: true,
            },
            OptFieldRefCase {
                parent_opt_ty: ids.opt_proto,
                parent_payload_ty: ids.proto_struct,
                via_deref: false,
                field_idx: 0,
                second_some_field: None,
                escape_f: false,
            },
        ];

        for case in neg_cases {
            let (mut func, merge_bb, _) = build_opt_field_ref_case(&ids, case);
            func.verify(&interns.types).expect("pre verify");
            let _ = run_sink_with_interns(&mut func, &interns);
            func.verify(&interns.types).expect("post verify");
            assert_eq!(
                func.values[func.blocks[merge_bb].params[0]].ty,
                ids.opt_ref_u32
            );
        }
    }

    struct MutSlotSinkWorldIds {
        mut_slice_u32: TypeId,
        mut_u32_slot: TypeId,
        raw_mut_u32_slot: TypeId,
        indirect_item: TypeId,
        mut_slice_indirect: TypeId,
        mut_indirect_thin: TypeId,
        s_init: crate::jir::interns::StrId,
    }

    fn mk_mut_slot_sink_world() -> (Interns, MutSlotSinkWorldIds) {
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::types::{AdtKind, NominalAbi, PinnedBoundary, StructMeta};

        const SLICE_U32: TypeId = TypeId(70);
        const SLICE_INDIRECT: TypeId = TypeId(75);
        let align4 = NonZeroU64::new(4).unwrap();
        let mut interns = mk_world();
        let s_init = interns.intern_str("init_slot");
        let s_item = interns.intern_str("Item");
        let s_val = interns.intern_str("val");
        let ids = MutSlotSinkWorldIds {
            mut_slice_u32: TypeId(71),
            mut_u32_slot: TypeId(72),
            raw_mut_u32_slot: TypeId(73),
            indirect_item: TypeId(74),
            mut_slice_indirect: TypeId(76),
            mut_indirect_thin: TypeId(77),
            s_init,
        };
        interns.intern_type(TypeDescriptor {
            id: SLICE_U32,
            name: None,
            kind: TypeKind::Slice(U32),
            layout: LayoutFacts::unsized_layout(0, align4),
            js: js_facts(SLICE_U32),
        });
        intern_ptr_ty(
            &mut interns,
            ids.mut_slice_u32,
            TypeKind::Reference {
                pointee: SLICE_U32,
                mutable: true,
            },
            PointerForm::FatSlice,
            8,
        );
        intern_ptr_ty(
            &mut interns,
            ids.mut_u32_slot,
            TypeKind::Reference {
                pointee: U32,
                mutable: true,
            },
            PointerForm::Slot,
            4,
        );
        intern_ptr_ty(
            &mut interns,
            ids.raw_mut_u32_slot,
            TypeKind::RawPointer {
                pointee: U32,
                mutable: true,
            },
            PointerForm::Slot,
            4,
        );
        interns.intern_type(TypeDescriptor {
            id: ids.indirect_item,
            name: Some(s_item),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 830,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_item,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_val),
                        ty: U32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, align4),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..js_facts(ids.indirect_item)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: SLICE_INDIRECT,
            name: None,
            kind: TypeKind::Slice(ids.indirect_item),
            layout: LayoutFacts::unsized_layout(0, align4),
            js: js_facts(SLICE_INDIRECT),
        });
        intern_ptr_ty(
            &mut interns,
            ids.mut_slice_indirect,
            TypeKind::Reference {
                pointee: SLICE_INDIRECT,
                mutable: true,
            },
            PointerForm::FatSlice,
            8,
        );
        intern_ptr_ty(
            &mut interns,
            ids.mut_indirect_thin,
            TypeKind::Reference {
                pointee: ids.indirect_item,
                mutable: true,
            },
            PointerForm::Thin,
            4,
        );
        (interns, ids)
    }

    #[test]
    fn pass_3_splits_hot_deref_and_sinks_mutable_slot_view_and_offset() {
        let (interns, ids) = mk_mut_slot_sink_world();

        // 1. Positive (`BorrowView` `mutable: true`): `let slot = &mut arr[c]; if *slot == 0 {
        //    init(slot); } else { *slot }` splits hot `Deref`s and sinks `slot` into `cold_bb`.
        {
            let mut b = FuncBuilder::new(
                item(980),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ids.mut_slice_u32, USIZE],
                    result: U32,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let cold_bb = b.block();
            let hot_bb = b.block();
            let arr = b.param(ids.mut_slice_u32, O);
            let idx = b.param(USIZE, O);

            let slot = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(arr),
                    path: vec![Proj::Deref, Proj::Index(idx)],
                    mutable: true,
                },
                ids.mut_u32_slot,
                O,
            );
            let cur = b.op(entry, OpKind::Deref(slot), U32, O);
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: cur,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(0, cold_bb)],
                    default: BlockTarget::bare(hot_bb),
                },
            );

            let res_cold = b.op(
                cold_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(981),
                        link_name: ids.s_init,
                    },
                    args: vec![slot],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                O,
            );
            b.terminate(cold_bb, RTerm::Return(Some(res_cold)));

            let res_hot = b.op(hot_bb, OpKind::Deref(slot), U32, O);
            b.terminate(hot_bb, RTerm::Return(Some(res_hot)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify");
            assert!(
                sink_pure_ops_standalone(&mut func, &interns.types),
                "Pass 3 must split hot Deref uses and sink mutable BorrowView into cold_bb"
            );
            func.verify(&interns.types).expect("post verify");
            assert!(
                func.blocks[cold_bb]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(slot)
                        && matches!(op.kind, OpKind::BorrowView { mutable: true, .. })),
                "original escaping mutable BorrowView must sink into cold_bb"
            );
            assert!(
                !func.blocks[entry]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(slot)),
                "original mutable BorrowView must not remain in entry"
            );
        }

        // 2. Positive (`Offset` + `BorrowView([Deref], mutable: true)` Mode B): hot `Deref` in
        //    `entry`, cold `init(slot)` in `cold_bb` sinks original `Offset` + reborrow into `cold_bb`.
        {
            let mut b = FuncBuilder::new(
                item(982),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ids.raw_mut_u32_slot, USIZE],
                    result: U32,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let cold_bb = b.block();
            let hot_bb = b.block();
            let base = b.param(ids.raw_mut_u32_slot, O);
            let idx = b.param(USIZE, O);

            let off = b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: base,
                    r: idx,
                    ty: ids.raw_mut_u32_slot,
                },
                ids.raw_mut_u32_slot,
                O,
            );
            let slot = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(off),
                    path: vec![Proj::Deref],
                    mutable: true,
                },
                ids.mut_u32_slot,
                O,
            );
            let cur = b.op(entry, OpKind::Deref(slot), U32, O);
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: cur,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(0, cold_bb)],
                    default: BlockTarget::bare(hot_bb),
                },
            );

            let res_cold = b.op(
                cold_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(983),
                        link_name: ids.s_init,
                    },
                    args: vec![slot],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                O,
            );
            b.terminate(cold_bb, RTerm::Return(Some(res_cold)));
            b.terminate(hot_bb, RTerm::Return(Some(cur)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify");
            assert!(
                sink_pure_ops_standalone(&mut func, &interns.types),
                "Pass 3 Mode B must clone hot Offset chain before Deref and sink original into cold_bb"
            );
            func.verify(&interns.types).expect("post verify");
            assert!(
                func.blocks[cold_bb]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(off))
                    && func.blocks[cold_bb]
                        .plain_ops
                        .iter()
                        .any(|op| op.result == Some(slot)),
                "original mutable Offset + reborrow must both sink into cold_bb"
            );
        }
    }

    #[test]
    fn pass_3_fails_closed_on_thin_mut_view_and_hot_store() {
        let (interns, ids) = mk_mut_slot_sink_world();

        // Negative 1: `mutable: true` `PointerForm::Thin` (`&mut arr[i]` on indirect struct slice)
        // reads heap memory and MUST NOT sink.
        {
            let mut b = FuncBuilder::new(
                item(984),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ids.mut_slice_indirect, USIZE],
                    result: U32,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let cold_bb = b.block();
            let hot_bb = b.block();
            let arr = b.param(ids.mut_slice_indirect, O);
            let idx = b.param(USIZE, O);

            let thin_slot = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(arr),
                    path: vec![Proj::Deref, Proj::Index(idx)],
                    mutable: true,
                },
                ids.mut_indirect_thin,
                O,
            );
            let loaded = b.op(entry, OpKind::Deref(thin_slot), ids.indirect_item, O);
            let v = b.op(
                entry,
                OpKind::Field {
                    base: loaded,
                    variant: None,
                    field: 0,
                },
                U32,
                O,
            );
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: v,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(0, cold_bb)],
                    default: BlockTarget::bare(hot_bb),
                },
            );
            let _ = b.op(
                cold_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(985),
                        link_name: ids.s_init,
                    },
                    args: vec![thin_slot],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                UNIT,
                O,
            );
            b.terminate(cold_bb, RTerm::Return(Some(v)));
            b.terminate(hot_bb, RTerm::Return(Some(v)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify");
            assert!(
                !sink_pure_ops_standalone(&mut func, &interns.types),
                "SOUNDNESS: mutable Thin BorrowView reads heap memory and MUST NOT sink"
            );
            func.verify(&interns.types).expect("post verify");
        }

        // Negative 2: hot `StoreThrough` in `entry` pins mutable `slot` in `entry`, so Mode B must
        // NOT split or sink `slot` into `cold_bb`.
        {
            let mut b = FuncBuilder::new(
                item(986),
                Signature {
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ids.mut_slice_u32, USIZE, U32],
                    result: U32,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let cold_bb = b.block();
            let hot_bb = b.block();
            let arr = b.param(ids.mut_slice_u32, O);
            let idx = b.param(USIZE, O);
            let new_v = b.param(U32, O);

            let slot = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(arr),
                    path: vec![Proj::Deref, Proj::Index(idx)],
                    mutable: true,
                },
                ids.mut_u32_slot,
                O,
            );
            let cur = b.op(entry, OpKind::Deref(slot), U32, O);
            b.effect(
                entry,
                OpKind::StoreThrough {
                    ptr: slot,
                    v: new_v,
                },
                O,
            );
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: cur,
                    scrut_ty: U32,
                    cases: vec![SwitchCase::bare(0, cold_bb)],
                    default: BlockTarget::bare(hot_bb),
                },
            );
            let res_cold = b.op(
                cold_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(987),
                        link_name: ids.s_init,
                    },
                    args: vec![slot],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                O,
            );
            b.terminate(cold_bb, RTerm::Return(Some(res_cold)));
            b.terminate(hot_bb, RTerm::Return(Some(cur)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify");
            assert!(
                !sink_pure_ops_standalone(&mut func, &interns.types),
                "hot StoreThrough in entry must pin mutable BorrowView in entry"
            );
            func.verify(&interns.types).expect("post verify");
        }
    }

    struct VecSinkWorldIds {
        ref_slice_u32: TypeId,
        mut_ref_slice_u32: TypeId,
        ptr_mut_u32: TypeId,
        vec_u32: TypeId,
        mut_ref_vec_u32: TypeId,
        pair: TypeId,
        ref_slice_pair: TypeId,
        vec_pair: TypeId,
        ref_vec_pair: TypeId,
        s_consume: crate::jir::interns::StrId,
        s_mutate: crate::jir::interns::StrId,
    }

    fn mk_vec_sink_world() -> (Interns, VecSinkWorldIds) {
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::types::{
            AdtKind, HeapAllocator, NominalAbi, PinnedBoundary, StructCandidate, StructMeta,
        };

        const SLICE_U32: TypeId = TypeId(150);
        const SLICE_PAIR: TypeId = TypeId(158);
        let align4 = NonZeroU64::new(4).unwrap();
        let mut interns = mk_world();
        let s_consume = interns.intern_str("consume_cold");
        let s_mutate = interns.intern_str("unknown_mutate");
        let s_vec = interns.intern_str("Vec");
        let s_pair = interns.intern_str("Pair");
        let s_x = interns.intern_str("x");
        let s_y = interns.intern_str("y");
        let s_buf = interns.intern_str("buf");
        let ids = VecSinkWorldIds {
            ref_slice_u32: TypeId(151),
            mut_ref_slice_u32: TypeId(152),
            ptr_mut_u32: TypeId(153),
            vec_u32: TypeId(154),
            mut_ref_vec_u32: TypeId(156),
            pair: TypeId(157),
            ref_slice_pair: TypeId(159),
            vec_pair: TypeId(160),
            ref_vec_pair: TypeId(161),
            s_consume,
            s_mutate,
        };
        interns.intern_type(TypeDescriptor {
            id: SLICE_U32,
            name: None,
            kind: TypeKind::Slice(U32),
            layout: LayoutFacts::unsized_layout(0, align4),
            js: JsFacts {
                is_indirect: true,
                ..js_facts(SLICE_U32)
            },
        });
        intern_ptr_ty(
            &mut interns,
            ids.ref_slice_u32,
            TypeKind::Reference {
                pointee: SLICE_U32,
                mutable: false,
            },
            PointerForm::FatSlice,
            8,
        );
        intern_ptr_ty(
            &mut interns,
            ids.mut_ref_slice_u32,
            TypeKind::Reference {
                pointee: SLICE_U32,
                mutable: true,
            },
            PointerForm::FatSlice,
            8,
        );
        intern_ptr_ty(
            &mut interns,
            ids.ptr_mut_u32,
            TypeKind::RawPointer {
                pointee: U32,
                mutable: true,
            },
            PointerForm::Slot,
            4,
        );
        interns.intern_type(TypeDescriptor {
            id: ids.vec_u32,
            name: Some(s_vec),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 990,
                },
                args: vec![U32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_buf),
                        ty: USIZE,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, align4),
            js: JsFacts {
                is_indirect: true,
                ..js_facts(ids.vec_u32)
            },
        });
        intern_ptr_ty(
            &mut interns,
            ids.mut_ref_vec_u32,
            TypeKind::Reference {
                pointee: ids.vec_u32,
                mutable: true,
            },
            PointerForm::Thin,
            4,
        );
        interns.intern_type(TypeDescriptor {
            id: ids.pair,
            name: Some(s_pair),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 991,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_pair,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_x),
                            ty: U32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_y),
                            ty: U32,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, align4),
            js: JsFacts {
                is_indirect: true,
                ..js_facts(ids.pair)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: SLICE_PAIR,
            name: None,
            kind: TypeKind::Slice(ids.pair),
            layout: LayoutFacts::unsized_layout(0, align4),
            js: JsFacts {
                is_indirect: true,
                ..js_facts(SLICE_PAIR)
            },
        });
        intern_ptr_ty(
            &mut interns,
            ids.ref_slice_pair,
            TypeKind::Reference {
                pointee: SLICE_PAIR,
                mutable: false,
            },
            PointerForm::FatSlice,
            8,
        );
        interns.intern_type(TypeDescriptor {
            id: ids.vec_pair,
            name: Some(s_vec),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 992,
                },
                args: vec![ids.pair],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_buf),
                        ty: USIZE,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, align4),
            js: JsFacts {
                is_indirect: true,
                ..js_facts(ids.vec_pair)
            },
        });
        intern_ptr_ty(
            &mut interns,
            ids.ref_vec_pair,
            TypeKind::Reference {
                pointee: ids.vec_pair,
                mutable: false,
            },
            PointerForm::Thin,
            4,
        );
        (interns, ids)
    }

    #[test]
    fn sinks_native_vec_and_soa_vec_as_slice_into_loop_cold_branch() {
        use crate::jir::repr::{
            Carrier, CarrierPolicy, NativeVecAction, NativeVecMeta, NativeVecOp, NativeVecStorage,
            SoaVecAction, SoaVecMeta, SoaVecOp, TypedArrayKind,
        };

        let (interns, ids) = mk_vec_sink_world();

        // 1. Positive: `NativeVec::AsSlice` in loop header before `if hot { push; continue; }
        //    else { cold(slice); return; }` has zero writes on `loop_hdr -> cold_bb` and sinks.
        {
            let mut b = FuncBuilder::new(
                item(990),
                Signature {
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ids.mut_ref_vec_u32, U32, BOOL],
                    result: U32,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let loop_hdr = b.block();
            let hot_bb = b.block();
            let cold_bb = b.block();
            let vec_ref = b.param(ids.mut_ref_vec_u32, O);
            let elem = b.param(U32, O);
            let hot_flag = b.param(BOOL, O);

            let nv_meta = NativeVecMeta {
                vec_ty: ids.vec_u32,
                elem_ty: U32,
                storage: NativeVecStorage::TypedArray(TypedArrayKind::U32),
                drop_is_noop: true,
            };

            b.terminate(entry, RTerm::Goto(BlockTarget::bare(loop_hdr)));
            let slice = b.op(
                loop_hdr,
                OpKind::NativeVec(Box::new(NativeVecOp {
                    meta: nv_meta,
                    action: NativeVecAction::AsSlice { vec: vec_ref },
                })),
                ids.ref_slice_u32,
                O,
            );
            b.terminate(
                loop_hdr,
                RTerm::Switch {
                    scrut: hot_flag,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, hot_bb)],
                    default: BlockTarget::bare(cold_bb),
                },
            );
            b.effect(
                hot_bb,
                OpKind::NativeVec(Box::new(NativeVecOp {
                    meta: nv_meta,
                    action: NativeVecAction::Push { vec: vec_ref, elem },
                })),
                O,
            );
            b.terminate(hot_bb, RTerm::Goto(BlockTarget::bare(loop_hdr)));
            let res = b.op(
                cold_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(991),
                        link_name: ids.s_consume,
                    },
                    args: vec![slice],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                O,
            );
            b.terminate(cold_bb, RTerm::Return(Some(res)));

            let policy = CarrierPolicy::BASELINE.with(Carrier::NativeVec);
            let mut func = b.finish();
            func.verify_carriers(&interns.types, policy)
                .expect("pre verify NativeVec::AsSlice");
            assert!(
                sink_pure_ops_standalone(&mut func, &interns.types),
                "NativeVec::AsSlice must sink out of loop header into cold arm"
            );
            func.verify_carriers(&interns.types, policy)
                .expect("post verify NativeVec::AsSlice");
            assert!(
                !func.blocks[loop_hdr]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(slice)),
                "NativeVec::AsSlice must not remain in loop header"
            );
            assert!(
                func.blocks[cold_bb]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(slice)),
                "NativeVec::AsSlice must sink into cold_bb"
            );
        }

        // 2. Positive: `SoaVec::AsSlice` in loop header sinks into same-depth cold loop arm.
        {
            let mut b = FuncBuilder::new(
                item(992),
                Signature {
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ids.ref_vec_pair, BOOL, BOOL],
                    result: U32,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let loop_hdr = b.block();
            let hot_bb = b.block();
            let cold_bb = b.block();
            let exit_bb = b.block();
            let vec_ref = b.param(ids.ref_vec_pair, O);
            let hot_flag = b.param(BOOL, O);
            let done_flag = b.param(BOOL, O);

            let soa_meta = SoaVecMeta {
                vec_ty: Some(ids.vec_pair),
                elem_ty: ids.pair,
                has_js_ref_cols: false,
            };

            b.terminate(entry, RTerm::Goto(BlockTarget::bare(loop_hdr)));
            let slice = b.op(
                loop_hdr,
                OpKind::SoaVec(Box::new(SoaVecOp {
                    meta: soa_meta,
                    action: SoaVecAction::AsSlice { vec: vec_ref },
                })),
                ids.ref_slice_pair,
                O,
            );
            b.terminate(
                loop_hdr,
                RTerm::Switch {
                    scrut: hot_flag,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, hot_bb)],
                    default: BlockTarget::bare(cold_bb),
                },
            );
            b.terminate(
                hot_bb,
                RTerm::Switch {
                    scrut: done_flag,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, exit_bb)],
                    default: BlockTarget::bare(loop_hdr),
                },
            );
            let _ = b.op(
                cold_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(993),
                        link_name: ids.s_consume,
                    },
                    args: vec![slice],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                O,
            );
            b.terminate(cold_bb, RTerm::Goto(BlockTarget::bare(loop_hdr)));
            let zero = b.op(
                exit_bb,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            b.terminate(exit_bb, RTerm::Return(Some(zero)));

            let policy = CarrierPolicy::BASELINE.with(Carrier::SoaVec);
            let mut func = b.finish();
            func.verify_carriers(&interns.types, policy)
                .expect("pre verify SoaVec::AsSlice");
            assert!(
                sink_pure_ops_standalone(&mut func, &interns.types),
                "SoaVec::AsSlice must sink out of loop header into cold arm"
            );
            func.verify_carriers(&interns.types, policy)
                .expect("post verify SoaVec::AsSlice");
            assert!(
                !func.blocks[loop_hdr]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(slice)),
                "SoaVec::AsSlice must not remain in loop header"
            );
            assert!(
                func.blocks[cold_bb]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(slice)),
                "SoaVec::AsSlice must sink into cold_bb"
            );
        }
    }

    #[test]
    fn fails_closed_for_native_vec_as_slice_across_intervening_mem_write_or_call() {
        use crate::jir::repr::{
            Carrier, CarrierPolicy, NativeVecAction, NativeVecMeta, NativeVecOp, NativeVecStorage,
            TypedArrayKind,
        };

        let (interns, ids) = mk_vec_sink_world();
        let policy = CarrierPolicy::BASELINE.with(Carrier::NativeVec);
        let nv_meta = NativeVecMeta {
            vec_ty: ids.vec_u32,
            elem_ty: U32,
            storage: NativeVecStorage::TypedArray(TypedArrayKind::U32),
            drop_is_noop: true,
        };

        #[derive(Clone, Copy)]
        enum Barrier {
            PushInDef,
            StoreThroughInDef,
            UnknownCallInDef,
            PushInMidDiamond,
        }

        for (label, barrier) in [
            ("NativeVec::Push in def_bb", Barrier::PushInDef),
            ("StoreThrough in def_bb", Barrier::StoreThroughInDef),
            ("unknown Call in def_bb", Barrier::UnknownCallInDef),
            ("NativeVec::Push in mid diamond", Barrier::PushInMidDiamond),
        ] {
            let mut b = FuncBuilder::new(
                item(994),
                Signature {
                    abi: AbiSignature {
                        parameters: 4,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ids.mut_ref_vec_u32, ids.ptr_mut_u32, U32, BOOL],
                    result: U32,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let vec_ref = b.param(ids.mut_ref_vec_u32, O);
            let raw_ptr = b.param(ids.ptr_mut_u32, O);
            let elem = b.param(U32, O);
            let cond = b.param(BOOL, O);

            let slice = b.op(
                entry,
                OpKind::NativeVec(Box::new(NativeVecOp {
                    meta: nv_meta,
                    action: NativeVecAction::AsSlice { vec: vec_ref },
                })),
                ids.ref_slice_u32,
                O,
            );

            match barrier {
                Barrier::PushInDef => {
                    b.effect(
                        entry,
                        OpKind::NativeVec(Box::new(NativeVecOp {
                            meta: nv_meta,
                            action: NativeVecAction::Push { vec: vec_ref, elem },
                        })),
                        O,
                    );
                }
                Barrier::StoreThroughInDef => {
                    b.effect(
                        entry,
                        OpKind::StoreThrough {
                            ptr: raw_ptr,
                            v: elem,
                        },
                        O,
                    );
                }
                Barrier::UnknownCallInDef => {
                    let _ = b.op(
                        entry,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: item(995),
                                link_name: ids.s_mutate,
                            },
                            args: Vec::new(),
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        UNIT,
                        O,
                    );
                }
                Barrier::PushInMidDiamond => {}
            }

            let target_bb = b.block();
            if matches!(barrier, Barrier::PushInMidDiamond) {
                let mid_bb = b.block();
                b.terminate(
                    entry,
                    RTerm::Switch {
                        scrut: cond,
                        scrut_ty: BOOL,
                        cases: vec![SwitchCase::bare(1, mid_bb)],
                        default: BlockTarget::bare(target_bb),
                    },
                );
                b.effect(
                    mid_bb,
                    OpKind::NativeVec(Box::new(NativeVecOp {
                        meta: nv_meta,
                        action: NativeVecAction::Push { vec: vec_ref, elem },
                    })),
                    O,
                );
                b.terminate(mid_bb, RTerm::Goto(BlockTarget::bare(target_bb)));
            } else {
                let hot_bb = b.block();
                b.terminate(
                    entry,
                    RTerm::Switch {
                        scrut: cond,
                        scrut_ty: BOOL,
                        cases: vec![SwitchCase::bare(1, target_bb)],
                        default: BlockTarget::bare(hot_bb),
                    },
                );
                b.terminate(hot_bb, RTerm::Return(Some(elem)));
            }

            let res = b.op(
                target_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(996),
                        link_name: ids.s_consume,
                    },
                    args: vec![slice],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                O,
            );
            b.terminate(target_bb, RTerm::Return(Some(res)));

            let mut func = b.finish();
            func.verify_carriers(&interns.types, policy)
                .expect("pre verify barrier");
            assert!(
                !sink_pure_ops_standalone(&mut func, &interns.types),
                "SOUNDNESS ({label}): NativeVec::AsSlice must NOT sink across intervening memory write/call"
            );
            func.verify_carriers(&interns.types, policy)
                .expect("post verify barrier");
            assert!(
                func.blocks[entry]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(slice)),
                "SOUNDNESS ({label}): NativeVec::AsSlice must stay pinned in entry"
            );
        }
    }

    #[test]
    fn sinks_subslice_borrow_views_into_cold_arm() {
        let (interns, ids) = mk_vec_sink_world();

        // 1. Positive: immutable `BorrowView([Deref, Subslice])` on `&[u8]` sinks into cold arm.
        {
            let mut b = FuncBuilder::new(
                item(997),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![REF_SLICE_U8, BOOL],
                    result: U32,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let cold_bb = b.block();
            let hot_bb = b.block();
            let slice = b.param(REF_SLICE_U8, O);
            let cond = b.param(BOOL, O);

            let sub = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(slice),
                    path: vec![
                        Proj::Deref,
                        Proj::Subslice {
                            from: 1,
                            to: 1,
                            from_end: true,
                        },
                    ],
                    mutable: false,
                },
                REF_SLICE_U8,
                O,
            );
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, cold_bb)],
                    default: BlockTarget::bare(hot_bb),
                },
            );
            let cold_res = b.op(
                cold_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(998),
                        link_name: ids.s_consume,
                    },
                    args: vec![sub],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                O,
            );
            b.terminate(cold_bb, RTerm::Return(Some(cold_res)));
            let zero = b.op(
                hot_bb,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            b.terminate(hot_bb, RTerm::Return(Some(zero)));

            let mut func = b.finish();
            func.verify(&interns.types)
                .expect("pre verify imm subslice");
            assert!(
                sink_pure_ops_standalone(&mut func, &interns.types),
                "immutable BorrowView([Deref, Subslice]) must sink into cold_bb"
            );
            func.verify(&interns.types)
                .expect("post verify imm subslice");
            assert!(
                !func.blocks[entry]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(sub))
                    && func.blocks[cold_bb]
                        .plain_ops
                        .iter()
                        .any(|op| op.result == Some(sub)),
                "immutable BorrowView([Deref, Subslice]) must move from entry to cold_bb"
            );
        }

        // 2. Positive: mutable `BorrowView([Deref, Subslice])` on `&mut [u32]` sinks into cold arm.
        {
            let mut b = FuncBuilder::new(
                item(999),
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ids.mut_ref_slice_u32, BOOL],
                    result: U32,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let cold_bb = b.block();
            let hot_bb = b.block();
            let slice = b.param(ids.mut_ref_slice_u32, O);
            let cond = b.param(BOOL, O);

            let sub_mut = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(slice),
                    path: vec![
                        Proj::Deref,
                        Proj::Subslice {
                            from: 0,
                            to: 2,
                            from_end: false,
                        },
                    ],
                    mutable: true,
                },
                ids.mut_ref_slice_u32,
                O,
            );
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, cold_bb)],
                    default: BlockTarget::bare(hot_bb),
                },
            );
            let cold_res = b.op(
                cold_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item(1000),
                        link_name: ids.s_consume,
                    },
                    args: vec![sub_mut],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                O,
            );
            b.terminate(cold_bb, RTerm::Return(Some(cold_res)));
            let zero = b.op(
                hot_bb,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            b.terminate(hot_bb, RTerm::Return(Some(zero)));

            let mut func = b.finish();
            func.verify(&interns.types)
                .expect("pre verify mut subslice");
            assert!(
                sink_pure_ops_standalone(&mut func, &interns.types),
                "mutable FatSlice BorrowView([Deref, Subslice]) must sink into cold_bb"
            );
            func.verify(&interns.types)
                .expect("post verify mut subslice");
            assert!(
                !func.blocks[entry]
                    .plain_ops
                    .iter()
                    .any(|op| op.result == Some(sub_mut))
                    && func.blocks[cold_bb]
                        .plain_ops
                        .iter()
                        .any(|op| op.result == Some(sub_mut)),
                "mutable FatSlice BorrowView([Deref, Subslice]) must move from entry to cold_bb"
            );
        }
    }

    #[test]
    fn sinks_readonly_field_and_fails_closed_across_set_field() {
        let (interns, ids) = mk_vec_sink_world();

        for with_set_field in [false, true] {
            let mut b = FuncBuilder::new(
                item(1001),
                Signature {
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ids.pair, U32, BOOL],
                    result: U32,
                },
            );
            let entry = FuncBuilder::ENTRY;
            let cold_bb = b.block();
            let hot_bb = b.block();
            let pair = b.param(ids.pair, O);
            let new_y = b.param(U32, O);
            let cond = b.param(BOOL, O);

            let field_y = b.op(
                entry,
                OpKind::Field {
                    base: pair,
                    variant: None,
                    field: 1,
                },
                U32,
                O,
            );
            if with_set_field {
                b.effect(
                    entry,
                    OpKind::SetField {
                        base: pair,
                        variant: None,
                        field: 1,
                        v: new_y,
                    },
                    O,
                );
            }
            b.terminate(
                entry,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, cold_bb)],
                    default: BlockTarget::bare(hot_bb),
                },
            );
            b.terminate(cold_bb, RTerm::Return(Some(field_y)));
            b.terminate(hot_bb, RTerm::Return(Some(new_y)));

            let mut func = b.finish();
            func.verify(&interns.types).expect("pre verify Field");
            let changed = sink_pure_ops_standalone(&mut func, &interns.types);
            func.verify(&interns.types).expect("post verify Field");
            if with_set_field {
                assert!(
                    !changed
                        && func.blocks[entry]
                            .plain_ops
                            .iter()
                            .any(|op| op.result == Some(field_y)),
                    "SOUNDNESS: Field must NOT sink past intervening SetField"
                );
            } else {
                assert!(
                    changed
                        && !func.blocks[entry]
                            .plain_ops
                            .iter()
                            .any(|op| op.result == Some(field_y))
                        && func.blocks[cold_bb]
                            .plain_ops
                            .iter()
                            .any(|op| op.result == Some(field_y)),
                    "read-only Field with zero intervening writes must sink into cold_bb"
                );
            }
        }
    }
}
