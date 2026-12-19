//! Slice-view forwarding and dominator-tree pure-op sinking for `partial_escape`.
//!
//! 1. [`forward_slice_views`]: forwards `PtrMetadata`, `ConstantIndex(0)`, constant-stride tail
//!    `Subslice`, and small fixed `[u8; N]` (`1..=8`) `Deref` loads through locally constructed
//!    immutable `SliceView` chains back to their underlying `&[T]` / `&[u8]` slice.
//! 2. [`sink_pure_ops`]: sinks strictly pure, non-throwing, memory-independent ops (`SliceView`,
//!    pure pointer/slice `BorrowView`/`RawView`, pure `Cast`/`Unary`/`Binary`, primitive `Const`)
//!    down the dominator tree to the LCA of their uses (clamped outside any natural loop not
//!    containing the defining block), so speculative `split_at` / `split_first` / chunk slices
//!    move out of hot fast paths into cold branches.

use std::collections::{BTreeMap, BTreeSet};

use crate::analysis::graph::natural_loops;
use crate::jir::interns::{Interns, StrId};
use crate::jir::repr::{Carrier, Func, Op, OpKind, Proj, RBlockId, Root, ValueId};
use crate::jir::semantic::{BinaryOp, CastKind, ConstTree, DropGlue, TypeId, UnaryOp};
use crate::jir::types::{IntWidth, TypeKind, TypeTable};

use super::super::cfg::{mask, sign_extend, Cfg, DefUse};
use super::super::slice_forward::{
    propagate_slice_views, slice_pointee_elem, slice_view_parts, SliceViewPropagation,
};
use super::{peeled_desc, substitute_dense, FastBuildHasher, FastMap, PeaPresence};

/// Whether slice-view forwarding is running before or after PEA scalarization.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum SliceForwardPhase {
    PrePea,
    PostPea,
}

/// Per-function cache for `TypeTable` descriptor lookups (`find_unsigned_int_ty` and
/// `find_ref_ty`) so repeated queries avoid re-scanning the entire descriptor table.
struct TypeLookupCache {
    unsigned_int: FastMap<u32, Option<TypeId>>,
    refs: FastMap<(TypeId, bool), Option<TypeId>>,
    /// Lazily populated index of all non-transparent `TypeKind::Reference` descriptors once
    /// multiple distinct reference queries miss, preserving first-match `.find()` order.
    ref_index: Option<FastMap<(TypeId, bool), TypeId>>,
}

impl Default for TypeLookupCache {
    fn default() -> Self {
        Self {
            unsigned_int: FastMap::with_hasher(FastBuildHasher),
            refs: FastMap::with_hasher(FastBuildHasher),
            ref_index: None,
        }
    }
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
            let mut idx = FastMap::with_hasher(FastBuildHasher);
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

/// Lazily computed [`DefUse`] cache shared across [`forward_slice_views`] sub-passes and
/// invalidated only when a sub-pass mutates `func`.
struct DefUseCache {
    du: Option<DefUse>,
}

impl DefUseCache {
    fn new() -> Self {
        Self { du: None }
    }

    fn get(&mut self, func: &Func) -> &DefUse {
        self.du.get_or_insert_with(|| DefUse::of(func))
    }

    fn invalidate(&mut self) {
        self.du = None;
    }
}

/// Builds deduplicated per-value op use sites and a terminator-use mask in one pass.
fn build_op_and_term_uses(func: &Func) -> (Vec<Vec<(RBlockId, usize)>>, Vec<bool>) {
    let mut op_uses: Vec<Vec<(RBlockId, usize)>> = vec![Vec::new(); func.values.len()];
    let mut term_used: Vec<bool> = vec![false; func.values.len()];
    for (bb, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.all_ops().enumerate() {
            op.kind.for_each_use(|v| {
                let list = &mut op_uses[v.0 as usize];
                if list.last().copied() != Some((bb, oi)) {
                    list.push((bb, oi));
                }
            });
        }
        block.term.for_each_use(|v| {
            term_used[v.0 as usize] = true;
        });
    }
    (op_uses, term_used)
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
    let OpKind::Const(ConstTree::Scalar { bits, bytes }) = du.def_kind(func, v)? else {
        return None;
    };
    let (signed, width) = table.int_info(func.values[v].ty)?;
    if width > 64 {
        return None;
    }
    let masked = mask(*bits, *bytes);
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
    let OpKind::Const(ConstTree::Scalar { bits, bytes }) = du.def_kind(func, v)? else {
        return None;
    };
    let (signed, width) = table.int_info(func.values[v].ty)?;
    if signed || width > 64 {
        return None;
    }
    u64::try_from(mask(*bits, *bytes)).ok()
}

/// Checks whether `v` (tracing backward through `Copy`/`Move` hops to an `OpKind::Aggregate`)
/// and all transitive `Move` aliases of every value on that chain have only non-mutating uses
/// (plus an optional single `allowed_op`, such as the `StoreThrough` currently being lowered).
fn unmutated_aggregate_chain(
    func: &Func,
    du: &DefUse,
    op_uses: &[Vec<(RBlockId, usize)>],
    term_used: &[bool],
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
        if term_used.get(w.0 as usize).copied().unwrap_or(true) {
            return None;
        }
        for &(u_bb, u_oi) in &op_uses[w.0 as usize] {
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
                let (op_uses, term_used) = build_op_and_term_uses(func);
                if let Some(peeled_base) =
                    unmutated_aggregate_chain(func, du, &op_uses, &term_used, *base, None)
                {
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
    const NONE: u32 = 0;
    const AGG: u32 = 1;
    let n = func.values.len();
    let mut stack_buf = [NONE; 128];
    let mut heap_buf;
    let def_tag: &mut [u32] = if n <= stack_buf.len() {
        &mut stack_buf[..n]
    } else {
        heap_buf = vec![NONE; n];
        &mut heap_buf
    };
    let mut has_field = false;
    let mut has_agg = false;
    for block in &func.blocks {
        for op in block.all_ops() {
            match op.kind {
                OpKind::Aggregate { .. } => {
                    has_agg = true;
                    if let Some(res) = op.result {
                        def_tag[res.0 as usize] = AGG;
                    }
                }
                OpKind::Move(src) => {
                    if let Some(res) = op.result {
                        def_tag[res.0 as usize] = src.0.saturating_add(2);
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
                let mut cur = base.0 as usize;
                for _ in 0..8 {
                    let tag = def_tag[cur];
                    if tag == AGG {
                        return true;
                    }
                    if tag >= 2 {
                        cur = (tag - 2) as usize;
                    } else {
                        break;
                    }
                }
                if def_tag[cur] == AGG {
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
    func: &mut Func,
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
            let mut tainted = vec![false; func.values.len()];
            let mut worklist: Vec<ValueId> = Vec::new();
            let mark_tainted = |v: ValueId, tainted: &mut [bool], worklist: &mut Vec<ValueId>| {
                if let Some(slot) = tainted.get_mut(v.0 as usize) {
                    if !*slot {
                        *slot = true;
                        worklist.push(v);
                    }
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
                            glue: crate::jir::semantic::DropGlue::None,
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
            let mut directly_mutated = vec![false; func.values.len()];
            let mut moved = vec![false; func.values.len()];
            for block in &func.blocks {
                for op in block.all_ops() {
                    if let Some(v) = op.kind.moved() {
                        if let Some(slot) = moved.get_mut(v.0 as usize) {
                            *slot = true;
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
                            if let Some(slot) = directly_mutated.get_mut(v.0 as usize) {
                                *slot = true;
                            }
                        }
                        OpKind::Drop {
                            root: Root::Value(v),
                            glue,
                            ..
                        } if !matches!(glue, crate::jir::semantic::DropGlue::None) => {
                            if let Some(slot) = directly_mutated.get_mut(v.0 as usize) {
                                *slot = true;
                            }
                        }
                        _ => {}
                    }
                }
            }
            let mark_directly_mutated =
                |v: ValueId,
                 directly_mutated: &mut [bool],
                 tainted: &mut [bool],
                 worklist: &mut Vec<ValueId>| {
                    if let Some(dm) = directly_mutated.get_mut(v.0 as usize) {
                        if !*dm {
                            *dm = true;
                            if let Some(t) = tainted.get_mut(v.0 as usize) {
                                *t = true;
                            }
                            worklist.push(v);
                            return;
                        }
                    }
                    mark_tainted(v, tainted, worklist);
                };
            while let Some(v) = worklist.pop() {
                match du.def_kind(func, v) {
                    Some(OpKind::Move(src)) => {
                        if directly_mutated[v.0 as usize] {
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
                    Some(OpKind::Field { base: src, .. }) if directly_mutated[v.0 as usize] => {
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
                                if directly_mutated[v.0 as usize] {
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
                    if du.use_count(res) == 0 || moved[res.0 as usize] {
                        continue;
                    }
                    // Walk `base` through `Move` while verifying nothing on the chain is tainted.
                    let mut cur = *base;
                    let mut ok = !tainted[cur.0 as usize];
                    for _ in 0..8 {
                        if !ok {
                            break;
                        }
                        match du.def_kind(func, cur) {
                            Some(OpKind::Move(src)) => {
                                cur = *src;
                                if tainted[cur.0 as usize] {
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
                    if moved[fv.0 as usize] {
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
                        || !tainted[fv.0 as usize];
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
        substitute_dense(func, &replace);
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

/// Traces a thin/slice/array element pointer back through `Cast(PtrToPtr|Subtype|PointerCoercion)`,
/// `Copy`/`Move`, `Binary(Offset)` / `Intrinsic("offset" | "arith_offset")`, and `RawView`/`BorrowView`
/// to an underlying immutable `&[T]` slice or `&[T; N]` array reference.
#[expect(
    clippy::too_many_arguments,
    reason = "recursive pointer-origin tracer threads read-only IR context and depth bound"
)]
fn trace_ptr_origin(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    du: &DefUse,
    views: &BTreeMap<ValueId, SliceViewInfo>,
    elem_ty: TypeId,
    start: ValueId,
    depth: u8,
) -> Option<SliceOrigin> {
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
        let base = trace_ptr_origin(func, table, interns, du, views, elem_ty, l, depth - 1)?;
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
        OpKind::Copy(x) | OpKind::Move(x) => {
            trace_ptr_origin(func, table, interns, du, views, elem_ty, *x, depth - 1)
        }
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
            trace_ptr_origin(func, table, interns, du, views, elem_ty, *v, depth - 1)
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
                        if let Some(deeper) = trace_ptr_origin(
                            func,
                            table,
                            interns,
                            du,
                            views,
                            elem_ty,
                            src,
                            depth - 1,
                        ) {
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
            trace_ptr_origin(func, table, interns, du, views, elem_ty, src, depth - 1)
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
            let origin = trace_ptr_origin(func, table, interns, du, views, elem_ty, ptr, 12);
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

/// Decomposes `StoreThrough { ptr, v }` of a little-endian primitive integer (`u16`/`u32`/`u64`/
/// `i16`/`i32`/`i64`) or small fixed integer array (`[u8/u16/u32/u64; 1..=4]`, `<= 16` bytes,
/// including transparent wrappers such as `Unaligned<[u64; 2]>`) written through a `Cast(PtrToPtr)`
/// from `*mut u8` into direct little-endian `u8` byte stores (`StoreThrough(Offset(bp, i), b_i)`).
///
/// Running this pre-PEA lets `partial_escape` scalarize the now-unescaped `[u64; 2]` aggregate
/// into pure 32-bit `(lo, hi)` lanes and eliminates `__rt.unscale_scalar`, `__rt.scalar_view`,
/// `__rt.pod_window_slot`, `__rt.write_array`, and `BigInt` packing on float/byte formatters.
#[expect(
    clippy::too_many_lines,
    reason = "plans and splices little-endian byte decompositions for integer and small array pointer stores"
)]
fn decompose_byte_ptr_stores(
    func: &mut Func,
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

    struct StorePlan {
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

    let mut plans: Vec<StorePlan> = {
        let du = du_cache.get(func);
        let mut op_term_uses = None;
        let mut plans: Vec<StorePlan> = Vec::new();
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
                        unwrap_steps.push((tf.field, tf.ty));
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
                let (elem_ty, elem_ref_ty, direct_elems, elem_count, elem_bytes) =
                    match inner_desc.kind {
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
                                let (op_uses, term_used) = op_term_uses
                                    .get_or_insert_with(|| build_op_and_term_uses(func));
                                unmutated_aggregate_chain(
                                    func,
                                    du,
                                    op_uses,
                                    term_used,
                                    *v,
                                    Some((bb, op_idx)),
                                )
                                .and_then(|peeled_v| {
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
                                })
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

                plans.push(StorePlan {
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
    };

    if plans.is_empty() {
        return false;
    }

    // Soundness guard: rewriting `StoreThrough(bp as *mut T, v)` into raw `u8` stores on `bp`
    // is only legal (and only eliminates the typed cast) when every typed pointer along the cast
    // chain becomes dead after decomposition AND `bp` has no other live wide-typed cast. Otherwise
    // a live typed view (e.g. `let raw = alloc(...) as *mut u32; *raw = 41; Box::from_raw(raw)`)
    // would alias newly introduced raw byte writes after `byte_views::analyze_reachable` has run.
    let (op_uses, term_used) = build_op_and_term_uses(func);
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
                    if term_used[v.0 as usize] {
                        return false;
                    }
                    op_uses[v.0 as usize].iter().all(|&(ubb, uoi)| {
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
            !op_uses[plan.byte_ptr.0 as usize].iter().any(|&(ubb, uoi)| {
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

    if plans.is_empty() {
        return false;
    }

    let u32_ty = ty_cache.find_unsigned_int_ty(table, 32);
    plans.sort_by(|a, b| b.bb.cmp(&a.bb).then_with(|| b.op_idx.cmp(&a.op_idx)));

    for plan in plans {
        let origin = func.blocks[plan.bb].plain_ops[plan.op_idx].origin;
        let off_ty = u32_ty.unwrap_or(plan.u8_ty);
        let off_bytes: u8 = if u32_ty.is_some() { 4 } else { 1 };
        let shift_ty = off_ty;
        let shift_bytes = off_bytes;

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
                            bytes: shift_bytes,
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
                            bytes: off_bytes,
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
            fields.push(tf.field);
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
    op_uses: &[Vec<(RBlockId, usize)>],
    term_used: &[bool],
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
        if term_used[v.0 as usize] || func.values[v].carrier != Carrier::Baseline {
            return None;
        }
        for &(bb, oi) in &op_uses[v.0 as usize] {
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
                            if is_raw && !term_used[res.0 as usize] {
                                let all_deref_borrows =
                                    op_uses[res.0 as usize].iter().all(|&(u_bb, u_oi)| {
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

#[expect(
    clippy::too_many_arguments,
    reason = "classifies both Cell-stored and SSA-value byte array initializers"
)]
fn classify_array_init(
    func: &Func,
    du: &DefUse,
    op_uses: &[Vec<(RBlockId, usize)>],
    term_used: &[bool],
    v: ValueId,
    m: u64,
    wrapper_fields: &[u32],
    require_single_use: bool,
) -> Option<InitShrinkPlan> {
    if term_used[v.0 as usize] || (require_single_use && op_uses[v.0 as usize].len() != 1) {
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
    func: &mut Func,
    table: &TypeTable,
    du_cache: &mut DefUseCache,
) -> bool {
    use crate::jir::repr::CellId;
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

    let (op_uses, term_used) = build_op_and_term_uses(func);

    // 1. Local `Cell` arrays or single-field wrappers over `[T; M]`.
    let mut cell_ops: Vec<Vec<(RBlockId, usize)>> = vec![Vec::new(); func.cells.len()];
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
                cell_ops[c.0 as usize].push((bb, oi));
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
        for (ci, ops_for_cell) in cell_ops.iter().enumerate() {
            let cell = CellId(ci as u32);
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
                        let Some(plan) = classify_array_init(
                            func,
                            du,
                            &op_uses,
                            &term_used,
                            *v,
                            m,
                            &wrapper_fields,
                            true,
                        ) else {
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
                audit_prefix_views(func, table, &op_uses, &term_used, &view_roots, elem_ty, m)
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
        for vi in 0..func.values.len() {
            let v = ValueId(vi as u32);
            if term_used[vi] || func.values[v].carrier != Carrier::Baseline {
                continue;
            }
            let arr_ty = func.values[v].ty;
            let Some((_inner_ty, elem_ty, m, wrapper_fields)) =
                peel_byte_array_wrapper(table, arr_ty)
            else {
                continue;
            };
            let Some(init_plan) =
                classify_array_init(func, du, &op_uses, &term_used, v, m, &wrapper_fields, false)
            else {
                continue;
            };
            let mut view_ops: Vec<(RBlockId, usize)> = Vec::new();
            let mut view_roots: Vec<ValueId> = Vec::new();
            let mut ok = true;
            for &(u_bb, u_oi) in &op_uses[vi] {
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
                audit_prefix_views(func, table, &op_uses, &term_used, &view_roots, elem_ty, m)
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

    for plan in cell_plans {
        func.cells[plan.cell].ty = plan.arr_n_ty;
        for init_plan in plan.init_plans {
            apply_init_shrink(func, init_plan, plan.arr_n_ty, plan.n, &plan.wrapper_fields);
        }
        rewrite_prefix_leaves(func, table, Root::Cell(plan.cell), plan.leaves);
        for &(bb, oi) in &cell_ops[plan.cell.0 as usize] {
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
    func: &mut Func,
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

    let (op_uses, term_used) = build_op_and_term_uses(func);

    let mut changed = false;
    let block_count = func.blocks.len();
    for bi in 0..block_count {
        let bb = RBlockId(bi as u32);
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
                if term_used[cur.0 as usize] || func.values[cur].carrier != Carrier::Baseline {
                    ok = false;
                    break;
                }
                for &(u_bb, u_oi) in &op_uses[cur.0 as usize] {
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

            func.blocks[bb].plain_ops[oi].kind = new_root_kind;
            for (c_bb, c_oi, c_src) in chain_casts {
                func.blocks[c_bb].plain_ops[c_oi].kind = OpKind::Copy(c_src);
            }
            for v in visited {
                func.values[v].ty = target_ref_ty;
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
    forward_slice_views_with_presence(func, table, interns, cfg, phase, presence, false)
}

#[expect(
    clippy::too_many_lines,
    reason = "orchestrates slice-view forwarding rewrites (PtrMetadata, ConstantIndex, Subslice, byte array loads)"
)]
pub(super) fn forward_slice_views_with_presence(
    func: &mut Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    cfg: &Cfg,
    phase: SliceForwardPhase,
    presence: PeaPresence,
    pre_slice_clean: bool,
) -> bool {
    let mut du_cache = DefUseCache::new();
    let mut ty_cache = TypeLookupCache::default();
    let mut pre_mutated = false;
    if !(phase == SliceForwardPhase::PostPea && pre_slice_clean) {
        if phase == SliceForwardPhase::PrePea
            && presence.needs_decompose_byte_ptr_stores()
            && decompose_byte_ptr_stores(func, table, cfg, &mut du_cache, &mut ty_cache)
        {
            pre_mutated = true;
        }
        if (pre_mutated || presence.has(PeaPresence::PREFIX_CAST_ARRAY))
            && shrink_prefix_cast_arrays(func, table, &mut du_cache)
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
        fold_immutable_aggregate_fields(func, table, cfg, &mut du_cache)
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
                    break;
                }
            }
            if has_slice_view && has_byte_array_deref {
                break;
            }
        }
        (has_slice_view, has_byte_array_deref)
    };
    if !has_slice_view && !has_byte_array_deref {
        return pre_changed;
    }

    enum ByteLoadOffset {
        Const(u64),
        Dynamic { val: ValueId, ty: TypeId, bytes: u8 },
    }

    enum Rewrite {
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

    let mut rewrites: Vec<(RBlockId, usize, Rewrite)> = {
        let du = du_cache.get(func);
        let views = if has_slice_view {
            collect_slice_views(func, table, interns, cfg, du)
        } else {
            BTreeMap::new()
        };
        let mut rewrites: Vec<(RBlockId, usize, Rewrite)> = Vec::new();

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
                                Rewrite::ReplaceKind(OpKind::Copy(info.len)),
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
                                Rewrite::ReplaceKind(OpKind::BorrowView {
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
                                Rewrite::ReplaceKind(OpKind::BorrowView {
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
                        let arr_ty = func.values[res].ty;
                        let Some(TypeKind::Array { element, length }) =
                            table.get(table.peeled(arr_ty)).map(|d| &d.kind)
                        else {
                            continue;
                        };
                        let n = *length;
                        let u8_ty = *element;
                        if !(1..=8).contains(&n)
                            || table.int_info(u8_ty) != Some((false, 8))
                            || table
                                .get(arr_ty)
                                .is_some_and(|d| d.js.transparent.is_some())
                        {
                            continue;
                        }
                        // Require an immutable `&[u8; N]` reference so Rust validity guarantees all
                        // `N` bytes are in bounds of the backing immutable `&[u8]` / `&[u8; M]`.
                        let ptr_ty = func.values[*ptr].ty;
                        if !matches!(
                            table.get(table.peeled(ptr_ty)).map(|d| &d.kind),
                            Some(TypeKind::Reference { mutable: false, .. })
                        ) {
                            continue;
                        }
                        let Some(orig) =
                            trace_ptr_origin(func, table, interns, du, &views, u8_ty, *ptr, 12)
                        else {
                            continue;
                        };
                        // Do not churn a plain `Deref` of an already-typed `&[u8; N]` value.
                        if orig.src_slice == peel_trivial_alias(func, du, *ptr) {
                            continue;
                        }
                        let load_off = match orig.offset {
                            SliceOffset::Zero => {
                                if orig.static_len.is_some_and(|m| n > m) {
                                    continue;
                                }
                                ByteLoadOffset::Const(0)
                            }
                            SliceOffset::Dynamic {
                                known_const: Some(off),
                                ..
                            } => {
                                let Some(end) = off.checked_add(n) else {
                                    continue;
                                };
                                if orig.static_len.is_some_and(|m| end > m) {
                                    continue;
                                }
                                ByteLoadOffset::Const(off)
                            }
                            SliceOffset::Dynamic {
                                value: dyn_off,
                                known_const: None,
                            } => {
                                let off_ty = func.values[dyn_off].ty;
                                let Some((false, bits)) = table.int_info(off_ty) else {
                                    continue;
                                };
                                if !matches!(bits, 32 | 64)
                                    || func.values[dyn_off].carrier != Carrier::Baseline
                                    || !du
                                        .def_block(dyn_off)
                                        .is_some_and(|def_bb| cfg.doms.dominates(def_bb, bb))
                                {
                                    continue;
                                }
                                ByteLoadOffset::Dynamic {
                                    val: dyn_off,
                                    ty: off_ty,
                                    bytes: (bits / 8) as u8,
                                }
                            }
                        };
                        if !du
                            .def_block(orig.src_slice)
                            .is_some_and(|def_bb| cfg.doms.dominates(def_bb, bb))
                        {
                            continue;
                        }
                        let Some(u8_ref_ty) = ty_cache.find_ref_ty(table, u8_ty, false) else {
                            continue;
                        };
                        rewrites.push((
                            bb,
                            op_idx,
                            Rewrite::ByteArrayLoad {
                                src_slice: orig.src_slice,
                                off: load_off,
                                n,
                                u8_ty,
                                u8_ref_ty,
                                arr_ty,
                            },
                        ));
                    }
                    _ => {}
                }
            }
        }
        rewrites
    };

    if rewrites.is_empty() {
        return pre_changed;
    }

    // Apply in reverse `(bb, op_idx)` order so earlier op indices stay exact when splicing.
    rewrites.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    for (bb, op_idx, rewrite) in rewrites {
        match rewrite {
            Rewrite::ReplaceKind(new_kind) => {
                func.blocks[bb].plain_ops[op_idx].kind = new_kind;
            }
            Rewrite::ByteArrayLoad {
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
                            bytes: off_bytes,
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
                                        bytes: off_bytes,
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

    true
}

fn is_pure_address_proj(path: &[Proj]) -> bool {
    matches!(
        path,
        [Proj::Deref]
            | [
                Proj::Deref,
                Proj::Subslice { .. } | Proj::Index(_) | Proj::ConstantIndex { .. }
            ]
    )
}

fn is_pure_local_array_view_path(func: &Func, path: &[Proj], moved: &[bool]) -> bool {
    match path {
        [] => true,
        [Proj::ConstantIndex { .. } | Proj::Subslice { .. }] => true,
        [Proj::Index(idx)] => {
            func.values
                .get(*idx)
                .is_some_and(|d| d.carrier == Carrier::Baseline)
                && !moved.get(idx.0 as usize).copied().unwrap_or(true)
        }
        _ => false,
    }
}

fn is_pure_scalar_array_aggregate(
    func: &Func,
    table: &TypeTable,
    res_ty: TypeId,
    op: &Op,
    moved: &[bool],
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
            && !moved.get(f.0 as usize).copied().unwrap_or(true)
    })
}

fn is_pure_int_to_byte_array_transmute(
    func: &Func,
    table: &TypeTable,
    res_ty: TypeId,
    op: &Op,
    moved: &[bool],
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
        || moved.get(v.0 as usize).copied().unwrap_or(true)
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

struct SinkFacts {
    moved: Vec<bool>,
    escaped_for_view: Vec<bool>,
    local_scalar_array: Vec<bool>,
}

fn collect_sink_facts(func: &Func, table: &TypeTable) -> SinkFacts {
    let n = func.values.len();
    let mut moved = vec![false; n];
    let mut mutated_or_stored = vec![false; n];
    let mut escaped_for_view = vec![false; n];
    let mut has_array_candidate = false;

    let mark = |flags: &mut [bool], v: ValueId| {
        if let Some(slot) = flags.get_mut(v.0 as usize) {
            *slot = true;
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
                    kind: CastKind::Transmute,
                    ..
                } => {
                    has_array_candidate = true;
                    op.kind.for_each_use(|v| mark(&mut escaped_for_view, v));
                }
                OpKind::SetField { base, v, .. } => {
                    mark(&mut mutated_or_stored, *base);
                    mark(&mut mutated_or_stored, *v);
                    mark(&mut escaped_for_view, *base);
                    mark(&mut escaped_for_view, *v);
                }
                OpKind::SetDiscriminant { base, .. } => {
                    mark(&mut mutated_or_stored, *base);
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

    let mut local_scalar_array = vec![false; n];
    if has_array_candidate {
        for block in &func.blocks {
            for op in &block.plain_ops {
                let Some(res) = op.result else {
                    continue;
                };
                let ri = res.0 as usize;
                let Some(res_def) = func.values.get(res) else {
                    continue;
                };
                if res_def.carrier != Carrier::Baseline
                    || mutated_or_stored.get(ri).copied().unwrap_or(true)
                {
                    continue;
                }
                if is_pure_scalar_array_aggregate(func, table, res_def.ty, op, &moved)
                    || is_pure_int_to_byte_array_transmute(func, table, res_def.ty, op, &moved)
                {
                    local_scalar_array[ri] = true;
                }
            }
        }
    }

    SinkFacts {
        moved,
        escaped_for_view,
        local_scalar_array,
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
        "wrapping_sub" | "unchecked_sub" => {
            args.len() == 2
                && arg_ty(0).is_some_and(|ty| table.int_info(ty).is_some())
                && table.int_info(res_ty).is_some()
        }
        "likely" | "unlikely" => args.len() == 1,
        _ => false,
    }
}

fn is_sinkable_pure_op(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    facts: &SinkFacts,
    op: &Op,
) -> bool {
    let Some(res) = op.result else {
        return false;
    };
    let Some(res_def) = func.values.get(res) else {
        return false;
    };
    if res_def.carrier != Carrier::Baseline {
        return false;
    }
    match &op.kind {
        OpKind::SliceView { .. } => true,
        OpKind::Intrinsic { name, args, .. } => {
            is_sinkable_pure_intrinsic(func, table, interns, *name, args, res_def.ty)
        }
        OpKind::Aggregate { .. }
        | OpKind::Cast {
            kind: CastKind::Transmute,
            ..
        } => facts
            .local_scalar_array
            .get(res.0 as usize)
            .copied()
            .unwrap_or(false),
        OpKind::Copy(_) | OpKind::Move(_) => match table.get(res_def.ty) {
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
        },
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
            let is_ptr_deref = is_pure_address_proj(path)
                && func.values.get(*v).is_some_and(|d| {
                    matches!(
                        peeled_desc(table, d.ty).map(|td| &td.kind),
                        Some(TypeKind::Reference { .. } | TypeKind::RawPointer { .. })
                    )
                });
            let is_immutable_local_arr_view = {
                let vi = v.0 as usize;
                facts.local_scalar_array.get(vi).copied().unwrap_or(false)
                    && !facts.escaped_for_view.get(vi).copied().unwrap_or(true)
                    && !facts.moved.get(vi).copied().unwrap_or(true)
                    && is_pure_local_array_view_path(func, path, &facts.moved)
            };
            is_ptr_deref || is_immutable_local_arr_view
        }
        OpKind::Cast {
            kind:
                CastKind::PtrToPtr | CastKind::Subtype | CastKind::PointerCoercion | CastKind::IntToInt,
            ..
        } => true,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata | UnaryOp::Not | UnaryOp::Neg,
            ..
        } => true,
        OpKind::Binary {
            op:
                BinaryOp::Offset
                | BinaryOp::Add
                | BinaryOp::Sub
                | BinaryOp::SubUnchecked
                | BinaryOp::Mul
                | BinaryOp::BitAnd
                | BinaryOp::BitOr
                | BinaryOp::BitXor
                | BinaryOp::Shl
                | BinaryOp::Shr
                | BinaryOp::Eq
                | BinaryOp::Ne
                | BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge,
            ..
        } => true,
        _ => false,
    }
}

/// Fast O(Ops) check for whether any sinkable pure op is used exclusively outside its defining
/// block. The first op sunk by [`sink_pure_ops`] must satisfy this (any use inside `def_bb` pins
/// `lca == def_bb`), so returning `None` avoids building [`Cfg`] and `natural_loops` completely.
/// When `Some(is_sinkable)` is returned, `sink_pure_ops_checked` reuses the precomputed mask.
fn find_cross_block_sinkable(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
) -> Option<Vec<bool>> {
    if func.blocks.len() <= 1 {
        return None;
    }
    let facts = collect_sink_facts(func, table);
    const NOT_SINKABLE: u32 = u32::MAX;
    let n_values = func.values.len();
    let mut stack_def = [NOT_SINKABLE; 128];
    let mut heap_def;
    let sinkable_def_bb: &mut [u32] = if n_values <= stack_def.len() {
        &mut stack_def[..n_values]
    } else {
        heap_def = vec![NOT_SINKABLE; n_values];
        &mut heap_def
    };
    let mut any_sinkable = false;
    for (bb, block) in func.blocks.iter_enumerated() {
        for op in &block.plain_ops {
            if is_sinkable_pure_op(func, table, interns, &facts, op) {
                if let Some(val) = op.result {
                    if let Some(slot) = sinkable_def_bb.get_mut(val.0 as usize) {
                        *slot = bb.0;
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
    let mut stack_flags = [0u8; 128];
    let mut heap_flags;
    let use_flags: &mut [u8] = if n_values <= stack_flags.len() {
        &mut stack_flags[..n_values]
    } else {
        heap_flags = vec![0u8; n_values];
        &mut heap_flags
    };
    for (bb, block) in func.blocks.iter_enumerated() {
        block.for_each_use(|v| {
            let vi = v.0 as usize;
            if let Some(&def_bb) = sinkable_def_bb.get(vi) {
                if def_bb != NOT_SINKABLE {
                    use_flags[vi] |= if def_bb == bb.0 {
                        USED_IN_DEF
                    } else {
                        USED_OUTSIDE
                    };
                }
            }
        });
    }
    if !use_flags.contains(&USED_OUTSIDE) {
        return None;
    }
    Some(sinkable_def_bb.iter().map(|&d| d != NOT_SINKABLE).collect())
}

/// Standalone entry point for [`sink_pure_ops`], fast-exiting before building [`Cfg`] when no
/// sinkable pure op can move across blocks.
#[cfg(test)]
pub(super) fn sink_pure_ops_standalone(func: &mut Func, table: &TypeTable) -> bool {
    sink_pure_ops_standalone_with_interns(func, table, None)
}

/// Interns-aware standalone entry point for [`sink_pure_ops`].
pub(super) fn sink_pure_ops_standalone_with_interns(
    func: &mut Func,
    table: &TypeTable,
    interns: Option<&Interns>,
) -> bool {
    let Some(is_sinkable) = find_cross_block_sinkable(func, table, interns) else {
        return false;
    };
    let cfg = Cfg::of(func);
    sink_pure_ops_checked(func, &cfg, &is_sinkable)
}

/// Sinks pure, memory-independent ops down the dominator tree to the LCA of their use blocks,
/// clamped outside any natural loop that does not contain the original defining block.
pub(super) fn sink_pure_ops(
    func: &mut Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    cfg: &Cfg,
) -> bool {
    let Some(is_sinkable) = find_cross_block_sinkable(func, table, interns) else {
        return false;
    };
    sink_pure_ops_checked(func, cfg, &is_sinkable)
}

fn sink_pure_ops_checked(func: &mut Func, cfg: &Cfg, is_sinkable: &[bool]) -> bool {
    let n_blocks = func.blocks.len();
    let loop_info = natural_loops(n_blocks, &cfg.doms);

    // Precompute flat dense `[loop_idx * n_blocks + bb]` membership matrix for O(1) checks.
    let num_loops = loop_info.loops.len();
    let mut loop_members = vec![false; num_loops * n_blocks];
    for (li, blocks) in loop_info.loops.values().enumerate() {
        let base = li * n_blocks;
        for &bb in blocks {
            loop_members[base + bb.0 as usize] = true;
        }
    }

    // Map each sinkable ValueId -> all blocks where it is used (ops, terminator, or edge args).
    let mut use_bbs: Vec<Vec<RBlockId>> = vec![Vec::new(); func.values.len()];
    let mut used_in_unreachable: Vec<bool> = vec![false; func.values.len()];
    for (bb, block) in func.blocks.iter_enumerated() {
        let reachable = cfg.doms.is_reachable(bb);
        block.for_each_use(|v| {
            let vi = v.0 as usize;
            if !is_sinkable.get(vi).copied().unwrap_or(false) {
                return;
            }
            if !reachable {
                used_in_unreachable[vi] = true;
                return;
            }
            let list = &mut use_bbs[vi];
            if list.last().copied() != Some(bb) {
                list.push(bb);
            }
        });
    }

    let mut moved_any = false;
    let mut operands: Vec<ValueId> = Vec::new();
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
            let vi = val.0 as usize;
            if !is_sinkable.get(vi).copied().unwrap_or(false) {
                continue;
            }
            if used_in_unreachable.get(vi).copied().unwrap_or(true) {
                continue;
            }
            let uses = &use_bbs[vi];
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
            let mut target = lca;
            if num_loops > 0 {
                let def_depth = loop_info.depth(def_bb);
                while target != def_bb {
                    let t_idx = target.0 as usize;
                    let d_idx = def_bb.0 as usize;
                    let enters_new_loop = loop_info.depth(target) > def_depth
                        || (0..num_loops).any(|li| {
                            let base = li * n_blocks;
                            loop_members[base + t_idx] && !loop_members[base + d_idx]
                        });
                    if !enters_new_loop {
                        break;
                    }
                    match cfg.doms.idom[target] {
                        Some(parent) => target = parent,
                        None => {
                            target = def_bb;
                            break;
                        }
                    }
                }
            }
            if target == def_bb || !cfg.doms.dominates(def_bb, target) {
                continue;
            }

            // Move the op from `def_bb` to the start of `target`.
            let op = func.blocks[def_bb].plain_ops.remove(op_idx);
            // Update `use_bbs` for every sinkable operand of `op` so earlier producers in `def_bb`
            // (or dominating blocks) see the op's new home in `target` on this exact pass!
            operands.clear();
            op.kind.for_each_use(|u| {
                if is_sinkable.get(u.0 as usize).copied().unwrap_or(false) {
                    operands.push(u);
                }
            });
            func.blocks[target].plain_ops.insert(0, op);
            moved_any = true;

            for &u in &operands {
                // Recompute `use_bbs[u]` cleanly only for `def_bb` and `target`.
                let ui = u.0 as usize;
                let still_in_def = {
                    let mut found = false;
                    func.blocks[def_bb].for_each_use(|v| {
                        if v == u {
                            found = true;
                        }
                    });
                    found
                };
                if let Some(list) = use_bbs.get_mut(ui) {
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
    use crate::jir::repr::{BlockTarget, FuncBuilder, OpKind, RCallee, RTerm, Root, SwitchCase};
    use crate::jir::semantic::{
        AbiSignature, BinaryOp, CallSemantic, CastKind, ConstTree, DefinitionId, ItemId, Signature,
        TypeId,
    };
    use crate::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm,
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
                int: Some(IntFacts { signed, width }),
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
                fields: (0..len as u32)
                    .map(|i| FieldDescriptor {
                        key: FieldKey::Index(i),
                        ty: U8,
                        offset: u64::from(i),
                    })
                    .collect(),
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
                    pointer_form: Some(form),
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
                    pointer_form: Some(form),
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
            OpKind::Const(ConstTree::Scalar { bits: 24, bytes: 4 }),
            U32,
            O,
        );
        let c16 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar { bits: 16, bytes: 4 }),
            U32,
            O,
        );
        let c8 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar { bits: 8, bytes: 4 }),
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
            OpKind::Const(ConstTree::Scalar { bits: 4, bytes: 4 }),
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
            OpKind::Const(ConstTree::Scalar { bits: 2, bytes: 4 }),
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
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 1 }),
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
            OpKind::Const(ConstTree::Scalar { bits: 4, bytes: 4 }),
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
                fields: vec![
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
                ],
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
        let _ = fold_immutable_aggregate_fields(&mut func, &interns.types, &cfg, &mut du_cache);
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
        assert!(!fold_immutable_aggregate_fields(
            &mut func2,
            &interns.types,
            &cfg2,
            &mut du_cache2,
        ));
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
                pointer_form: Some(PointerForm::FatSlice),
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
                pointer_form: Some(PointerForm::Slot),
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
        assert!(sink_pure_ops_standalone_with_interns(
            &mut func,
            &interns.types,
            Some(&interns),
        ));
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
}
