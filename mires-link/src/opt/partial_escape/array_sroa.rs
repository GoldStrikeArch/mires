//! Small constant-trip fixed-array literal SROA and bounded unrolling (`length` in `2..=4`).
//!
//! Eliminates short non-escaping, read-only fixed-size array literals (`[e_0, ..., e_{N-1}]` or
//! `[e; N]` with `2 <= N <= 4`) that are:
//! 1. Indexed only with compile-time constant indices (including through `RawView`/`SliceRef`
//!    coercions that value-only PEA does not track),
//! 2. Indexed by the induction variable `0..N` of a small, single-latch, non-nested natural loop
//!    (`<= 4` blocks, `<= 25` ops — allowing `Call`/`Host`/`Assert`/tiny diamonds that
//!    `opt::loop_unroll` skips), unrolling the `N` iterations and substituting each `arr[i]` with
//!    scalar `e_i`, OR
//! 3. Indexed at `1..=2` dynamic sites with a dominating proof that `0 <= k < N`, lowering each
//!    read to a bounded `RTerm::Switch` over `0..N` selecting `e_0..e_{N-1}`.
//!
//! Every mode fails closed whenever the array may escape, be mutated, hold cloning elements,
//! exceed size bounds, or be indexed by an unproven index.

use std::collections::{BTreeMap, BTreeSet};

use mires_object::index_vec::IndexVec;

use crate::analysis::graph::natural_loops;
use crate::jir::interns::Interns;
use crate::jir::repr::{
    BlockTarget, Carrier, CellId, Defs, Func, FuncMut, InvokeOp, Op, OpKind, Proj, RBlock,
    RBlockId, RTerm, Root, SwitchCase, ValueId,
};
use crate::jir::semantic::{BinaryOp, CastKind, ConstTree, DropGlue, TypeId, UnaryOp};
use crate::jir::types::{IntWidth, TypeKind, TypeTable};

use super::super::cfg::Cfg;
use super::peeled_desc;

const MIN_ARRAY_LEN: usize = 2;
const MAX_ARRAY_LEN: usize = 4;
const MAX_UNROLL_BLOCKS: usize = 4;
const MAX_UNROLL_OPS: usize = 25;
const MAX_SWITCH_READ_SITES: usize = 2;
const MAX_ARRAYS_PER_FUNC: usize = 8;

/// Eliminates small (`2..=4`) non-escaping read-only fixed-length array literals via constant
/// folding, bounded constant-trip loop unrolling, or bounded `Switch` scalarization.
pub(super) fn run(func: &mut FuncMut<'_>, table: &TypeTable, interns: Option<&Interns>) -> bool {
    if !has_small_array_candidate(func, table) {
        return false;
    }
    let mut changed = false;
    for _ in 0..MAX_ARRAYS_PER_FUNC {
        let step_changed = try_scalarize_one_array(func, table, interns);
        if !step_changed {
            break;
        }
        changed = true;
    }
    changed
}

fn has_small_array_candidate(func: &Func, table: &TypeTable) -> bool {
    func.blocks.iter().any(|block| {
        block.plain_ops.iter().any(|op| {
            let Some(res) = op.result else {
                return false;
            };
            let def = func.values[res];
            if def.carrier != Carrier::Baseline {
                return false;
            }
            match &op.kind {
                OpKind::Aggregate {
                    active_field: None,
                    fields,
                    ..
                } if (MIN_ARRAY_LEN..=MAX_ARRAY_LEN).contains(&fields.len()) => {
                    small_array_elem_ty(table, def.ty, fields.len()).is_some()
                }
                OpKind::Repeat { count, .. }
                    if (MIN_ARRAY_LEN as u64..=MAX_ARRAY_LEN as u64).contains(count) =>
                {
                    small_array_elem_ty(table, def.ty, *count as usize).is_some()
                }
                OpKind::Const(ConstTree::Aggregate(trees))
                    if (MIN_ARRAY_LEN..=MAX_ARRAY_LEN).contains(&trees.len()) =>
                {
                    small_array_elem_ty(table, def.ty, trees.len()).is_some()
                }
                _ => false,
            }
        })
    })
}

fn small_array_elem_ty(table: &TypeTable, arr_ty: TypeId, expected_len: usize) -> Option<TypeId> {
    let desc = peeled_desc(table, arr_ty)?;
    if desc.js.crosses_transparent_union {
        return None;
    }
    let TypeKind::Array { element, length } = desc.kind else {
        return None;
    };
    if length as usize != expected_len || table.is_zst(element) || table.needs_clone(element) {
        return None;
    }
    Some(element)
}

#[derive(Clone, Debug)]
enum ArrayElements {
    Values(Vec<ValueId>),
    ConstScalars(Vec<(ConstTree, TypeId)>),
}

impl ArrayElements {
    fn len(&self) -> usize {
        match self {
            Self::Values(vs) => vs.len(),
            Self::ConstScalars(cs) => cs.len(),
        }
    }
}

struct ArrayCandidate {
    arr_bb: RBlockId,
    elements: ArrayElements,
    cell: Option<CellId>,
    const_reads: Vec<(RBlockId, usize, ValueId, usize)>,
    dyn_reads: Vec<(RBlockId, usize, ValueId, ValueId)>,
    len_reads: Vec<(RBlockId, usize, ValueId)>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AliasKind {
    ArrVal,
    BasePtr,
    SliceRef,
    ElemPtr(ValueId),
    ConstElemPtr(usize),
}

fn try_scalarize_one_array(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    interns: Option<&Interns>,
) -> bool {
    let cfg = Cfg::of(func);
    let defs = Defs::compute(func);

    let mut moved_vals: BTreeSet<ValueId> = BTreeSet::new();
    let mut use_sites: IndexVec<ValueId, Vec<(RBlockId, usize)>> =
        IndexVec::from_elem(Vec::new(), func.values.len());
    let mut term_uses: BTreeSet<ValueId> = BTreeSet::new();
    let mut const_uints: BTreeMap<ValueId, u64> = BTreeMap::new();

    for (bb, block) in func.blocks.iter_enumerated() {
        for (oi, op) in block.all_ops().enumerate() {
            if let OpKind::Move(src) = op.kind {
                moved_vals.insert(src);
            }
            if let (Some(res), OpKind::Const(ConstTree::Scalar { bits, .. })) =
                (op.result, &op.kind)
            {
                if let Ok(v) = u64::try_from(*bits) {
                    const_uints.insert(res, v);
                }
            }
            op.kind.for_each_use(|u| {
                if let Some(list) = use_sites.get_mut(u) {
                    if list.last().copied() != Some((bb, oi)) {
                        list.push((bb, oi));
                    }
                }
            });
        }
        block.term.for_each_use(|u| {
            term_uses.insert(u);
        });
    }

    let candidates = collect_candidates(
        func,
        table,
        interns,
        &cfg,
        &defs,
        &moved_vals,
        &use_sites,
        &term_uses,
        &const_uints,
    );
    if candidates.is_empty() {
        return false;
    }

    for cand in candidates {
        // Case 1: Only constant-index / length reads — replace directly without changing CFG.
        if cand.dyn_reads.is_empty() {
            if cand.const_reads.is_empty() && cand.len_reads.is_empty() {
                continue;
            }
            apply_const_only_sroa(func.raw_mut(), table, &cand);
            return true;
        }

        // Case 2: Dynamic reads inside a small single-latch counted `0..N` loop — unroll `N`
        // iterations and substitute `arr[iv]` with scalar `e_i`.
        if let Some(plan) = analyze_counted_loop_unroll(func, table, &cfg, &defs, &cand) {
            apply_counted_loop_unroll(func.raw_mut(), table, &cand, &plan);
            return true;
        }

        // Case 3: Fallback bounded `Switch` scalarization when `1..=2` dynamic read sites have
        // dominating `0 <= k < N` proofs.
        if cand.dyn_reads.len() <= MAX_SWITCH_READ_SITES
            && cand.dyn_reads.iter().all(|&(bb, oi, _, idx)| {
                prove_index_in_bounds(
                    func,
                    table,
                    &cfg,
                    &defs,
                    (bb, oi, idx),
                    cand.elements.len() as u64,
                )
            })
        {
            apply_bounded_switch_sroa(func.raw_mut(), table, &cand);
            return true;
        }
    }

    false
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-pass array candidate discovery shares precomputed CFG/DefUse tables"
)]
fn collect_candidates(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    cfg: &Cfg,
    defs: &Defs,
    moved_vals: &BTreeSet<ValueId>,
    use_sites: &IndexVec<ValueId, Vec<(RBlockId, usize)>>,
    term_uses: &BTreeSet<ValueId>,
    const_uints: &BTreeMap<ValueId, u64>,
) -> Vec<ArrayCandidate> {
    let mut out = Vec::new();
    for &bb in &cfg.doms.rpo {
        for op in &func.blocks[bb].plain_ops {
            let Some(arr_val) = op.result else {
                continue;
            };
            let def = func.values[arr_val];
            if def.carrier != Carrier::Baseline {
                continue;
            }
            let (elem_ty, elements) = match &op.kind {
                OpKind::Aggregate {
                    active_field: None,
                    fields,
                    ..
                } if (MIN_ARRAY_LEN..=MAX_ARRAY_LEN).contains(&fields.len()) => {
                    let Some(elem_ty) = small_array_elem_ty(table, def.ty, fields.len()) else {
                        continue;
                    };
                    let mut elems = Vec::with_capacity(fields.len());
                    let mut ok = true;
                    for &f in fields {
                        if func.values[f].carrier != Carrier::Baseline || moved_vals.contains(&f) {
                            ok = false;
                            break;
                        }
                        elems.push(peel_transparent_elem(func, table, defs, f, elem_ty));
                    }
                    if !ok {
                        continue;
                    }
                    let actual_elem_ty = func.values[elems[0]].ty;
                    if !elems.iter().all(|&e| func.values[e].ty == actual_elem_ty) {
                        continue;
                    }
                    (actual_elem_ty, ArrayElements::Values(elems))
                }
                OpKind::Repeat {
                    v: element, count, ..
                } if (MIN_ARRAY_LEN as u64..=MAX_ARRAY_LEN as u64).contains(count) => {
                    let len = *count as usize;
                    let Some(elem_ty) = small_array_elem_ty(table, def.ty, len) else {
                        continue;
                    };
                    if func.values[*element].carrier != Carrier::Baseline
                        || moved_vals.contains(element)
                    {
                        continue;
                    }
                    let elem = peel_transparent_elem(func, table, defs, *element, elem_ty);
                    let actual_elem_ty = func.values[elem].ty;
                    (actual_elem_ty, ArrayElements::Values(vec![elem; len]))
                }
                OpKind::Const(ConstTree::Aggregate(trees))
                    if (MIN_ARRAY_LEN..=MAX_ARRAY_LEN).contains(&trees.len()) =>
                {
                    let Some(elem_ty) = small_array_elem_ty(table, def.ty, trees.len()) else {
                        continue;
                    };
                    if !trees.iter().all(|t| matches!(t, ConstTree::Scalar { .. })) {
                        continue;
                    }
                    let elems: Vec<(ConstTree, TypeId)> =
                        trees.iter().cloned().map(|t| (t, elem_ty)).collect();
                    (elem_ty, ArrayElements::ConstScalars(elems))
                }
                _ => continue,
            };

            if let Some(cand) = audit_array_uses(
                func,
                table,
                interns,
                cfg,
                use_sites,
                term_uses,
                const_uints,
                arr_val,
                bb,
                elem_ty,
                elements,
            ) {
                out.push(cand);
            }
        }
    }
    out
}

/// Peels a single transparent wrapper (e.g. `MaybeUninit::new(x)`) around an array element so the
/// extracted scalar matches `Deref` after `*const MaybeUninit<T>` -> `*const T`.
fn peel_transparent_elem(
    func: &Func,
    table: &TypeTable,
    defs: &Defs,
    v: ValueId,
    elem_ty: TypeId,
) -> ValueId {
    let peeled_elem = table.peeled(elem_ty);
    if func.values[v].ty == peeled_elem {
        return v;
    }
    let Some(loc) = defs.op_loc(v) else {
        return v;
    };
    let Some(op) = func.plain_op(loc) else {
        return v;
    };
    match &op.kind {
        OpKind::Aggregate {
            active_field: None,
            fields,
            ..
        } if fields.len() == 1 && func.values[fields[0]].ty == peeled_elem => fields[0],
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: inner,
            ..
        } if func.values[*inner].ty == peeled_elem => *inner,
        _ => v,
    }
}

struct ArrayAuditState {
    aliases: BTreeMap<ValueId, AliasKind>,
    queue: Vec<ValueId>,
    tracked_cell: Option<CellId>,
    const_reads: Vec<(RBlockId, usize, ValueId, usize)>,
    dyn_reads: Vec<(RBlockId, usize, ValueId, ValueId)>,
    len_reads: Vec<(RBlockId, usize, ValueId)>,
}

impl ArrayAuditState {
    fn push_alias(&mut self, func: &Func, res: Option<ValueId>, kind: AliasKind) -> bool {
        let Some(r) = res else {
            return true;
        };
        if func.values[r].carrier != Carrier::Baseline {
            return false;
        }
        match self.aliases.get(&r) {
            Some(&prev) => prev == kind,
            None => {
                self.aliases.insert(r, kind);
                self.queue.push(r);
                true
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "fail-closed single-use classification during fixed-array alias walk"
)]
fn audit_one_array_use(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    cfg: &Cfg,
    const_uints: &BTreeMap<ValueId, u64>,
    (arr_len, elem_ty, peeled_elem): (usize, TypeId, TypeId),
    (cur, kind, bb, oi, op): (ValueId, AliasKind, RBlockId, usize, &Op),
    state: &mut ArrayAuditState,
) -> Option<()> {
    match &op.kind {
        OpKind::Copy(s) | OpKind::Move(s) if *s == cur => {
            state.push_alias(func, op.result, kind).then_some(())
        }
        OpKind::Drop {
            root: Root::Value(v),
            glue: DropGlue::None,
            ..
        } if *v == cur => Some(()),
        OpKind::CellStore { cell, v } if *v == cur && kind == AliasKind::ArrVal => {
            if state.tracked_cell.is_some()
                || !audit_single_store_array_cell(func, cfg, *cell, bb, oi)
            {
                return None;
            }
            state.tracked_cell = Some(*cell);
            for (_, cblock) in func.blocks.iter_enumerated() {
                for cop in &cblock.plain_ops {
                    match &cop.kind {
                        OpKind::BorrowView {
                            root: Root::Cell(c),
                            path,
                            mutable: false,
                        }
                        | OpKind::RawView {
                            root: Root::Cell(c),
                            path,
                            mutable: false,
                        } if *c == *cell => {
                            let derived = derive_from_arr_path(path, arr_len, const_uints)?;
                            if !state.push_alias(func, cop.result, derived) {
                                return None;
                            }
                        }
                        OpKind::BorrowView {
                            root: Root::Cell(c),
                            mutable: true,
                            ..
                        }
                        | OpKind::RawView {
                            root: Root::Cell(c),
                            mutable: true,
                            ..
                        } if *c == *cell => return None,
                        _ => {}
                    }
                }
            }
            Some(())
        }
        OpKind::Cast {
            kind: CastKind::Transmute,
            v,
            from,
            to,
        } if *v == cur && kind == AliasKind::ArrVal => {
            let to_elem = small_array_elem_ty(table, *to, arr_len)?;
            let from_elem = small_array_elem_ty(table, *from, arr_len)?;
            if table.peeled(to_elem) != table.peeled(from_elem) {
                return None;
            }
            state
                .push_alias(func, op.result, AliasKind::ArrVal)
                .then_some(())
        }
        OpKind::BorrowView {
            root: Root::Value(v),
            path,
            mutable: false,
        }
        | OpKind::RawView {
            root: Root::Value(v),
            path,
            mutable: false,
        } if *v == cur => {
            let derived = match kind {
                AliasKind::ArrVal => derive_from_arr_path(path, arr_len, const_uints)?,
                AliasKind::BasePtr | AliasKind::SliceRef => {
                    let [Proj::Deref, rest @ ..] = path.as_slice() else {
                        return None;
                    };
                    if rest.is_empty() {
                        AliasKind::BasePtr
                    } else {
                        derive_from_arr_path(rest, arr_len, const_uints)?
                    }
                }
                AliasKind::ElemPtr(_) | AliasKind::ConstElemPtr(_) => {
                    if path.as_slice() != [Proj::Deref] {
                        return None;
                    }
                    kind
                }
            };
            state.push_alias(func, op.result, derived).then_some(())
        }
        OpKind::Cast {
            kind: CastKind::PointerCoercion,
            v,
            to,
            ..
        } if *v == cur && kind == AliasKind::BasePtr => {
            let pt = table.pointee(*to)?;
            let Some(TypeKind::Slice(se)) = peeled_desc(table, pt).map(|d| &d.kind) else {
                return None;
            };
            if table.peeled(*se) != peeled_elem {
                return None;
            }
            state
                .push_alias(func, op.result, AliasKind::SliceRef)
                .then_some(())
        }
        OpKind::Cast {
            kind: CastKind::PtrToPtr | CastKind::Subtype,
            v,
            from,
            to,
        } if *v == cur => {
            let next = match kind {
                AliasKind::BasePtr => {
                    let to_pt = table.pointee(*to)?;
                    let pt_ok = match peeled_desc(table, to_pt).map(|d| &d.kind) {
                        Some(TypeKind::Array { element, length }) => {
                            *length as usize == arr_len && table.peeled(*element) == peeled_elem
                        }
                        Some(_) => table.peeled(to_pt) == peeled_elem,
                        None => false,
                    };
                    if !pt_ok {
                        return None;
                    }
                    AliasKind::BasePtr
                }
                AliasKind::SliceRef => {
                    if table.pointee(*from) != table.pointee(*to) {
                        return None;
                    }
                    AliasKind::SliceRef
                }
                AliasKind::ElemPtr(_) | AliasKind::ConstElemPtr(_) => {
                    let to_pt = table.pointee(*to)?;
                    if table.peeled(to_pt) != peeled_elem {
                        return None;
                    }
                    kind
                }
                AliasKind::ArrVal => return None,
            };
            state.push_alias(func, op.result, next).then_some(())
        }
        OpKind::SliceView { ptr, len } if *ptr == cur && kind == AliasKind::BasePtr => {
            if const_uints.get(len).copied() != Some(arr_len as u64) {
                return None;
            }
            state
                .push_alias(func, op.result, AliasKind::SliceRef)
                .then_some(())
        }
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v,
            ..
        } if *v == cur && kind == AliasKind::SliceRef => {
            let res = op.result?;
            let res_def = func.values[res];
            if res_def.carrier != Carrier::Baseline || table.int_info(res_def.ty).is_none() {
                return None;
            }
            state.len_reads.push((bb, oi, res));
            Some(())
        }
        OpKind::Binary {
            op: BinaryOp::Offset,
            l,
            r,
            ..
        } if *l == cur && kind == AliasKind::BasePtr => {
            let next = match const_uints.get(r).copied() {
                Some(idx) if (idx as usize) < arr_len => AliasKind::ConstElemPtr(idx as usize),
                Some(_) => return None,
                None => AliasKind::ElemPtr(*r),
            };
            state.push_alias(func, op.result, next).then_some(())
        }
        OpKind::Intrinsic { name, args, .. }
            if args.len() == 2
                && args[0] == cur
                && kind == AliasKind::BasePtr
                && interns
                    .and_then(|i| i.str(*name))
                    .is_some_and(|n| matches!(n, "offset" | "arith_offset")) =>
        {
            let next = match const_uints.get(&args[1]).copied() {
                Some(idx) if (idx as usize) < arr_len => AliasKind::ConstElemPtr(idx as usize),
                Some(_) => return None,
                None => AliasKind::ElemPtr(args[1]),
            };
            state.push_alias(func, op.result, next).then_some(())
        }
        OpKind::Deref(ptr) if *ptr == cur => {
            let res = op.result?;
            let res_def = func.values[res];
            if res_def.carrier != Carrier::Baseline || res_def.ty != elem_ty {
                return None;
            }
            match kind {
                AliasKind::ConstElemPtr(ci) => state.const_reads.push((bb, oi, res, ci)),
                AliasKind::ElemPtr(idx) => state.dyn_reads.push((bb, oi, res, idx)),
                AliasKind::BasePtr => state.const_reads.push((bb, oi, res, 0)),
                _ => return None,
            }
            Some(())
        }
        _ => None,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "fail-closed use-graph audit for a fixed-array literal candidate"
)]
fn audit_array_uses(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    cfg: &Cfg,
    use_sites: &IndexVec<ValueId, Vec<(RBlockId, usize)>>,
    term_uses: &BTreeSet<ValueId>,
    const_uints: &BTreeMap<ValueId, u64>,
    arr_val: ValueId,
    arr_bb: RBlockId,
    elem_ty: TypeId,
    elements: ArrayElements,
) -> Option<ArrayCandidate> {
    let arr_len = elements.len();
    let peeled_elem = table.peeled(elem_ty);
    let mut state = ArrayAuditState {
        aliases: BTreeMap::from([(arr_val, AliasKind::ArrVal)]),
        queue: vec![arr_val],
        tracked_cell: None,
        const_reads: Vec::new(),
        dyn_reads: Vec::new(),
        len_reads: Vec::new(),
    };

    while let Some(cur) = state.queue.pop() {
        if term_uses.contains(&cur) {
            return None;
        }
        let kind = state.aliases[&cur];
        for &(bb, oi) in &use_sites[cur] {
            let op = func.blocks[bb].op(oi)?;
            if oi >= func.blocks[bb].plain_ops.len() {
                return None;
            }
            audit_one_array_use(
                func,
                table,
                interns,
                cfg,
                const_uints,
                (arr_len, elem_ty, peeled_elem),
                (cur, kind, bb, oi, op),
                &mut state,
            )?;
        }
    }

    if state.const_reads.is_empty() && state.dyn_reads.is_empty() {
        return None;
    }

    Some(ArrayCandidate {
        arr_bb,
        elements,
        cell: state.tracked_cell,
        const_reads: state.const_reads,
        dyn_reads: state.dyn_reads,
        len_reads: state.len_reads,
    })
}

fn derive_from_arr_path(
    path: &[Proj],
    arr_len: usize,
    const_uints: &BTreeMap<ValueId, u64>,
) -> Option<AliasKind> {
    match path {
        [] => Some(AliasKind::BasePtr),
        [Proj::Index(idx)] => match const_uints.get(idx).copied() {
            Some(c) if (c as usize) < arr_len => Some(AliasKind::ConstElemPtr(c as usize)),
            Some(_) => None,
            None => Some(AliasKind::ElemPtr(*idx)),
        },
        [Proj::ConstantIndex {
            offset, from_end, ..
        }] => {
            let idx = if *from_end {
                if *offset == 0 {
                    return None;
                }
                (arr_len as u64).checked_sub(*offset)?
            } else {
                *offset
            };
            ((idx as usize) < arr_len).then_some(AliasKind::ConstElemPtr(idx as usize))
        }
        _ => None,
    }
}

fn audit_single_store_array_cell(
    func: &Func,
    cfg: &Cfg,
    cell: CellId,
    store_bb: RBlockId,
    store_oi: usize,
) -> bool {
    let mut alloc_site: Option<(RBlockId, usize)> = None;
    let mut store_count = 0usize;
    let mut view_sites: Vec<(RBlockId, usize)> = Vec::new();
    for (bb, block) in func.blocks.iter_enumerated() {
        let plain_len = block.plain_ops.len();
        for (oi, op) in block.all_ops().enumerate() {
            match &op.kind {
                OpKind::CellAlloc(c) if *c == cell => {
                    if oi >= plain_len || alloc_site.is_some() {
                        return false;
                    }
                    alloc_site = Some((bb, oi));
                }
                OpKind::CellStore { cell: c, .. } if *c == cell => {
                    store_count += 1;
                    if oi >= plain_len || store_count > 1 {
                        return false;
                    }
                }
                OpKind::CellLoad(c) if *c == cell => return false,
                OpKind::Drop {
                    root: Root::Cell(c),
                    glue,
                    ..
                } if *c == cell && !matches!(glue, DropGlue::None) => return false,
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    mutable,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(c),
                    mutable,
                    ..
                } if *c == cell => {
                    if *mutable || oi >= plain_len {
                        return false;
                    }
                    view_sites.push((bb, oi));
                }
                _ => {}
            }
        }
    }
    let Some((alloc_bb, alloc_oi)) = alloc_site else {
        return false;
    };
    let alloc_dom_store = if alloc_bb == store_bb {
        alloc_oi < store_oi
    } else {
        cfg.doms.dominates(alloc_bb, store_bb)
    };
    alloc_dom_store
        && view_sites.iter().all(|&(v_bb, v_oi)| {
            if v_bb == store_bb {
                store_oi < v_oi
            } else {
                cfg.doms.dominates(store_bb, v_bb)
            }
        })
}

fn elem_op_kind(elements: &ArrayElements, idx: usize) -> OpKind {
    match elements {
        ArrayElements::Values(vs) => OpKind::Copy(vs[idx]),
        ArrayElements::ConstScalars(cs) => OpKind::Const(cs[idx].0.clone()),
    }
}

fn rewrite_len_read_op(
    func: &mut Func,
    table: &TypeTable,
    bb: RBlockId,
    oi: usize,
    res: ValueId,
    arr_len: usize,
) {
    if let Some((_, bits)) = table.int_info(func.values[res].ty) {
        if let Some(width) = IntWidth::from_bits(bits) {
            func.blocks[bb].plain_ops[oi].kind = OpKind::Const(ConstTree::Scalar {
                bits: arr_len as u128,
                width,
            });
        }
    }
}

fn cleanup_dead_array_cell(func: &mut Func, cell: Option<CellId>) {
    let Some(c) = cell else {
        return;
    };
    let still_used = func.blocks.iter().any(|block| {
        block.all_ops().any(|op| {
            matches!(
                op.kind,
                OpKind::CellLoad(cc)
                    | OpKind::BorrowView {
                        root: Root::Cell(cc),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(cc),
                        ..
                    }
                    | OpKind::Drop {
                        root: Root::Cell(cc),
                        glue: DropGlue::Direct(_) | DropGlue::Dynamic,
                        ..
                    } if cc == c
            )
        })
    });
    if still_used {
        return;
    }
    for block in &mut func.blocks {
        block.plain_ops.retain(|op| {
            !matches!(
                op.kind,
                OpKind::CellAlloc(cc)
                    | OpKind::CellStore { cell: cc, .. }
                    | OpKind::Drop {
                        root: Root::Cell(cc),
                        glue: DropGlue::None,
                        ..
                    } if cc == c
            )
        });
    }
}

fn apply_const_only_sroa(func: &mut Func, table: &TypeTable, cand: &ArrayCandidate) {
    for &(bb, oi, _, ci) in &cand.const_reads {
        func.blocks[bb].plain_ops[oi].kind = elem_op_kind(&cand.elements, ci);
    }
    let arr_len = cand.elements.len();
    for &(bb, oi, res) in &cand.len_reads {
        rewrite_len_read_op(func, table, bb, oi, res, arr_len);
    }
    sweep_and_cleanup_cell(func, table, cand.cell);
}

fn sweep_and_cleanup_cell(func: &mut Func, table: &TypeTable, cell: Option<CellId>) {
    if cell.is_some() {
        let mut witnesses = Vec::new();
        let _swept = crate::opt::dce::run_with(
            func,
            table,
            &crate::opt::dce::Options::default(),
            &mut witnesses,
        );
        cleanup_dead_array_cell(func, cell);
    }
}

// ---------------------------------------------------------------------------------------------
// Mode 2: Bounded Constant-Trip (`2..=4`) Loop Unrolling for Fixed-Array Literals
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Rel {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

impl Rel {
    const fn from_binary(op: BinaryOp) -> Option<Self> {
        match op {
            BinaryOp::Lt => Some(Self::Lt),
            BinaryOp::Le => Some(Self::Le),
            BinaryOp::Gt => Some(Self::Gt),
            BinaryOp::Ge => Some(Self::Ge),
            BinaryOp::Eq => Some(Self::Eq),
            BinaryOp::Ne => Some(Self::Ne),
            _ => None,
        }
    }

    const fn swap(self) -> Self {
        match self {
            Self::Lt => Self::Gt,
            Self::Le => Self::Ge,
            Self::Gt => Self::Lt,
            Self::Ge => Self::Le,
            Self::Eq => Self::Eq,
            Self::Ne => Self::Ne,
        }
    }

    const fn negate(self) -> Self {
        match self {
            Self::Lt => Self::Ge,
            Self::Le => Self::Gt,
            Self::Gt => Self::Le,
            Self::Ge => Self::Lt,
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
        }
    }
}

const fn mask_bits(raw: u128, bits: u32) -> u128 {
    if bits >= 128 {
        raw
    } else if bits == 0 {
        0
    } else {
        raw & ((1u128 << bits) - 1)
    }
}

fn sign_extend(raw: u128, bits: u32) -> i128 {
    let masked = mask_bits(raw, bits);
    if bits == 0 || bits >= 128 {
        masked as i128
    } else if ((masked >> (bits - 1)) & 1) == 1 {
        (masked as i128).wrapping_sub(1i128 << bits)
    } else {
        masked as i128
    }
}

fn eval_cmp(rel: Rel, lhs: u128, rhs: u128, signed: bool, bits: u32) -> bool {
    if signed {
        let a = sign_extend(lhs, bits);
        let b = sign_extend(rhs, bits);
        match rel {
            Rel::Lt => a < b,
            Rel::Le => a <= b,
            Rel::Gt => a > b,
            Rel::Ge => a >= b,
            Rel::Eq => a == b,
            Rel::Ne => a != b,
        }
    } else {
        let a = mask_bits(lhs, bits);
        let b = mask_bits(rhs, bits);
        match rel {
            Rel::Lt => a < b,
            Rel::Le => a <= b,
            Rel::Gt => a > b,
            Rel::Ge => a >= b,
            Rel::Eq => a == b,
            Rel::Ne => a != b,
        }
    }
}

fn plain_def<'a>(func: &'a Func, defs: &Defs, v: ValueId) -> Option<(RBlockId, &'a Op)> {
    let loc = defs.op_loc(v)?;
    Some((loc.block, func.plain_op(loc)?))
}

fn peel_local_aliases(
    func: &Func,
    table: &TypeTable,
    defs: &Defs,
    mut v: ValueId,
    limit_blocks: Option<&BTreeSet<RBlockId>>,
) -> ValueId {
    for _ in 0..16 {
        let Some((bb, op)) = plain_def(func, defs, v) else {
            break;
        };
        if limit_blocks.is_some_and(|allowed| !allowed.contains(&bb)) {
            break;
        }
        match op.kind {
            OpKind::Copy(s) | OpKind::Move(s) => v = s,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: s,
                from,
                to,
            } if table.int_info(from).map(|(_, b)| b) == table.int_info(to).map(|(_, b)| b) => {
                v = s;
            }
            _ => break,
        }
    }
    v
}

fn resolve_scalar_const(func: &Func, defs: &Defs, mut v: ValueId) -> Option<(u128, IntWidth)> {
    for _ in 0..16 {
        let (_, op) = plain_def(func, defs, v)?;
        match op.kind {
            OpKind::Const(ConstTree::Scalar { bits, width }) => return Some((bits, width)),
            OpKind::Copy(s) | OpKind::Move(s) => v = s,
            _ => return None,
        }
    }
    None
}

fn is_bool_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        peeled_desc(table, ty).map(|d| &d.kind),
        Some(TypeKind::Bool)
    )
}

fn match_header_switch(
    func: &Func,
    table: &TypeTable,
    header: RBlockId,
    loop_blocks: &BTreeSet<RBlockId>,
) -> Option<(ValueId, bool, BlockTarget, BlockTarget)> {
    let RTerm::Switch {
        scrut,
        scrut_ty,
        cases,
        default,
    } = &func.blocks[header].term
    else {
        return None;
    };
    if !is_bool_ty(table, *scrut_ty) {
        return None;
    }
    for c in cases {
        if c.value != 0 && c.value != 1 {
            return None;
        }
    }
    let eval_bool = |val: u128| -> &BlockTarget {
        for c in cases {
            if c.value == val {
                return &c.target;
            }
        }
        default
    };
    let t_false = eval_bool(0);
    let t_true = eval_bool(1);
    let false_in = loop_blocks.contains(&t_false.block);
    let true_in = loop_blocks.contains(&t_true.block);
    if false_in == true_in {
        return None;
    }
    if true_in {
        Some((*scrut, true, t_true.clone(), t_false.clone()))
    } else {
        Some((*scrut, false, t_false.clone(), t_true.clone()))
    }
}

struct ArrayUnrollPlan {
    header: RBlockId,
    loop_blocks: BTreeSet<RBlockId>,
    body_topo: Vec<RBlockId>,
    latch: RBlockId,
    continue_target: BlockTarget,
    exit_target: BlockTarget,
    iv_idx: usize,
    iv_width: IntWidth,
    trips: usize,
    rewrite_outside_header_params: bool,
}

fn analyze_counted_loop_unroll(
    func: &Func,
    table: &TypeTable,
    cfg: &Cfg,
    defs: &Defs,
    cand: &ArrayCandidate,
) -> Option<ArrayUnrollPlan> {
    let trips = cand.elements.len();
    let loop_info = natural_loops(func.blocks.len(), &cfg.doms);
    for (header, loop_blocks_vec) in loop_info.loops {
        let loop_blocks: BTreeSet<RBlockId> = loop_blocks_vec.into_iter().collect();
        if loop_blocks.len() < 2 || loop_blocks.len() > MAX_UNROLL_BLOCKS {
            continue;
        }
        // Array definition must strictly dominate the loop header (outside `loop_blocks`).
        if loop_blocks.contains(&cand.arr_bb) || !cfg.doms.dominates(cand.arr_bb, header) {
            continue;
        }
        // Every dynamic read of `cand` must sit inside `loop_blocks \ {header}`.
        if !cand
            .dyn_reads
            .iter()
            .all(|&(bb, _, _, _)| bb != header && loop_blocks.contains(&bb))
        {
            continue;
        }
        if let Some(plan) =
            check_single_loop_for_array(func, table, cfg, defs, cand, header, &loop_blocks, trips)
        {
            return Some(plan);
        }
    }
    None
}

#[expect(
    clippy::too_many_arguments,
    reason = "loop unroll legality check over CFG, Defs, natural loop, and array candidate"
)]
fn check_single_loop_for_array(
    func: &Func,
    table: &TypeTable,
    cfg: &Cfg,
    defs: &Defs,
    cand: &ArrayCandidate,
    header: RBlockId,
    loop_blocks: &BTreeSet<RBlockId>,
    trips: usize,
) -> Option<ArrayUnrollPlan> {
    // Require single entry at `header` and single latch inside `loop_blocks`.
    let mut header_outside_preds = Vec::new();
    let mut header_inside_preds = Vec::new();
    for pred in cfg.reachable_preds(header) {
        if loop_blocks.contains(&pred) {
            header_inside_preds.push(pred);
        } else {
            header_outside_preds.push(pred);
        }
    }
    if header_outside_preds.is_empty() || header_inside_preds.len() != 1 {
        return None;
    }
    let latch = header_inside_preds[0];
    if latch == header {
        return None;
    }

    // All non-header blocks must be entered only from inside `loop_blocks`.
    for &bb in loop_blocks {
        if bb == header {
            continue;
        }
        if cfg.reachable_preds(bb).any(|p| !loop_blocks.contains(&p)) {
            return None;
        }
    }

    // Extract single backedge args from `latch -> header`, and check op count & zero nested loops.
    let mut backedge_args: Option<Vec<ValueId>> = None;
    let mut total_ops = 0usize;
    let mut has_other_exit = false;
    let mut loop_defined_vals: BTreeSet<ValueId> = BTreeSet::new();
    let mut body_defined_vals: BTreeSet<ValueId> = BTreeSet::new();

    for &bb in loop_blocks {
        let block = &func.blocks[bb];
        total_ops += block.plain_ops.len();
        if let Some(inv) = block.invoke_op() {
            total_ops += 1;
            if let Some(res) = inv.result {
                loop_defined_vals.insert(res);
                if bb != header {
                    body_defined_vals.insert(res);
                }
            }
        }
        for &p in &block.params {
            loop_defined_vals.insert(p);
            if bb != header {
                body_defined_vals.insert(p);
            }
        }
        for op in &block.plain_ops {
            if let Some(res) = op.result {
                loop_defined_vals.insert(res);
                if bb != header {
                    body_defined_vals.insert(res);
                }
            }
        }
        if let RTerm::Invoke { unwind, .. } = &block.term {
            if loop_blocks.contains(&unwind.block) {
                return None;
            }
            has_other_exit = true;
        }
        for (target, args) in block.term.edges() {
            if target == header {
                if bb != latch || backedge_args.is_some() {
                    return None;
                }
                backedge_args = Some(args.to_vec());
            } else if !loop_blocks.contains(&target) && bb != header {
                has_other_exit = true;
            }
        }
    }
    if total_ops > MAX_UNROLL_OPS {
        return None;
    }
    let backedge_args = backedge_args?;
    if backedge_args.len() != func.blocks[header].params.len() {
        return None;
    }

    // Topological sort of `loop_blocks \ {header}` verifying the body is a strict acyclic DAG
    // (proving zero nested loops!).
    let body_topo = topo_sort_body_dag(func, cfg, header, loop_blocks)?;
    if body_topo.len() + 1 != loop_blocks.len() {
        return None;
    }

    // Verify all ops inside `loop_blocks` are safe to clone `N` times.
    for &bb in loop_blocks {
        for op in func.blocks[bb].all_ops() {
            match &op.kind {
                OpKind::Move(v) if !loop_defined_vals.contains(v) => return None,
                OpKind::CellAlloc(_) | OpKind::SpillRead(_) | OpKind::SpillWrite { .. } => {
                    return None;
                }
                _ => {}
            }
        }
    }

    // Verify outside uses of loop-defined values respect dominance after unrolling.
    let header_params_set: BTreeSet<ValueId> = func.blocks[header].params.iter().copied().collect();
    let header_op_results: BTreeSet<ValueId> = func.blocks[header]
        .all_ops()
        .filter_map(|op| op.result)
        .collect();
    let mut outside_uses_header_param = false;
    let mut outside_uses_header_op = false;
    for (bb, block) in func.blocks.iter_enumerated() {
        if loop_blocks.contains(&bb) || !cfg.doms.is_reachable(bb) {
            continue;
        }
        let mut bad_body_use = false;
        let mut check_v = |v: ValueId| {
            if body_defined_vals.contains(&v) {
                bad_body_use = true;
            } else if header_params_set.contains(&v) {
                outside_uses_header_param = true;
            } else if header_op_results.contains(&v) {
                outside_uses_header_op = true;
            }
        };
        for op in block.all_ops() {
            op.kind.for_each_use(&mut check_v);
        }
        block.term.for_each_use(check_v);
        if bad_body_use {
            return None;
        }
    }
    if (outside_uses_header_param || outside_uses_header_op) && has_other_exit {
        return None;
    }

    let (continue_target, exit_target, iv_idx, iv_width) = match_counted_iv_for_array(
        func,
        table,
        defs,
        cand,
        (header, loop_blocks, trips),
        (&header_outside_preds, &backedge_args),
    )?;

    Some(ArrayUnrollPlan {
        header,
        loop_blocks: loop_blocks.clone(),
        body_topo,
        latch,
        continue_target,
        exit_target,
        iv_idx,
        iv_width,
        trips,
        rewrite_outside_header_params: outside_uses_header_param,
    })
}

fn match_counted_iv_for_array(
    func: &Func,
    table: &TypeTable,
    defs: &Defs,
    cand: &ArrayCandidate,
    (header, loop_blocks, trips): (RBlockId, &BTreeSet<RBlockId>, usize),
    (header_outside_preds, backedge_args): (&[RBlockId], &[ValueId]),
) -> Option<(BlockTarget, BlockTarget, usize, IntWidth)> {
    // Match header `Switch` comparing `iv` against `trips` (`0..N`).
    let (mut scrut, mut continue_when_true, continue_target, exit_target) =
        match_header_switch(func, table, header, loop_blocks)?;
    if continue_target.block == header {
        return None;
    }
    let header_only: BTreeSet<RBlockId> = [header].into_iter().collect();
    for _ in 0..8 {
        scrut = peel_local_aliases(func, table, defs, scrut, Some(&header_only));
        let Some((bb, op)) = plain_def(func, defs, scrut) else {
            break;
        };
        if bb != header {
            break;
        }
        if let OpKind::Unary {
            op: UnaryOp::Not,
            v,
            ..
        } = op.kind
        {
            scrut = v;
            continue_when_true = !continue_when_true;
        } else {
            break;
        }
    }
    let (cmp_bb, cmp_op_node) = plain_def(func, defs, scrut)?;
    if cmp_bb != header {
        return None;
    }
    let OpKind::Binary {
        op: cmp_op,
        l: cmp_l,
        r: cmp_r,
        ty: iv_ty,
    } = cmp_op_node.kind
    else {
        return None;
    };
    let mut rel = Rel::from_binary(cmp_op)?;
    let (signed, bits) = table.int_info(iv_ty)?;
    if !(8..=64).contains(&bits) {
        return None;
    }
    let expected_width = IntWidth::from_bits(bits)?;

    let lhs_p = peel_local_aliases(func, table, defs, cmp_l, Some(&header_only));
    let rhs_p = peel_local_aliases(func, table, defs, cmp_r, Some(&header_only));
    let (iv_idx, iv_param, bound_bits, bound_width, iv_on_left) =
        if let Some(idx) = func.blocks[header].params.iter().position(|&p| p == lhs_p) {
            let (bbits, bwidth) = resolve_scalar_const(func, defs, rhs_p)?;
            (idx, lhs_p, bbits, bwidth, true)
        } else {
            let idx = func.blocks[header]
                .params
                .iter()
                .position(|&p| p == rhs_p)?;
            let (bbits, bwidth) = resolve_scalar_const(func, defs, lhs_p)?;
            (idx, rhs_p, bbits, bwidth, false)
        };
    if bound_width != expected_width
        || func.values[iv_param].ty != iv_ty
        || func.values[iv_param].carrier != Carrier::Baseline
    {
        return None;
    }
    if !iv_on_left {
        rel = rel.swap();
    }
    if !continue_when_true {
        rel = rel.negate();
    }

    // All outside entry edges to `header` must initialize `iv_idx` to constant `0`.
    for &pred in header_outside_preds {
        let mut saw = false;
        for (target, args) in func.blocks[pred].term.edges() {
            if target != header {
                continue;
            }
            saw = true;
            let &arg = args.get(iv_idx)?;
            let (init_bits, init_width) = resolve_scalar_const(func, defs, arg)?;
            if init_width != expected_width || mask_bits(init_bits, bits) != 0 {
                return None;
            }
        }
        if !saw {
            return None;
        }
    }

    // Verify backedge `backedge_args[iv_idx]` computes `iv_param + 1`.
    let step_val = resolve_iv_in_body(
        func,
        table,
        defs,
        header,
        loop_blocks,
        backedge_args[iv_idx],
    )?;
    let (step_bb, step_op) = plain_def(func, defs, step_val)?;
    if !loop_blocks.contains(&step_bb) {
        return None;
    }
    let OpKind::Binary {
        op: BinaryOp::Add | BinaryOp::AddUnchecked,
        l: sl,
        r: sr,
        ty: step_ty,
    } = step_op.kind
    else {
        return None;
    };
    if step_ty != iv_ty {
        return None;
    }
    let sl_p = resolve_iv_in_body(func, table, defs, header, loop_blocks, sl)?;
    let sr_p = resolve_iv_in_body(func, table, defs, header, loop_blocks, sr)?;
    let one_const = if sl_p == iv_param {
        resolve_scalar_const(func, defs, sr_p)?
    } else if sr_p == iv_param {
        resolve_scalar_const(func, defs, sl_p)?
    } else {
        return None;
    };
    if one_const.1 != expected_width || mask_bits(one_const.0, bits) != 1 {
        return None;
    }

    // Exact machine simulation verifying the loop executes `iv = 0, 1, ..., trips - 1` and exits at
    // `iv = trips`.
    let bound = mask_bits(bound_bits, bits);
    for step_idx in 0..trips {
        if !eval_cmp(rel, step_idx as u128, bound, signed, bits) {
            return None;
        }
    }
    if eval_cmp(rel, trips as u128, bound, signed, bits) {
        return None;
    }

    // Every dynamic read of `cand` inside `loop_blocks` must index by `iv_param`.
    for &(_, _, _, idx_val) in &cand.dyn_reads {
        if resolve_iv_in_body(func, table, defs, header, loop_blocks, idx_val)? != iv_param {
            return None;
        }
    }

    Some((continue_target, exit_target, iv_idx, expected_width))
}

/// Topologically orders `loop_blocks \ {header}` ignoring backedges to `header`. Returns `None` if
/// any internal cycle (nested loop) exists.
fn topo_sort_body_dag(
    func: &Func,
    cfg: &Cfg,
    header: RBlockId,
    loop_blocks: &BTreeSet<RBlockId>,
) -> Option<Vec<RBlockId>> {
    let mut in_deg: BTreeMap<RBlockId, usize> = BTreeMap::new();
    for &bb in loop_blocks {
        if bb == header {
            continue;
        }
        let mut deg = 0usize;
        for pred in cfg.reachable_preds(bb) {
            if pred != header && loop_blocks.contains(&pred) {
                deg += 1;
            }
        }
        in_deg.insert(bb, deg);
    }
    let mut ready: Vec<RBlockId> = in_deg
        .iter()
        .filter_map(|(&bb, &d)| (d == 0).then_some(bb))
        .collect();
    let mut order = Vec::with_capacity(in_deg.len());
    while let Some(bb) = ready.pop() {
        order.push(bb);
        let mut seen_succ = BTreeSet::new();
        func.blocks[bb].term.for_each_succ(|succ| {
            if succ != header && loop_blocks.contains(&succ) && seen_succ.insert(succ) {
                if let Some(d) = in_deg.get_mut(&succ) {
                    *d -= 1;
                    if *d == 0 {
                        ready.push(succ);
                    }
                }
            }
        });
    }
    (order.len() == in_deg.len()).then_some(order)
}

/// Peels `Copy`/`Move`/same-width `IntToInt` and non-header single-value intra-loop block params.
fn resolve_iv_in_body(
    func: &Func,
    table: &TypeTable,
    defs: &Defs,
    header: RBlockId,
    loop_blocks: &BTreeSet<RBlockId>,
    mut v: ValueId,
) -> Option<ValueId> {
    for _ in 0..16 {
        v = peel_local_aliases(func, table, defs, v, Some(loop_blocks));
        if defs.op_loc(v).is_some() {
            return Some(v);
        }
        // Check if `v` is a block parameter of a non-header body block whose incoming edges all agree.
        let mut stepped = false;
        for &bb in loop_blocks {
            if bb == header {
                continue;
            }
            if let Some(pos) = func.blocks[bb].params.iter().position(|&p| p == v) {
                let mut agreed: Option<ValueId> = None;
                let mut all_inside = true;
                for &pred in loop_blocks {
                    for (t, args) in func.blocks[pred].term.edges() {
                        if t == bb {
                            let &a = args.get(pos)?;
                            match agreed {
                                None => agreed = Some(a),
                                Some(prev) if prev == a => {}
                                Some(_) => {
                                    all_inside = false;
                                    break;
                                }
                            }
                        }
                    }
                    if !all_inside {
                        break;
                    }
                }
                if all_inside {
                    if let Some(next) = agreed {
                        if next != v {
                            v = next;
                            stepped = true;
                            break;
                        }
                    }
                }
            }
        }
        if !stepped {
            break;
        }
    }
    Some(v)
}

fn apply_counted_loop_unroll(
    func: &mut Func,
    table: &TypeTable,
    cand: &ArrayCandidate,
    plan: &ArrayUnrollPlan,
) {
    let trips = plan.trips;
    let orig_header = func.blocks[plan.header].clone();
    let orig_body: BTreeMap<RBlockId, RBlock> = plan
        .body_topo
        .iter()
        .map(|&b| (b, func.blocks[b].clone()))
        .collect();

    let dyn_read_set: BTreeSet<(RBlockId, usize)> = cand
        .dyn_reads
        .iter()
        .map(|&(bb, oi, _, _)| (bb, oi))
        .collect();
    let const_read_map: BTreeMap<(RBlockId, usize), usize> = cand
        .const_reads
        .iter()
        .map(|&(bb, oi, _, ci)| ((bb, oi), ci))
        .collect();
    let len_read_set: BTreeSet<(RBlockId, usize)> =
        cand.len_reads.iter().map(|&(bb, oi, _)| (bb, oi)).collect();

    // First rewrite any constant/length reads OUTSIDE `loop_blocks`.
    for &(bb, oi, _, ci) in &cand.const_reads {
        if !plan.loop_blocks.contains(&bb) {
            func.blocks[bb].plain_ops[oi].kind = elem_op_kind(&cand.elements, ci);
        }
    }
    for &(bb, oi, res) in &cand.len_reads {
        if !plan.loop_blocks.contains(&bb) {
            rewrite_len_read_op(func, table, bb, oi, res, trips);
        }
    }

    // Pre-allocate block IDs for `hdr_bb[0..=trips]` and `body_bb[0..trips][b]`.
    // Iteration 0 reuses `plan.header` and original body `RBlockId`s (and their `ValueId`s).
    let mut hdr_bbs: Vec<RBlockId> = Vec::with_capacity(trips + 1);
    hdr_bbs.push(plan.header);
    for _ in 1..=trips {
        let new_bb = func.blocks.push(RBlock {
            params: Vec::new(),
            plain_ops: Vec::new(),
            term: RTerm::Unreachable,
        });
        hdr_bbs.push(new_bb);
    }

    let mut body_bbs: Vec<BTreeMap<RBlockId, RBlockId>> = Vec::with_capacity(trips);
    let mut iter0_map = BTreeMap::new();
    for &b in &plan.body_topo {
        iter0_map.insert(b, b);
    }
    body_bbs.push(iter0_map);
    for _ in 1..trips {
        let mut m = BTreeMap::new();
        for &b in &plan.body_topo {
            let new_bb = func.blocks.push(RBlock {
                params: Vec::new(),
                plain_ops: Vec::new(),
                term: RTerm::Unreachable,
            });
            m.insert(b, new_bb);
        }
        body_bbs.push(m);
    }

    let iv_def = func.values[orig_header.params[plan.iv_idx]];
    let mut cur_header_args = orig_header.params.clone();

    let remap_val = |map: &BTreeMap<ValueId, ValueId>, v: ValueId| -> ValueId {
        map.get(&v).copied().unwrap_or(v)
    };

    let remap_target_for_iter = |target: &BlockTarget,
                                 map: &BTreeMap<ValueId, ValueId>,
                                 iter: usize,
                                 body_bbs: &[BTreeMap<RBlockId, RBlockId>],
                                 hdr_bbs: &[RBlockId],
                                 next_hdr_args: &mut Option<Vec<ValueId>>|
     -> BlockTarget {
        let mapped_args: Vec<ValueId> = target.args.iter().map(|&a| remap_val(map, a)).collect();
        if target.block == plan.header {
            *next_hdr_args = Some(mapped_args);
            BlockTarget::bare(hdr_bbs[iter + 1])
        } else if let Some(&mapped_bb) = body_bbs[iter].get(&target.block) {
            BlockTarget::new(mapped_bb, mapped_args)
        } else {
            BlockTarget::new(target.block, mapped_args)
        }
    };

    for iter in 0..trips {
        let reuse_body_ids = iter == 0;
        let iv_const = func.values.push(iv_def);
        let mut val_map: BTreeMap<ValueId, ValueId> = BTreeMap::new();
        for (p_idx, &param) in orig_header.params.iter().enumerate() {
            if p_idx == plan.iv_idx {
                val_map.insert(param, iv_const);
            } else {
                val_map.insert(param, cur_header_args[p_idx]);
            }
        }

        // Build `hdr_bbs[iter]` (always takes `continue_target`).
        let mut hdr_ops = Vec::with_capacity(orig_header.plain_ops.len() + 1);
        hdr_ops.push(Op {
            result: Some(iv_const),
            origin: iv_def.origin,
            kind: OpKind::Const(ConstTree::Scalar {
                bits: iter as u128,
                width: plan.iv_width,
            }),
        });
        for (oi, op) in orig_header.plain_ops.iter().enumerate() {
            let cloned = clone_op_for_iter(
                func,
                table,
                cand,
                (plan.header, oi, op),
                iter,
                &val_map,
                false,
                &dyn_read_set,
                &const_read_map,
                &len_read_set,
            );
            if let (Some(old_res), Some(new_res)) = (op.result, cloned.result) {
                val_map.insert(old_res, new_res);
            }
            hdr_ops.push(cloned);
        }
        let mut unused_next = None;
        let cont_tgt = remap_target_for_iter(
            &plan.continue_target,
            &val_map,
            iter,
            &body_bbs,
            &hdr_bbs,
            &mut unused_next,
        );
        let hdr_bb = hdr_bbs[iter];
        if iter == 0 {
            func.blocks[hdr_bb].plain_ops = hdr_ops;
            func.blocks[hdr_bb].term = RTerm::Goto(cont_tgt);
        } else {
            func.blocks[hdr_bb] = RBlock {
                params: Vec::new(),
                plain_ops: hdr_ops,
                term: RTerm::Goto(cont_tgt),
            };
        }

        // Build every body block in topological order.
        let mut next_header_args: Option<Vec<ValueId>> = None;
        for &orig_bb in &plan.body_topo {
            let orig_blk = &orig_body[&orig_bb];
            let new_bb = body_bbs[iter][&orig_bb];
            let mut new_params = Vec::with_capacity(orig_blk.params.len());
            for &old_p in &orig_blk.params {
                let p_id = if reuse_body_ids {
                    old_p
                } else {
                    func.values.push(func.values[old_p])
                };
                val_map.insert(old_p, p_id);
                new_params.push(p_id);
            }
            let mut new_ops = Vec::with_capacity(orig_blk.plain_ops.len());
            for (oi, op) in orig_blk.plain_ops.iter().enumerate() {
                let cloned = clone_op_for_iter(
                    func,
                    table,
                    cand,
                    (orig_bb, oi, op),
                    iter,
                    &val_map,
                    reuse_body_ids,
                    &dyn_read_set,
                    &const_read_map,
                    &len_read_set,
                );
                if let (Some(old_res), Some(new_res)) = (op.result, cloned.result) {
                    val_map.insert(old_res, new_res);
                }
                new_ops.push(cloned);
            }
            let new_term = clone_term_for_iter(
                func,
                &orig_blk.term,
                &mut val_map,
                (plan.header, iter, reuse_body_ids),
                (&body_bbs, &hdr_bbs),
                &mut next_header_args,
            );
            func.blocks[new_bb] = RBlock {
                params: new_params,
                plain_ops: new_ops,
                term: new_term,
            };
            if orig_bb == plan.latch {
                debug_assert!(next_header_args.is_some());
            }
        }
        cur_header_args = next_header_args.expect("latch must supply backedge args");
    }

    // Build `hdr_bbs[trips]` (final header check at `iv == trips`: reuses original header op
    // `ValueId`s so every `ValueId` stays defined once, and jumps unconditionally to `exit_target`).
    let reads = UnrollReadSets {
        dyn_reads: &dyn_read_set,
        const_reads: &const_read_map,
        len_reads: &len_read_set,
    };
    build_unrolled_final_header(
        func,
        table,
        cand,
        plan,
        &orig_header,
        &cur_header_args,
        &hdr_bbs,
        &body_bbs,
        reads,
    );

    sweep_and_cleanup_cell(func, table, cand.cell);
}

struct UnrollReadSets<'a> {
    dyn_reads: &'a BTreeSet<(RBlockId, usize)>,
    const_reads: &'a BTreeMap<(RBlockId, usize), usize>,
    len_reads: &'a BTreeSet<(RBlockId, usize)>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "final unrolled header builder threads the precomputed read-index maps and block tables"
)]
fn build_unrolled_final_header(
    func: &mut Func,
    table: &TypeTable,
    cand: &ArrayCandidate,
    plan: &ArrayUnrollPlan,
    orig_header: &RBlock,
    cur_header_args: &[ValueId],
    hdr_bbs: &[RBlockId],
    body_bbs: &[BTreeMap<RBlockId, RBlockId>],
    reads: UnrollReadSets<'_>,
) {
    let trips = plan.trips;
    let iv_def = func.values[orig_header.params[plan.iv_idx]];
    let final_iv_const = func.values.push(iv_def);
    let mut final_map: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    for (p_idx, &param) in orig_header.params.iter().enumerate() {
        if p_idx == plan.iv_idx {
            final_map.insert(param, final_iv_const);
        } else {
            final_map.insert(param, cur_header_args[p_idx]);
        }
    }
    let mut final_ops = Vec::with_capacity(orig_header.plain_ops.len() + 1);
    final_ops.push(Op {
        result: Some(final_iv_const),
        origin: iv_def.origin,
        kind: OpKind::Const(ConstTree::Scalar {
            bits: trips as u128,
            width: plan.iv_width,
        }),
    });
    for (oi, op) in orig_header.plain_ops.iter().enumerate() {
        let cloned = clone_op_for_iter(
            func,
            table,
            cand,
            (plan.header, oi, op),
            trips,
            &final_map,
            true,
            reads.dyn_reads,
            reads.const_reads,
            reads.len_reads,
        );
        if let (Some(old_res), Some(new_res)) = (op.result, cloned.result) {
            final_map.insert(old_res, new_res);
        }
        final_ops.push(cloned);
    }
    let exit_args: Vec<ValueId> = plan
        .exit_target
        .args
        .iter()
        .map(|&a| final_map.get(&a).copied().unwrap_or(a))
        .collect();
    func.blocks[hdr_bbs[trips]] = RBlock {
        params: Vec::new(),
        plain_ops: final_ops,
        term: RTerm::Goto(BlockTarget::new(plan.exit_target.block, exit_args)),
    };

    // If any outside block directly referenced a `header.param` (only allowed when `exit_target`
    // is the sole loop exit), redirect those outside uses to `hdr_bbs[trips]`'s final values.
    if plan.rewrite_outside_header_params {
        let mut unrolled_blocks: BTreeSet<RBlockId> = hdr_bbs.iter().copied().collect();
        for m in body_bbs {
            unrolled_blocks.extend(m.values().copied());
        }
        for (bb, block) in func.blocks.iter_enumerated_mut() {
            if unrolled_blocks.contains(&bb) {
                continue;
            }
            block.visit_values_mut(|v| {
                if let Some(&mapped) = final_map.get(v) {
                    *v = mapped;
                }
            });
        }
    }
}

fn clone_term_for_iter(
    func: &mut Func,
    term: &RTerm,
    val_map: &mut BTreeMap<ValueId, ValueId>,
    (header, iter, reuse_body_ids): (RBlockId, usize, bool),
    (body_bbs, hdr_bbs): (&[BTreeMap<RBlockId, RBlockId>], &[RBlockId]),
    next_header_args: &mut Option<Vec<ValueId>>,
) -> RTerm {
    let remap_val = |map: &BTreeMap<ValueId, ValueId>, v: ValueId| -> ValueId {
        map.get(&v).copied().unwrap_or(v)
    };
    let remap_target = |target: &BlockTarget,
                        map: &BTreeMap<ValueId, ValueId>,
                        next_hdr: &mut Option<Vec<ValueId>>|
     -> BlockTarget {
        let mapped_args: Vec<ValueId> = target.args.iter().map(|&a| remap_val(map, a)).collect();
        if target.block == header {
            *next_hdr = Some(mapped_args);
            BlockTarget::bare(hdr_bbs[iter + 1])
        } else if let Some(&mapped_bb) = body_bbs[iter].get(&target.block) {
            BlockTarget::new(mapped_bb, mapped_args)
        } else {
            BlockTarget::new(target.block, mapped_args)
        }
    };
    match term {
        RTerm::Goto(target) => RTerm::Goto(remap_target(target, val_map, next_header_args)),
        RTerm::Switch {
            scrut,
            scrut_ty,
            cases,
            default,
        } => {
            let new_cases = cases
                .iter()
                .map(|c| {
                    SwitchCase::new(c.value, remap_target(&c.target, val_map, next_header_args))
                })
                .collect();
            let new_def = remap_target(default, val_map, next_header_args);
            RTerm::Switch {
                scrut: remap_val(val_map, *scrut),
                scrut_ty: *scrut_ty,
                cases: new_cases,
                default: new_def,
            }
        }
        RTerm::Invoke { op, normal, unwind } => {
            let mut raw_inv = Op {
                result: op.result,
                origin: op.origin,
                kind: op.kind.clone(),
            };
            raw_inv.kind.visit_values_mut(|v| {
                *v = remap_val(val_map, *v);
            });
            if let Some(old_res) = raw_inv.result {
                let new_res = if reuse_body_ids {
                    old_res
                } else {
                    func.values.push(func.values[old_res])
                };
                raw_inv.result = Some(new_res);
                val_map.insert(old_res, new_res);
            }
            let cloned_inv =
                InvokeOp::try_from_op(raw_inv).expect("cloned invoke op preserves throwing kind");
            let new_normal = remap_target(normal, val_map, next_header_args);
            let new_unwind = remap_target(unwind, val_map, next_header_args);
            RTerm::Invoke {
                op: Box::new(cloned_inv),
                normal: new_normal,
                unwind: new_unwind,
            }
        }
        RTerm::Return(v) => RTerm::Return(v.map(|x| remap_val(val_map, x))),
        RTerm::Throw(v) => RTerm::Throw(v.map(|x| remap_val(val_map, x))),
        RTerm::Unreachable => RTerm::Unreachable,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-op cloning during bounded array-loop unrolling"
)]
fn clone_op_for_iter(
    func: &mut Func,
    table: &TypeTable,
    cand: &ArrayCandidate,
    (orig_bb, oi, op): (RBlockId, usize, &Op),
    iter: usize,
    val_map: &BTreeMap<ValueId, ValueId>,
    reuse_id: bool,
    dyn_read_set: &BTreeSet<(RBlockId, usize)>,
    const_read_map: &BTreeMap<(RBlockId, usize), usize>,
    len_read_set: &BTreeSet<(RBlockId, usize)>,
) -> Op {
    let mut cloned = op.clone();
    if dyn_read_set.contains(&(orig_bb, oi)) {
        cloned.kind = elem_op_kind(&cand.elements, iter);
    } else if let Some(&ci) = const_read_map.get(&(orig_bb, oi)) {
        cloned.kind = elem_op_kind(&cand.elements, ci);
    } else if len_read_set.contains(&(orig_bb, oi)) {
        if let Some(res) = op.result {
            if let Some((_, bits)) = table.int_info(func.values[res].ty) {
                if let Some(width) = IntWidth::from_bits(bits) {
                    cloned.kind = OpKind::Const(ConstTree::Scalar {
                        bits: cand.elements.len() as u128,
                        width,
                    });
                }
            }
        }
    } else {
        cloned.kind.visit_values_mut(|v| {
            if let Some(&mapped) = val_map.get(v) {
                *v = mapped;
            }
        });
    }
    if let Some(old_res) = cloned.result {
        let new_res = if reuse_id {
            old_res
        } else {
            func.values.push(func.values[old_res])
        };
        cloned.result = Some(new_res);
    }
    cloned
}

// ---------------------------------------------------------------------------------------------
// Mode 3: Bounded `Switch` Fallback for Proven `0 <= k < N` Dynamic Reads
// ---------------------------------------------------------------------------------------------

fn prove_index_in_bounds(
    func: &Func,
    table: &TypeTable,
    cfg: &Cfg,
    defs: &Defs,
    (read_bb, read_oi, idx_val): (RBlockId, usize, ValueId),
    arr_len: u64,
) -> bool {
    let idx_def = func.values[idx_val];
    if idx_def.carrier != Carrier::Baseline {
        return false;
    }
    let Some((signed, bits)) = table.int_info(idx_def.ty) else {
        return false;
    };
    if signed || !(8..=64).contains(&bits) {
        return false;
    }
    let idx_root = peel_local_aliases(func, table, defs, idx_val, None);

    // Proof A: Bitwise AND with a constant mask `< arr_len`.
    if let Some((_, op)) = plain_def(func, defs, idx_root) {
        if let OpKind::Binary {
            op: BinaryOp::BitAnd,
            l,
            r,
            ..
        } = op.kind
        {
            let mask_ok = |v: ValueId| -> bool {
                resolve_scalar_const(func, defs, v)
                    .is_some_and(|(m, _)| mask_bits(m, bits) < arr_len as u128)
            };
            if mask_ok(l) || mask_ok(r) {
                return true;
            }
        }
    }

    // Proof B & C: Walk dominator chain from `read_bb` upward looking for either a dominating
    // `OpKind::Assert` or a dominating single-arm `RTerm::Switch` proving `idx_root < arr_len`.
    let mut cur = read_bb;
    let mut visited = BTreeSet::new();
    while visited.insert(cur) {
        let limit = if cur == read_bb {
            read_oi
        } else {
            func.blocks[cur].plain_ops.len()
        };
        for op in &func.blocks[cur].plain_ops[..limit] {
            if let OpKind::Assert { cond, expected, .. } = op.kind {
                if cond_proves_unsigned_lt(func, table, defs, cond, expected, idx_root, arr_len) {
                    return true;
                }
            }
        }
        let Some(idom) = cfg.doms.idom[cur] else {
            break;
        };
        if switch_edge_proves_unsigned_lt(func, table, defs, idom, cur, idx_root, arr_len) {
            return true;
        }
        cur = idom;
    }
    false
}

fn cond_proves_unsigned_lt(
    func: &Func,
    table: &TypeTable,
    defs: &Defs,
    mut cond: ValueId,
    mut want_true: bool,
    idx_root: ValueId,
    arr_len: u64,
) -> bool {
    for _ in 0..8 {
        cond = peel_local_aliases(func, table, defs, cond, None);
        let Some((_, op)) = plain_def(func, defs, cond) else {
            return false;
        };
        match op.kind {
            OpKind::Unary {
                op: UnaryOp::Not,
                v,
                ..
            } => {
                cond = v;
                want_true = !want_true;
            }
            OpKind::Binary { op: bin, l, r, ty } => {
                let Some(mut rel) = Rel::from_binary(bin) else {
                    return false;
                };
                let Some((signed, bits)) = table.int_info(ty) else {
                    return false;
                };
                if signed {
                    return false;
                }
                let lp = peel_local_aliases(func, table, defs, l, None);
                let rp = peel_local_aliases(func, table, defs, r, None);
                let bound = if lp == idx_root {
                    let Some((b, _)) = resolve_scalar_const(func, defs, rp) else {
                        return false;
                    };
                    mask_bits(b, bits)
                } else if rp == idx_root {
                    rel = rel.swap();
                    let Some((b, _)) = resolve_scalar_const(func, defs, lp) else {
                        return false;
                    };
                    mask_bits(b, bits)
                } else {
                    return false;
                };
                if !want_true {
                    rel = rel.negate();
                }
                return match rel {
                    Rel::Lt => bound <= arr_len as u128,
                    Rel::Le => bound < arr_len as u128,
                    Rel::Eq => bound < arr_len as u128,
                    _ => false,
                };
            }
            _ => return false,
        }
    }
    false
}

fn switch_edge_proves_unsigned_lt(
    func: &Func,
    table: &TypeTable,
    defs: &Defs,
    pred: RBlockId,
    target: RBlockId,
    idx_root: ValueId,
    arr_len: u64,
) -> bool {
    let RTerm::Switch {
        scrut,
        scrut_ty,
        cases,
        default,
    } = &func.blocks[pred].term
    else {
        return false;
    };
    if !is_bool_ty(table, *scrut_ty) {
        return false;
    }
    let eval_bool = |val: u128| -> RBlockId {
        for c in cases {
            if c.value == val {
                return c.target.block;
            }
        }
        default.block
    };
    let b_false = eval_bool(0);
    let b_true = eval_bool(1);
    if b_false == b_true {
        return false;
    }
    if b_true == target {
        cond_proves_unsigned_lt(func, table, defs, *scrut, true, idx_root, arr_len)
    } else if b_false == target {
        cond_proves_unsigned_lt(func, table, defs, *scrut, false, idx_root, arr_len)
    } else {
        false
    }
}

fn apply_bounded_switch_sroa(func: &mut Func, table: &TypeTable, cand: &ArrayCandidate) {
    let arr_len = cand.elements.len();
    for &(bb, oi, _, ci) in &cand.const_reads {
        func.blocks[bb].plain_ops[oi].kind = elem_op_kind(&cand.elements, ci);
    }
    for &(bb, oi, res) in &cand.len_reads {
        rewrite_len_read_op(func, table, bb, oi, res, arr_len);
    }

    // Sort dynamic read sites by `(bb, Reverse(oi))` so splitting multiple reads in the same block
    // never shifts earlier `oi` offsets.
    let mut sorted_reads = cand.dyn_reads.clone();
    sorted_reads.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));

    for (bb, oi, deref_res, idx_val) in sorted_reads {
        let origin = func.blocks[bb].plain_ops[oi].origin;
        let elem_vals: Vec<ValueId> = match &cand.elements {
            ArrayElements::Values(vs) => vs.clone(),
            ArrayElements::ConstScalars(cs) => {
                // Materialize scalar element constants at the end of the prefix block before `Switch`.
                let mut inserted = Vec::with_capacity(cs.len());
                for (tree, ty) in cs {
                    let v = func.push_value(*ty, Carrier::Baseline, origin);
                    inserted.push((v, tree.clone()));
                }
                let mut out = Vec::with_capacity(inserted.len());
                let ops_to_insert: Vec<Op> = inserted
                    .into_iter()
                    .map(|(v, tree)| {
                        out.push(v);
                        Op {
                            result: Some(v),
                            origin,
                            kind: OpKind::Const(tree),
                        }
                    })
                    .collect();
                func.blocks[bb].plain_ops.splice(oi..oi, ops_to_insert);
                out
            }
        };
        let split_at = match &cand.elements {
            ArrayElements::Values(_) => oi,
            ArrayElements::ConstScalars(cs) => oi + cs.len(),
        };
        let tail_ops = func.blocks[bb].plain_ops.split_off(split_at + 1);
        let _removed_deref = func.blocks[bb].plain_ops.pop();
        let orig_term = std::mem::replace(&mut func.blocks[bb].term, RTerm::Unreachable);
        let cont_bb = func.blocks.push(RBlock {
            params: vec![deref_res],
            plain_ops: tail_ops,
            term: orig_term,
        });
        let cases: Vec<SwitchCase> = (0..arr_len - 1)
            .map(|i| SwitchCase::new(i as u128, BlockTarget::new(cont_bb, vec![elem_vals[i]])))
            .collect();
        let default = BlockTarget::new(cont_bb, vec![elem_vals[arr_len - 1]]);
        func.blocks[bb].term = RTerm::Switch {
            scrut: idx_val,
            scrut_ty: func.values[idx_val].ty,
            cases,
            default,
        };
    }

    sweep_and_cleanup_cell(func, table, cand.cell);
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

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
        IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, PointerForm, TypeDescriptor, TypeKind,
    };

    const O: OriginId = OriginId(0);
    const BOOL: TypeId = TypeId(1);
    const U32: TypeId = TypeId(2);
    const ARR3_U32: TypeId = TypeId(3);
    const REF_U32: TypeId = TypeId(4);
    const REF_ARR3_U32: TypeId = TypeId(5);
    const SLICE_U32: TypeId = TypeId(6);
    const REF_SLICE_U32: TypeId = TypeId(7);

    fn mk_interns() -> Interns {
        let mut interns = Interns::new();
        let align4 = NonZeroU64::new(4).unwrap();
        let bool_js = JsFacts::plain(BOOL);
        interns.intern_type(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: bool_js,
        });
        let mut u32_js = JsFacts::plain(U32);
        u32_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        interns.intern_type(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: u32_js,
        });
        let mut arr_js = JsFacts::plain(ARR3_U32);
        arr_js.is_indirect = true;
        arr_js.needs_clone = true;
        interns.intern_type(TypeDescriptor {
            id: ARR3_U32,
            name: None,
            kind: TypeKind::Array {
                element: U32,
                length: 3,
            },
            layout: LayoutFacts::sized(12, align4),
            js: arr_js,
        });
        let mut ref_u32_js = JsFacts::plain(REF_U32);
        ref_u32_js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(TypeDescriptor {
            id: REF_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, align4),
            js: ref_u32_js,
        });
        let mut ref_arr_js = JsFacts::plain(REF_ARR3_U32);
        ref_arr_js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(TypeDescriptor {
            id: REF_ARR3_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: ARR3_U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, align4),
            js: ref_arr_js,
        });
        let mut slice_js = JsFacts::plain(SLICE_U32);
        slice_js.is_indirect = true;
        interns.intern_type(TypeDescriptor {
            id: SLICE_U32,
            name: None,
            kind: TypeKind::Slice(U32),
            layout: LayoutFacts::unsized_layout(0, align4),
            js: slice_js,
        });
        let mut ref_slice_js = JsFacts::plain(REF_SLICE_U32);
        ref_slice_js.shape = JsShape::Pointer(PointerForm::FatSlice);
        interns.intern_type(TypeDescriptor {
            id: REF_SLICE_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: SLICE_U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, align4),
            js: ref_slice_js,
        });
        interns
    }

    fn item(h: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: h,
            },
            instantiation: 0,
        }
    }

    #[test]
    fn counted_loop_with_call_and_fixed_array_literal_unrolls_and_eliminates_array() {
        let mut interns = mk_interns();
        let mix_sym = interns.intern_str("mix_step");
        let sig = Signature {
            arguments: vec![U32, U32, U32],
            result: U32,
            abi: AbiSignature {
                parameters: 3,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(item(901), sig);
        let entry = FuncBuilder::ENTRY;
        let header = b.block();
        let body = b.block();
        let exit = b.block();

        let e0 = b.param(U32, O);
        let e1 = b.param(U32, O);
        let e2 = b.param(U32, O);

        // `F = [e0, e1, e2]; k = 0; acc = 0; while (k != 3) { w = F[k]; acc = mix_step(acc, w); k += 1; }`
        let arr = b.op(
            entry,
            OpKind::Aggregate {
                ty: ARR3_U32,
                variant: 0,
                active_field: None,
                fields: vec![e0, e1, e2],
            },
            ARR3_U32,
            O,
        );
        let arr_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(arr),
                path: vec![],
                mutable: false,
            },
            REF_ARR3_U32,
            O,
        );
        let slice_ref = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: arr_ref,
                from: REF_ARR3_U32,
                to: REF_SLICE_U32,
            },
            REF_SLICE_U32,
            O,
        );
        let c0 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let k = b.block_param(header, U32, O);
        let acc = b.block_param(header, U32, O);
        b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![c0, c0])));

        let c3 = b.op(
            header,
            OpKind::Const(ConstTree::Scalar {
                bits: 3,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let cmp = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Ne,
                l: k,
                r: c3,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cmp,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, body)],
                default: BlockTarget::new(exit, vec![acc]),
            },
        );

        let elem_ref = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(slice_ref),
                path: vec![Proj::Deref, Proj::Index(k)],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let w = b.op(body, OpKind::Deref(elem_ref), U32, O);
        let next_acc = b.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(902),
                    link_name: mix_sym,
                },
                args: vec![acc, w],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            O,
        );
        let c1 = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let next_k = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: k,
                r: c1,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(
            body,
            RTerm::Goto(BlockTarget::new(header, vec![next_k, next_acc])),
        );

        let out = b.block_param(exit, U32, O);
        b.terminate(exit, RTerm::Return(Some(out)));

        let mut func = b.finish();
        func.verify(&interns.types).expect("pre verify");
        let (changed, _) = FuncMut::track(&mut func, |fm| {
            super::run(fm, &interns.types, Some(&interns))
        });
        assert!(changed, "3-trip counted loop with call must unroll");
        func.verify(&interns.types).expect("post verify");

        // Run DCE to sweep the now-dead array literal and views.
        let mut witnesses = Vec::new();
        crate::opt::dce::run_with(
            &mut func,
            &interns.types,
            &crate::opt::dce::Options::default(),
            &mut witnesses,
        );
        func.verify(&interns.types).expect("post DCE verify");

        assert!(
            !func.blocks.iter().any(|blk| blk
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::Aggregate { .. } | OpKind::Deref(_)))),
            "array literal and Deref must both disappear completely after unroll + DCE"
        );
        let call_count: usize = func
            .blocks
            .iter()
            .map(|blk| {
                blk.plain_ops
                    .iter()
                    .filter(|op| matches!(op.kind, OpKind::Call { .. }))
                    .count()
            })
            .sum();
        assert_eq!(
            call_count, 3,
            "unrolled loop must emit exactly 3 mix_step calls"
        );
    }

    #[test]
    fn bounded_switch_fallback_scalarizes_proven_in_bounds_read_and_fails_closed_when_unproven() {
        let interns = mk_interns();
        let build = |with_assert: bool| {
            let sig = Signature {
                arguments: vec![U32, U32, U32, U32],
                result: U32,
                abi: AbiSignature {
                    parameters: 4,
                    ..AbiSignature::default()
                },
            };
            let mut b = FuncBuilder::new(item(903), sig);
            let entry = FuncBuilder::ENTRY;
            let e0 = b.param(U32, O);
            let e1 = b.param(U32, O);
            let e2 = b.param(U32, O);
            let k = b.param(U32, O);
            let arr = b.op(
                entry,
                OpKind::Aggregate {
                    ty: ARR3_U32,
                    variant: 0,
                    active_field: None,
                    fields: vec![e0, e1, e2],
                },
                ARR3_U32,
                O,
            );
            if with_assert {
                let c3 = b.op(
                    entry,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 3,
                        width: IntWidth::W32,
                    }),
                    U32,
                    O,
                );
                let ok = b.op(
                    entry,
                    OpKind::Binary {
                        op: BinaryOp::Lt,
                        l: k,
                        r: c3,
                        ty: U32,
                    },
                    BOOL,
                    O,
                );
                b.effect(
                    entry,
                    OpKind::Assert {
                        cond: ok,
                        expected: true,
                        msg: crate::jir::repr::RAssertMessage::BoundsCheck {
                            length: c3,
                            index: k,
                        },
                        track_caller: CallerLocation::None,
                    },
                    O,
                );
            }
            let r = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(arr),
                    path: vec![Proj::Index(k)],
                    mutable: false,
                },
                REF_U32,
                O,
            );
            let val = b.op(entry, OpKind::Deref(r), U32, O);
            b.terminate(entry, RTerm::Return(Some(val)));
            b.finish()
        };

        // Positive: proven `k < 3` via `Assert` lowers `arr[k]` to `Switch(k)` and kills `arr`.
        let before_ok = build(true);
        let mut f_ok = before_ok.clone();
        f_ok.verify(&interns.types).expect("pre verify ok");
        let (changed, _) = FuncMut::track(&mut f_ok, |fm| {
            super::run(fm, &interns.types, Some(&interns))
        });
        assert!(changed, "proven k < 3 dynamic index must lower to Switch");
        f_ok.verify(&interns.types).expect("post verify ok");
        let mut witnesses = Vec::new();
        crate::opt::dce::run_with(
            &mut f_ok,
            &interns.types,
            &crate::opt::dce::Options::default(),
            &mut witnesses,
        );
        assert!(
            matches!(f_ok.blocks[FuncBuilder::ENTRY].term, RTerm::Switch { .. }),
            "entry block must dispatch on Switch(k)"
        );
        assert!(
            !f_ok.blocks.iter().any(|blk| blk
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::Aggregate { .. } | OpKind::Deref(_)))),
            "array Aggregate and Deref must disappear after Switch SROA + DCE"
        );
        // Semantic equivalence via interpreter for k = 0, 1, 2 (and out-of-bounds panic at k = 3!).
        for k_val in [0u128, 1, 2, 3] {
            let args = vec![
                (
                    mires_interp::Value::from_int(10, mires_interp::IntWidth::W32, false),
                    None,
                ),
                (
                    mires_interp::Value::from_int(20, mires_interp::IntWidth::W32, false),
                    None,
                ),
                (
                    mires_interp::Value::from_int(30, mires_interp::IntWidth::W32, false),
                    None,
                ),
                (
                    mires_interp::Value::from_int(k_val, mires_interp::IntWidth::W32, false),
                    None,
                ),
            ];
            assert!(
                matches!(
                    crate::lower::ssa::check::compare_funcs(
                        &before_ok,
                        &f_ok,
                        &interns.types,
                        &interns,
                        &std::collections::BTreeMap::new(),
                        &args,
                        200
                    ),
                    crate::lower::ssa::check::Verdict::Agree
                ),
                "Switch SROA must agree with original IR for k={k_val}"
            );
        }

        // Negative: unproven `k` must fail closed and keep `arr` intact.
        let mut f_bad = build(false);
        f_bad.verify(&interns.types).expect("pre verify bad");
        let (changed_bad, _) = FuncMut::track(&mut f_bad, |fm| {
            super::run(fm, &interns.types, Some(&interns))
        });
        assert!(!changed_bad, "unproven index must fail closed");
    }

    #[test]
    fn oversized_loop_body_or_escaping_or_mutated_array_fails_closed() {
        let mut interns = mk_interns();
        let sink_sym = interns.intern_str("sink");

        // Negative 1: Escaping array passed to Call must fail closed.
        let sig = Signature {
            arguments: vec![U32, U32, U32],
            result: U32,
            abi: AbiSignature {
                parameters: 3,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(item(904), sig);
        let entry = FuncBuilder::ENTRY;
        let e0 = b.param(U32, O);
        let e1 = b.param(U32, O);
        let e2 = b.param(U32, O);
        let arr = b.op(
            entry,
            OpKind::Aggregate {
                ty: ARR3_U32,
                variant: 0,
                active_field: None,
                fields: vec![e0, e1, e2],
            },
            ARR3_U32,
            O,
        );
        let arr_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(arr),
                path: vec![],
                mutable: false,
            },
            REF_ARR3_U32,
            O,
        );
        let _ = b.op(
            entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(905),
                    link_name: sink_sym,
                },
                args: vec![arr_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            O,
        );
        let r0 = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(arr),
                path: vec![Proj::ConstantIndex {
                    offset: 0,
                    min_length: 3,
                    from_end: false,
                }],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let v0 = b.op(entry, OpKind::Deref(r0), U32, O);
        b.terminate(entry, RTerm::Return(Some(v0)));
        let mut f = b.finish();
        f.verify(&interns.types).expect("pre verify");
        let (changed, _) =
            FuncMut::track(&mut f, |fm| super::run(fm, &interns.types, Some(&interns)));
        assert!(!changed, "escaping array must fail closed");

        // Negative 2: Loop body exceeding MAX_UNROLL_OPS (25 ops) must NOT unroll (even if
        // constant-trip) and if index is only compared with `!=` (unproven `< N` for Switch),
        // must fail closed completely without code-size blowup!
        let sig2 = Signature {
            arguments: vec![U32, U32, U32],
            result: U32,
            abi: AbiSignature {
                parameters: 3,
                ..AbiSignature::default()
            },
        };
        let mut b2 = FuncBuilder::new(item(906), sig2);
        let entry = FuncBuilder::ENTRY;
        let header = b2.block();
        let body = b2.block();
        let exit = b2.block();
        let e0 = b2.param(U32, O);
        let e1 = b2.param(U32, O);
        let e2 = b2.param(U32, O);
        let arr = b2.op(
            entry,
            OpKind::Aggregate {
                ty: ARR3_U32,
                variant: 0,
                active_field: None,
                fields: vec![e0, e1, e2],
            },
            ARR3_U32,
            O,
        );
        let c0 = b2.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let k = b2.block_param(header, U32, O);
        let acc = b2.block_param(header, U32, O);
        b2.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![c0, c0])));
        let c3 = b2.op(
            header,
            OpKind::Const(ConstTree::Scalar {
                bits: 3,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let cmp = b2.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Ne,
                l: k,
                r: c3,
                ty: U32,
            },
            BOOL,
            O,
        );
        b2.terminate(
            header,
            RTerm::Switch {
                scrut: cmp,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, body)],
                default: BlockTarget::new(exit, vec![acc]),
            },
        );
        let elem_ref = b2.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(arr),
                path: vec![Proj::Index(k)],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let mut cur = b2.op(body, OpKind::Deref(elem_ref), U32, O);
        for _ in 0..25 {
            cur = b2.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: cur,
                    r: acc,
                    ty: U32,
                },
                U32,
                O,
            );
        }
        let c1 = b2.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let next_k = b2.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: k,
                r: c1,
                ty: U32,
            },
            U32,
            O,
        );
        b2.terminate(
            body,
            RTerm::Goto(BlockTarget::new(header, vec![next_k, cur])),
        );
        let out = b2.block_param(exit, U32, O);
        b2.terminate(exit, RTerm::Return(Some(out)));
        let mut f2 = b2.finish();
        f2.verify(&interns.types).expect("pre verify f2");
        let (changed2, _) =
            FuncMut::track(&mut f2, |fm| super::run(fm, &interns.types, Some(&interns)));
        assert!(!changed2, "loop exceeding 25 ops must not unroll");
    }

    #[test]
    fn diamond_counted_loop_over_fixed_array_unrolls_and_agrees_in_interpreter() {
        let interns = mk_interns();
        let sig = Signature {
            arguments: vec![U32, U32, U32, U32],
            result: U32,
            abi: AbiSignature {
                parameters: 4,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(item(910), sig);
        let entry = FuncBuilder::ENTRY;
        let header = b.block();
        let body = b.block();
        let latch = b.block();
        let exit = b.block();

        let e0 = b.param(U32, O);
        let e1 = b.param(U32, O);
        let e2 = b.param(U32, O);
        let thresh = b.param(U32, O);

        // `F = [e0, e1, e2]; k = 0; acc = 0; while (k < 3) { w = F[k]; acc = if w > thresh { acc + w } else { acc }; k += 1; }`
        // Note: 4-block diamond (`header -> body -> (then_add | latch)` / `body` switches directly
        // to `latch` with two different `acc` args!).
        let arr = b.op(
            entry,
            OpKind::Aggregate {
                ty: ARR3_U32,
                variant: 0,
                active_field: None,
                fields: vec![e0, e1, e2],
            },
            ARR3_U32,
            O,
        );
        let c0 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let k = b.block_param(header, U32, O);
        let acc = b.block_param(header, U32, O);
        b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![c0, c0])));

        let c3 = b.op(
            header,
            OpKind::Const(ConstTree::Scalar {
                bits: 3,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let cmp = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: k,
                r: c3,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cmp,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, body)],
                default: BlockTarget::new(exit, vec![acc]),
            },
        );

        let r = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(arr),
                path: vec![Proj::Index(k)],
                mutable: false,
            },
            REF_U32,
            O,
        );
        let w = b.op(body, OpKind::Deref(r), U32, O);
        let gt = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Gt,
                l: w,
                r: thresh,
                ty: U32,
            },
            BOOL,
            O,
        );
        let added = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: acc,
                r: w,
                ty: U32,
            },
            U32,
            O,
        );
        let latch_acc = b.block_param(latch, U32, O);
        b.terminate(
            body,
            RTerm::Switch {
                scrut: gt,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::new(1, BlockTarget::new(latch, vec![added]))],
                default: BlockTarget::new(latch, vec![acc]),
            },
        );

        let c1 = b.op(
            latch,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let next_k = b.op(
            latch,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: k,
                r: c1,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(
            latch,
            RTerm::Goto(BlockTarget::new(header, vec![next_k, latch_acc])),
        );
        let out = b.block_param(exit, U32, O);
        b.terminate(exit, RTerm::Return(Some(out)));

        let before = b.finish();
        let mut after = before.clone();
        after.verify(&interns.types).expect("pre verify");
        let (changed, _) = FuncMut::track(&mut after, |fm| {
            super::run(fm, &interns.types, Some(&interns))
        });
        assert!(changed, "diamond 3-trip loop over fixed array must unroll");
        after.verify(&interns.types).expect("post verify");
        let mut witnesses = Vec::new();
        crate::opt::dce::run_with(
            &mut after,
            &interns.types,
            &crate::opt::dce::Options::default(),
            &mut witnesses,
        );
        after.verify(&interns.types).expect("post DCE verify");
        assert!(
            !after.blocks.iter().any(|blk| blk
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::Aggregate { .. } | OpKind::Deref(_)))),
            "array Aggregate and Deref must disappear after diamond loop unroll + DCE"
        );
        assert!(
            matches!(after.blocks[header].term, RTerm::Goto(_)),
            "diamond 3-trip loop must be unrolled (unconditional header Goto, not kept as a loop)"
        );
        for thresh_val in [0u128, 15, 25, 100] {
            let args = vec![
                (
                    mires_interp::Value::from_int(10, mires_interp::IntWidth::W32, false),
                    None,
                ),
                (
                    mires_interp::Value::from_int(20, mires_interp::IntWidth::W32, false),
                    None,
                ),
                (
                    mires_interp::Value::from_int(30, mires_interp::IntWidth::W32, false),
                    None,
                ),
                (
                    mires_interp::Value::from_int(thresh_val, mires_interp::IntWidth::W32, false),
                    None,
                ),
            ];
            assert!(
                matches!(
                    crate::lower::ssa::check::compare_funcs(
                        &before,
                        &after,
                        &interns.types,
                        &interns,
                        &std::collections::BTreeMap::new(),
                        &args,
                        500
                    ),
                    crate::lower::ssa::check::Verdict::Agree
                ),
                "unrolled diamond loop must agree with original IR for thresh={thresh_val}"
            );
        }
    }
}
