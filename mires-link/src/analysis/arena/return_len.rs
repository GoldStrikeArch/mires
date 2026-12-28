//! Stage 2 interprocedural return-`Vec` length and return-`Vec` element upper-bound summaries.

use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{
    CellId, Dominators, Func, OpKind, Proj, RBlockId, RCallee, RTerm, Root, SwitchCase, ValueId,
};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, DropGlue, StandardOperation, UnaryOp,
};
use mires_object::jir::types::{TypeKind, TypeTable};

use crate::analysis::heap::is_global_vec_ty;
use crate::lower::js::value;

use super::{
    is_empty_vec_val, is_unsigned_vec_ty, peel_copy_move_local, propagate_cell_borrows, width_max,
    LiveProgram, ProgramBoundsFacts, ReturnVecElemBound, ReturnVecLen,
};

pub(super) fn analyze_return_vec_lens(program: &LiveProgram<'_>, facts: &mut ProgramBoundsFacts) {
    if let Some(locals) = &program.local_facts {
        for (idx, &(_, _, func, _)) in program.live_items.iter().enumerate() {
            if !program.is_user_item(func.item) {
                continue;
            }
            if let Some(summary) = &locals[idx].return_vec_len {
                facts.return_vec_len.insert(func.item, summary.clone());
            }
        }
        return;
    }
    let eligible: Vec<(&Func, &TypeTable)> = program
        .live_items
        .iter()
        .filter_map(|&(_, _, func, interns)| {
            (program.is_user_item(func.item) && is_global_vec_ty(&interns.types, func.sig.result))
                .then_some((func, &interns.types))
        })
        .collect();
    let computed: Vec<Option<(mires_object::jir::semantic::ItemId, ReturnVecLen)>> =
        if eligible.len() > 16 && crate::par::num_threads() > 1 {
            crate::par::map(&eligible, |&(func, types)| {
                summarize_return_vec_len(func, types).map(|s| (func.item, s))
            })
        } else {
            eligible
                .iter()
                .map(|&(func, types)| summarize_return_vec_len(func, types).map(|s| (func.item, s)))
                .collect()
        };
    for (id, summary) in computed.into_iter().flatten() {
        facts.return_vec_len.insert(id, summary);
    }
}

struct ReturnVecLenCx<'a> {
    func: &'a Func,
    types: &'a TypeTable,
    doms: Dominators,
    defs: IndexVec<ValueId, Option<(RBlockId, usize)>>,
    param_idx: IndexVec<ValueId, Option<usize>>,
    /// Maps each tracked SSA `Vec` value (or whole-value copy/move/borrow alias) to its root
    /// defining `ValueId`.
    val_root: BTreeMap<ValueId, ValueId>,
    /// SSA `Vec` roots whose length may be mutated in place (e.g. `NativeVecPush`, `SetField`,
    /// `StoreThrough`, `RawView`, non-len-preserving `Call`, escaping into a block param or
    /// disqualified `Cell`). Creation-time lengths (`Const(0)`, `Param`, etc.) are unsound for any
    /// root in this set.
    mutated_vec_vals: BTreeSet<ValueId>,
    /// Pairs `(vec_root, cell)` where a tracked SSA `Vec` value is stored into `cell`.
    val_cell_stores: Vec<(ValueId, CellId)>,
}

fn is_immut_ref_ty(types: &TypeTable, ty: mires_object::jir::semantic::TypeId) -> bool {
    matches!(
        types.get(types.peeled(ty)).map(|d| &d.kind),
        Some(TypeKind::Reference { mutable: false, .. })
    )
}

fn is_len_preserving_vec_call(semantic: &CallSemantic) -> bool {
    matches!(
        semantic,
        CallSemantic::Standard(
            StandardOperation::VecAsSlice
                | StandardOperation::NativeVecAsSlice
                | StandardOperation::VecAsMutSlice
                | StandardOperation::NativeVecAsMutSlice
                | StandardOperation::VecLen
                | StandardOperation::VecIsEmpty
                | StandardOperation::VecIndex
                | StandardOperation::VecIndexMut
                | StandardOperation::VecIter
                | StandardOperation::VecIterMut
                | StandardOperation::VecDrop
        )
    )
}

struct SsaVecMutations {
    val_root: BTreeMap<ValueId, ValueId>,
    mutated: BTreeSet<ValueId>,
    val_cell_stores: Vec<(ValueId, CellId)>,
}

impl<'a> ReturnVecLenCx<'a> {
    fn new(func: &'a Func, types: &'a TypeTable) -> Self {
        let n = func.values.len();
        let doms = Dominators::of(func);
        let mut defs = IndexVec::from_elem(None, n);
        for (bid, b) in func.blocks.iter_enumerated() {
            for (i, op) in b.all_ops().enumerate() {
                if let Some(res) = op.result {
                    defs[res] = Some((bid, i));
                }
            }
        }
        let mut param_idx = IndexVec::from_elem(None, n);
        for (i, &p) in func.params().iter().enumerate() {
            param_idx[p] = Some(i);
        }
        let SsaVecMutations {
            val_root,
            mutated: mutated_vec_vals,
            val_cell_stores,
        } = Self::scan_ssa_vec_mutations(func, types, &doms);
        Self {
            func,
            types,
            doms,
            defs,
            param_idx,
            val_root,
            mutated_vec_vals,
            val_cell_stores,
        }
    }

    /// Scans SSA `Vec` values (`NativeVec` objects or loaded `Vec` values) and collects every root
    /// whose length may be mutated in place anywhere in `func`.
    fn scan_ssa_vec_mutations(
        func: &Func,
        types: &TypeTable,
        doms: &Dominators,
    ) -> SsaVecMutations {
        let mut val_root: BTreeMap<ValueId, ValueId> = BTreeMap::new();
        for &bid in &doms.rpo {
            for op in func.blocks[bid].all_ops() {
                let Some(res) = op.result else { continue };
                match &op.kind {
                    OpKind::Call { .. } | OpKind::CellLoad(_)
                        if is_global_vec_ty(types, func.values[res].ty) =>
                    {
                        val_root.insert(res, res);
                    }
                    OpKind::Copy(s) | OpKind::Move(s) => {
                        if let Some(&root) = val_root.get(s) {
                            val_root.insert(res, root);
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(s),
                        path,
                        ..
                    } if matches!(path.as_slice(), [] | [Proj::Deref]) => {
                        if let Some(&root) = val_root.get(s) {
                            val_root.insert(res, root);
                        }
                    }
                    _ => {}
                }
            }
        }

        let mut mutated: BTreeSet<ValueId> = BTreeSet::new();
        let mut val_cell_stores: Vec<(ValueId, CellId)> = Vec::new();
        for b in &func.blocks {
            for op in b.all_ops() {
                match &op.kind {
                    OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Field { .. }
                    | OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::BorrowView {
                        root: Root::Value(_),
                        path,
                        ..
                    } if matches!(path.as_slice(), [] | [Proj::Deref]) => {}
                    OpKind::CellStore { cell, v } => {
                        if let Some(&root) = val_root.get(v) {
                            val_cell_stores.push((root, *cell));
                        }
                    }
                    OpKind::Call { semantic, args, .. } => {
                        for &a in args {
                            if let Some(&root) = val_root.get(&a) {
                                if !is_len_preserving_vec_call(semantic)
                                    && !is_immut_ref_ty(types, func.values[a].ty)
                                {
                                    mutated.insert(root);
                                }
                            }
                        }
                    }
                    _ => {
                        op.kind.for_each_use(|u| {
                            if let Some(&root) = val_root.get(&u) {
                                if !is_immut_ref_ty(types, func.values[u].ty)
                                    || matches!(
                                        op.kind,
                                        OpKind::SetField { .. }
                                            | OpKind::StoreThrough { .. }
                                            | OpKind::RawView { .. }
                                    )
                                {
                                    mutated.insert(root);
                                }
                            }
                        });
                    }
                }
            }
            // Any terminator use other than `Return` (e.g. passing to a block param where it may
            // be mutated) conservatively disqualifies the SSA `Vec` root.
            if !matches!(b.term, RTerm::Return(_)) {
                b.term.for_each_use(|u| {
                    if let Some(&root) = val_root.get(&u) {
                        if !is_immut_ref_ty(types, func.values[u].ty) {
                            mutated.insert(root);
                        }
                    }
                });
            }
        }
        SsaVecMutations {
            val_root,
            mutated,
            val_cell_stores,
        }
    }

    fn expr_len(&self, v: ValueId) -> Option<ReturnVecLen> {
        let p = peel_copy_move_local(self.func, self.defs.as_slice(), v);
        if let Some(pi) = self.param_idx[p] {
            return Some(ReturnVecLen::Param(pi));
        }
        let (db, di) = self.defs[p]?;
        match &self.func.blocks[db].op(di)?.kind {
            OpKind::Const(ConstTree::Scalar { bits, width }) => {
                let max = self
                    .types
                    .int_info(self.types.peeled(self.func.values[p].ty))
                    .map_or(u128::MAX, |(_, w)| width_max(w));
                Some(ReturnVecLen::Const(width.truncate(*bits).min(max)))
            }
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice_v,
                ..
            } => {
                let sp = peel_copy_move_local(self.func, self.defs.as_slice(), *slice_v);
                self.param_idx[sp].map(ReturnVecLen::ParamSliceLen)
            }
            OpKind::Binary {
                op: BinaryOp::Shl | BinaryOp::ShlUnchecked,
                l,
                r,
                ty,
            } => {
                let (_, bits) = self.types.int_info(*ty)?;
                let lp = peel_copy_move_local(self.func, self.defs.as_slice(), *l);
                let rp = peel_copy_move_local(self.func, self.defs.as_slice(), *r);
                let l_is_one = self.defs[lp].is_some_and(|(lb, li)| {
                    matches!(
                        self.func.blocks[lb].op(li).map(|op| &op.kind),
                        Some(OpKind::Const(ConstTree::Scalar { bits: 1, .. }))
                    )
                });
                if l_is_one {
                    self.param_idx[rp].map(|pi| ReturnVecLen::OneShlParam {
                        shift_param: pi,
                        bits,
                    })
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn vec_val_len(
        &self,
        v: ValueId,
        cell_lens: &BTreeMap<CellId, ReturnVecLen>,
    ) -> Option<ReturnVecLen> {
        let p = peel_copy_move_local(self.func, self.defs.as_slice(), v);
        if self
            .val_root
            .get(&p)
            .is_some_and(|root| self.mutated_vec_vals.contains(root))
        {
            return None;
        }
        let (db, di) = self.defs[p]?;
        match &self.func.blocks[db].op(di)?.kind {
            OpKind::CellLoad(c) => cell_lens.get(c).cloned(),
            OpKind::Call {
                semantic: CallSemantic::Standard(StandardOperation::NativeVecFromElemZeroed),
                args,
                ..
            } if !args.is_empty() => self.expr_len(args[0]),
            OpKind::Call {
                semantic: CallSemantic::Standard(StandardOperation::VecFromElem),
                args,
                ..
            } if args.len() >= 2 => self.expr_len(args[1]),
            OpKind::Call {
                semantic:
                    CallSemantic::Standard(
                        StandardOperation::VecNew
                        | StandardOperation::NativeVecNew
                        | StandardOperation::VecWithCapacity
                        | StandardOperation::NativeVecWithCapacity,
                    ),
                ..
            } => Some(ReturnVecLen::Const(0)),
            OpKind::Call {
                semantic: CallSemantic::Standard(StandardOperation::SliceToVec),
                args,
                ..
            } if !args.is_empty() => {
                let sp = peel_copy_move_local(self.func, self.defs.as_slice(), args[0]);
                self.param_idx[sp].map(ReturnVecLen::ParamSliceLen)
            }
            _ => None,
        }
    }

    /// Tracks single-store local `Vec` cells whose length is never mutated after initialization,
    /// and propagates disqualified cells back into `self.mutated_vec_vals`.
    fn collect_vec_cell_init_lens(&mut self) -> BTreeMap<CellId, ReturnVecLen> {
        let mut cell_init_len: BTreeMap<CellId, ReturnVecLen> = BTreeMap::new();
        let mut cell_disqualified: BTreeSet<CellId> = BTreeSet::new();
        let mut cell_borrows: BTreeMap<ValueId, CellId> = BTreeMap::new();
        let mut cell_stores: BTreeMap<CellId, usize> = BTreeMap::new();

        for b in &self.func.blocks {
            for op in b.all_ops() {
                if let (
                    Some(res),
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        path,
                        ..
                    },
                ) = (op.result, &op.kind)
                {
                    if path.is_empty() && is_global_vec_ty(self.types, self.func.cells[*c].ty) {
                        cell_borrows.insert(res, *c);
                    } else {
                        cell_disqualified.insert(*c);
                    }
                }
            }
        }
        propagate_cell_borrows(self.func, &self.doms, &mut cell_borrows);

        let empty_cells = BTreeMap::new();
        for b in &self.func.blocks {
            for op in b.all_ops() {
                match &op.kind {
                    OpKind::CellStore { cell, v }
                        if is_global_vec_ty(self.types, self.func.cells[*cell].ty) =>
                    {
                        let cnt = cell_stores.entry(*cell).or_insert(0);
                        *cnt += 1;
                        if *cnt > 1 {
                            cell_disqualified.insert(*cell);
                        } else if let Some(len_s) = self.vec_val_len(*v, &empty_cells) {
                            cell_init_len.insert(*cell, len_s);
                        } else {
                            cell_disqualified.insert(*cell);
                        }
                    }
                    OpKind::Call { semantic, args, .. } => {
                        for &a in args {
                            if let Some(&cid) = cell_borrows.get(&a) {
                                let ok = matches!(
                                    semantic,
                                    CallSemantic::Standard(
                                        StandardOperation::VecAsSlice
                                            | StandardOperation::NativeVecAsSlice
                                            | StandardOperation::VecAsMutSlice
                                            | StandardOperation::NativeVecAsMutSlice
                                            | StandardOperation::VecLen
                                            | StandardOperation::VecIsEmpty
                                            | StandardOperation::VecIndex
                                            | StandardOperation::VecIndexMut
                                            | StandardOperation::VecIter
                                            | StandardOperation::VecIterMut
                                            | StandardOperation::VecDrop
                                    )
                                );
                                if !ok {
                                    cell_disqualified.insert(cid);
                                }
                            }
                        }
                    }
                    OpKind::Copy(_)
                    | OpKind::Move(_)
                    | OpKind::Field { .. }
                    | OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    OpKind::BorrowView {
                        root: Root::Value(_),
                        path,
                        ..
                    } if matches!(path.as_slice(), [] | [Proj::Deref]) => {}
                    _ => {
                        for u in op.kind.uses() {
                            if let Some(&cid) = cell_borrows.get(&u) {
                                cell_disqualified.insert(cid);
                            }
                        }
                    }
                }
            }
        }
        cell_init_len.retain(|c, _| !cell_disqualified.contains(c));
        for &(root, cell) in &self.val_cell_stores {
            if cell_disqualified.contains(&cell) {
                self.mutated_vec_vals.insert(root);
            }
        }
        cell_init_len
    }

    /// Collects `(origin_block, ReturnVecLen)` for every return, unfolding a merged block-param return.
    fn collect_returns(
        &self,
        cell_init_len: &BTreeMap<CellId, ReturnVecLen>,
    ) -> Option<Vec<(RBlockId, ReturnVecLen)>> {
        let mut returns: Vec<(RBlockId, ReturnVecLen)> = Vec::new();
        for (bid, b) in self.func.blocks.iter_enumerated() {
            if let RTerm::Return(Some(ret_v)) = b.term {
                if let Some(len_s) = self.vec_val_len(ret_v, cell_init_len) {
                    returns.push((bid, len_s));
                } else {
                    let pv = peel_copy_move_local(self.func, self.defs.as_slice(), ret_v);
                    let pos = b.params.iter().position(|&p| p == pv)?;
                    let mut edge_rets = Vec::new();
                    let mut ok = true;
                    for (pred_id, pred) in self.func.blocks.iter_enumerated() {
                        for (target, args) in pred.term.edges() {
                            if target == bid {
                                if let Some(len_s) = args
                                    .get(pos)
                                    .and_then(|&a| self.vec_val_len(a, cell_init_len))
                                {
                                    edge_rets.push((pred_id, len_s));
                                } else {
                                    ok = false;
                                }
                            }
                        }
                    }
                    if ok && !edge_rets.is_empty() {
                        returns.extend(edge_rets);
                    } else {
                        return None;
                    }
                }
            }
        }
        (!returns.is_empty()).then_some(returns)
    }

    /// Matches a two-way conditional return guarded by a `bool` entry parameter (`fflate::h_map`).
    fn match_cond_bool_return(&self, returns: &[(RBlockId, ReturnVecLen)]) -> Option<ReturnVecLen> {
        for (bid, b) in self.func.blocks.iter_enumerated() {
            if !self.doms.is_reachable(bid) {
                continue;
            }
            let RTerm::Switch {
                scrut,
                cases,
                default,
                ..
            } = &b.term
            else {
                continue;
            };
            let sp = peel_copy_move_local(self.func, self.defs.as_slice(), *scrut);
            let Some(cond_param) = self.param_idx[sp] else {
                continue;
            };
            if !matches!(
                self.types
                    .get(self.types.peeled(self.func.values[sp].ty))
                    .map(|d| &d.kind),
                Some(TypeKind::Bool)
            ) {
                continue;
            }
            let (false_blk, true_blk) = match cases.as_slice() {
                [SwitchCase { value: 0, target }] => (target.block, default.block),
                [SwitchCase { value: 1, target }] => (default.block, target.block),
                [SwitchCase {
                    value: 0,
                    target: fb,
                }, SwitchCase {
                    value: 1,
                    target: tb,
                }]
                | [SwitchCase {
                    value: 1,
                    target: tb,
                }, SwitchCase {
                    value: 0,
                    target: fb,
                }] => (fb.block, tb.block),
                _ => continue,
            };
            if false_blk == true_blk
                || bid == true_blk
                || bid == false_blk
                || !self.doms.dominates(bid, true_blk)
                || !self.doms.dominates(bid, false_blk)
            {
                continue;
            }
            let reachable_from = |start: RBlockId| -> BTreeSet<RBlockId> {
                let mut seen = BTreeSet::new();
                let mut stack = vec![start];
                while let Some(cur) = stack.pop() {
                    if !seen.insert(cur) {
                        continue;
                    }
                    for succ in self.func.blocks[cur].term.successors() {
                        if !seen.contains(&succ) {
                            stack.push(succ);
                        }
                    }
                }
                seen
            };
            let reach_true = reachable_from(true_blk);
            let reach_false = reachable_from(false_blk);
            if reach_true.contains(&false_blk) || reach_false.contains(&true_blk) {
                continue;
            }
            let mut when_true: Option<ReturnVecLen> = None;
            let mut when_false: Option<ReturnVecLen> = None;
            let mut all_exclusive = true;
            for (rb, len_s) in returns {
                let in_true = reach_true.contains(rb);
                let in_false = reach_false.contains(rb);
                if in_true == in_false {
                    all_exclusive = false;
                    break;
                }
                if in_true {
                    if !self.doms.dominates(true_blk, *rb) || self.doms.dominates(false_blk, *rb) {
                        all_exclusive = false;
                        break;
                    }
                    if when_true.as_ref().is_some_and(|prev| prev != len_s) {
                        all_exclusive = false;
                        break;
                    }
                    when_true = Some(len_s.clone());
                } else {
                    if !self.doms.dominates(false_blk, *rb) || self.doms.dominates(true_blk, *rb) {
                        all_exclusive = false;
                        break;
                    }
                    if when_false.as_ref().is_some_and(|prev| prev != len_s) {
                        all_exclusive = false;
                        break;
                    }
                    when_false = Some(len_s.clone());
                }
            }
            if !all_exclusive {
                continue;
            }
            if let (Some(wt), Some(wf)) = (when_true, when_false) {
                return Some(ReturnVecLen::CondBoolParam {
                    cond_param,
                    when_true: Box::new(wt),
                    when_false: Box::new(wf),
                });
            }
        }
        None
    }
}

pub(super) fn summarize_return_vec_len(func: &Func, types: &TypeTable) -> Option<ReturnVecLen> {
    let mut cx = ReturnVecLenCx::new(func, types);
    let cell_init_len = cx.collect_vec_cell_init_lens();
    let returns = cx.collect_returns(&cell_init_len)?;
    if returns.iter().all(|(_, l)| l == &returns[0].1) {
        return Some(returns[0].1.clone());
    }
    if returns.len() == 2 {
        return cx.match_cond_bool_return(&returns);
    }
    None
}

pub(super) fn summarize_return_vec_elem_bound(
    func: &Func,
    interns: &Interns,
) -> Option<ReturnVecElemBound> {
    let types = &interns.types;
    is_unsigned_vec_ty(types, func.sig.result)?;
    for (p_idx, &p_val) in func.params().iter().enumerate() {
        let p_ty = func.values[p_val].ty;
        let Some(pt) = value::pointee_of(types, p_ty) else {
            continue;
        };
        if !matches!(
            types.get(types.peeled(pt)).map(|d| &d.kind),
            Some(TypeKind::Slice(_))
        ) {
            continue;
        }
        if func_returns_vec_lt_param_slice(func, types, interns, p_val) {
            return Some(ReturnVecElemBound::LtParamSliceLen { slice_param: p_idx });
        }
    }
    None
}

/// Proves `ReturnVecElemBound::LtParamSliceLen { slice_param }` for functions like
/// `d3-hierarchy::walk(nodes: &[Node], root: usize, post: bool) -> Vec<usize>` where every element
/// pushed into the returned `Vec` is checked `< nodes.len()`.
pub(super) fn analyze_return_vec_elem_bounds(
    program: &LiveProgram<'_>,
    facts: &mut ProgramBoundsFacts,
) {
    if let Some(locals) = &program.local_facts {
        for (idx, &(_, _, func, _)) in program.live_items.iter().enumerate() {
            if !program.is_user_item(func.item) {
                continue;
            }
            if let Some(bound) = locals[idx].return_vec_elem_bound {
                facts.return_vec_elem_bound.insert(func.item, bound);
            }
        }
        return;
    }
    let eligible: Vec<(&Func, &Interns)> = program
        .live_items
        .iter()
        .filter_map(|&(_, _, func, interns)| {
            (program.is_user_item(func.item)
                && is_unsigned_vec_ty(&interns.types, func.sig.result).is_some())
            .then_some((func, interns))
        })
        .collect();
    let computed: Vec<Option<(mires_object::jir::semantic::ItemId, ReturnVecElemBound)>> =
        if eligible.len() > 16 && crate::par::num_threads() > 1 {
            crate::par::map(&eligible, |&(func, interns)| {
                summarize_return_vec_elem_bound(func, interns).map(|b| (func.item, b))
            })
        } else {
            eligible
                .iter()
                .map(|&(func, interns)| {
                    summarize_return_vec_elem_bound(func, interns).map(|b| (func.item, b))
                })
                .collect()
        };
    for (id, bound) in computed.into_iter().flatten() {
        facts.return_vec_elem_bound.insert(id, bound);
    }
}

struct ReturnVecAuditCx<'a> {
    func: &'a Func,
    interns: &'a Interns,
    doms: Dominators,
    defs: IndexVec<ValueId, Option<(RBlockId, usize)>>,
    canon: IndexVec<ValueId, ValueId>,
    checked_lt: Vec<(RBlockId, Option<usize>, ValueId)>,
}

fn func_returns_vec_lt_param_slice(
    func: &Func,
    types: &TypeTable,
    interns: &Interns,
    slice_param_val: ValueId,
) -> bool {
    let n = func.values.len();
    let doms = Dominators::of(func);
    let mut defs = IndexVec::from_elem(None, n);
    let mut canon = IndexVec::from_fn(n, |v| v);
    for (bid, b) in func.blocks.iter_enumerated() {
        for (i, op) in b.all_ops().enumerate() {
            if let Some(res) = op.result {
                defs[res] = Some((bid, i));
            }
        }
    }
    for &b in &doms.rpo {
        for op in func.blocks[b].all_ops() {
            let Some(res) = op.result else { continue };
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) => canon[res] = canon[*s],
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v,
                    from,
                    to,
                } if matches!(
                    (types.int_info(*from), types.int_info(*to)),
                    (Some((false, a)), Some((false, b))) if a == b
                ) =>
                {
                    canon[res] = canon[*v];
                }
                _ => {}
            }
        }
    }

    let checked_lt = collect_slice_lt_asserts(func, types, &doms, &defs, &canon, slice_param_val);
    let Some(ret_cells) = find_returned_vec_cells(func, &defs) else {
        return false;
    };
    let cx = ReturnVecAuditCx {
        func,
        interns,
        doms,
        defs,
        canon,
        checked_lt,
    };
    ret_cells
        .into_iter()
        .all(|rc| audit_returned_vec_cell(&cx, rc))
}

fn collect_slice_lt_asserts(
    func: &Func,
    types: &TypeTable,
    doms: &Dominators,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    canon: &IndexVec<ValueId, ValueId>,
    slice_param_val: ValueId,
) -> Vec<(RBlockId, Option<usize>, ValueId)> {
    let n = func.values.len();
    let mut slice_vals = IndexVec::from_elem(false, n);
    slice_vals[slice_param_val] = true;
    let mut len_vals = IndexVec::from_elem(false, n);
    for &b in &doms.rpo {
        for op in func.blocks[b].all_ops() {
            let Some(res) = op.result else { continue };
            match &op.kind {
                OpKind::Copy(s) | OpKind::Move(s) => {
                    if slice_vals[*s] {
                        slice_vals[res] = true;
                    }
                    if len_vals[*s] {
                        len_vals[res] = true;
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(s),
                    path,
                    ..
                } if matches!(path.as_slice(), [Proj::Deref]) && slice_vals[*s] => {
                    slice_vals[res] = true;
                }
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v,
                    ..
                } if slice_vals[*v] => {
                    len_vals[canon[res]] = true;
                }
                _ => {}
            }
        }
    }

    let mut checked_lt: Vec<(RBlockId, Option<usize>, ValueId)> = Vec::new();
    for (bid, b) in func.blocks.iter_enumerated() {
        for (oi, op) in b.all_ops().enumerate() {
            if let OpKind::Assert {
                cond,
                expected: true,
                ..
            } = &op.kind
            {
                let cc = canon[*cond];
                if let Some((db, di)) = defs[cc] {
                    if let Some(OpKind::Binary {
                        op: BinaryOp::Lt,
                        l,
                        r,
                        ty,
                    }) = func.blocks[db].op(di).map(|op| &op.kind)
                    {
                        if matches!(types.int_info(*ty), Some((false, _))) && len_vals[canon[*r]] {
                            checked_lt.push((bid, Some(oi), canon[*l]));
                        }
                    }
                }
            }
        }
    }
    checked_lt
}

fn find_returned_vec_cells(
    func: &Func,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
) -> Option<BTreeSet<CellId>> {
    let mut ret_cells = BTreeSet::new();
    for b in &func.blocks {
        if let RTerm::Return(Some(rv)) = b.term {
            let pv = peel_copy_move_local(func, defs.as_slice(), rv);
            let (db, di) = defs[pv]?;
            match func.blocks[db].op(di)?.kind {
                OpKind::CellLoad(c) => {
                    ret_cells.insert(c);
                }
                _ => return None,
            }
        }
    }
    (!ret_cells.is_empty()).then_some(ret_cells)
}

/// Verifies `rc` is initialized empty, only mutated via allowed ops (`VecPush`, `SliceSwap`,
/// `SliceSort`, `reverse`, `VecReserve*`), and every pushed value is proven `< slice_param.len()`.
fn audit_returned_vec_cell(cx: &ReturnVecAuditCx<'_>, rc: CellId) -> bool {
    let n = cx.func.values.len();
    let mut borrows = IndexVec::from_elem(false, n);
    let mut mut_slices = IndexVec::from_elem(false, n);
    let mut stores = 0usize;
    let mut pushed: Vec<(RBlockId, usize, ValueId)> = Vec::new();

    for &bid in &cx.doms.rpo {
        let b = &cx.func.blocks[bid];
        for op in b.all_ops() {
            match &op.kind {
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path,
                    ..
                } if *c == rc => {
                    if !path.is_empty() {
                        return false;
                    }
                    if let Some(res) = op.result {
                        borrows[res] = true;
                    }
                }
                OpKind::Copy(s) | OpKind::Move(s) => {
                    if let Some(res) = op.result {
                        if borrows[*s] {
                            borrows[res] = true;
                        }
                        if mut_slices[*s] {
                            mut_slices[res] = true;
                        }
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(s),
                    path,
                    ..
                } if matches!(path.as_slice(), [] | [Proj::Deref]) => {
                    if let Some(res) = op.result {
                        if borrows[*s] {
                            borrows[res] = true;
                        }
                        if mut_slices[*s] {
                            mut_slices[res] = true;
                        }
                    }
                }
                OpKind::Call {
                    semantic:
                        CallSemantic::Standard(
                            StandardOperation::VecAsSlice
                            | StandardOperation::NativeVecAsSlice
                            | StandardOperation::VecAsMutSlice
                            | StandardOperation::NativeVecAsMutSlice,
                        ),
                    args,
                    ..
                } if args.first().is_some_and(|&a| borrows[a]) => {
                    if let Some(res) = op.result {
                        mut_slices[res] = true;
                    }
                }
                _ => {}
            }
        }
    }

    for (bid, b) in cx.func.blocks.iter_enumerated() {
        for (oi, op) in b.all_ops().enumerate() {
            match &op.kind {
                OpKind::CellStore { cell, v } if *cell == rc => {
                    stores += 1;
                    if stores > 1 || !is_empty_vec_val(cx.func, cx.defs.as_slice(), *v) {
                        return false;
                    }
                }
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    ..
                } if *c == rc => {}
                OpKind::RawView {
                    root: Root::Cell(c),
                    ..
                } if *c == rc => return false,
                OpKind::Copy(_) | OpKind::Move(_) => {}
                OpKind::BorrowView {
                    root: Root::Value(_),
                    path,
                    ..
                } if matches!(path.as_slice(), [] | [Proj::Deref]) => {}
                OpKind::Call {
                    semantic:
                        CallSemantic::Standard(
                            StandardOperation::VecAsSlice
                            | StandardOperation::NativeVecAsSlice
                            | StandardOperation::VecAsMutSlice
                            | StandardOperation::NativeVecAsMutSlice,
                        ),
                    args,
                    ..
                } if args.first().is_some_and(|&a| borrows[a]) => {}
                OpKind::Call {
                    semantic:
                        CallSemantic::Standard(
                            StandardOperation::VecPush | StandardOperation::NativeVecPush,
                        ),
                    args,
                    ..
                } if args.len() >= 2 && borrows[args[0]] => {
                    pushed.push((bid, oi, args[1]));
                }
                OpKind::Call {
                    callee,
                    semantic,
                    args,
                    ..
                } if args.iter().any(|&a| borrows[a] || mut_slices[a]) => {
                    let ok_std = matches!(
                        semantic,
                        CallSemantic::Standard(
                            StandardOperation::VecLen
                                | StandardOperation::VecIsEmpty
                                | StandardOperation::VecReserve
                                | StandardOperation::NativeVecReserve
                                | StandardOperation::SliceSwap
                                | StandardOperation::SliceSort
                                | StandardOperation::SliceSortCmp
                                | StandardOperation::VecDrop
                        )
                    );
                    let ok_rev = matches!(callee, RCallee::Direct { .. })
                        && args.len() == 1
                        && mut_slices[args[0]]
                        && is_slice_reverse_call(cx.interns, callee);
                    if !ok_std && !ok_rev {
                        return false;
                    }
                }
                OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                } => {}
                _ => {
                    for u in op.kind.uses() {
                        if borrows[u] || mut_slices[u] {
                            return false;
                        }
                    }
                }
            }
        }
    }

    if pushed.is_empty() {
        return false;
    }

    for (pb, poi, pv) in pushed {
        let cpv = cx.canon[pv];
        let dom_ok = cx.checked_lt.iter().any(|&(cb, coi, cv)| {
            cv == cpv
                && if cb == pb {
                    coi.is_none_or(|i| i < poi)
                } else {
                    cx.doms.dominates(cb, pb)
                }
        });
        if dom_ok {
            continue;
        }
        if !value_asserted_before_return(cx.func, pb, poi, cpv, &cx.checked_lt) {
            return false;
        }
    }
    true
}

fn is_slice_reverse_call(interns: &Interns, callee: &RCallee) -> bool {
    let RCallee::Direct { link_name, .. } = callee else {
        return false;
    };
    let Some(name) = interns.str(*link_name) else {
        return false;
    };
    name.starts_with("core$slice$") && (name.contains("_reverse$") || name.contains("$reverse$"))
}

/// Checks that along ALL paths starting after `(start_block, start_op)` before any `Return`,
/// `target_v < slice_len` is asserted.
fn value_asserted_before_return(
    func: &Func,
    start_block: RBlockId,
    start_op: usize,
    target_v: ValueId,
    checked_lt: &[(RBlockId, Option<usize>, ValueId)],
) -> bool {
    if checked_lt.iter().any(|&(cb, coi, cv)| {
        cb == start_block && cv == target_v && coi.is_some_and(|i| i > start_op)
    }) {
        return true;
    }
    if matches!(func.blocks[start_block].term, RTerm::Return(_)) {
        return false;
    }
    let mut visited = BTreeSet::new();
    let mut stack = func.blocks[start_block].term.successors();
    while let Some(b) = stack.pop() {
        if !visited.insert(b) {
            continue;
        }
        if checked_lt
            .iter()
            .any(|&(cb, _, cv)| cb == b && cv == target_v)
        {
            continue;
        }
        match func.blocks[b].term {
            RTerm::Return(_) => return false,
            RTerm::Unreachable | RTerm::Throw(_) => continue,
            _ => {
                for s in func.blocks[b].term.successors() {
                    if !visited.contains(&s) {
                        stack.push(s);
                    }
                }
            }
        }
    }
    true
}
