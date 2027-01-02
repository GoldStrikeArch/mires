//! Stage 2 interprocedural return-`Vec` length and return-`Vec` element upper-bound summaries.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use mires_jir_ssa::repr::{
    CellId, Dominators, Func, NativeRcAction, NativeVecAction, OpKind, Proj, RBlockId, RCallee,
    RTerm, Root, SoaVecAction, SwitchCase, ValueId,
};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BinaryOp, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId, DropGlue, ItemId,
    StandardOperation, TypeId, UnaryOp,
};
use mires_object::jir::types::{
    AdtKind, AllocatorIdentity, FieldIdx, RepresentationCandidate, TypeKind, TypeTable, VariantIdx,
};

use crate::analysis::heap::{is_global_vec_ty, is_vec_len_field};
use crate::lower::js::value;

use super::{
    adt_def_of, for_each_type_child, is_empty_vec_val, is_unsigned_vec_ty, peel_copy_move_local,
    propagate_cell_borrows, width_max, LiveProgram, ProgramBoundsFacts, ReturnVecElemBound,
    ReturnVecLen,
};

fn native_rc_preserves_slice_source(action: &NativeRcAction) -> Option<ValueId> {
    match *action {
        NativeRcAction::FromSliceCopy { slice: s }
        | NativeRcAction::FromVec { vec: s }
        | NativeRcAction::Deref { recv: s } => Some(s),
        _ => None,
    }
}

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
                    OpKind::Call { .. }
                    | OpKind::CellLoad(_)
                    | OpKind::NativeVec(_)
                    | OpKind::SoaVec(_)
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
                    OpKind::SoaVec(soa) => {
                        let len_preserving = soa.action.std_op().is_some_and(|op| {
                            is_len_preserving_vec_call(&CallSemantic::Standard(op))
                        });
                        soa.action.for_each_use(|a| {
                            if let Some(&root) = val_root.get(&a) {
                                if !len_preserving && !is_immut_ref_ty(types, func.values[a].ty) {
                                    mutated.insert(root);
                                }
                            }
                        });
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
            OpKind::SoaVec(soa) => match soa.action {
                SoaVecAction::FromElemZeroed { len } => self.expr_len(len),
                SoaVecAction::New | SoaVecAction::WithCapacity { .. } => {
                    Some(ReturnVecLen::Const(0))
                }
                SoaVecAction::FromArray { array } => match self
                    .types
                    .get(self.types.peeled(self.func.values[array].ty))
                    .map(|d| &d.kind)
                {
                    Some(TypeKind::Array { length, .. }) => {
                        Some(ReturnVecLen::Const(u128::from(*length)))
                    }
                    _ => None,
                },
                _ => None,
            },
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

// ============================================================================
// Stage 2: Whole-program closed-world non-empty slice / Box<[T]> / Vec<T> ADT field facts
// ============================================================================

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SliceFieldKind {
    SliceRef,
    BoxSlice,
    RcSlice,
    GlobalVec,
}

/// Strictly UNPEELED classification of slice-like field types whose length is never inside an
/// interior-mutable wrapper (`UnsafeCell` / `Cell` / `MaybeUninit` / `ManuallyDrop` all return
/// `None`).
fn classify_slice_like_field_ty(table: &TypeTable, ty: TypeId) -> Option<SliceFieldKind> {
    let desc = table.get(ty)?;
    if desc.layout.is_zst() {
        return None;
    }
    match &desc.kind {
        TypeKind::Reference {
            pointee,
            mutable: false,
        } if matches!(
            table.get(table.peeled(*pointee)).map(|d| &d.kind),
            Some(TypeKind::Slice(_))
        ) =>
        {
            Some(SliceFieldKind::SliceRef)
        }
        TypeKind::Adt { args, .. }
            if desc.candidate() == RepresentationCandidate::Box
                && desc.allocator() == AllocatorIdentity::Global
                && args.first().is_some_and(|&p| {
                    matches!(
                        table.get(table.peeled(p)).map(|d| &d.kind),
                        Some(TypeKind::Slice(_))
                    )
                }) =>
        {
            Some(SliceFieldKind::BoxSlice)
        }
        TypeKind::Adt { args, .. }
            if matches!(
                desc.candidate(),
                RepresentationCandidate::Rc | RepresentationCandidate::Arc
            ) && desc.allocator() == AllocatorIdentity::Global
                && args.first().is_some_and(|&p| {
                    matches!(
                        table.get(table.peeled(p)).map(|d| &d.kind),
                        Some(TypeKind::Slice(_))
                    )
                }) =>
        {
            Some(SliceFieldKind::RcSlice)
        }
        TypeKind::Adt { .. }
            if desc.candidate() == RepresentationCandidate::Vec
                && desc.allocator() == AllocatorIdentity::Global
                && is_global_vec_ty(table, ty) =>
        {
            Some(SliceFieldKind::GlobalVec)
        }
        _ => None,
    }
}

/// Returns the pointee when dereferencing a reference, raw pointer, or global `Box<T>` / `Rc<T>` /
/// `Arc<T>`.
fn deref_pointee_ty(table: &TypeTable, ty: TypeId) -> Option<TypeId> {
    if let Some(desc) = table.get(ty) {
        if matches!(
            desc.candidate(),
            RepresentationCandidate::Box
                | RepresentationCandidate::Rc
                | RepresentationCandidate::Arc
        ) {
            if let TypeKind::Adt { args, .. } = &desc.kind {
                if let Some(&inner) = args.first() {
                    return Some(inner);
                }
            }
        }
    }
    match table.get(table.peeled(ty)).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
            Some(*pointee)
        }
        _ => None,
    }
}

/// Walks a `BorrowView` / `RawView` projection path starting from `root_ty`, returning
/// `(adt_def, variant_idx, field_idx)` if the projection lands on a slice-like ADT field
/// (optionally followed only by `Proj::Deref` steps dereferencing `Box<[T]>`/`&[T]`/`Rc<[T]>`
/// to `[T]`). Returns `None` on unions, subslice projections, or element indexing after the field.
fn adt_slice_field_of_proj(
    table: &TypeTable,
    root_ty: TypeId,
    path: &[Proj],
) -> Option<(DefinitionId, u32, u32)> {
    let mut cur_ty = root_ty;
    let mut cur_variant: Option<u32> = None;
    let mut last_hit: Option<(DefinitionId, u32, u32)> = None;
    for proj in path {
        match proj {
            Proj::Downcast { variant } => {
                cur_variant = Some(*variant);
                last_hit = None;
            }
            Proj::Deref => {
                let next_ty = deref_pointee_ty(table, cur_ty)?;
                // Preserve `last_hit` ONLY when dereferencing a slice-like container (or ref to it).
                let preserves = last_hit.is_some()
                    && (classify_slice_like_field_ty(table, cur_ty).is_some()
                        || matches!(
                            table.get(table.peeled(cur_ty)).map(|d| &d.kind),
                            Some(TypeKind::Reference { pointee, .. })
                                if classify_slice_like_field_ty(table, *pointee).is_some()
                                    || matches!(
                                        table.get(table.peeled(*pointee)).map(|d| &d.kind),
                                        Some(TypeKind::Slice(_))
                                    )
                        ));
                if !preserves {
                    last_hit = None;
                }
                cur_ty = next_ty;
                cur_variant = None;
            }
            Proj::Field { field, ty } => {
                let desc = table.get(cur_ty)?;
                let mut next_ty = *ty;
                let mut hit = None;
                if let TypeKind::Adt { def, kind, .. } = &desc.kind {
                    match kind {
                        AdtKind::Struct { fields, .. } => {
                            let f = fields.get(FieldIdx(*field))?;
                            next_ty = f.ty;
                            if last_hit.is_some()
                                && cur_variant.is_none()
                                && is_transparent_slice_ptr_field(table, cur_ty, *field)
                            {
                                hit = last_hit;
                            } else if classify_slice_like_field_ty(table, f.ty).is_some() {
                                hit = Some((*def, cur_variant.unwrap_or(0), *field));
                            }
                        }
                        AdtKind::Enum { variants, .. } => {
                            let v_idx = match cur_variant {
                                Some(v) => v,
                                None if variants.len() == 1 => 0,
                                None => return None,
                            };
                            let f = variants
                                .get(VariantIdx(v_idx))?
                                .fields
                                .get(FieldIdx(*field))?;
                            next_ty = f.ty;
                            if classify_slice_like_field_ty(table, f.ty).is_some() {
                                hit = Some((*def, v_idx, *field));
                            }
                        }
                        AdtKind::Union { .. } | AdtKind::Opaque => return None,
                    }
                }
                cur_ty = next_ty;
                cur_variant = None;
                last_hit = hit;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                last_hit = None;
                cur_ty = match table.get(table.peeled(cur_ty)).map(|d| &d.kind) {
                    Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => *e,
                    _ => return None,
                };
                cur_variant = None;
            }
            Proj::Subslice { .. } => return None,
        }
    }
    last_hit
}

/// Returns `(pointee, mutable, is_ref)` when `ty` (after transparent peeling) is a reference or
/// raw pointer.
fn raw_or_ref_pointee(table: &TypeTable, ty: TypeId) -> Option<(TypeId, bool, bool)> {
    match &table.get(table.peeled(ty))?.kind {
        TypeKind::Reference { pointee, mutable } => Some((*pointee, *mutable, true)),
        TypeKind::RawPointer { pointee, mutable } => Some((*pointee, *mutable, false)),
        _ => None,
    }
}

/// True when `Transmute(from -> to)` only changes transparent pointer wrappers around the exact
/// same pointee (e.g. `Unique<[T]> -> *const [T]`, `NonNull<T> <-> *mut T` in `slice::IterMut`)
/// without upgrading an immutable `&T` reference to a mutable reference/pointer.
fn is_same_pointee_ptr_transmute(table: &TypeTable, from: TypeId, to: TypeId) -> bool {
    let (Some((fp, fmut, fref)), Some((tp, tmut, _))) = (
        raw_or_ref_pointee(table, from),
        raw_or_ref_pointee(table, to),
    ) else {
        return false;
    };
    fp == tp && !(fref && !fmut && tmut)
}

/// True when `Field { base: base_ty, field }` projects the sole transparent pointer field of a
/// slice smart pointer (`Box<[T]>.0 -> Unique<[T]> -> NonNull<[T]> -> *const [T]`).
fn is_transparent_slice_ptr_field(table: &TypeTable, base_ty: TypeId, field: u32) -> bool {
    let Some(desc) = table.get(base_ty) else {
        return false;
    };
    if field == 0
        && desc.candidate() == RepresentationCandidate::Box
        && classify_slice_like_field_ty(table, base_ty) == Some(SliceFieldKind::BoxSlice)
    {
        return true;
    }
    desc.js
        .transparent
        .is_some_and(|tf| tf.field == FieldIdx(field))
        && raw_or_ref_pointee(table, base_ty).is_some_and(|(pt, _, _)| {
            matches!(
                table.get(table.peeled(pt)).map(|d| &d.kind),
                Some(TypeKind::Slice(_))
            )
        })
}

/// Traces a slice / `Box<[T]>` / `Rc<[T]>` / `Vec<T>` SSA value back to the ADT field
/// `(adt_def, variant_idx, field_idx)` it was projected from (if any).
pub(crate) fn adt_slice_field_of_slice<'a>(
    func: &Func,
    table: &TypeTable,
    _interns: Option<&Interns>,
    def_of: &impl Fn(ValueId) -> Option<&'a OpKind>,
    mut v: ValueId,
) -> Option<(DefinitionId, u32, u32)> {
    for _ in 0..16 {
        let op = def_of(v)?;
        match op {
            OpKind::Copy(s) | OpKind::Move(s) => v = *s,
            OpKind::Cast {
                kind: CastKind::Subtype | CastKind::PtrToPtr,
                v: s,
                ..
            } => v = *s,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: s,
                from,
                to,
            } if is_same_pointee_ptr_transmute(table, *from, *to) => v = *s,
            OpKind::Deref(ptr) => v = *ptr,
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                let base_ty = func.values.get(*base)?.ty;
                let TypeKind::Adt { def, kind, .. } = &table.get(base_ty)?.kind else {
                    return None;
                };
                if variant.is_none() && is_transparent_slice_ptr_field(table, base_ty, *field) {
                    v = *base;
                    continue;
                }
                let (v_idx, fty) = match kind {
                    AdtKind::Struct { fields, .. } => {
                        (variant.unwrap_or(0), fields.get(FieldIdx(*field))?.ty)
                    }
                    AdtKind::Enum { variants, .. } => {
                        let vi = match variant {
                            Some(v) => *v,
                            None if variants.len() == 1 => 0,
                            None => return None,
                        };
                        (
                            vi,
                            variants
                                .get(VariantIdx(vi))?
                                .fields
                                .get(FieldIdx(*field))?
                                .ty,
                        )
                    }
                    AdtKind::Union { .. } | AdtKind::Opaque => return None,
                };
                return classify_slice_like_field_ty(table, fty).map(|_| (*def, v_idx, *field));
            }
            OpKind::BorrowView { root, path, .. }
            | OpKind::RawView {
                root,
                path,
                mutable: false,
            } => {
                if path.is_empty()
                    || matches!(path.as_slice(), [Proj::Deref] | [Proj::Deref, Proj::Deref])
                {
                    match *root {
                        Root::Value(s) => {
                            v = s;
                            continue;
                        }
                        Root::Cell(_) => return None,
                    }
                }
                let root_ty = match *root {
                    Root::Value(s) => func.values.get(s)?.ty,
                    Root::Cell(c) => func.cells.get(c)?.ty,
                };
                return adt_slice_field_of_proj(table, root_ty, path);
            }
            OpKind::Call {
                semantic:
                    CallSemantic::Standard(
                        StandardOperation::VecAsSlice
                        | StandardOperation::NativeVecAsSlice
                        | StandardOperation::VecAsMutSlice
                        | StandardOperation::NativeVecAsMutSlice
                        | StandardOperation::RcDeref
                        | StandardOperation::NativeRcDeref,
                    ),
                args,
                ..
            } if !args.is_empty() => {
                v = args[0];
            }
            OpKind::NativeRc(rc) if matches!(rc.action, NativeRcAction::Deref { .. }) => {
                if let NativeRcAction::Deref { recv } = rc.action {
                    v = recv;
                }
            }
            OpKind::NativeVec(nv) => match nv.action {
                NativeVecAction::AsSlice { vec } | NativeVecAction::AsMutSlice { vec } => {
                    v = vec;
                }
                _ => return None,
            },
            OpKind::SoaVec(soa) => match soa.action {
                SoaVecAction::AsSlice { vec } | SoaVecAction::AsMutSlice { vec } => {
                    v = vec;
                }
                _ => return None,
            },
            _ => return None,
        }
    }
    None
}

/// Traces an unsigned length SSA value (`PtrMetadata(slice)`, `VecLen(&vec)`, or `vec.len`) back
/// to the ADT slice-like field `(adt_def, variant_idx, field_idx)` whose length it reads.
pub(crate) fn adt_slice_field_of_len<'a>(
    func: &Func,
    table: &TypeTable,
    interns: Option<&Interns>,
    def_of: &impl Fn(ValueId) -> Option<&'a OpKind>,
    mut len_v: ValueId,
) -> Option<(DefinitionId, u32, u32)> {
    for _ in 0..8 {
        let op = def_of(len_v)?;
        match op {
            OpKind::Copy(s) | OpKind::Move(s) => len_v = *s,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v,
                ..
            } => {
                return adt_slice_field_of_slice(func, table, interns, def_of, *v);
            }
            OpKind::Call {
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
                args,
                ..
            } if !args.is_empty() => {
                return adt_slice_field_of_slice(func, table, interns, def_of, args[0]);
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } => {
                let base_ty = func.values.get(*base)?.ty;
                if interns.is_some_and(|i| is_vec_len_field(table, i, base_ty, *field)) {
                    return adt_slice_field_of_slice(func, table, interns, def_of, *base);
                }
                return None;
            }
            OpKind::Deref(ptr) => {
                // `&vec.len` projected directly through a `BorrowView` ending at `vec.len`.
                let OpKind::BorrowView { root, path, .. } = def_of(*ptr)? else {
                    return None;
                };
                let (last, prefix) = path.split_last()?;
                let Proj::Field { field: lf, ty: _ } = *last else {
                    return None;
                };
                let root_ty = match *root {
                    Root::Value(s) => func.values.get(s)?.ty,
                    Root::Cell(c) => func.cells.get(c)?.ty,
                };
                // Check `prefix` lands on a `GlobalVec` ADT field and `lf` is `Vec::len`.
                let mut cur_ty = root_ty;
                for p in prefix {
                    match p {
                        Proj::Deref => cur_ty = deref_pointee_ty(table, cur_ty)?,
                        Proj::Downcast { .. } => {}
                        Proj::Field { ty, .. } => cur_ty = *ty,
                        Proj::Index(_) | Proj::ConstantIndex { .. } => {
                            cur_ty = match table.get(table.peeled(cur_ty)).map(|d| &d.kind) {
                                Some(TypeKind::Slice(e) | TypeKind::Array { element: e, .. }) => *e,
                                _ => return None,
                            };
                        }
                        Proj::Subslice { .. } => return None,
                    }
                }
                if interns.is_some_and(|i| is_vec_len_field(table, i, cur_ty, lf)) {
                    return adt_slice_field_of_proj(table, root_ty, prefix);
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

fn collect_adt_defs_in_ty(table: &TypeTable, root: TypeId, out: &mut BTreeSet<DefinitionId>) {
    let mut seen: BTreeSet<TypeId> = BTreeSet::new();
    let mut stack = vec![root];
    while let Some(cur) = stack.pop() {
        if !seen.insert(cur) {
            continue;
        }
        if let Some(def) = adt_def_of(table, cur) {
            out.insert(def);
        }
        let Some(desc) = table.get(cur) else {
            continue;
        };
        for_each_type_child(&desc.kind, |child, _| {
            if !seen.contains(&child) {
                stack.push(child);
            }
        });
    }
}

fn is_readonly_intrinsic(name: &str) -> bool {
    matches!(
        name,
        "size_of"
            | "align_of"
            | "min_align_of"
            | "size_of_val"
            | "align_of_val"
            | "min_align_of_val"
            | "discriminant_value"
            | "type_id"
            | "needs_drop"
            | "forget"
            | "offset"
            | "arith_offset"
            | "aggregate_raw_ptr"
            | "integer_min"
            | "integer_max"
            | "unchecked_sub"
            | "unchecked_add"
            | "wrapping_sub"
            | "wrapping_add"
            | "saturating_sub"
            | "saturating_add"
            | "assume"
            | "likely"
            | "unlikely"
            | "black_box"
            | "const_eval_select"
    )
}

/// Summarizes functions `f(args...) -> Box<[T]> | Vec<T> | Rc<[T]> | Arc<[T]> | &[T]` whose every
/// return value preserves the exact length of slice-like parameter `args[pi]` (e.g.
/// `<Box<[T]> as From<&[T]>>::from`, `Vec::from(&[T])`, `into_boxed_slice` wrappers).
#[expect(
    clippy::too_many_lines,
    reason = "single-pass fixpoint over direct calls, NativeVec ops, and slice-like return provenance"
)]
fn compute_preserves_param_slice_len(program: &LiveProgram<'_>) -> BTreeMap<ItemId, usize> {
    let mut map: BTreeMap<ItemId, usize> = BTreeMap::new();
    for _ in 0..4 {
        let before = map.len();
        for &(_, _, func, interns) in &program.live_items {
            if program.drop_glue_items.contains(&func.item) || map.contains_key(&func.item) {
                continue;
            }
            let types = &interns.types;
            if classify_slice_like_field_ty(types, func.sig.result).is_none() {
                continue;
            }
            let n = func.values.len();
            let mut defs = IndexVec::from_elem(None, n);
            for (bid, b) in func.blocks.iter_enumerated() {
                for (oi, op) in b.all_ops().enumerate() {
                    if let Some(r) = op.result {
                        defs[r] = Some((bid, oi));
                    }
                }
            }
            let mut param_idx = IndexVec::from_elem(None, n);
            for (i, &p) in func.params().iter().enumerate() {
                param_idx[p] = Some(i);
            }
            // Local single-store cell tracking for `let v = s.to_vec(); v.into_boxed_slice()`.
            let mut cell_src: BTreeMap<CellId, Option<ValueId>> = BTreeMap::new();
            for b in &func.blocks {
                for op in b.all_ops() {
                    match &op.kind {
                        OpKind::CellStore { cell, v } => {
                            cell_src
                                .entry(*cell)
                                .and_modify(|slot| *slot = None)
                                .or_insert(Some(*v));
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
                        } => {
                            cell_src.insert(*c, None);
                        }
                        _ => {}
                    }
                }
            }

            let trace_len_param =
                |start: ValueId, map: &BTreeMap<ItemId, usize>| -> Option<usize> {
                    let mut cur = start;
                    for _ in 0..12 {
                        cur = peel_copy_move_local(func, defs.as_slice(), cur);
                        if let Some(pi) = param_idx[cur] {
                            return Some(pi);
                        }
                        let (db, di) = defs[cur]?;
                        let op = func.blocks[db].op(di)?;
                        match &op.kind {
                            OpKind::CellLoad(c) => {
                                cur = (*cell_src.get(c)?)?;
                            }
                            OpKind::BorrowView {
                                root: Root::Cell(c),
                                path,
                                mutable: false,
                            } if path.is_empty() => {
                                cur = (*cell_src.get(c)?)?;
                            }
                            OpKind::BorrowView {
                                root: Root::Value(s),
                                path,
                                ..
                            } if path.is_empty()
                                || matches!(
                                    path.as_slice(),
                                    [Proj::Deref] | [Proj::Deref, Proj::Deref]
                                ) =>
                            {
                                cur = *s;
                            }
                            OpKind::Deref(s) => {
                                cur = *s;
                            }
                            OpKind::Cast {
                                kind: CastKind::Subtype | CastKind::PtrToPtr,
                                v: s,
                                ..
                            } => cur = *s,
                            OpKind::Cast {
                                kind: CastKind::Transmute,
                                v: s,
                                from,
                                to,
                            } if is_same_pointee_ptr_transmute(types, *from, *to) => cur = *s,
                            OpKind::Field {
                                base,
                                variant: None,
                                field,
                            } if is_transparent_slice_ptr_field(
                                types,
                                func.values[*base].ty,
                                *field,
                            ) =>
                            {
                                cur = *base;
                            }
                            OpKind::SliceView { len, .. } => {
                                let lp = peel_copy_move_local(func, defs.as_slice(), *len);
                                let (lb, li) = defs[lp]?;
                                match &func.blocks[lb].op(li)?.kind {
                                    OpKind::Unary {
                                        op: UnaryOp::PtrMetadata,
                                        v: s,
                                        ..
                                    } => cur = *s,
                                    OpKind::Call {
                                        semantic: CallSemantic::Standard(StandardOperation::VecLen),
                                        args,
                                        ..
                                    } if !args.is_empty() => cur = args[0],
                                    _ => return None,
                                }
                            }
                            OpKind::Intrinsic { name, args, .. }
                                if args.len() == 2
                                    && interns.str(*name) == Some("aggregate_raw_ptr") =>
                            {
                                let lp = peel_copy_move_local(func, defs.as_slice(), args[1]);
                                let (lb, li) = defs[lp]?;
                                match &func.blocks[lb].op(li)?.kind {
                                    OpKind::Unary {
                                        op: UnaryOp::PtrMetadata,
                                        v: s,
                                        ..
                                    } => cur = *s,
                                    _ => return None,
                                }
                            }
                            OpKind::NativeRc(rc) => {
                                cur = native_rc_preserves_slice_source(&rc.action)?;
                            }
                            OpKind::NativeVec(nv) => match nv.action {
                                NativeVecAction::SliceToVec { slice: s }
                                | NativeVecAction::IntoBoxedSlice { vec: s }
                                | NativeVecAction::Clone { vec: s }
                                | NativeVecAction::AsSlice { vec: s } => {
                                    cur = s;
                                }
                                NativeVecAction::FromElemZeroed { len }
                                | NativeVecAction::FromElem { len, .. } => {
                                    let lp = peel_copy_move_local(func, defs.as_slice(), len);
                                    let (lb, li) = defs[lp]?;
                                    match &func.blocks[lb].op(li)?.kind {
                                        OpKind::Unary {
                                            op: UnaryOp::PtrMetadata,
                                            v: s,
                                            ..
                                        } => cur = *s,
                                        _ => return None,
                                    }
                                }
                                _ => return None,
                            },
                            OpKind::SoaVec(soa) => match soa.action {
                                SoaVecAction::IntoBoxedSlice { vec: s }
                                | SoaVecAction::AsSlice { vec: s } => {
                                    cur = s;
                                }
                                SoaVecAction::FromElemZeroed { len } => {
                                    let lp = peel_copy_move_local(func, defs.as_slice(), len);
                                    let (lb, li) = defs[lp]?;
                                    match &func.blocks[lb].op(li)?.kind {
                                        OpKind::Unary {
                                            op: UnaryOp::PtrMetadata,
                                            v: s,
                                            ..
                                        } => cur = *s,
                                        _ => return None,
                                    }
                                }
                                _ => return None,
                            },
                            OpKind::Call {
                                callee,
                                semantic,
                                args,
                                ..
                            } => match semantic {
                                CallSemantic::Standard(
                                    StandardOperation::SliceToVec
                                    | StandardOperation::NativeVecIntoBoxedSlice
                                    | StandardOperation::VecClone
                                    | StandardOperation::RcFromSliceCopy
                                    | StandardOperation::RcFromVec
                                    | StandardOperation::RcFromBox
                                    | StandardOperation::VecAsSlice
                                    | StandardOperation::NativeVecAsSlice
                                    | StandardOperation::RcDeref
                                    | StandardOperation::NativeRcDeref,
                                ) if !args.is_empty() => {
                                    cur = args[0];
                                }
                                CallSemantic::Standard(
                                    StandardOperation::NativeVecFromElemZeroed,
                                ) if !args.is_empty() => {
                                    let lp = peel_copy_move_local(func, defs.as_slice(), args[0]);
                                    let (lb, li) = defs[lp]?;
                                    match &func.blocks[lb].op(li)?.kind {
                                        OpKind::Unary {
                                            op: UnaryOp::PtrMetadata,
                                            v: s,
                                            ..
                                        } => cur = *s,
                                        _ => return None,
                                    }
                                }
                                CallSemantic::Standard(StandardOperation::VecFromElem)
                                    if args.len() >= 2 =>
                                {
                                    let lp = peel_copy_move_local(func, defs.as_slice(), args[1]);
                                    let (lb, li) = defs[lp]?;
                                    match &func.blocks[lb].op(li)?.kind {
                                        OpKind::Unary {
                                            op: UnaryOp::PtrMetadata,
                                            v: s,
                                            ..
                                        } => cur = *s,
                                        _ => return None,
                                    }
                                }
                                _ => {
                                    if let RCallee::Direct { item, .. } = callee {
                                        let &pi = map.get(item)?;
                                        cur = *args.get(pi)?;
                                    } else {
                                        return None;
                                    }
                                }
                            },
                            _ => return None,
                        }
                    }
                    None
                };

            let mut agreed: Option<usize> = None;
            let mut ok = true;
            for b in &func.blocks {
                if let RTerm::Return(Some(rv)) = b.term {
                    let Some(pi) = trace_len_param(rv, &map) else {
                        ok = false;
                        break;
                    };
                    match agreed {
                        None => agreed = Some(pi),
                        Some(prev) if prev == pi => {}
                        Some(_) => {
                            ok = false;
                            break;
                        }
                    }
                }
            }
            if ok {
                if let Some(pi) = agreed {
                    let arg_ok = func.sig.arguments.get(pi).is_some_and(|&arg_ty| {
                        classify_slice_like_field_ty(types, arg_ty).is_some()
                            || deref_pointee_ty(types, arg_ty)
                                .is_some_and(|p| classify_slice_like_field_ty(types, p).is_some())
                    });
                    if arg_ok {
                        map.insert(func.item, pi);
                    }
                }
            }
        }
        if map.len() == before {
            break;
        }
    }
    map
}

enum SliceLenSource {
    Value(ValueId),
    VecElemField {
        vec_place: (Root, Vec<u32>),
        idx: ValueId,
        variant: Option<u32>,
        field: u32,
        site_block: RBlockId,
        site_op: usize,
        is_remove: bool,
    },
}

struct NonEmptyProofEnv<'a> {
    surviving: &'a BTreeSet<AdtFieldKey>,
    preserves_len: &'a BTreeMap<ItemId, usize>,
    ret_vec_len: &'a BTreeMap<ItemId, ReturnVecLen>,
    closed_nonempty_params: &'a BTreeSet<(ItemId, usize)>,
}

type AdtFieldKey = (DefinitionId, u32, u32);
type FieldWriteSite = (usize, RBlockId, usize, ValueId);
type ClosedCallSite = (usize, RBlockId, usize, Vec<ValueId>);

struct NonEmptyFuncCx<'a> {
    func: &'a Func,
    types: &'a TypeTable,
    interns: &'a Interns,
    doms: Dominators,
    preds: IndexVec<RBlockId, Vec<RBlockId>>,
    defs: IndexVec<ValueId, Option<(RBlockId, usize)>>,
    param_idx: IndexVec<ValueId, Option<usize>>,
}

impl<'a> NonEmptyFuncCx<'a> {
    fn new(func: &'a Func, interns: &'a Interns) -> Self {
        let n = func.values.len();
        let doms = Dominators::of(func);
        let mut preds = IndexVec::from_elem(Vec::new(), func.blocks.len());
        for (bid, b) in func.blocks.iter_enumerated() {
            for succ in b.term.successors() {
                if !preds[succ].contains(&bid) {
                    preds[succ].push(bid);
                }
            }
        }
        let mut defs = IndexVec::from_elem(None, n);
        for (bid, b) in func.blocks.iter_enumerated() {
            for (oi, op) in b.all_ops().enumerate() {
                if let Some(r) = op.result {
                    defs[r] = Some((bid, oi));
                }
            }
        }
        let mut param_idx = IndexVec::from_elem(None, n);
        for (i, &p) in func.params().iter().enumerate() {
            param_idx[p] = Some(i);
        }
        Self {
            func,
            types: &interns.types,
            interns,
            doms,
            preds,
            defs,
            param_idx,
        }
    }

    fn def_kind(&self, v: ValueId) -> Option<&'a OpKind> {
        let (b, i) = self.defs.get(v).copied().flatten()?;
        self.func.blocks[b].op(i).map(|op| &op.kind)
    }

    fn peel(&self, v: ValueId) -> ValueId {
        peel_copy_move_local(self.func, self.defs.as_slice(), v)
    }

    fn const_unsigned(&self, v: ValueId) -> Option<u128> {
        let p = self.peel(v);
        match self.def_kind(p)? {
            OpKind::Const(ConstTree::Scalar { bits, width }) => {
                let (_, int_bits) = self
                    .types
                    .int_info(self.types.peeled(self.func.values[p].ty))?;
                Some(width.truncate(*bits).min(width_max(int_bits)))
            }
            _ => None,
        }
    }

    /// Normalized place identity for a `&Vec<T>` / `&mut Vec<T>` borrow (`base` + field path).
    fn vec_ref_place(&self, mut v: ValueId) -> Option<(Root, Vec<u32>)> {
        for _ in 0..8 {
            v = self.peel(v);
            match self.def_kind(v) {
                Some(OpKind::BorrowView { root, path, .. }) => {
                    if path.is_empty() || matches!(path.as_slice(), [Proj::Deref]) {
                        if let Root::Value(s) = *root {
                            v = s;
                            continue;
                        }
                    }
                    let mut fields = Vec::new();
                    for p in path {
                        match p {
                            Proj::Deref => {}
                            Proj::Field { field, .. } => fields.push(*field),
                            _ => return None,
                        }
                    }
                    let norm_root = match *root {
                        Root::Value(s) => Root::Value(self.peel(s)),
                        Root::Cell(c) => Root::Cell(c),
                    };
                    return Some((norm_root, fields));
                }
                _ => return Some((Root::Value(v), Vec::new())),
            }
        }
        None
    }

    /// Traces a `PtrMetadata` length value to either an underlying slice SSA value or an element
    /// field read from a `Vec` (either via `&vec[idx]` or `vec.remove(idx)`).
    fn trace_len_source(&self, len_v: ValueId) -> Option<SliceLenSource> {
        let lp = self.peel(len_v);
        let OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: mut cur,
            ..
        } = self.def_kind(lp)?
        else {
            return None;
        };
        for _ in 0..10 {
            cur = self.peel(cur);
            match self.def_kind(cur) {
                Some(OpKind::Cast {
                    kind: CastKind::Subtype | CastKind::PtrToPtr,
                    v: s,
                    ..
                }) => cur = *s,
                Some(OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: s,
                    from,
                    to,
                }) if is_same_pointee_ptr_transmute(self.types, *from, *to) => cur = *s,
                Some(OpKind::BorrowView {
                    root: Root::Value(s),
                    path,
                    ..
                }) if path.is_empty()
                    || matches!(path.as_slice(), [Proj::Deref] | [Proj::Deref, Proj::Deref]) =>
                {
                    cur = *s;
                }
                Some(OpKind::Field {
                    base,
                    variant: None,
                    field,
                }) if is_transparent_slice_ptr_field(
                    self.types,
                    self.func.values[*base].ty,
                    *field,
                ) =>
                {
                    cur = *base;
                }
                Some(OpKind::Field {
                    base,
                    variant,
                    field,
                }) => {
                    let bp = self.peel(*base);
                    if let Some((site_block, site_op)) = self.defs.get(bp).copied().flatten() {
                        match self.def_kind(bp) {
                            Some(OpKind::Call {
                                semantic: CallSemantic::Standard(StandardOperation::VecRemove),
                                args,
                                ..
                            }) if args.len() >= 2 => {
                                if let Some(vec_place) = self.vec_ref_place(args[0]) {
                                    return Some(SliceLenSource::VecElemField {
                                        vec_place,
                                        idx: self.peel(args[1]),
                                        variant: *variant,
                                        field: *field,
                                        site_block,
                                        site_op,
                                        is_remove: true,
                                    });
                                }
                            }
                            Some(OpKind::Deref(elem_ptr)) => {
                                let ep = self.peel(*elem_ptr);
                                if let Some(OpKind::BorrowView {
                                    root: Root::Value(slice_val),
                                    path,
                                    ..
                                }) = self.def_kind(ep)
                                {
                                    if let [Proj::Deref, Proj::Index(idx)] = path.as_slice() {
                                        let mut sv = self.peel(*slice_val);
                                        if let Some(OpKind::BorrowView {
                                            root: Root::Value(inner),
                                            path: inner_path,
                                            ..
                                        }) = self.def_kind(sv)
                                        {
                                            if inner_path.is_empty()
                                                || matches!(inner_path.as_slice(), [Proj::Deref])
                                            {
                                                sv = self.peel(*inner);
                                            }
                                        }
                                        if let Some(OpKind::Call {
                                            semantic:
                                                CallSemantic::Standard(
                                                    StandardOperation::VecAsSlice
                                                    | StandardOperation::NativeVecAsSlice
                                                    | StandardOperation::VecAsMutSlice
                                                    | StandardOperation::NativeVecAsMutSlice,
                                                ),
                                            args,
                                            ..
                                        }) = self.def_kind(sv)
                                        {
                                            if let Some(&vec_arg) = args.first() {
                                                if let Some(vec_place) = self.vec_ref_place(vec_arg)
                                                {
                                                    let (idx_b, idx_oi) = self
                                                        .defs
                                                        .get(ep)
                                                        .copied()
                                                        .flatten()
                                                        .unwrap_or((site_block, site_op));
                                                    return Some(SliceLenSource::VecElemField {
                                                        vec_place,
                                                        idx: self.peel(*idx),
                                                        variant: *variant,
                                                        field: *field,
                                                        site_block: idx_b,
                                                        site_op: idx_oi,
                                                        is_remove: false,
                                                    });
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    return Some(SliceLenSource::Value(cur));
                }
                _ => return Some(SliceLenSource::Value(cur)),
            }
        }
        Some(SliceLenSource::Value(cur))
    }

    /// True when no mutating operation can execute on any CFG path strictly between
    /// `(start_b, start_oi)` and `(end_b, end_oi)` (with `start_b` dominating `end_b`).
    fn no_mutating_op_between(
        &self,
        start_b: RBlockId,
        start_oi: usize,
        end_b: RBlockId,
        end_oi: usize,
    ) -> bool {
        if !self.doms.dominates(start_b, end_b) {
            return false;
        }
        if start_b == end_b && start_oi >= end_oi {
            return false;
        }
        let op_is_readonly = |kind: &OpKind| -> bool {
            match kind {
                OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Const(_)
                | OpKind::Unary { .. }
                | OpKind::Binary { .. }
                | OpKind::Cast { .. }
                | OpKind::Field { .. }
                | OpKind::Discriminant(_)
                | OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::CellLoad(_)
                | OpKind::BorrowView { .. }
                | OpKind::RawView { mutable: false, .. }
                | OpKind::Assert { .. }
                | OpKind::Drop {
                    glue: DropGlue::None,
                    ..
                }
                | OpKind::VtableEq { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. } => true,
                OpKind::Intrinsic { name, .. } => {
                    self.interns.str(*name).is_some_and(is_readonly_intrinsic)
                }
                OpKind::Call {
                    semantic:
                        CallSemantic::Standard(
                            StandardOperation::VecAsSlice
                            | StandardOperation::NativeVecAsSlice
                            | StandardOperation::VecAsMutSlice
                            | StandardOperation::NativeVecAsMutSlice
                            | StandardOperation::VecLen
                            | StandardOperation::VecIsEmpty
                            | StandardOperation::RcDeref
                            | StandardOperation::NativeRcDeref,
                        ),
                    ..
                } => true,
                OpKind::NativeRc(rc) => {
                    rc.is_read_only()
                        && !matches!(rc.action, NativeRcAction::GetMutUnchecked { .. })
                }
                OpKind::NativeVec(nv) => matches!(
                    nv.action,
                    NativeVecAction::AsSlice { .. }
                        | NativeVecAction::AsMutSlice { .. }
                        | NativeVecAction::Len { .. }
                        | NativeVecAction::IsEmpty { .. }
                ),
                OpKind::SoaVec(soa) => matches!(
                    soa.action,
                    SoaVecAction::AsSlice { .. } | SoaVecAction::AsMutSlice { .. }
                ),
                _ => false,
            }
        };

        if start_b == end_b {
            return self.func.blocks[start_b]
                .all_ops()
                .enumerate()
                .skip(start_oi + 1)
                .take(end_oi - start_oi - 1)
                .all(|(_, op)| op_is_readonly(&op.kind));
        }
        // Check tail of `start_b` after `start_oi` and head of `end_b` before `end_oi`.
        if !self.func.blocks[start_b]
            .all_ops()
            .enumerate()
            .skip(start_oi + 1)
            .all(|(_, op)| op_is_readonly(&op.kind))
        {
            return false;
        }
        if matches!(self.func.blocks[start_b].term, RTerm::Invoke { .. }) {
            return false;
        }
        if !self.func.blocks[end_b]
            .all_ops()
            .enumerate()
            .take(end_oi)
            .all(|(_, op)| op_is_readonly(&op.kind))
        {
            return false;
        }
        // Reverse BFS from `end_b`'s predecessors stopping at `start_b`.
        let mut seen: BTreeSet<RBlockId> = BTreeSet::new();
        let mut work: VecDeque<RBlockId> = VecDeque::new();
        for &p in &self.preds[end_b] {
            if !self.doms.is_reachable(p) {
                continue;
            }
            if p == end_b || (p == RBlockId(0) && start_b != RBlockId(0)) {
                return false;
            }
            if p != start_b && seen.insert(p) {
                work.push_back(p);
            }
        }
        while let Some(b) = work.pop_front() {
            if matches!(self.func.blocks[b].term, RTerm::Invoke { .. })
                || !self.func.blocks[b]
                    .all_ops()
                    .all(|op| op_is_readonly(&op.kind))
            {
                return false;
            }
            for &p in &self.preds[b] {
                if !self.doms.is_reachable(p) {
                    continue;
                }
                if p == end_b || (p == RBlockId(0) && start_b != RBlockId(0)) {
                    return false;
                }
                if p != start_b && seen.insert(p) {
                    work.push_back(p);
                }
            }
        }
        true
    }

    fn same_len_val(&self, a: ValueId, b: ValueId) -> bool {
        let pa = self.peel(a);
        let pb = self.peel(b);
        if pa == pb {
            return true;
        }
        let (Some(sa), Some(sb)) = (self.trace_len_source(pa), self.trace_len_source(pb)) else {
            return false;
        };
        match (sa, sb) {
            (SliceLenSource::Value(va), SliceLenSource::Value(vb)) => va == vb,
            (
                SliceLenSource::VecElemField {
                    vec_place: vp1,
                    idx: i1,
                    variant: v1,
                    field: f1,
                    site_block: b1,
                    site_op: o1,
                    is_remove: r1,
                },
                SliceLenSource::VecElemField {
                    vec_place: vp2,
                    idx: i2,
                    variant: v2,
                    field: f2,
                    site_block: b2,
                    site_op: o2,
                    is_remove: r2,
                },
            ) => {
                if vp1 != vp2 || i1 != i2 || v1 != v2 || f1 != f2 {
                    return false;
                }
                match (r1, r2) {
                    (false, true) => self.no_mutating_op_between(b1, o1, b2, o2),
                    (true, false) => self.no_mutating_op_between(b2, o2, b1, o1),
                    (false, false) => {
                        self.no_mutating_op_between(b1, o1, b2, o2)
                            || self.no_mutating_op_between(b2, o2, b1, o1)
                    }
                    (true, true) => b1 == b2 && o1 == o2,
                }
            }
            _ => false,
        }
    }

    /// Checks whether a dominating `Assert` or `Switch` branch at `(at_block, at_op)` establishes
    /// `lhs < rhs` (strictly!) for unsigned integers.
    fn guard_proves_strict_lt(
        &self,
        at_block: RBlockId,
        at_op: Option<usize>,
        lhs: ValueId,
        rhs: ValueId,
    ) -> bool {
        let lp = self.peel(lhs);
        let rp = self.peel(rhs);
        let cmp_proves = |cond: ValueId, expected: bool| -> bool {
            let Some(OpKind::Binary { op, l, r, ty }) = self.def_kind(self.peel(cond)) else {
                return false;
            };
            if !matches!(self.types.int_info(*ty), Some((false, _))) {
                return false;
            }
            let pl = self.peel(*l);
            let pr = self.peel(*r);
            matches!(
                (*op, expected),
                (BinaryOp::Lt, true) | (BinaryOp::Ge, false) if pl == lp && self.same_len_val(pr, rp)
            ) || matches!(
                (*op, expected),
                (BinaryOp::Gt, true) | (BinaryOp::Le, false) if self.same_len_val(pl, rp) && pr == lp
            )
        };
        self.any_dominating_guard(at_block, at_op, &cmp_proves, &|_, _| false)
    }

    /// Checks whether a dominating `Assert` or `Switch` branch at `(at_block, at_op)` establishes
    /// `val >= 1` (`val > 0`, `val != 0`, `val >= k (k >= 1)`, `val == k (k >= 1)`, or non-zero
    /// integer switch arm).
    fn guard_proves_nonzero(&self, at_block: RBlockId, at_op: Option<usize>, val: ValueId) -> bool {
        let vp = self.peel(val);
        let cmp_proves = |cond: ValueId, expected: bool| -> bool {
            let Some(OpKind::Binary { op, l, r, ty }) = self.def_kind(self.peel(cond)) else {
                return false;
            };
            if !matches!(self.types.int_info(*ty), Some((false, _))) {
                return false;
            }
            let pl = self.peel(*l);
            let pr = self.peel(*r);
            match (*op, expected) {
                (BinaryOp::Gt, true) | (BinaryOp::Le, false) if pl == vp => {
                    self.const_unsigned(pr).is_some()
                }
                (BinaryOp::Lt, true) | (BinaryOp::Ge, false) if pr == vp => {
                    self.const_unsigned(pl).is_some()
                }
                (BinaryOp::Ge, true) | (BinaryOp::Lt, false) if pl == vp => {
                    self.const_unsigned(pr).is_some_and(|c| c >= 1)
                }
                (BinaryOp::Le, true) | (BinaryOp::Gt, false) if pr == vp => {
                    self.const_unsigned(pl).is_some_and(|c| c >= 1)
                }
                (BinaryOp::Ne, true) | (BinaryOp::Eq, false) => {
                    (pl == vp && self.const_unsigned(pr) == Some(0))
                        || (pr == vp && self.const_unsigned(pl) == Some(0))
                }
                (BinaryOp::Eq, true) | (BinaryOp::Ne, false) => {
                    (pl == vp && self.const_unsigned(pr).is_some_and(|c| c >= 1))
                        || (pr == vp && self.const_unsigned(pl).is_some_and(|c| c >= 1))
                }
                // `x < val` (any unsigned `x`) implies `val >= 1`!
                (BinaryOp::Lt, true) | (BinaryOp::Ge, false) if pr == vp => true,
                (BinaryOp::Gt, true) | (BinaryOp::Le, false) if pl == vp => true,
                _ => false,
            }
        };
        let int_switch_proves = |scrut: ValueId, arm: Option<u128>| -> bool {
            if self.peel(scrut) != vp {
                return false;
            }
            match arm {
                Some(c) => c >= 1,
                None => true, // default arm when `0` is handled in cases (checked by caller)
            }
        };
        self.any_dominating_guard(at_block, at_op, &cmp_proves, &int_switch_proves)
    }

    fn any_dominating_guard(
        &self,
        at_block: RBlockId,
        at_op: Option<usize>,
        cmp_proves: &impl Fn(ValueId, bool) -> bool,
        int_switch_proves: &impl Fn(ValueId, Option<u128>) -> bool,
    ) -> bool {
        let mut cur = Some(at_block);
        while let Some(b) = cur {
            let max_oi = if b == at_block { at_op } else { None };
            for (oi, op) in self.func.blocks[b].all_ops().enumerate() {
                if max_oi.is_some_and(|lim| oi >= lim) {
                    break;
                }
                if let OpKind::Assert { cond, expected, .. } = &op.kind {
                    if cmp_proves(*cond, *expected) {
                        return true;
                    }
                }
            }
            if b.0 != 0 {
                if let [pred] = self.preds[b].as_slice() {
                    if let RTerm::Switch {
                        scrut,
                        scrut_ty,
                        cases,
                        default,
                    } = &self.func.blocks[*pred].term
                    {
                        let is_bool = matches!(
                            self.types
                                .get(self.types.peeled(*scrut_ty))
                                .map(|d| &d.kind),
                            Some(TypeKind::Bool)
                        );
                        let mut hit_case: Option<u128> = None;
                        let hit_default = default.block == b;
                        let mut multi = false;
                        for c in cases {
                            if c.target.block == b {
                                if hit_case.is_some() || hit_default {
                                    multi = true;
                                    break;
                                }
                                hit_case = Some(c.value);
                            }
                        }
                        if !multi {
                            let expected = match (hit_case, hit_default) {
                                (Some(0), false) => Some(false),
                                (Some(1), false) if is_bool => Some(true),
                                (None, true) if cases.iter().all(|c| c.value == 0) => Some(true),
                                (None, true)
                                    if is_bool
                                        && !cases.is_empty()
                                        && cases.iter().all(|c| c.value == 1) =>
                                {
                                    Some(false)
                                }
                                _ => None,
                            };
                            if let Some(exp) = expected {
                                if cmp_proves(*scrut, exp) {
                                    return true;
                                }
                            }
                            if let Some(c) = hit_case {
                                if int_switch_proves(*scrut, Some(c)) {
                                    return true;
                                }
                            } else if hit_default
                                && cases.iter().any(|c| c.value == 0)
                                && int_switch_proves(*scrut, None)
                            {
                                return true;
                            }
                        }
                    }
                }
            }
            cur = self.doms.idom[b];
        }
        false
    }

    fn is_proven_nonzero_uint(
        &self,
        at_block: RBlockId,
        at_op: Option<usize>,
        val: ValueId,
        env: &NonEmptyProofEnv<'_>,
        depth: u8,
    ) -> bool {
        if depth > 8 {
            return false;
        }
        let p = self.peel(val);
        if self.const_unsigned(p).is_some_and(|c| c >= 1) {
            return true;
        }
        if self.guard_proves_nonzero(at_block, at_op, p) {
            return true;
        }
        match self.def_kind(p) {
            Some(OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: s,
                ..
            }) => self.is_proven_nonempty_slice(at_block, at_op, *s, env, depth + 1),
            Some(OpKind::Call {
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
                args,
                ..
            }) if !args.is_empty() => {
                self.is_proven_nonempty_slice(at_block, at_op, args[0], env, depth + 1)
            }
            Some(OpKind::Binary {
                op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                l,
                r,
                ty,
            }) if matches!(self.types.int_info(*ty), Some((false, _))) => {
                // `l - r >= 1` when `r < l` strictly dominates the site!
                self.guard_proves_strict_lt(at_block, at_op, *r, *l)
            }
            Some(OpKind::Intrinsic { name, args, .. })
                if args.len() == 2
                    && matches!(
                        self.types.int_info(self.func.values[p].ty),
                        Some((false, _))
                    )
                    && matches!(
                        self.interns.str(*name),
                        Some("unchecked_sub" | "wrapping_sub")
                    ) =>
            {
                self.guard_proves_strict_lt(at_block, at_op, args[1], args[0])
            }
            Some(OpKind::Binary {
                op: BinaryOp::AddUnchecked,
                l,
                r,
                ty,
            }) if matches!(self.types.int_info(*ty), Some((false, _))) => {
                self.is_proven_nonzero_uint(at_block, at_op, *l, env, depth + 1)
                    || self.is_proven_nonzero_uint(at_block, at_op, *r, env, depth + 1)
            }
            Some(OpKind::Field {
                base,
                variant: None,
                field: 0,
            }) => {
                let bp = self.peel(*base);
                match self.def_kind(bp) {
                    Some(OpKind::Binary {
                        op: BinaryOp::SubWithOverflow,
                        l,
                        r,
                        ty,
                    }) if matches!(self.types.int_info(*ty), Some((false, _))) => {
                        self.guard_proves_strict_lt(at_block, at_op, *r, *l)
                    }
                    Some(OpKind::Binary {
                        op: BinaryOp::AddWithOverflow,
                        l,
                        r,
                        ty,
                    }) if matches!(self.types.int_info(*ty), Some((false, _))) => {
                        // Checked add with overflow asserted false: non-wrapping!
                        let no_overflow = self.add_overflow_asserted_false(at_block, at_op, bp);
                        no_overflow
                            && (self.is_proven_nonzero_uint(at_block, at_op, *l, env, depth + 1)
                                || self.is_proven_nonzero_uint(at_block, at_op, *r, env, depth + 1))
                    }
                    _ => false,
                }
            }
            None => {
                // Inductive upward loop parameter (`let mut i = 1; while ... { i += 1; }`) or
                // acyclic merge parameter whose every incoming edge is >= 1.
                self.param_is_proven_nonzero(at_block, p, env, depth)
            }
            _ => false,
        }
    }

    fn add_overflow_asserted_false(
        &self,
        at_block: RBlockId,
        at_op: Option<usize>,
        pair_p: ValueId,
    ) -> bool {
        let mut cur = Some(at_block);
        while let Some(b) = cur {
            let lim = if b == at_block { at_op } else { None };
            for (oi, op) in self.func.blocks[b].all_ops().enumerate() {
                if lim.is_some_and(|l| oi >= l) {
                    break;
                }
                if let OpKind::Assert {
                    cond,
                    expected: false,
                    ..
                } = &op.kind
                {
                    if let Some(OpKind::Field {
                        base,
                        variant: None,
                        field: 1,
                    }) = self.def_kind(self.peel(*cond))
                    {
                        if self.peel(*base) == pair_p {
                            return true;
                        }
                    }
                }
            }
            cur = self.doms.idom[b];
        }
        false
    }

    fn param_is_proven_nonzero(
        &self,
        at_block: RBlockId,
        p: ValueId,
        env: &NonEmptyProofEnv<'_>,
        depth: u8,
    ) -> bool {
        if depth >= 5 {
            return false;
        }
        let mut param_site = None;
        for (bid, blk) in self.func.blocks.iter_enumerated() {
            if bid.0 == 0 {
                continue;
            }
            if let Some(pos) = blk.params.iter().position(|&v| v == p) {
                param_site = Some((bid, pos));
                break;
            }
        }
        let Some((pblk, pos)) = param_site else {
            return false;
        };
        if !self.doms.dominates(pblk, at_block) || self.preds[pblk].is_empty() {
            return false;
        }
        let has_backedge = self.preds[pblk]
            .iter()
            .any(|&pr| self.doms.dominates(pblk, pr));
        let mut saw_entry = false;
        for &pr in &self.preds[pblk] {
            let is_back = self.doms.dominates(pblk, pr);
            for (target, args) in self.func.blocks[pr].term.edges() {
                if target != pblk {
                    continue;
                }
                let Some(&arg) = args.get(pos) else {
                    return false;
                };
                if is_back {
                    let ap = self.peel(arg);
                    if ap == p {
                        continue;
                    }
                    // Upward non-wrapping step `p + k` (`AddUnchecked`, checked `AddWithOverflow`,
                    // or `Add(p, 1)` guarded by `p < rhs` at `pr`!).
                    let step_ok = match self.def_kind(ap) {
                        Some(OpKind::Binary {
                            op: BinaryOp::AddUnchecked,
                            l,
                            r,
                            ty,
                        }) if matches!(self.types.int_info(*ty), Some((false, _))) => {
                            (self.peel(*l) == p && self.const_unsigned(*r).is_some())
                                || (self.peel(*r) == p && self.const_unsigned(*l).is_some())
                        }
                        Some(OpKind::Field {
                            base,
                            variant: None,
                            field: 0,
                        }) => {
                            let bp = self.peel(*base);
                            matches!(
                                self.def_kind(bp),
                                Some(OpKind::Binary {
                                    op: BinaryOp::AddWithOverflow,
                                    l,
                                    r,
                                    ty,
                                }) if matches!(self.types.int_info(*ty), Some((false, _)))
                                    && ((self.peel(*l) == p && self.const_unsigned(*r).is_some())
                                        || (self.peel(*r) == p
                                            && self.const_unsigned(*l).is_some()))
                            ) && self.add_overflow_asserted_false(pr, None, bp)
                        }
                        Some(OpKind::Binary {
                            op: BinaryOp::Add,
                            l,
                            r,
                            ty,
                        }) if matches!(self.types.int_info(*ty), Some((false, _))) => {
                            let is_plus_one = (self.peel(*l) == p
                                && self.const_unsigned(*r) == Some(1))
                                || (self.peel(*r) == p && self.const_unsigned(*l) == Some(1));
                            // `p < any_uint` dominates `pr` => `p <= width_max - 1` => `p + 1` cannot wrap!
                            is_plus_one && self.any_dominating_lt_on(pr, p)
                        }
                        _ => false,
                    };
                    if !step_ok {
                        return false;
                    }
                } else {
                    saw_entry = true;
                    if !self.is_proven_nonzero_uint(pr, None, arg, env, depth + 1) {
                        return false;
                    }
                }
            }
        }
        saw_entry && (!has_backedge || saw_entry)
    }

    fn any_dominating_lt_on(&self, at_block: RBlockId, val: ValueId) -> bool {
        let vp = self.peel(val);
        let cmp_proves = |cond: ValueId, expected: bool| -> bool {
            let Some(OpKind::Binary { op, l, r, ty }) = self.def_kind(self.peel(cond)) else {
                return false;
            };
            if !matches!(self.types.int_info(*ty), Some((false, _))) {
                return false;
            }
            matches!(
                (*op, expected),
                (BinaryOp::Lt, true) | (BinaryOp::Ge, false) if self.peel(*l) == vp
            ) || matches!(
                (*op, expected),
                (BinaryOp::Gt, true) | (BinaryOp::Le, false) if self.peel(*r) == vp
            )
        };
        self.any_dominating_guard(at_block, None, &cmp_proves, &|_, _| false)
    }

    /// Checks whether a slice-like SSA value `val` (`&[T]`, `Box<[T]>`, `Rc<[T]>`, `Arc<[T]>`,
    /// `Vec<T>`) is proven to have `len >= 1` at `(at_block, at_op)`.
    #[expect(
        clippy::too_many_lines,
        reason = "recursive non-empty slice proof covering calls, NativeVec ops, and dominating guards"
    )]
    fn is_proven_nonempty_slice(
        &self,
        at_block: RBlockId,
        at_op: Option<usize>,
        val: ValueId,
        env: &NonEmptyProofEnv<'_>,
        depth: u8,
    ) -> bool {
        if depth > 10 {
            return false;
        }
        let p = self.peel(val);

        // 0. If any dominating `PtrMetadata(p)` / `VecLen(&p)` value is proven `>= 1` at `(at_block, at_op)`!
        for (bid, blk) in self.func.blocks.iter_enumerated() {
            if !self.doms.dominates(bid, at_block) {
                continue;
            }
            for (oi, op) in blk.all_ops().enumerate() {
                if bid == at_block && at_op.is_some_and(|lim| oi >= lim) {
                    break;
                }
                let Some(len_res) = op.result else {
                    continue;
                };
                let reads_p_len = match &op.kind {
                    OpKind::Unary {
                        op: UnaryOp::PtrMetadata,
                        v,
                        ..
                    } => self.peel(*v) == p,
                    OpKind::Call {
                        semantic: CallSemantic::Standard(StandardOperation::VecLen),
                        args,
                        ..
                    } if !args.is_empty() => {
                        let a0 = self.peel(args[0]);
                        a0 == p
                            || matches!(
                                self.def_kind(a0),
                                Some(OpKind::BorrowView { root: Root::Value(s), path, .. })
                                    if (path.is_empty() || matches!(path.as_slice(), [Proj::Deref]))
                                        && self.peel(*s) == p
                            )
                    }
                    _ => false,
                };
                if reads_p_len && self.guard_proves_nonzero(at_block, at_op, len_res) {
                    return true;
                }
            }
        }

        // 1. Field of an already-surviving non-empty ADT slice field (greatest fixpoint!).
        if let Some(key) = adt_slice_field_of_slice(
            self.func,
            self.types,
            Some(self.interns),
            &|v| self.def_kind(v),
            p,
        ) {
            if env.surviving.contains(&key) {
                return true;
            }
        }

        // 2. Entry parameter of a closed internal function whose every caller passes non-empty.
        if let Some(pi) = self.param_idx[p] {
            if env.closed_nonempty_params.contains(&(self.func.item, pi)) {
                return true;
            }
        }

        match self.def_kind(p) {
            Some(OpKind::Const(tree)) => const_tree_is_nonempty_slice(tree),
            Some(OpKind::Cast {
                kind: CastKind::PointerCoercion,
                from,
                ..
            }) => {
                // `&[T; N]` -> `&[T]` unsize coercion where `N >= 1`.
                let pt = value::pointee_of(self.types, self.types.peeled(*from));
                pt.is_some_and(|p_ty| {
                    matches!(
                        self.types.get(self.types.peeled(p_ty)).map(|d| &d.kind),
                        Some(TypeKind::Array { length, .. }) if *length >= 1
                    )
                })
            }
            Some(OpKind::Cast {
                kind: CastKind::Subtype | CastKind::PtrToPtr,
                v: s,
                ..
            }) => self.is_proven_nonempty_slice(at_block, at_op, *s, env, depth + 1),
            Some(OpKind::Cast {
                kind: CastKind::Transmute,
                v: s,
                from,
                to,
            }) if is_same_pointee_ptr_transmute(self.types, *from, *to) => {
                self.is_proven_nonempty_slice(at_block, at_op, *s, env, depth + 1)
            }
            Some(OpKind::Field {
                base,
                variant: None,
                field,
            }) if is_transparent_slice_ptr_field(
                self.types,
                self.func.values[*base].ty,
                *field,
            ) =>
            {
                self.is_proven_nonempty_slice(at_block, at_op, *base, env, depth + 1)
            }
            Some(OpKind::Deref(ptr)) => {
                self.is_proven_nonempty_slice(at_block, at_op, *ptr, env, depth + 1)
            }
            Some(OpKind::BorrowView { root, path, .. }) => match path.as_slice() {
                [] | [Proj::Deref] | [Proj::Deref, Proj::Deref] => match *root {
                    Root::Value(s) => {
                        self.is_proven_nonempty_slice(at_block, at_op, s, env, depth + 1)
                    }
                    Root::Cell(_) => false,
                },
                [Proj::Deref, Proj::Subslice {
                    from,
                    to,
                    from_end: false,
                }] => *to > *from,
                _ => false,
            },
            Some(OpKind::SliceView { len, .. }) => {
                self.is_proven_nonzero_uint(at_block, at_op, *len, env, depth + 1)
            }
            Some(OpKind::Intrinsic { name, args, .. })
                if args.len() == 2 && self.interns.str(*name) == Some("aggregate_raw_ptr") =>
            {
                self.is_proven_nonzero_uint(at_block, at_op, args[1], env, depth + 1)
            }
            Some(OpKind::NativeRc(rc)) => native_rc_preserves_slice_source(&rc.action)
                .is_some_and(|s| self.is_proven_nonempty_slice(at_block, at_op, s, env, depth + 1)),
            Some(OpKind::NativeVec(nv)) => match nv.action {
                NativeVecAction::SliceToVec { slice: s }
                | NativeVecAction::IntoBoxedSlice { vec: s }
                | NativeVecAction::Clone { vec: s }
                | NativeVecAction::AsSlice { vec: s } => {
                    self.is_proven_nonempty_slice(at_block, at_op, s, env, depth + 1)
                }
                NativeVecAction::FromElemZeroed { len } | NativeVecAction::FromElem { len, .. } => {
                    self.is_proven_nonzero_uint(at_block, at_op, len, env, depth + 1)
                }
                NativeVecAction::New | NativeVecAction::WithCapacity { .. } => {
                    self.ssa_vec_is_proven_nonempty(p, at_block, at_op, env, depth + 1)
                }
                _ => false,
            },
            Some(OpKind::SoaVec(soa)) => match soa.action {
                SoaVecAction::IntoBoxedSlice { vec: s } | SoaVecAction::AsSlice { vec: s } => {
                    self.is_proven_nonempty_slice(at_block, at_op, s, env, depth + 1)
                }
                SoaVecAction::FromElemZeroed { len } => {
                    self.is_proven_nonzero_uint(at_block, at_op, len, env, depth + 1)
                }
                SoaVecAction::FromArray { array } => matches!(
                    self.types
                        .get(self.types.peeled(self.func.values[array].ty))
                        .map(|d| &d.kind),
                    Some(TypeKind::Array { length, .. }) if *length > 0
                ),
                SoaVecAction::New | SoaVecAction::WithCapacity { .. } => {
                    self.ssa_vec_is_proven_nonempty(p, at_block, at_op, env, depth + 1)
                }
                _ => false,
            },
            Some(OpKind::Call {
                callee,
                semantic,
                args,
                ..
            }) => match semantic {
                CallSemantic::RawParts
                    if args.len() == 2
                        && matches!(
                            callee,
                            RCallee::Runtime { member, sysroot: true }
                                if self.interns.str(*member) == Some("slice_from_parts")
                        ) =>
                {
                    self.is_proven_nonzero_uint(at_block, at_op, args[1], env, depth + 1)
                }
                CallSemantic::Standard(
                    StandardOperation::SliceToVec
                    | StandardOperation::NativeVecIntoBoxedSlice
                    | StandardOperation::VecClone
                    | StandardOperation::RcFromSliceCopy
                    | StandardOperation::RcFromVec
                    | StandardOperation::RcFromBox
                    | StandardOperation::VecAsSlice
                    | StandardOperation::NativeVecAsSlice
                    | StandardOperation::RcDeref
                    | StandardOperation::NativeRcDeref,
                ) if !args.is_empty() => {
                    self.is_proven_nonempty_slice(at_block, at_op, args[0], env, depth + 1)
                }
                CallSemantic::Standard(StandardOperation::NativeVecFromElemZeroed)
                    if !args.is_empty() =>
                {
                    self.is_proven_nonzero_uint(at_block, at_op, args[0], env, depth + 1)
                }
                CallSemantic::Standard(StandardOperation::VecFromElem) if args.len() >= 2 => {
                    self.is_proven_nonzero_uint(at_block, at_op, args[1], env, depth + 1)
                }
                CallSemantic::Standard(
                    StandardOperation::VecNew
                    | StandardOperation::VecWithCapacity
                    | StandardOperation::NativeVecNew
                    | StandardOperation::NativeVecWithCapacity,
                ) => self.ssa_vec_is_proven_nonempty(p, at_block, at_op, env, depth + 1),
                _ => {
                    let RCallee::Direct { item, .. } = callee else {
                        return false;
                    };
                    if let Some(&pi) = env.preserves_len.get(item) {
                        if let Some(&arg) = args.get(pi) {
                            return self.is_proven_nonempty_slice(
                                at_block,
                                at_op,
                                arg,
                                env,
                                depth + 1,
                            );
                        }
                    }
                    if let Some(rvl) = env.ret_vec_len.get(item) {
                        return match rvl {
                            ReturnVecLen::Const(c) => *c >= 1,
                            ReturnVecLen::OneShlParam { .. } => true,
                            ReturnVecLen::Param(pi) => args.get(*pi).is_some_and(|&a| {
                                self.is_proven_nonzero_uint(at_block, at_op, a, env, depth + 1)
                            }),
                            ReturnVecLen::ParamSliceLen(pi) => args.get(*pi).is_some_and(|&a| {
                                self.is_proven_nonempty_slice(at_block, at_op, a, env, depth + 1)
                            }),
                            ReturnVecLen::CondBoolParam { .. } => false,
                        };
                    }
                    false
                }
            },
            Some(OpKind::CellLoad(c)) => {
                // Single-store local cell initialized with a proven non-empty slice/Box/Vec and
                // never mutated to a potentially empty value.
                self.cell_is_proven_nonempty(*c, at_block, at_op, env, depth + 1)
            }
            None => {
                // Acyclic merge block param: every incoming edge passes a non-empty slice.
                for (bid, blk) in self.func.blocks.iter_enumerated() {
                    if bid.0 == 0 {
                        continue;
                    }
                    if let Some(pos) = blk.params.iter().position(|&v| v == p) {
                        if !self.doms.dominates(bid, at_block)
                            || self.preds[bid].is_empty()
                            || self.preds[bid]
                                .iter()
                                .any(|&pr| self.doms.dominates(bid, pr))
                        {
                            return false;
                        }
                        for &pr in &self.preds[bid] {
                            for (target, args) in self.func.blocks[pr].term.edges() {
                                if target == bid {
                                    let Some(&arg) = args.get(pos) else {
                                        return false;
                                    };
                                    if !self.is_proven_nonempty_slice(pr, None, arg, env, depth + 1)
                                    {
                                        return false;
                                    }
                                }
                            }
                        }
                        return true;
                    }
                }
                false
            }
            _ => false,
        }
    }

    /// Audits all mutable borrows of a local `Vec` (either `Cell`-backed or SSA-value-backed).
    /// Returns `None` if any mutable borrow escapes or performs a non-monotone / unknown mutation;
    /// otherwise returns `Some(saw_dominating_nonempty)` indicating whether a strictly dominating
    /// `VecPush`/`NativeVecPush` or `VecExtendFromSlice`/`VecExtendFromVec` with proven non-empty
    /// source ran before `(at_block, at_op)`.
    fn audit_monotone_local_vec_borrows(
        &self,
        mut mut_borrows: BTreeSet<ValueId>,
        at_block: RBlockId,
        at_op: Option<usize>,
        env: &NonEmptyProofEnv<'_>,
        depth: u8,
    ) -> Option<bool> {
        let mut saw_dominating_nonempty = false;
        loop {
            let before = mut_borrows.len();
            for blk in &self.func.blocks {
                for op in blk.all_ops() {
                    if let Some(res) = op.result {
                        match &op.kind {
                            OpKind::Copy(s) | OpKind::Move(s) if mut_borrows.contains(s) => {
                                mut_borrows.insert(res);
                            }
                            OpKind::BorrowView {
                                root: Root::Value(s),
                                path,
                                ..
                            } if mut_borrows.contains(s)
                                && (path.is_empty()
                                    || matches!(path.as_slice(), [Proj::Deref])) =>
                            {
                                mut_borrows.insert(res);
                            }
                            _ => {}
                        }
                    }
                }
            }
            if mut_borrows.len() == before {
                break;
            }
        }
        for (bid, blk) in self.func.blocks.iter_enumerated() {
            for (oi, op) in blk.all_ops().enumerate() {
                if op.result.is_some_and(|r| mut_borrows.contains(&r)) {
                    continue;
                }
                if !op_uses_any_local(&op.kind, |u| mut_borrows.contains(&u)) {
                    continue;
                }
                let strictly_before = (bid != at_block && self.doms.dominates(bid, at_block))
                    || (bid == at_block && at_op.is_none_or(|lim| oi < lim));
                match &op.kind {
                    OpKind::Call {
                        semantic:
                            CallSemantic::Standard(
                                StandardOperation::VecPush | StandardOperation::NativeVecPush,
                            ),
                        args,
                        ..
                    } if args.first().is_some_and(|a| mut_borrows.contains(a))
                        && !args[1..].iter().any(|a| mut_borrows.contains(a)) =>
                    {
                        if strictly_before {
                            saw_dominating_nonempty = true;
                        }
                    }
                    OpKind::Call {
                        semantic:
                            CallSemantic::Standard(
                                StandardOperation::VecExtendFromSlice
                                | StandardOperation::VecExtendFromVec,
                            ),
                        args,
                        ..
                    } if args.len() >= 2
                        && mut_borrows.contains(&args[0])
                        && !args[1..].iter().any(|a| mut_borrows.contains(a)) =>
                    {
                        if strictly_before
                            && !saw_dominating_nonempty
                            && self.is_proven_nonempty_slice(bid, Some(oi), args[1], env, depth + 1)
                        {
                            saw_dominating_nonempty = true;
                        }
                    }
                    OpKind::Call {
                        semantic:
                            CallSemantic::Standard(
                                StandardOperation::VecLen
                                | StandardOperation::VecIsEmpty
                                | StandardOperation::VecReserve
                                | StandardOperation::NativeVecReserve
                                | StandardOperation::VecReserveExact
                                | StandardOperation::NativeVecReserveExact
                                | StandardOperation::VecAsSlice
                                | StandardOperation::NativeVecAsSlice
                                | StandardOperation::VecDrop,
                            ),
                        args,
                        ..
                    } if args.first().is_some_and(|a| mut_borrows.contains(a)) => {}
                    OpKind::SoaVec(soa) => match soa.action {
                        SoaVecAction::Push { vec, elem }
                            if mut_borrows.contains(&vec) && !mut_borrows.contains(&elem) =>
                        {
                            if strictly_before {
                                saw_dominating_nonempty = true;
                            }
                        }
                        SoaVecAction::Reserve { vec, .. }
                        | SoaVecAction::ReserveExact { vec, .. }
                        | SoaVecAction::AsSlice { vec }
                            if mut_borrows.contains(&vec) => {}
                        _ => return None,
                    },
                    OpKind::Drop {
                        glue: DropGlue::None,
                        ..
                    } => {}
                    _ => return None,
                }
            }
            let mut term_uses = false;
            blk.term.for_each_use(|u| {
                if mut_borrows.contains(&u) {
                    term_uses = true;
                }
            });
            if term_uses {
                return None;
            }
        }
        Some(saw_dominating_nonempty)
    }

    fn ssa_vec_is_proven_nonempty(
        &self,
        vec_val: ValueId,
        at_block: RBlockId,
        at_op: Option<usize>,
        env: &NonEmptyProofEnv<'_>,
        depth: u8,
    ) -> bool {
        let Some((db, _)) = self.defs.get(vec_val).copied().flatten() else {
            return false;
        };
        if !self.doms.dominates(db, at_block) {
            return false;
        }
        let mut mut_borrows: BTreeSet<ValueId> = BTreeSet::new();
        for blk in &self.func.blocks {
            for op in blk.all_ops() {
                match &op.kind {
                    OpKind::BorrowView {
                        root: Root::Value(s),
                        path,
                        mutable: true,
                    } if self.peel(*s) == vec_val => {
                        if !path.is_empty() {
                            return false;
                        }
                        if let Some(res) = op.result {
                            mut_borrows.insert(res);
                        } else {
                            return false;
                        }
                    }
                    OpKind::RawView {
                        root: Root::Value(s),
                        mutable: true,
                        ..
                    } if self.peel(*s) == vec_val => return false,
                    _ => {}
                }
            }
        }
        if mut_borrows.is_empty() {
            return false;
        }
        self.audit_monotone_local_vec_borrows(mut_borrows, at_block, at_op, env, depth)
            == Some(true)
    }

    fn cell_is_proven_nonempty(
        &self,
        cell: CellId,
        at_block: RBlockId,
        at_op: Option<usize>,
        env: &NonEmptyProofEnv<'_>,
        depth: u8,
    ) -> bool {
        let mut store_site: Option<(RBlockId, usize, ValueId)> = None;
        let mut mut_borrows: BTreeSet<ValueId> = BTreeSet::new();
        for (bid, blk) in self.func.blocks.iter_enumerated() {
            for (oi, op) in blk.all_ops().enumerate() {
                match &op.kind {
                    OpKind::CellStore { cell: c, v } if *c == cell => {
                        if store_site.is_some() {
                            return false;
                        }
                        store_site = Some((bid, oi, *v));
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        path,
                        mutable: true,
                    } if *c == cell => {
                        if !path.is_empty() {
                            return false;
                        }
                        if let Some(res) = op.result {
                            mut_borrows.insert(res);
                        } else {
                            return false;
                        }
                    }
                    OpKind::RawView {
                        root: Root::Cell(c),
                        mutable: true,
                        ..
                    } if *c == cell => return false,
                    _ => {}
                }
            }
        }
        let Some((sb, soi, sv)) = store_site else {
            return false;
        };
        if !self.doms.dominates(sb, at_block) {
            return false;
        }
        if !mut_borrows.is_empty() {
            match self.audit_monotone_local_vec_borrows(mut_borrows, at_block, at_op, env, depth) {
                None => return false,
                Some(true) => return true,
                Some(false) => {}
            }
        }
        self.is_proven_nonempty_slice(sb, Some(soi), sv, env, depth)
    }
}

fn op_uses_any_local(kind: &OpKind, mut pred: impl FnMut(ValueId) -> bool) -> bool {
    let mut hit = false;
    kind.for_each_use(|v| {
        if !hit && pred(v) {
            hit = true;
        }
    });
    hit
}

fn const_tree_is_nonempty_slice(mut tree: &ConstTree) -> bool {
    for _ in 0..8 {
        match tree {
            ConstTree::Reference(inner) => tree = inner.as_ref(),
            ConstTree::Slice(items) | ConstTree::Aggregate(items) => return !items.is_empty(),
            ConstTree::StaticSlice { length, .. } => return *length >= 1,
            ConstTree::ConstSlot { elements, .. } => return !elements.is_empty(),
            _ => return false,
        }
    }
    false
}

/// Audits `ConstTree` values of type `adt_ty`, disqualifying any `(adt_def, variant, field)`
/// whose constant slice-like field is not provably non-empty.
fn audit_const_adt_tree(
    table: &TypeTable,
    ty: TypeId,
    tree: &ConstTree,
    disqualified_fields: &mut BTreeSet<(DefinitionId, u32, u32)>,
) {
    let peeled = table.peeled(ty);
    let Some(desc) = table.get(peeled) else {
        return;
    };
    match (&desc.kind, tree) {
        (
            TypeKind::Adt {
                def,
                kind: AdtKind::Struct { fields, .. },
                ..
            },
            ConstTree::Aggregate(items),
        ) => {
            for (fi, (fdesc, item)) in fields.iter().zip(items.iter()).enumerate() {
                if classify_slice_like_field_ty(table, fdesc.ty).is_some()
                    && !const_tree_is_nonempty_slice(item)
                {
                    disqualified_fields.insert((*def, 0, fi as u32));
                }
                audit_const_adt_tree(table, fdesc.ty, item, disqualified_fields);
            }
        }
        (
            TypeKind::Adt {
                def,
                kind: AdtKind::Enum { variants, .. },
                ..
            },
            ConstTree::Variant {
                variant,
                fields: items,
            },
        ) => {
            if let Some(vdesc) = variants.get(*variant) {
                for (fi, (fdesc, item)) in vdesc.fields.iter().zip(items.iter()).enumerate() {
                    if classify_slice_like_field_ty(table, fdesc.ty).is_some()
                        && !const_tree_is_nonempty_slice(item)
                    {
                        disqualified_fields.insert((*def, variant.0, fi as u32));
                    }
                    audit_const_adt_tree(table, fdesc.ty, item, disqualified_fields);
                }
            }
        }
        (TypeKind::Reference { pointee, .. }, ConstTree::Reference(inner)) => {
            audit_const_adt_tree(table, *pointee, inner, disqualified_fields);
        }
        (TypeKind::Tuple(elems), ConstTree::Aggregate(items)) => {
            for (&et, item) in elems.iter().zip(items.iter()) {
                audit_const_adt_tree(table, et, item, disqualified_fields);
            }
        }
        (
            TypeKind::Array { element, .. } | TypeKind::Slice(element),
            ConstTree::Aggregate(items) | ConstTree::Slice(items),
        ) => {
            for item in items {
                audit_const_adt_tree(table, *element, item, disqualified_fields);
            }
        }
        _ => {}
    }
}

/// Whole-program closed-world analysis populating [`ProgramBoundsFacts::nonempty_adt_slice_fields`].
///
/// Proves `(adt_def, variant_idx, field_idx)` has `len >= 1` ONLY when:
/// 1. `adt_def` is closed-world (not poisoned by statics/declined functions, not exported across
///    the JS boundary, not a union, and never touched by `Transmute`, non-readonly intrinsics,
///    `Host`/`Foreign` calls, or mutable `RawView`).
/// 2. Every mutable borrow `&mut field` of `(adt_def, variant_idx, field_idx)` stays strictly local
///    (never escaping to a call, cell, aggregate, return, throw, or raw pointer) and every write
///    (`Aggregate`, `SetField`, or `StoreThrough`) passes a value proven `len >= 1`.
#[expect(
    clippy::too_many_lines,
    reason = "closed-world whole-program discovery, borrow audit, and monotone greatest fixpoint for non-empty ADT slice fields"
)]
pub(super) fn analyze_nonempty_adt_slice_fields(
    program: &LiveProgram<'_>,
    facts: &mut ProgramBoundsFacts,
) {
    if program.poisoned_defs.is_all() || program.live_items.is_empty() {
        return;
    }

    let preserves_len = compute_preserves_param_slice_len(program);

    // Step 1: Collect globally disqualified ADTs (poisoned, exported, union, unsafe/host/foreign).
    let mut disqualified_adts: BTreeSet<DefinitionId> = BTreeSet::new();
    for &(_, item, func, interns) in &program.live_items {
        let types = &interns.types;
        if item.linkage.is_exported()
            || matches!(
                item.jir.semantic(),
                Some(
                    BodySemantic::JsExport
                        | BodySemantic::JsExportUnchecked
                        | BodySemantic::JsExportOut
                        | BodySemantic::JsMarshalFromJs
                        | BodySemantic::JsMarshalToJs
                        | BodySemantic::JsCodecFromJs
                        | BodySemantic::JsCodecToJs
                )
            )
        {
            for &arg_ty in &func.sig.arguments {
                collect_adt_defs_in_ty(types, arg_ty, &mut disqualified_adts);
            }
            collect_adt_defs_in_ty(types, func.sig.result, &mut disqualified_adts);
        }
        if !program.is_user_item(func.item) {
            continue;
        }
        for b in &func.blocks {
            for op in b.all_ops() {
                match &op.kind {
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        from,
                        to,
                        ..
                    } => {
                        if !is_same_pointee_ptr_transmute(types, *from, *to) {
                            collect_adt_defs_in_ty(types, *from, &mut disqualified_adts);
                            collect_adt_defs_in_ty(types, *to, &mut disqualified_adts);
                        }
                    }
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        from,
                        to,
                        ..
                    } => {
                        let benign_ptr_cast = match (
                            raw_or_ref_pointee(types, *from),
                            raw_or_ref_pointee(types, *to),
                        ) {
                            (Some((fp, fmut, fref)), Some((tp, tmut, _))) => {
                                let upgrades_shared_ref = fref && !fmut && tmut;
                                let same_or_slice_elem = fp == tp
                                    || matches!(
                                        types.get(types.peeled(fp)).map(|d| &d.kind),
                                        Some(TypeKind::Slice(e)) if *e == tp
                                    );
                                same_or_slice_elem && !upgrades_shared_ref
                            }
                            _ => false,
                        };
                        if !benign_ptr_cast {
                            collect_adt_defs_in_ty(types, *from, &mut disqualified_adts);
                            collect_adt_defs_in_ty(types, *to, &mut disqualified_adts);
                        }
                    }
                    OpKind::Intrinsic { name, args, .. } => {
                        if !interns.str(*name).is_some_and(is_readonly_intrinsic) {
                            for &a in args {
                                collect_adt_defs_in_ty(
                                    types,
                                    func.values[a].ty,
                                    &mut disqualified_adts,
                                );
                            }
                            if let Some(r) = op.result {
                                collect_adt_defs_in_ty(
                                    types,
                                    func.values[r].ty,
                                    &mut disqualified_adts,
                                );
                            }
                        }
                    }
                    OpKind::Host { args, .. } => {
                        for &a in args {
                            collect_adt_defs_in_ty(
                                types,
                                func.values[a].ty,
                                &mut disqualified_adts,
                            );
                        }
                        if let Some(r) = op.result {
                            collect_adt_defs_in_ty(
                                types,
                                func.values[r].ty,
                                &mut disqualified_adts,
                            );
                        }
                    }
                    OpKind::Call {
                        callee: RCallee::Foreign { .. },
                        args,
                        ..
                    } => {
                        for &a in args {
                            collect_adt_defs_in_ty(
                                types,
                                func.values[a].ty,
                                &mut disqualified_adts,
                            );
                        }
                        if let Some(r) = op.result {
                            collect_adt_defs_in_ty(
                                types,
                                func.values[r].ty,
                                &mut disqualified_adts,
                            );
                        }
                    }
                    OpKind::RawView {
                        root,
                        path,
                        mutable: true,
                    } => {
                        let rty = match *root {
                            Root::Value(v) => func.values[v].ty,
                            Root::Cell(c) => func.cells[c].ty,
                        };
                        // Allow shallow mutable raw-pointer conversion of `&mut [T]`/`&mut T`
                        // (`path` is `[]` or `[Proj::Deref]`, as in `slice::IterMut`), provided it
                        // does not target a slice-like field directly; any field projection (e.g.
                        // `&raw mut entry.label` or `UnsafeCell::get`) or direct raw pointer to a
                        // slice-like field disqualifies all reachable ADTs.
                        let target_ty = if matches!(path.as_slice(), [Proj::Deref]) {
                            deref_pointee_ty(types, rty)
                        } else if path.is_empty() {
                            Some(rty)
                        } else {
                            None
                        };
                        let benign_shallow = target_ty
                            .is_some_and(|tt| classify_slice_like_field_ty(types, tt).is_none())
                            && (path.is_empty() || matches!(path.as_slice(), [Proj::Deref]));
                        if !benign_shallow {
                            collect_adt_defs_in_ty(types, rty, &mut disqualified_adts);
                            if let Some(r) = op.result {
                                collect_adt_defs_in_ty(
                                    types,
                                    func.values[r].ty,
                                    &mut disqualified_adts,
                                );
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // Step 2: Discover candidate `(adt_def, variant, field)` entries, collect all write sites,
    // and audit local mutable field borrows, `SetField`, `SetDiscriminant`, and `Const`.
    let mut candidates: BTreeSet<AdtFieldKey> = BTreeSet::new();
    let mut disqualified_fields: BTreeSet<AdtFieldKey> = BTreeSet::new();
    let mut write_sites: BTreeMap<AdtFieldKey, Vec<FieldWriteSite>> = BTreeMap::new();

    for (fi, &(_, _, func, interns)) in program.live_items.iter().enumerate() {
        if !program.is_user_item(func.item) {
            continue;
        }
        let types = &interns.types;
        // Map tracked local mutable field borrows `ValueId -> (adt_def, variant, field)`.
        let mut field_mut_borrows: BTreeMap<ValueId, (DefinitionId, u32, u32)> = BTreeMap::new();

        for (bid, b) in func.blocks.iter_enumerated() {
            for (oi, op) in b.all_ops().enumerate() {
                match &op.kind {
                    OpKind::Aggregate {
                        ty,
                        variant,
                        active_field: None,
                        fields: agg_fields,
                    } => {
                        let peeled = types.peeled(*ty);
                        let Some(TypeKind::Adt { def, kind, .. }) =
                            types.get(peeled).map(|d| &d.kind)
                        else {
                            continue;
                        };
                        if program.poisoned_defs.contains(def) || disqualified_adts.contains(def) {
                            continue;
                        }
                        let field_descs = match kind {
                            AdtKind::Struct { fields, .. } => Some(fields.as_slice()),
                            AdtKind::Enum { variants, .. } => variants
                                .get(VariantIdx(*variant))
                                .map(|v| v.fields.as_slice()),
                            AdtKind::Union { .. } | AdtKind::Opaque => None,
                        };
                        let Some(field_descs) = field_descs else {
                            continue;
                        };
                        for (idx, (fdesc, &fval)) in
                            field_descs.iter().zip(agg_fields.iter()).enumerate()
                        {
                            if classify_slice_like_field_ty(types, fdesc.ty).is_some() {
                                let key = (*def, *variant, idx as u32);
                                candidates.insert(key);
                                write_sites
                                    .entry(key)
                                    .or_default()
                                    .push((fi, bid, oi, fval));
                            }
                        }
                    }
                    OpKind::Aggregate {
                        ty,
                        active_field: Some(_),
                        ..
                    } => {
                        if let Some(def) = adt_def_of(types, *ty) {
                            disqualified_adts.insert(def);
                        }
                    }
                    OpKind::SetField {
                        base,
                        variant,
                        field,
                        v,
                    } => {
                        let bty = types.peeled(func.values[*base].ty);
                        if let Some(TypeKind::Adt { def, kind, .. }) =
                            types.get(bty).map(|d| &d.kind)
                        {
                            let v_idx = variant.unwrap_or(0);
                            let fty = match kind {
                                AdtKind::Struct { fields, .. } => {
                                    fields.get(FieldIdx(*field)).map(|f| f.ty)
                                }
                                AdtKind::Enum { variants, .. } => variants
                                    .get(VariantIdx(v_idx))
                                    .and_then(|vd| vd.fields.get(FieldIdx(*field)))
                                    .map(|f| f.ty),
                                AdtKind::Union { .. } | AdtKind::Opaque => None,
                            };
                            if fty
                                .is_some_and(|ft| classify_slice_like_field_ty(types, ft).is_some())
                            {
                                let key = (*def, v_idx, *field);
                                write_sites.entry(key).or_default().push((fi, bid, oi, *v));
                            }
                        }
                    }
                    OpKind::SetDiscriminant { base, variant } => {
                        let bty = types.peeled(func.values[*base].ty);
                        if let Some(TypeKind::Adt {
                            def,
                            kind: AdtKind::Enum { variants, .. },
                            ..
                        }) = types.get(bty).map(|d| &d.kind)
                        {
                            if let Some(vd) = variants.get(VariantIdx(*variant)) {
                                for f_idx in 0..vd.fields.len() {
                                    disqualified_fields.insert((*def, *variant, f_idx as u32));
                                }
                            }
                        }
                    }
                    OpKind::Const(tree) => {
                        if let Some(res) = op.result {
                            audit_const_adt_tree(
                                types,
                                func.values[res].ty,
                                tree,
                                &mut disqualified_fields,
                            );
                        }
                    }
                    OpKind::BorrowView {
                        root,
                        path,
                        mutable: true,
                    } => {
                        let root_ty = match *root {
                            Root::Value(v) => func.values[v].ty,
                            Root::Cell(c) => func.cells[c].ty,
                        };
                        if let Some(key) = adt_slice_field_of_proj(types, root_ty, path) {
                            if let Some(res) = op.result {
                                field_mut_borrows.insert(res, key);
                            } else {
                                disqualified_fields.insert(key);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        // Propagate local `&mut field` borrows through `Copy`/`Move`/reborrows and audit every use.
        if !field_mut_borrows.is_empty() {
            loop {
                let before = field_mut_borrows.len();
                for b in &func.blocks {
                    for op in b.all_ops() {
                        let Some(res) = op.result else { continue };
                        if field_mut_borrows.contains_key(&res) {
                            continue;
                        }
                        match &op.kind {
                            OpKind::Copy(s) | OpKind::Move(s) => {
                                if let Some(&key) = field_mut_borrows.get(s) {
                                    field_mut_borrows.insert(res, key);
                                }
                            }
                            OpKind::BorrowView {
                                root: Root::Value(s),
                                path,
                                ..
                            } if path.is_empty() || matches!(path.as_slice(), [Proj::Deref]) => {
                                if let Some(&key) = field_mut_borrows.get(s) {
                                    field_mut_borrows.insert(res, key);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                if field_mut_borrows.len() == before {
                    break;
                }
            }
            for (bid, b) in func.blocks.iter_enumerated() {
                for (oi, op) in b.all_ops().enumerate() {
                    if op
                        .result
                        .is_some_and(|r| field_mut_borrows.contains_key(&r))
                    {
                        continue;
                    }
                    let mut touched: Vec<(ValueId, (DefinitionId, u32, u32))> = Vec::new();
                    op.kind.for_each_use(|u| {
                        if let Some(&key) = field_mut_borrows.get(&u) {
                            touched.push((u, key));
                        }
                    });
                    if touched.is_empty() {
                        continue;
                    }
                    for (u, key) in touched {
                        let safe = match &op.kind {
                            OpKind::Deref(p) if *p == u => true,
                            OpKind::Unary {
                                op: UnaryOp::PtrMetadata,
                                v,
                                ..
                            } if *v == u => true,
                            OpKind::BorrowView {
                                root: Root::Value(s),
                                mutable: false,
                                ..
                            } if *s == u => true,
                            OpKind::Drop {
                                glue: DropGlue::None,
                                ..
                            } => true,
                            OpKind::StoreThrough { ptr, v } if *ptr == u && *v != u => {
                                write_sites.entry(key).or_default().push((fi, bid, oi, *v));
                                true
                            }
                            OpKind::Call {
                                semantic:
                                    CallSemantic::Standard(
                                        StandardOperation::VecLen
                                        | StandardOperation::VecIsEmpty
                                        | StandardOperation::VecAsSlice
                                        | StandardOperation::NativeVecAsSlice
                                        | StandardOperation::RcDeref
                                        | StandardOperation::NativeRcDeref
                                        | StandardOperation::VecPush
                                        | StandardOperation::NativeVecPush
                                        | StandardOperation::VecReserve
                                        | StandardOperation::NativeVecReserve
                                        | StandardOperation::VecReserveExact
                                        | StandardOperation::NativeVecReserveExact,
                                    ),
                                args,
                                ..
                            } if args.first() == Some(&u) && !args[1..].contains(&u) => true,
                            OpKind::NativeRc(rc) if matches!(rc.action, NativeRcAction::Deref { recv } if recv == u) => {
                                true
                            }
                            OpKind::NativeVec(nv) => {
                                let mut buf = [ValueId(0); 3];
                                let args = nv.action.args_buf(&mut buf);
                                args.first() == Some(&u)
                                    && !args[1..].contains(&u)
                                    && matches!(
                                        nv.action,
                                        NativeVecAction::Len { .. }
                                            | NativeVecAction::IsEmpty { .. }
                                            | NativeVecAction::AsSlice { .. }
                                            | NativeVecAction::Push { .. }
                                            | NativeVecAction::Reserve { .. }
                                            | NativeVecAction::ReserveExact { .. }
                                    )
                            }
                            OpKind::SoaVec(soa) => {
                                let mut buf = [ValueId(0); 3];
                                let args = soa.action.args_buf(&mut buf);
                                args.first() == Some(&u)
                                    && !args[1..].contains(&u)
                                    && matches!(
                                        soa.action,
                                        SoaVecAction::AsSlice { .. }
                                            | SoaVecAction::Push { .. }
                                            | SoaVecAction::Reserve { .. }
                                            | SoaVecAction::ReserveExact { .. }
                                    )
                            }
                            _ => false,
                        };
                        if !safe {
                            disqualified_fields.insert(key);
                        }
                    }
                }
                b.term.for_each_use(|u| {
                    if let Some(&key) = field_mut_borrows.get(&u) {
                        disqualified_fields.insert(key);
                    }
                });
            }
        }
    }

    let mut surviving: BTreeSet<(DefinitionId, u32, u32)> = candidates
        .into_iter()
        .filter(|key| {
            !program.poisoned_defs.contains(&key.0)
                && !disqualified_adts.contains(&key.0)
                && !disqualified_fields.contains(key)
        })
        .collect();
    if surviving.is_empty() {
        return;
    }

    // Precompute per-function analysis contexts ONLY for functions referenced by write sites or
    // direct calls to closed internal helpers that construct candidate ADTs.
    let mut relevant_funcs: BTreeSet<usize> = BTreeSet::new();
    let mut closed_callees_used: BTreeSet<ItemId> = BTreeSet::new();
    for key in &surviving {
        if let Some(sites) = write_sites.get(key) {
            for &(fi, _, _, _) in sites {
                relevant_funcs.insert(fi);
                let item = program.live_items[fi].2.item;
                if program.is_closed_internal(item) {
                    closed_callees_used.insert(item);
                }
            }
        }
    }
    // Collect call sites targeting `closed_callees_used`.
    let mut closed_call_sites: BTreeMap<ItemId, Vec<ClosedCallSite>> = BTreeMap::new();
    if !closed_callees_used.is_empty() {
        for (fi, &(_, _, func, _)) in program.live_items.iter().enumerate() {
            if program.drop_glue_items.contains(&func.item) {
                continue;
            }
            for (bid, b) in func.blocks.iter_enumerated() {
                for (oi, op) in b.all_ops().enumerate() {
                    if let OpKind::Call {
                        callee: RCallee::Direct { item, .. },
                        args,
                        ..
                    } = &op.kind
                    {
                        if closed_callees_used.contains(item) {
                            relevant_funcs.insert(fi);
                            closed_call_sites.entry(*item).or_default().push((
                                fi,
                                bid,
                                oi,
                                args.clone(),
                            ));
                        }
                    }
                }
            }
        }
    }

    let func_cxs: BTreeMap<usize, NonEmptyFuncCx<'_>> = relevant_funcs
        .into_iter()
        .map(|fi| {
            let (_, _, func, interns) = program.live_items[fi];
            (fi, NonEmptyFuncCx::new(func, interns))
        })
        .collect();

    // Step 3: Greatest fixpoint over `surviving` fields (and closed-internal non-empty params).
    loop {
        let mut closed_nonempty_params: BTreeSet<(ItemId, usize)> = BTreeSet::new();
        for (&callee_item, calls) in &closed_call_sites {
            let Some(&callee_fi) = program.by_item_id.get(&callee_item) else {
                continue;
            };
            let (_, _, callee_func, callee_interns) = program.live_items[callee_fi];
            for (pi, &pval) in callee_func.params().iter().enumerate() {
                if classify_slice_like_field_ty(&callee_interns.types, callee_func.values[pval].ty)
                    .is_none()
                {
                    continue;
                }
                let empty_params = BTreeSet::new();
                let caller_env = NonEmptyProofEnv {
                    surviving: &surviving,
                    preserves_len: &preserves_len,
                    ret_vec_len: &facts.return_vec_len,
                    closed_nonempty_params: &empty_params,
                };
                let all_nonempty = !calls.is_empty()
                    && calls.iter().all(|(caller_fi, bid, oi, args)| {
                        args.get(pi).is_some_and(|&arg| {
                            func_cxs.get(caller_fi).is_some_and(|cx| {
                                cx.is_proven_nonempty_slice(*bid, Some(*oi), arg, &caller_env, 0)
                            })
                        })
                    });
                if all_nonempty {
                    closed_nonempty_params.insert((callee_item, pi));
                }
            }
        }

        let before = surviving.len();
        let prev_surviving = surviving.clone();
        let proof_env = NonEmptyProofEnv {
            surviving: &prev_surviving,
            preserves_len: &preserves_len,
            ret_vec_len: &facts.return_vec_len,
            closed_nonempty_params: &closed_nonempty_params,
        };
        surviving.retain(|key| {
            let Some(sites) = write_sites.get(key) else {
                return false;
            };
            !sites.is_empty()
                && sites.iter().all(|&(fi, bid, oi, val)| {
                    func_cxs.get(&fi).is_some_and(|cx| {
                        cx.is_proven_nonempty_slice(bid, Some(oi), val, &proof_env, 0)
                    })
                })
        });
        if surviving.len() == before {
            break;
        }
    }

    facts.nonempty_adt_slice_fields.extend(surviving);
}

#[cfg(test)]
mod nonempty_adt_field_tests {
    use super::*;
    use crate::analysis::heap::HeapPlan;
    use crate::item::{AllocatorProvider, ItemKind, LinkItem, LinkJir, Linkage, OptimizationInfo};
    use crate::opt::witness::{ArenaIndexSource, BoundsFact, WitnessBatch};
    use crate::opts::Opts;
    use mires_jir_ssa::repr::{
        BlockTarget, FuncBuilder, RAssertMessage, RBlockId, RTerm, SwitchCase,
    };
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::origin::{CallerLocation, OriginId, OriginTable};
    use mires_object::jir::semantic::{AbiSignature, Body, Signature};
    use mires_object::jir::types::{
        EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, HeapAllocator, IntFacts, IntWidth,
        JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructCandidate,
        StructMeta, TransparentField, TypeDescriptor, VariantDescriptor,
    };
    use mires_object::jir::StrId;
    use mires_object::object::ItemMap;
    use std::num::NonZeroU64;
    use std::sync::Arc;

    #[derive(Clone, Copy)]
    enum Mode {
        Positive,
        EmptyConstructor,
        MutFieldEscape,
        ExportedAdt,
        UnguardedSub,
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end whole-program non-empty Box<[u16]> ADT field analysis, range BCE, witness verification, and 4 fail-closed negatives"
    )]
    fn nonempty_box_slice_adt_field_eliminates_bounds_check_and_fails_closed() {
        let mut interns = Interns::new();
        let s_entry = interns.intern_str("Entry");
        let s_leaf = interns.intern_str("Leaf");
        let s_edge = interns.intern_str("Edge");
        let s_label = interns.intern_str("label");
        let s_box = interns.intern_str("Box");
        let s_vec = interns.intern_str("Vec");
        let sym_to_vec = interns.intern_str("slice_to_vec");
        let sym_into_box = interns.intern_str("vec_into_boxed_slice");
        let sym_box_from = interns.intern_str("box_from_slice");
        let sym_mutate = interns.intern_str("mutate_box_label");
        let sym_reader = interns.intern_str("edge_first_char");

        let unit_ty = TypeId(1);
        let bool_ty = TypeId(2);
        let u16_ty = TypeId(3);
        let usize_ty = TypeId(4);
        let slice_u16 = TypeId(5);
        let ref_slice_u16 = TypeId(6);
        let raw_slice_u16 = TypeId(7);
        let raw_u16 = TypeId(8);
        let ref_u16 = TypeId(9);
        let vec_u16 = TypeId(10);
        let box_slice_u16 = TypeId(11);
        let ref_box_slice_u16 = TypeId(12);
        let mut_box_slice_u16 = TypeId(13);
        let entry_ty = TypeId(14);
        let ref_entry_ty = TypeId(15);
        let mut_entry_ty = TypeId(16);

        let entry_def = DefinitionId {
            crate_id: 9,
            local_hash: 500,
        };

        let mk_d = |id: TypeId,
                    kind: TypeKind,
                    int: Option<IntFacts>,
                    size: Option<u64>,
                    ptr: Option<PointerForm>| TypeDescriptor {
            id,
            name: None,
            kind,
            layout: match size {
                Some(sz) => LayoutFacts::sized(sz, NonZeroU64::MIN),
                None => LayoutFacts::unknown(false),
            },
            js: JsFacts {
                shape: if let Some(i) = int {
                    JsShape::Int(i)
                } else if let Some(p) = ptr {
                    JsShape::Pointer(p)
                } else {
                    JsShape::Plain
                },
                ..JsFacts::plain(id)
            },
        };
        let int_f = |signed, width| Some(IntFacts { signed, width });

        interns.types.insert(mk_d(
            unit_ty,
            TypeKind::Tuple(Vec::new()),
            None,
            Some(0),
            None,
        ));
        interns
            .types
            .insert(mk_d(bool_ty, TypeKind::Bool, None, Some(1), None));
        interns.types.insert(mk_d(
            u16_ty,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            },
            int_f(false, IntWidth::W16),
            Some(2),
            None,
        ));
        interns.types.insert(mk_d(
            usize_ty,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            int_f(false, IntWidth::W32),
            Some(4),
            None,
        ));
        interns
            .types
            .insert(mk_d(slice_u16, TypeKind::Slice(u16_ty), None, None, None));
        interns.types.insert(mk_d(
            ref_slice_u16,
            TypeKind::Reference {
                pointee: slice_u16,
                mutable: false,
            },
            None,
            Some(8),
            Some(PointerForm::FatSlice),
        ));
        interns.types.insert(mk_d(
            raw_slice_u16,
            TypeKind::RawPointer {
                pointee: slice_u16,
                mutable: false,
            },
            None,
            Some(8),
            Some(PointerForm::FatSlice),
        ));
        interns.types.insert(mk_d(
            raw_u16,
            TypeKind::RawPointer {
                pointee: u16_ty,
                mutable: false,
            },
            None,
            Some(4),
            Some(PointerForm::Thin),
        ));
        interns.types.insert(mk_d(
            ref_u16,
            TypeKind::Reference {
                pointee: u16_ty,
                mutable: false,
            },
            None,
            Some(4),
            Some(PointerForm::Thin),
        ));
        interns.types.insert(mk_d(
            vec_u16,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 10,
                },
                args: vec![u16_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            None,
            Some(12),
            None,
        ));
        let mut box_d = mk_d(
            box_slice_u16,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 11,
                },
                args: vec![slice_u16],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_box,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: raw_slice_u16,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::Box(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            None,
            Some(8),
            Some(PointerForm::FatSlice),
        );
        box_d.js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: raw_slice_u16,
        });
        box_d.js.peeled = raw_slice_u16;
        interns.types.insert(box_d);
        interns.types.insert(mk_d(
            ref_box_slice_u16,
            TypeKind::Reference {
                pointee: box_slice_u16,
                mutable: false,
            },
            None,
            Some(4),
            Some(PointerForm::Thin),
        ));
        interns.types.insert(mk_d(
            mut_box_slice_u16,
            TypeKind::Reference {
                pointee: box_slice_u16,
                mutable: true,
            },
            None,
            Some(4),
            Some(PointerForm::Thin),
        ));
        let mut entry_d = mk_d(
            entry_ty,
            TypeKind::Adt {
                def: entry_def,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_leaf,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_edge,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_label),
                                ty: box_slice_u16,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            None,
            Some(16),
            None,
        );
        entry_d.name = Some(s_entry);
        interns.types.insert(entry_d);
        interns.types.insert(mk_d(
            ref_entry_ty,
            TypeKind::Reference {
                pointee: entry_ty,
                mutable: false,
            },
            None,
            Some(4),
            Some(PointerForm::Thin),
        ));
        interns.types.insert(mk_d(
            mut_entry_ty,
            TypeKind::Reference {
                pointee: entry_ty,
                mutable: true,
            },
            None,
            Some(4),
            Some(PointerForm::Thin),
        ));

        let o = OriginId(0);
        let mk_item_id = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: h,
            },
            instantiation: 0,
        };
        let mk_sig = |args: Vec<TypeId>, result: TypeId| Signature {
            abi: AbiSignature {
                parameters: args.len() as u16,
                ..AbiSignature::default()
            },
            arguments: args,
            result,
        };

        let box_from_id = mk_item_id(600);
        let reader_id = mk_item_id(601);
        let root_id = mk_item_id(602);
        let mutate_id = mk_item_id(603);

        // Helper `box_from_slice(s: &[u16]) -> Box<[u16]>` via `SliceToVec` + `NativeVecIntoBoxedSlice`.
        let f_box_from = {
            let mut b = FuncBuilder::new(box_from_id, mk_sig(vec![ref_slice_u16], box_slice_u16));
            let s = b.param(ref_slice_u16, o);
            let e = FuncBuilder::ENTRY;
            let v = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item_id(610),
                        link_name: sym_to_vec,
                    },
                    args: vec![s],
                    semantic: CallSemantic::Standard(StandardOperation::SliceToVec),
                    track_caller: CallerLocation::None,
                },
                vec_u16,
                o,
            );
            let bx = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item_id(611),
                        link_name: sym_into_box,
                    },
                    args: vec![v],
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecIntoBoxedSlice),
                    track_caller: CallerLocation::None,
                },
                box_slice_u16,
                o,
            );
            b.terminate(e, RTerm::Return(Some(bx)));
            b.finish()
        };

        // Reader `edge_first_char(entry: &Entry) -> u16` checking `0 < label.len()` on `Entry::Edge`.
        let f_reader = {
            let mut b = FuncBuilder::new(reader_id, mk_sig(vec![ref_entry_ty], u16_ty));
            let entry = b.param(ref_entry_ty, o);
            let e = FuncBuilder::ENTRY;
            let label_ref = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(entry),
                    path: vec![
                        Proj::Deref,
                        Proj::Downcast { variant: 1 },
                        Proj::Field {
                            field: 0,
                            ty: box_slice_u16,
                        },
                    ],
                    mutable: false,
                },
                ref_box_slice_u16,
                o,
            );
            let label_slice = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(label_ref),
                    path: vec![Proj::Deref, Proj::Deref],
                    mutable: false,
                },
                ref_slice_u16,
                o,
            );
            let len = b.op(
                e,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: label_slice,
                    ty: ref_slice_u16,
                },
                usize_ty,
                o,
            );
            let z = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                usize_ty,
                o,
            );
            let in_bounds = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: z,
                    r: len,
                    ty: usize_ty,
                },
                bool_ty,
                o,
            );
            b.effect(
                e,
                OpKind::Assert {
                    cond: in_bounds,
                    expected: true,
                    msg: RAssertMessage::BoundsCheck {
                        length: len,
                        index: z,
                    },
                    track_caller: CallerLocation::None,
                },
                o,
            );
            let elem_ref = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(label_slice),
                    path: vec![Proj::Deref, Proj::Index(z)],
                    mutable: false,
                },
                ref_u16,
                o,
            );
            let ch = b.op(e, OpKind::Deref(elem_ref), u16_ty, o);
            b.terminate(e, RTerm::Return(Some(ch)));
            b.finish()
        };

        // Escaping helper `mutate_box_label(&mut Box<[u16]>)` used in `Mode::MutFieldEscape`.
        let f_mutate = {
            let mut b = FuncBuilder::new(mutate_id, mk_sig(vec![mut_box_slice_u16], unit_ty));
            let _m = b.param(mut_box_slice_u16, o);
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };

        let build_root = |mode: Mode| -> Func {
            let sig = if matches!(mode, Mode::ExportedAdt) {
                mk_sig(vec![ref_slice_u16, usize_ty], entry_ty)
            } else {
                mk_sig(vec![ref_slice_u16, usize_ty], u16_ty)
            };
            let mut b = FuncBuilder::new(root_id, sig);
            let key = b.param(ref_slice_u16, o);
            let prefix = b.param(usize_ty, o);
            let e = FuncBuilder::ENTRY;
            let non_empty_blk = b.block();
            let split_blk = b.block();
            let done_blk = b.block();

            let key_len = b.op(
                e,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: key,
                    ty: ref_slice_u16,
                },
                usize_ty,
                o,
            );
            let z = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                usize_ty,
                o,
            );
            let has_chars = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Gt,
                    l: key_len,
                    r: z,
                    ty: usize_ty,
                },
                bool_ty,
                o,
            );
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: has_chars,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase::new(1, BlockTarget::bare(non_empty_blk))],
                    default: BlockTarget::bare(done_blk),
                },
            );

            // Site 1: construct `Entry::Edge { label: box_from_slice(key) }` under `key_len > 0`
            // (or empty slice in `Mode::EmptyConstructor`).
            let ctor_arg = if matches!(mode, Mode::EmptyConstructor) {
                b.op(
                    e,
                    OpKind::Const(ConstTree::Slice(Vec::new())),
                    ref_slice_u16,
                    o,
                )
            } else {
                key
            };
            let bx1 = b.op(
                non_empty_blk,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: box_from_id,
                        link_name: sym_box_from,
                    },
                    args: vec![ctor_arg],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
                box_slice_u16,
                o,
            );
            let edge1 = b.op(
                non_empty_blk,
                OpKind::Aggregate {
                    ty: entry_ty,
                    variant: 1,
                    active_field: None,
                    fields: vec![bx1],
                },
                entry_ty,
                o,
            );
            let c_edge = b.cell(entry_ty, false, o);
            b.effect(non_empty_blk, OpKind::CellAlloc(c_edge), o);
            b.effect(
                non_empty_blk,
                OpKind::CellStore {
                    cell: c_edge,
                    v: edge1,
                },
                o,
            );

            // Guard `prefix < key_len` (or `prefix <= key_len` in `UnguardedSub` so `key_len - prefix` can be 0!).
            let split_cond = b.op(
                non_empty_blk,
                OpKind::Binary {
                    op: if matches!(mode, Mode::UnguardedSub) {
                        BinaryOp::Le
                    } else {
                        BinaryOp::Lt
                    },
                    l: prefix,
                    r: key_len,
                    ty: usize_ty,
                },
                bool_ty,
                o,
            );
            b.terminate(
                non_empty_blk,
                RTerm::Switch {
                    scrut: split_cond,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase::new(1, BlockTarget::bare(split_blk))],
                    default: BlockTarget::bare(done_blk),
                },
            );

            // Site 2: overwrite `edge.label` via local `&mut Box<[u16]>` with `&key[prefix..]`
            // (length `key_len - prefix >= 1` when `prefix < key_len`).
            let raw_k = b.op(
                split_blk,
                OpKind::RawView {
                    root: Root::Value(key),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                raw_slice_u16,
                o,
            );
            let ptr_k = b.op(
                split_blk,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: raw_k,
                    from: raw_slice_u16,
                    to: raw_u16,
                },
                raw_u16,
                o,
            );
            let off_k = b.op(
                split_blk,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: ptr_k,
                    r: prefix,
                    ty: raw_u16,
                },
                raw_u16,
                o,
            );
            let rem_len = b.op(
                split_blk,
                OpKind::Binary {
                    op: BinaryOp::Sub,
                    l: key_len,
                    r: prefix,
                    ty: usize_ty,
                },
                usize_ty,
                o,
            );
            let suffix = b.op(
                split_blk,
                OpKind::SliceView {
                    ptr: off_k,
                    len: rem_len,
                },
                ref_slice_u16,
                o,
            );
            let bx2 = b.op(
                split_blk,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: box_from_id,
                        link_name: sym_box_from,
                    },
                    args: vec![suffix],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
                box_slice_u16,
                o,
            );
            let edge_mut = b.op(
                split_blk,
                OpKind::BorrowView {
                    root: Root::Cell(c_edge),
                    path: vec![
                        Proj::Downcast { variant: 1 },
                        Proj::Field {
                            field: 0,
                            ty: box_slice_u16,
                        },
                    ],
                    mutable: true,
                },
                mut_box_slice_u16,
                o,
            );
            if matches!(mode, Mode::MutFieldEscape) {
                b.effect(
                    split_blk,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mutate_id,
                            link_name: sym_mutate,
                        },
                        args: vec![edge_mut],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                    o,
                );
            } else {
                b.effect(
                    split_blk,
                    OpKind::StoreThrough {
                        ptr: edge_mut,
                        v: bx2,
                    },
                    o,
                );
            }
            let edge_ref = b.op(
                split_blk,
                OpKind::BorrowView {
                    root: Root::Cell(c_edge),
                    path: vec![],
                    mutable: false,
                },
                ref_entry_ty,
                o,
            );
            let first = b.op(
                split_blk,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: reader_id,
                        link_name: sym_reader,
                    },
                    args: vec![edge_ref],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
                u16_ty,
                o,
            );
            if matches!(mode, Mode::ExportedAdt) {
                let loaded = b.op(split_blk, OpKind::CellLoad(c_edge), entry_ty, o);
                b.terminate(split_blk, RTerm::Return(Some(loaded)));
                let leaf = b.op(
                    done_blk,
                    OpKind::Aggregate {
                        ty: entry_ty,
                        variant: 0,
                        active_field: None,
                        fields: Vec::new(),
                    },
                    entry_ty,
                    o,
                );
                b.terminate(done_blk, RTerm::Return(Some(leaf)));
            } else {
                b.terminate(split_blk, RTerm::Return(Some(first)));
                let z16 = b.op(
                    done_blk,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W16,
                    }),
                    u16_ty,
                    o,
                );
                b.terminate(done_blk, RTerm::Return(Some(z16)));
            }
            b.finish()
        };

        let interns_arc = Arc::new(interns);
        let mk_item = |name: &str, func: &Func, linkage: Linkage| -> LinkItem {
            let fb = mires_object::jir::semantic::FnBody {
                item: func.item,
                signature: func.sig.clone(),
                semantic: BodySemantic::Ordinary,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
            };
            let summary = mires_object::item::ItemSummary::synthetic_available(
                crate::item::JsName::from(name),
                Some(func.item),
            )
            .with_linkage(linkage.clone());
            LinkItem {
                name: crate::item::JsName::from(name),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage,
                debug_path: name.to_owned(),
                crate_name: "test".to_owned(),
                map: ItemMap::default(),
                dts: None,
                optimization: OptimizationInfo::default(),
                allocator_provider: AllocatorProvider::Default,
                synthesized: None,
                jir: LinkJir::from_decoded(
                    summary,
                    Body::Function(fb),
                    OriginTable::empty(StrId(0)),
                    Arc::clone(&interns_arc),
                ),
            }
        };

        let run_mode = |mode: Mode| -> ProgramBoundsFacts {
            let root = build_root(mode);
            let root_name = crate::item::JsName::from("root_entry");
            let box_name = crate::item::JsName::from("box_from_slice");
            let reader_name = crate::item::JsName::from("edge_first_char");
            let mut_name = crate::item::JsName::from("mutate_box_label");
            let root_linkage = if matches!(mode, Mode::ExportedAdt) {
                Linkage::exported(root_name.clone())
            } else {
                Linkage::rooted(root_name.clone())
            };
            let mut table = BTreeMap::from([
                (
                    root_name.clone(),
                    mk_item("root_entry", &root, root_linkage),
                ),
                (
                    box_name.clone(),
                    mk_item("box_from_slice", &f_box_from, Linkage::internal()),
                ),
                (
                    reader_name.clone(),
                    mk_item("edge_first_char", &f_reader, Linkage::internal()),
                ),
            ]);
            let mut funcs: BTreeMap<
                crate::item::JsName,
                Result<&Func, crate::jir::decline::Decline>,
            > = BTreeMap::from([
                (root_name.clone(), Ok(&root)),
                (box_name.clone(), Ok(&f_box_from)),
                (reader_name.clone(), Ok(&f_reader)),
            ]);
            let mut live = BTreeSet::from([root_name, box_name, reader_name]);
            if matches!(mode, Mode::MutFieldEscape) {
                table.insert(
                    mut_name.clone(),
                    mk_item("mutate_box_label", &f_mutate, Linkage::internal()),
                );
                funcs.insert(mut_name.clone(), Ok(&f_mutate));
                live.insert(mut_name);
            }
            crate::analysis::arena::analyze(
                &table,
                &funcs,
                &BTreeMap::new(),
                &live,
                &Opts::default().with_optimized(),
                &HeapPlan::default().with_native_vec(true),
            )
        };

        // 1. Positive: proves `(entry_def, 1, 0)` non-empty, eliminates `0 < label.len()` in
        //    `edge_first_char`, and passes witness verification!
        let pos_facts = run_mode(Mode::Positive);
        assert!(
            pos_facts
                .nonempty_adt_slice_fields
                .contains(&(entry_def, 1, 0)),
            "closed-world non-empty Box<[u16]> ADT field must be proven"
        );
        let mut reader_opt = f_reader.clone();
        reader_opt
            .verify(&interns_arc.types)
            .expect("pre-range reader verify");
        let mut witnesses = WitnessBatch::new();
        let range_out = crate::opt::range::run_with_interns_and_facts(
            &mut reader_opt,
            &interns_arc.types,
            &interns_arc,
            Some(&pos_facts),
            &mut witnesses,
        );
        assert!(
            range_out.asserts_removed >= 1,
            "0 < edge.label.len() bounds check MUST be eliminated"
        );
        assert!(
            !reader_opt.blocks[RBlockId(0)]
                .all_ops()
                .any(|op| matches!(op.kind, OpKind::Assert { .. })),
            "reader must have zero remaining bounds-check asserts"
        );
        assert!(
            witnesses.anchored.iter().any(|w| matches!(
                w,
                crate::opt::witness::AnchoredWitness::BoundsRemoved {
                    fact: BoundsFact::MonotoneArena {
                        elem_def,
                        sentinel: None,
                        source: ArenaIndexSource::NonEmptySliceField {
                            variant: 1,
                            field: 0,
                        },
                    },
                    ..
                } if *elem_def == entry_def
            )),
            "expected NonEmptySliceField witness, got {:?}",
            witnesses.anchored
        );
        witnesses
            .check_with_interns(
                &reader_opt,
                &interns_arc.types,
                Some(&interns_arc),
                Some(&pos_facts),
            )
            .expect("NonEmptySliceField witness must verify under strict checking");

        // 2. Fail-closed negatives: every unsound case MUST NOT prove `(entry_def, 1, 0)`.
        for (label, mode) in [
            ("empty constructor", Mode::EmptyConstructor),
            ("&mut field escape to call", Mode::MutFieldEscape),
            ("exported ADT", Mode::ExportedAdt),
            ("unguarded subtraction (prefix <= len)", Mode::UnguardedSub),
        ] {
            let neg_facts = run_mode(mode);
            assert!(
                !neg_facts
                    .nonempty_adt_slice_fields
                    .contains(&(entry_def, 1, 0)),
                "{label} MUST fail closed and NOT mark Entry::Edge.label non-empty"
            );
            // Also confirm witness verifier rejects a forged witness against empty facts!
            assert!(
                witnesses
                    .check_with_interns(
                        &reader_opt,
                        &interns_arc.types,
                        Some(&interns_arc),
                        Some(&neg_facts),
                    )
                    .is_err(),
                "witness verifier MUST reject NonEmptySliceField when fact is absent ({label})"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests transparent Box/Unique Transmute, IterMut shallow RawView, VecRemove length equivalence, SSA VecExtendFromSlice, and fail-closed negatives"
    )]
    fn nonempty_box_slice_adt_field_handles_transparent_unique_transmute_iter_mut_vec_remove_and_extend(
    ) {
        use crate::analysis::heap::HeapPlan;
        use crate::item::{
            AllocatorProvider, ItemKind, LinkItem, LinkJir, Linkage, OptimizationInfo,
        };
        use crate::opt::witness::{ArenaIndexSource, BoundsFact, WitnessBatch};
        use crate::opts::Opts;
        use mires_jir_ssa::repr::{BlockTarget, FuncBuilder};
        use mires_object::jir::origin::{CallerLocation, OriginId, OriginTable};
        use mires_object::jir::semantic::{AbiSignature, Body, Signature};
        use mires_object::jir::types::{
            EnumMeta, FieldDescriptor, FieldKey, HeapAllocator, IntFacts, IntWidth, JsFacts,
            JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructCandidate,
            StructMeta, TransparentField, TypeDescriptor, VariantDescriptor,
        };
        use mires_object::jir::{ItemId, StrId};
        use mires_object::object::ItemMap;
        use std::num::NonZeroU64;
        use std::sync::Arc;

        #[derive(Clone, Copy)]
        enum Case {
            Positive,
            InterveningMutationBeforeRemove,
            RawMutFieldProjection,
            TypePunningPtrCast,
            ExtendFromUnguardedSlice,
        }

        let mut interns = Interns::new();
        let s_box = interns.intern_str("Box");
        let s_unique = interns.intern_str("Unique");
        let s_nonnull_slice = interns.intern_str("NonNullSlice");
        let s_vec = interns.intern_str("Vec");
        let s_entry = interns.intern_str("Entry");
        let s_node = interns.intern_str("Node");
        let s_leaf = interns.intern_str("Leaf");
        let s_edge = interns.intern_str("Edge");
        let s_f0 = interns.intern_str("0");
        let s_label = interns.intern_str("label");
        let s_entries = interns.intern_str("entries");

        let sym_to_vec = interns.intern_str("slice_to_vec");
        let sym_into_box = interns.intern_str("vec_into_boxed_slice");
        let sym_as_slice = interns.intern_str("vec_as_slice");
        let sym_as_mut_slice = interns.intern_str("vec_as_mut_slice");
        let sym_remove = interns.intern_str("vec_remove");
        let sym_with_cap = interns.intern_str("vec_with_capacity");
        let sym_extend = interns.intern_str("vec_extend_from_slice");
        let sym_push = interns.intern_str("vec_push");
        let sym_mutate = interns.intern_str("opaque_mutate");

        let unit_ty = TypeId(1);
        let bool_ty = TypeId(2);
        let u16_ty = TypeId(3);
        let usize_ty = TypeId(4);
        let slice_u16 = TypeId(5);
        let ref_slice_u16 = TypeId(6);
        let raw_slice_u16 = TypeId(7);
        let raw_u16 = TypeId(8);
        let ref_u16 = TypeId(9);
        let vec_u16 = TypeId(10);
        let mut_vec_u16 = TypeId(11);
        let unique_slice_u16 = TypeId(12);
        let box_slice_u16 = TypeId(13);
        let raw_mut_box_u16 = TypeId(14);
        let entry_ty = TypeId(15);
        let ref_entry_ty = TypeId(16);
        let mut_entry_ty = TypeId(17);
        let raw_mut_entry_ty = TypeId(18);
        let slice_entry = TypeId(19);
        let ref_slice_entry = TypeId(20);
        let mut_slice_entry = TypeId(21);
        let raw_mut_slice_entry = TypeId(22);
        let nonnull_slice_entry = TypeId(23);
        let vec_entry = TypeId(24);
        let ref_vec_entry = TypeId(25);
        let mut_vec_entry = TypeId(26);
        let node_ty = TypeId(27);
        let mut_node_ty = TypeId(28);

        let entry_def = DefinitionId {
            crate_id: 9,
            local_hash: 600,
        };
        let node_def = DefinitionId {
            crate_id: 9,
            local_hash: 601,
        };

        let mk_d = |id: TypeId,
                    kind: TypeKind,
                    int: Option<IntFacts>,
                    size: Option<u64>,
                    ptr: Option<PointerForm>| TypeDescriptor {
            id,
            name: None,
            kind,
            layout: match size {
                Some(sz) => LayoutFacts::sized(sz, NonZeroU64::MIN),
                None => LayoutFacts::unknown(false),
            },
            js: JsFacts {
                shape: if let Some(i) = int {
                    JsShape::Int(i)
                } else if let Some(p) = ptr {
                    JsShape::Pointer(p)
                } else {
                    JsShape::Plain
                },
                ..JsFacts::plain(id)
            },
        };
        let int_f = |signed, width| Some(IntFacts { signed, width });

        interns.types.insert(mk_d(
            unit_ty,
            TypeKind::Tuple(Vec::new()),
            None,
            Some(0),
            None,
        ));
        interns
            .types
            .insert(mk_d(bool_ty, TypeKind::Bool, None, Some(1), None));
        interns.types.insert(mk_d(
            u16_ty,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W16,
            },
            int_f(false, IntWidth::W16),
            Some(2),
            None,
        ));
        interns.types.insert(mk_d(
            usize_ty,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            int_f(false, IntWidth::W32),
            Some(4),
            None,
        ));
        interns
            .types
            .insert(mk_d(slice_u16, TypeKind::Slice(u16_ty), None, None, None));
        interns.types.insert(mk_d(
            ref_slice_u16,
            TypeKind::Reference {
                pointee: slice_u16,
                mutable: false,
            },
            None,
            Some(8),
            Some(PointerForm::FatSlice),
        ));
        interns.types.insert(mk_d(
            raw_slice_u16,
            TypeKind::RawPointer {
                pointee: slice_u16,
                mutable: false,
            },
            None,
            Some(8),
            Some(PointerForm::FatSlice),
        ));
        interns.types.insert(mk_d(
            raw_u16,
            TypeKind::RawPointer {
                pointee: u16_ty,
                mutable: false,
            },
            None,
            Some(4),
            Some(PointerForm::Thin),
        ));
        interns.types.insert(mk_d(
            ref_u16,
            TypeKind::Reference {
                pointee: u16_ty,
                mutable: false,
            },
            None,
            Some(4),
            Some(PointerForm::Thin),
        ));
        interns.types.insert(mk_d(
            vec_u16,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 602,
                },
                args: vec![u16_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            None,
            Some(12),
            None,
        ));
        interns.types.insert(mk_d(
            mut_vec_u16,
            TypeKind::Reference {
                pointee: vec_u16,
                mutable: true,
            },
            None,
            Some(4),
            Some(PointerForm::Thin),
        ));
        let mut unique_d = mk_d(
            unique_slice_u16,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 603,
                },
                args: vec![slice_u16],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_unique,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: raw_slice_u16,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            None,
            Some(8),
            Some(PointerForm::FatSlice),
        );
        unique_d.js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: raw_slice_u16,
        });
        unique_d.js.peeled = raw_slice_u16;
        interns.types.insert(unique_d);

        let mut box_d = mk_d(
            box_slice_u16,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 604,
                },
                args: vec![slice_u16],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_box,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: unique_slice_u16,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::Box(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            None,
            Some(8),
            Some(PointerForm::FatSlice),
        );
        box_d.js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: unique_slice_u16,
        });
        box_d.js.peeled = raw_slice_u16;
        interns.types.insert(box_d);

        interns.types.insert(mk_d(
            raw_mut_box_u16,
            TypeKind::RawPointer {
                pointee: box_slice_u16,
                mutable: true,
            },
            None,
            Some(4),
            Some(PointerForm::Thin),
        ));
        interns.types.insert(mk_d(
            entry_ty,
            TypeKind::Adt {
                def: entry_def,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_leaf,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: s_edge,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_label),
                                ty: box_slice_u16,
                                offset: 0,
                            }]),
                        },
                    ]),
                    meta: EnumMeta::default(),
                },
            },
            None,
            Some(12),
            None,
        ));
        interns.types.insert(mk_d(
            ref_entry_ty,
            TypeKind::Reference {
                pointee: entry_ty,
                mutable: false,
            },
            None,
            Some(4),
            Some(PointerForm::Thin),
        ));
        interns.types.insert(mk_d(
            mut_entry_ty,
            TypeKind::Reference {
                pointee: entry_ty,
                mutable: true,
            },
            None,
            Some(4),
            Some(PointerForm::Thin),
        ));
        interns.types.insert(mk_d(
            raw_mut_entry_ty,
            TypeKind::RawPointer {
                pointee: entry_ty,
                mutable: true,
            },
            None,
            Some(4),
            Some(PointerForm::Thin),
        ));
        interns.types.insert(mk_d(
            slice_entry,
            TypeKind::Slice(entry_ty),
            None,
            None,
            None,
        ));
        interns.types.insert(mk_d(
            ref_slice_entry,
            TypeKind::Reference {
                pointee: slice_entry,
                mutable: false,
            },
            None,
            Some(8),
            Some(PointerForm::FatSlice),
        ));
        interns.types.insert(mk_d(
            mut_slice_entry,
            TypeKind::Reference {
                pointee: slice_entry,
                mutable: true,
            },
            None,
            Some(8),
            Some(PointerForm::FatSlice),
        ));
        interns.types.insert(mk_d(
            raw_mut_slice_entry,
            TypeKind::RawPointer {
                pointee: slice_entry,
                mutable: true,
            },
            None,
            Some(8),
            Some(PointerForm::FatSlice),
        ));
        let mut nn_slice_d = mk_d(
            nonnull_slice_entry,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 605,
                },
                args: vec![slice_entry],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_nonnull_slice,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: raw_mut_slice_entry,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            None,
            Some(8),
            Some(PointerForm::FatSlice),
        );
        nn_slice_d.js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: raw_mut_slice_entry,
        });
        nn_slice_d.js.peeled = raw_mut_slice_entry;
        interns.types.insert(nn_slice_d);

        interns.types.insert(mk_d(
            vec_entry,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 606,
                },
                args: vec![entry_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            None,
            Some(12),
            None,
        ));
        interns.types.insert(mk_d(
            ref_vec_entry,
            TypeKind::Reference {
                pointee: vec_entry,
                mutable: false,
            },
            None,
            Some(4),
            Some(PointerForm::Thin),
        ));
        interns.types.insert(mk_d(
            mut_vec_entry,
            TypeKind::Reference {
                pointee: vec_entry,
                mutable: true,
            },
            None,
            Some(4),
            Some(PointerForm::Thin),
        ));
        interns.types.insert(mk_d(
            node_ty,
            TypeKind::Adt {
                def: node_def,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_node,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_entries),
                        ty: vec_entry,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            None,
            Some(12),
            None,
        ));
        interns.types.insert(mk_d(
            mut_node_ty,
            TypeKind::Reference {
                pointee: node_ty,
                mutable: true,
            },
            None,
            Some(4),
            Some(PointerForm::Thin),
        ));
        let _ = s_entry;

        let mk_item_id = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: h,
            },
            instantiation: 0,
        };
        let mk_sig = |arguments: Vec<TypeId>, result: TypeId| Signature {
            abi: AbiSignature {
                parameters: arguments.len() as u16,
                ..AbiSignature::default()
            },
            arguments,
            result,
        };
        let o = OriginId(0);
        let root_id = mk_item_id(620);
        let reader_id = mk_item_id(621);
        let leaf_mut_id = mk_item_id(622);
        let mutate_id = mk_item_id(623);

        // Reader matching `edge_starting_with`: `Deref -> Field(Entry, 1, 0) -> Field(Box, 0) ->
        // Transmute(Unique -> *const [u16]) -> PtrMetadata -> Gt(len, 0) -> Assert(BoundsCheck)`.
        let f_reader = {
            let mut b = FuncBuilder::new(reader_id, mk_sig(vec![ref_entry_ty], u16_ty));
            let entry_ref = b.param(ref_entry_ty, o);
            let e = FuncBuilder::ENTRY;
            let entry_val = b.op(e, OpKind::Deref(entry_ref), entry_ty, o);
            let bx = b.op(
                e,
                OpKind::Field {
                    base: entry_val,
                    variant: Some(1),
                    field: 0,
                },
                box_slice_u16,
                o,
            );
            let uniq = b.op(
                e,
                OpKind::Field {
                    base: bx,
                    variant: None,
                    field: 0,
                },
                unique_slice_u16,
                o,
            );
            let raw = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: uniq,
                    from: unique_slice_u16,
                    to: raw_slice_u16,
                },
                raw_slice_u16,
                o,
            );
            let len = b.op(
                e,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: raw,
                    ty: raw_slice_u16,
                },
                usize_ty,
                o,
            );
            let z = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                usize_ty,
                o,
            );
            let ok = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Gt,
                    l: len,
                    r: z,
                    ty: usize_ty,
                },
                bool_ty,
                o,
            );
            b.effect(
                e,
                OpKind::Assert {
                    cond: ok,
                    expected: true,
                    msg: RAssertMessage::BoundsCheck {
                        length: len,
                        index: z,
                    },
                    track_caller: CallerLocation::None,
                },
                o,
            );
            let elem_ref = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(raw),
                    path: vec![Proj::Deref, Proj::Index(z)],
                    mutable: false,
                },
                ref_u16,
                o,
            );
            let ch = b.op(e, OpKind::Deref(elem_ref), u16_ty, o);
            b.terminate(e, RTerm::Return(Some(ch)));
            b.finish()
        };

        // Sibling `leaf_mut`: benign `slice::IterMut` shallow `RawView(&mut [Entry], [Deref], mut)`
        // + same-pointee `Transmute(*mut [Entry] <-> NonNull<[Entry]>)` + slice-to-elem `PtrToPtr`.
        let build_leaf_mut = |case: Case| -> Func {
            let mut b = FuncBuilder::new(leaf_mut_id, mk_sig(vec![mut_node_ty], unit_ty));
            let node = b.param(mut_node_ty, o);
            let e = FuncBuilder::ENTRY;
            let entries_mut = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(node),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: vec_entry,
                        },
                    ],
                    mutable: true,
                },
                mut_vec_entry,
                o,
            );
            let sl = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item_id(630),
                        link_name: sym_as_mut_slice,
                    },
                    args: vec![entries_mut],
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutSlice),
                    track_caller: CallerLocation::None,
                },
                mut_slice_entry,
                o,
            );
            let raw_sl = b.op(
                e,
                OpKind::RawView {
                    root: Root::Value(sl),
                    path: vec![Proj::Deref],
                    mutable: true,
                },
                raw_mut_slice_entry,
                o,
            );
            let nn = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: raw_sl,
                    from: raw_mut_slice_entry,
                    to: nonnull_slice_entry,
                },
                nonnull_slice_entry,
                o,
            );
            let back = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: nn,
                    from: nonnull_slice_entry,
                    to: raw_mut_slice_entry,
                },
                raw_mut_slice_entry,
                o,
            );
            let elem_ptr = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: back,
                    from: raw_mut_slice_entry,
                    to: raw_mut_entry_ty,
                },
                raw_mut_entry_ty,
                o,
            );
            if matches!(case, Case::RawMutFieldProjection) {
                let _bad = b.op(
                    e,
                    OpKind::RawView {
                        root: Root::Value(elem_ptr),
                        path: vec![
                            Proj::Deref,
                            Proj::Downcast { variant: 1 },
                            Proj::Field {
                                field: 0,
                                ty: box_slice_u16,
                            },
                        ],
                        mutable: true,
                    },
                    raw_mut_box_u16,
                    o,
                );
            } else if matches!(case, Case::TypePunningPtrCast) {
                let _pun = b.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: elem_ptr,
                        from: raw_mut_entry_ty,
                        to: raw_mut_box_u16,
                    },
                    raw_mut_box_u16,
                    o,
                );
            }
            b.terminate(e, RTerm::Return(None));
            b.finish()
        };

        let f_mutate = {
            let mut b = FuncBuilder::new(mutate_id, mk_sig(vec![mut_node_ty], unit_ty));
            let _n = b.param(mut_node_ty, o);
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };

        // Root modeling both `create_path` (`entries[idx]` -> `offset < old_len` -> `entries.remove(idx)` ->
        // `&removed.label[offset..]`) AND `remove` (`Vec::with_capacity` + `extend_from_slice(&removed.label)`).
        let build_root = |case: Case| -> Func {
            let mut b = FuncBuilder::new(
                root_id,
                mk_sig(
                    vec![mut_node_ty, usize_ty, usize_ty, ref_slice_u16],
                    unit_ty,
                ),
            );
            let node = b.param(mut_node_ty, o);
            let idx = b.param(usize_ty, o);
            let offset = b.param(usize_ty, o);
            let extra = b.param(ref_slice_u16, o);
            let e = FuncBuilder::ENTRY;
            let split_blk = b.block();
            let done_blk = b.block();

            let entries_ref = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(node),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: vec_entry,
                        },
                    ],
                    mutable: false,
                },
                ref_vec_entry,
                o,
            );
            let sl = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item_id(631),
                        link_name: sym_as_slice,
                    },
                    args: vec![entries_ref],
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
                    track_caller: CallerLocation::None,
                },
                ref_slice_entry,
                o,
            );
            let e_ref = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(sl),
                    path: vec![Proj::Deref, Proj::Index(idx)],
                    mutable: false,
                },
                ref_entry_ty,
                o,
            );
            let e_val = b.op(e, OpKind::Deref(e_ref), entry_ty, o);
            let old_bx = b.op(
                e,
                OpKind::Field {
                    base: e_val,
                    variant: Some(1),
                    field: 0,
                },
                box_slice_u16,
                o,
            );
            let old_u = b.op(
                e,
                OpKind::Field {
                    base: old_bx,
                    variant: None,
                    field: 0,
                },
                unique_slice_u16,
                o,
            );
            let old_raw = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: old_u,
                    from: unique_slice_u16,
                    to: raw_slice_u16,
                },
                raw_slice_u16,
                o,
            );
            let old_len = b.op(
                e,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: old_raw,
                    ty: raw_slice_u16,
                },
                usize_ty,
                o,
            );
            let lt = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: offset,
                    r: old_len,
                    ty: usize_ty,
                },
                bool_ty,
                o,
            );
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: lt,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase::new(1, BlockTarget::bare(split_blk))],
                    default: BlockTarget::bare(done_blk),
                },
            );

            if matches!(case, Case::InterveningMutationBeforeRemove) {
                b.effect(
                    split_blk,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mutate_id,
                            link_name: sym_mutate,
                        },
                        args: vec![node],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                    o,
                );
            }
            let entries_mut = b.op(
                split_blk,
                OpKind::BorrowView {
                    root: Root::Value(node),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: vec_entry,
                        },
                    ],
                    mutable: true,
                },
                mut_vec_entry,
                o,
            );
            let removed = b.op(
                split_blk,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item_id(632),
                        link_name: sym_remove,
                    },
                    args: vec![entries_mut, idx],
                    semantic: CallSemantic::Standard(StandardOperation::VecRemove),
                    track_caller: CallerLocation::None,
                },
                entry_ty,
                o,
            );
            let rem_bx = b.op(
                split_blk,
                OpKind::Field {
                    base: removed,
                    variant: Some(1),
                    field: 0,
                },
                box_slice_u16,
                o,
            );
            let rem_u = b.op(
                split_blk,
                OpKind::Field {
                    base: rem_bx,
                    variant: None,
                    field: 0,
                },
                unique_slice_u16,
                o,
            );
            let rem_raw = b.op(
                split_blk,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: rem_u,
                    from: unique_slice_u16,
                    to: raw_slice_u16,
                },
                raw_slice_u16,
                o,
            );
            let rem_len = b.op(
                split_blk,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: rem_raw,
                    ty: raw_slice_u16,
                },
                usize_ty,
                o,
            );
            // Site A: `Box::from(&removed.label[offset..])` proven non-empty via `offset < old_len == rem_len`!
            let tail_len = b.op(
                split_blk,
                OpKind::Binary {
                    op: BinaryOp::SubUnchecked,
                    l: rem_len,
                    r: offset,
                    ty: usize_ty,
                },
                usize_ty,
                o,
            );
            let ptr_u16 = b.op(
                split_blk,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: rem_raw,
                    from: raw_slice_u16,
                    to: raw_u16,
                },
                raw_u16,
                o,
            );
            let off_ptr = b.op(
                split_blk,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: ptr_u16,
                    r: offset,
                    ty: raw_u16,
                },
                raw_u16,
                o,
            );
            let tail_sv = b.op(
                split_blk,
                OpKind::SliceView {
                    ptr: off_ptr,
                    len: tail_len,
                },
                ref_slice_u16,
                o,
            );
            let v1 = b.op(
                split_blk,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item_id(633),
                        link_name: sym_to_vec,
                    },
                    args: vec![tail_sv],
                    semantic: CallSemantic::Standard(StandardOperation::SliceToVec),
                    track_caller: CallerLocation::None,
                },
                vec_u16,
                o,
            );
            let bx1 = b.op(
                split_blk,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item_id(634),
                        link_name: sym_into_box,
                    },
                    args: vec![v1],
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecIntoBoxedSlice),
                    track_caller: CallerLocation::None,
                },
                box_slice_u16,
                o,
            );
            let edge1 = b.op(
                split_blk,
                OpKind::Aggregate {
                    ty: entry_ty,
                    variant: 1,
                    active_field: None,
                    fields: vec![bx1],
                },
                entry_ty,
                o,
            );
            b.effect(
                split_blk,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item_id(635),
                        link_name: sym_push,
                    },
                    args: vec![entries_mut, edge1],
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
                    track_caller: CallerLocation::None,
                },
                o,
            );

            // Site B: SSA `Vec::with_capacity` + `VecExtendFromSlice(&mut joined, &removed.label)` -> `into_boxed_slice`.
            let joined = b.op(
                split_blk,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item_id(636),
                        link_name: sym_with_cap,
                    },
                    args: vec![rem_len],
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecWithCapacity),
                    track_caller: CallerLocation::None,
                },
                vec_u16,
                o,
            );
            let joined_mut = b.op(
                split_blk,
                OpKind::BorrowView {
                    root: Root::Value(joined),
                    path: Vec::new(),
                    mutable: true,
                },
                mut_vec_u16,
                o,
            );
            let rem_slice = b.op(
                split_blk,
                OpKind::BorrowView {
                    root: Root::Value(rem_raw),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                ref_slice_u16,
                o,
            );
            let extend_src = if matches!(case, Case::ExtendFromUnguardedSlice) {
                extra
            } else {
                rem_slice
            };
            b.effect(
                split_blk,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item_id(637),
                        link_name: sym_extend,
                    },
                    args: vec![joined_mut, extend_src],
                    semantic: CallSemantic::Standard(StandardOperation::VecExtendFromSlice),
                    track_caller: CallerLocation::None,
                },
                o,
            );
            let bx2 = b.op(
                split_blk,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item_id(634),
                        link_name: sym_into_box,
                    },
                    args: vec![joined],
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecIntoBoxedSlice),
                    track_caller: CallerLocation::None,
                },
                box_slice_u16,
                o,
            );
            let edge2 = b.op(
                split_blk,
                OpKind::Aggregate {
                    ty: entry_ty,
                    variant: 1,
                    active_field: None,
                    fields: vec![bx2],
                },
                entry_ty,
                o,
            );
            b.effect(
                split_blk,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item_id(635),
                        link_name: sym_push,
                    },
                    args: vec![entries_mut, edge2],
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
                    track_caller: CallerLocation::None,
                },
                o,
            );
            b.terminate(split_blk, RTerm::Return(None));
            b.terminate(done_blk, RTerm::Return(None));
            b.finish()
        };

        let interns_arc = Arc::new(interns);
        let mk_item = |name: &str, func: &Func, linkage: Linkage| -> LinkItem {
            let fb = mires_object::jir::semantic::FnBody {
                item: func.item,
                signature: func.sig.clone(),
                semantic: BodySemantic::Ordinary,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
            };
            let summary = mires_object::item::ItemSummary::synthetic_available(
                crate::item::JsName::from(name),
                Some(func.item),
            )
            .with_linkage(linkage.clone());
            LinkItem {
                name: crate::item::JsName::from(name),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage,
                debug_path: name.to_owned(),
                crate_name: "test".to_owned(),
                map: ItemMap::default(),
                dts: None,
                optimization: OptimizationInfo::default(),
                allocator_provider: AllocatorProvider::Default,
                synthesized: None,
                jir: LinkJir::from_decoded(
                    summary,
                    Body::Function(fb),
                    OriginTable::empty(StrId(0)),
                    Arc::clone(&interns_arc),
                ),
            }
        };

        let run_case = |case: Case| -> ProgramBoundsFacts {
            let root = build_root(case);
            let leaf_mut = build_leaf_mut(case);
            let root_name = crate::item::JsName::from("root_split_merge");
            let reader_name = crate::item::JsName::from("edge_starting_with_like");
            let leaf_name = crate::item::JsName::from("leaf_mut_like");
            let mut_name = crate::item::JsName::from("opaque_mutate");
            let table = BTreeMap::from([
                (
                    root_name.clone(),
                    mk_item(
                        "root_split_merge",
                        &root,
                        Linkage::rooted(root_name.clone()),
                    ),
                ),
                (
                    reader_name.clone(),
                    mk_item("edge_starting_with_like", &f_reader, Linkage::internal()),
                ),
                (
                    leaf_name.clone(),
                    mk_item(
                        "leaf_mut_like",
                        &leaf_mut,
                        Linkage::rooted(leaf_name.clone()),
                    ),
                ),
                (
                    mut_name.clone(),
                    mk_item("opaque_mutate", &f_mutate, Linkage::internal()),
                ),
            ]);
            let funcs: BTreeMap<crate::item::JsName, Result<&Func, crate::jir::decline::Decline>> =
                BTreeMap::from([
                    (root_name.clone(), Ok(&root)),
                    (reader_name.clone(), Ok(&f_reader)),
                    (leaf_name.clone(), Ok(&leaf_mut)),
                    (mut_name.clone(), Ok(&f_mutate)),
                ]);
            let live = BTreeSet::from([root_name, reader_name, leaf_name, mut_name]);
            crate::analysis::arena::analyze(
                &table,
                &funcs,
                &BTreeMap::new(),
                &live,
                &Opts::default().with_optimized(),
                &HeapPlan::default().with_native_vec(true),
            )
        };

        // Positive: proves `(entry_def, 1, 0)` across IterMut shallow RawView + Unique Transmute +
        // VecRemove length equivalence + SSA VecExtendFromSlice, and eliminates `0 < label.len()`!
        let pos_facts = run_case(Case::Positive);
        assert!(
            pos_facts
                .nonempty_adt_slice_fields
                .contains(&(entry_def, 1, 0)),
            "Entry::Edge.label must be proven non-empty across IterMut/VecRemove/VecExtendFromSlice"
        );
        let mut reader_opt = f_reader.clone();
        reader_opt
            .verify(&interns_arc.types)
            .expect("pre-range reader verify");
        let mut witnesses = WitnessBatch::new();
        let range_out = crate::opt::range::run_with_interns_and_facts(
            &mut reader_opt,
            &interns_arc.types,
            &interns_arc,
            Some(&pos_facts),
            &mut witnesses,
        );
        assert!(
            range_out.asserts_removed >= 1,
            "0 < label.len() through Field(Box.0) + Transmute(Unique -> *const [u16]) must elide"
        );
        assert!(
            witnesses.anchored.iter().any(|w| matches!(
                w,
                crate::opt::witness::AnchoredWitness::BoundsRemoved {
                    fact: BoundsFact::MonotoneArena {
                        elem_def,
                        sentinel: None,
                        source: ArenaIndexSource::NonEmptySliceField {
                            variant: 1,
                            field: 0,
                        },
                    },
                    ..
                } if *elem_def == entry_def
            )),
            "expected NonEmptySliceField witness, got {:?}",
            witnesses.anchored
        );
        witnesses
            .check_with_interns(
                &reader_opt,
                &interns_arc.types,
                Some(&interns_arc),
                Some(&pos_facts),
            )
            .expect("NonEmptySliceField witness must verify under strict checking");

        // Fail-closed negatives: every unsound variant MUST reject `(entry_def, 1, 0)`.
        for (label, case) in [
            (
                "intervening mutation before VecRemove",
                Case::InterveningMutationBeforeRemove,
            ),
            (
                "&raw mut entry.label field projection",
                Case::RawMutFieldProjection,
            ),
            (
                "type-punning PtrToPtr *mut Entry -> *mut Box<[u16]>",
                Case::TypePunningPtrCast,
            ),
            (
                "VecExtendFromSlice with unguarded slice",
                Case::ExtendFromUnguardedSlice,
            ),
        ] {
            let neg_facts = run_case(case);
            assert!(
                !neg_facts
                    .nonempty_adt_slice_fields
                    .contains(&(entry_def, 1, 0)),
                "{label} MUST fail closed and NOT mark Entry::Edge.label non-empty"
            );
        }
    }
}
