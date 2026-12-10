//! Checked arithmetic lowering normalizations: unsigned `AddWithOverflow` tuple splitting and
//! dominance-proven signed step overflow folding.

use rcgjs_object::index_vec::IndexVec;

use crate::jir::repr::{Carrier, Dominators, Func, Op, OpKind, RBlockId, RTerm, ValueId};
use crate::jir::semantic::{BinaryOp, CastKind, ConstTree, TypeId};
use crate::jir::types::TypeKind;
use crate::jir::TypeTable;

use super::super::cfg::{mask, mask_bits};
use super::{signed_value, CfgCache};

/// Splits a projected unsigned `AddWithOverflow` pair into two scalar values.
///
/// Rust commonly lowers `overflowing_add` to a tuple that is immediately projected as `.0` and
/// `.1`. Materializing that tuple in JavaScript costs an arrow closure and an array allocation.
/// For an unsigned modular integer the overflow bit is exactly `wrapped < lhs`, so the pair can
/// stay scalar whenever every use is one of those two projections:
///
/// ```text
/// pair = AddWithOverflow(lhs, rhs)  ->  wrapped = Add(lhs, rhs)
/// pair.0                            ->  wrapped
/// pair.1                            ->  Lt(wrapped, lhs)
/// ```
///
/// Refusing the rewrite on any other use keeps aggregate identity and storage semantics out of
/// this small lowering normalization.
pub(super) fn split_unsigned_checked_adds(func: &mut Func, table: &TypeTable) -> bool {
    #[derive(Clone, Copy)]
    enum UseState {
        Unused,
        Projected { bool_ty: Option<TypeId> },
        Invalid,
    }

    #[derive(Clone, Copy)]
    struct Candidate {
        lhs: ValueId,
        ty: TypeId,
        origin: crate::jir::origin::OriginId,
        state: UseState,
    }

    let n_values = func.values.len();
    let mut candidates: IndexVec<ValueId, Option<Candidate>> = IndexVec::from_elem(None, n_values);
    let mut candidate_ids: Vec<ValueId> = Vec::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            let (
                Some(result),
                OpKind::Binary {
                    op: BinaryOp::AddWithOverflow,
                    l,
                    ty,
                    ..
                },
            ) = (op.result, &op.kind)
            else {
                continue;
            };
            let Some((false, _bits)) = table.int_info(*ty) else {
                continue;
            };
            if candidates[result].is_none() {
                candidate_ids.push(result);
            }
            candidates[result] = Some(Candidate {
                lhs: *l,
                ty: *ty,
                origin: op.origin,
                state: UseState::Unused,
            });
        }
    }
    if candidate_ids.is_empty() {
        return false;
    }

    for block in &func.blocks {
        for op in block.all_ops() {
            op.kind.for_each_use(|used| {
                let Some(Some(candidate)) = candidates.get_mut(used) else {
                    return;
                };
                if matches!(candidate.state, UseState::Invalid) {
                    return;
                }
                match (&op.kind, op.result) {
                    (
                        OpKind::Field {
                            base,
                            variant: None,
                            field: 0,
                        },
                        Some(result),
                    ) if *base == used && func.values[result].ty == candidate.ty => {
                        if matches!(candidate.state, UseState::Unused) {
                            candidate.state = UseState::Projected { bool_ty: None };
                        }
                    }
                    (
                        OpKind::Field {
                            base,
                            variant: None,
                            field: 1,
                        },
                        Some(result),
                    ) if *base == used => {
                        let ty = func.values[result].ty;
                        candidate.state = match candidate.state {
                            UseState::Unused | UseState::Projected { bool_ty: None } => {
                                UseState::Projected { bool_ty: Some(ty) }
                            }
                            UseState::Projected { bool_ty: Some(k) } if k == ty => {
                                UseState::Projected { bool_ty: Some(ty) }
                            }
                            UseState::Projected { .. } | UseState::Invalid => UseState::Invalid,
                        };
                    }
                    _ => candidate.state = UseState::Invalid,
                }
            });
        }
        block.term.for_each_use(|used| {
            if let Some(Some(candidate)) = candidates.get_mut(used) {
                candidate.state = UseState::Invalid;
            }
        });
    }
    candidate_ids.sort_unstable();
    let mut surviving = 0usize;
    for &pair in &candidate_ids {
        if candidates[pair].is_some_and(|c| matches!(c.state, UseState::Projected { .. })) {
            surviving += 1;
        } else {
            candidates[pair] = None;
        }
    }
    if surviving == 0 {
        return false;
    }

    let mut overflow_values: IndexVec<ValueId, Option<ValueId>> =
        IndexVec::from_elem(None, n_values);
    let mut overflow_count = 0usize;
    for pair in candidate_ids {
        let Some(candidate) = candidates[pair] else {
            continue;
        };
        func.values[pair].ty = candidate.ty;
        if let UseState::Projected {
            bool_ty: Some(bool_ty),
        } = candidate.state
        {
            let overflow = func.push_value(bool_ty, Carrier::Baseline, candidate.origin);
            overflow_values[pair] = Some(overflow);
            overflow_count += 1;
        }
    }

    for block in &mut func.blocks {
        let mut rewritten = Vec::with_capacity(block.plain_ops.len() + overflow_count);
        for mut op in std::mem::take(&mut block.plain_ops) {
            let result = op.result;
            if let Some(pair) = result.filter(|&p| candidates.get(p).copied().flatten().is_some()) {
                let candidate = candidates[pair].expect("checked Some above");
                op.kind = match op.kind {
                    OpKind::Binary {
                        op: BinaryOp::AddWithOverflow,
                        l,
                        r,
                        ty,
                    } => OpKind::Binary {
                        op: BinaryOp::Add,
                        l,
                        r,
                        ty,
                    },
                    other => other,
                };
                rewritten.push(op);
                if let Some(overflow) = overflow_values[pair] {
                    rewritten.push(Op {
                        result: Some(overflow),
                        origin: candidate.origin,
                        kind: OpKind::Binary {
                            op: BinaryOp::Lt,
                            l: pair,
                            r: candidate.lhs,
                            ty: candidate.ty,
                        },
                    });
                }
                continue;
            }

            if let OpKind::Field {
                base,
                variant: None,
                field,
            } = op.kind
            {
                if candidates.get(base).copied().flatten().is_some() {
                    op.kind = match field {
                        0 => OpKind::Copy(base),
                        1 => OpKind::Copy(
                            overflow_values[base].expect("field 1 candidate has overflow value"),
                        ),
                        _ => unreachable!("candidate validation accepted only fields 0 and 1"),
                    };
                } else {
                    op.kind = OpKind::Field {
                        base,
                        variant: None,
                        field,
                    };
                }
            }
            rewritten.push(op);
        }
        block.plain_ops = rewritten;
    }
    true
}

#[derive(Clone, Copy)]
enum StepCandidate {
    /// Proven non-overflowing signed `AddWithOverflow`; waiting to confirm a `.1` overflow projection.
    Pending(TypeId),
    /// Proven and projected via `.1` with all uses valid; ready to rewrite.
    Ready(TypeId),
    /// Disqualified by an unsupported use.
    Invalid,
}

impl StepCandidate {
    const fn ty(self) -> Option<TypeId> {
        match self {
            Self::Pending(ty) | Self::Ready(ty) => Some(ty),
            Self::Invalid => None,
        }
    }
}

struct SignedStepCx<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    defs: IndexVec<ValueId, Option<(RBlockId, usize)>>,
    reachable: IndexVec<RBlockId, bool>,
    preds: IndexVec<RBlockId, Vec<(RBlockId, &'a [ValueId])>>,
    single_edge: IndexVec<ValueId, Option<ValueId>>,
}

impl<'a> SignedStepCx<'a> {
    fn build(
        func: &'a Func,
        table: &'a TypeTable,
        cached_doms: Option<&Dominators>,
    ) -> Option<Self> {
        let n_values = func.values.len();
        let n_blocks = func.blocks.len();
        if n_blocks <= 1 {
            return None;
        }

        let mut has_signed_add_ovf = false;
        let mut defs: IndexVec<ValueId, Option<(RBlockId, usize)>> =
            IndexVec::from_elem(None, n_values);
        for (b_id, block) in func.blocks.iter_enumerated() {
            for (op_idx, op) in block.all_ops().enumerate() {
                if let Some(result) = op.result {
                    defs[result] = Some((b_id, op_idx));
                }
                if let OpKind::Binary {
                    op: BinaryOp::AddWithOverflow,
                    ty,
                    ..
                } = op.kind
                {
                    if matches!(table.int_info(ty), Some((true, bits)) if bits >= 2) {
                        has_signed_add_ovf = true;
                    }
                }
            }
        }
        if !has_signed_add_ovf {
            return None;
        }

        let reachable: IndexVec<RBlockId, bool> = if let Some(doms) = cached_doms {
            IndexVec::from_fn(n_blocks, |b| doms.is_reachable(b))
        } else {
            let mut reachable: IndexVec<RBlockId, bool> = IndexVec::from_elem(false, n_blocks);
            reachable[RBlockId(0)] = true;
            let mut stack = vec![RBlockId(0)];
            while let Some(b) = stack.pop() {
                func.blocks[b].term.for_each_succ(|succ| {
                    if let Some(slot) = reachable.get_mut(succ) {
                        if !*slot {
                            *slot = true;
                            stack.push(succ);
                        }
                    }
                });
            }
            reachable
        };

        let mut preds: IndexVec<RBlockId, Vec<(RBlockId, &'a [ValueId])>> =
            IndexVec::from_elem(Vec::new(), n_blocks);
        for (pred_id, block) in func.blocks.iter_enumerated() {
            if !reachable[pred_id] {
                continue;
            }
            for (target, args) in block.term.edges() {
                if let Some(list) = preds.get_mut(target) {
                    list.push((pred_id, args));
                }
            }
        }

        let mut single_edge: IndexVec<ValueId, Option<ValueId>> =
            IndexVec::from_elem(None, n_values);
        for (b_id, block) in func.blocks.iter_enumerated() {
            if b_id == RBlockId(0) || !reachable[b_id] {
                continue;
            }
            if let [(pred_id, args)] = preds[b_id].as_slice() {
                if *pred_id != b_id && args.len() == block.params.len() {
                    for (&param, &arg) in block.params.iter().zip(args.iter()) {
                        single_edge[param] = Some(arg);
                    }
                }
            }
        }

        Some(Self {
            func,
            table,
            defs,
            reachable,
            preds,
            single_edge,
        })
    }

    fn def_op(&self, v: ValueId) -> Option<&'a Op> {
        let (b, i) = self.defs.get(v).copied().flatten()?;
        self.func.blocks.get(b)?.op(i)
    }

    fn strip_aliases(&self, mut v: ValueId) -> ValueId {
        for _ in 0..16 {
            if let Some(op) = self.def_op(v) {
                match op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) => v = s,
                    _ => break,
                }
            } else if let Some(src) = self.single_edge.get(v).copied().flatten() {
                v = src;
            } else {
                break;
            }
        }
        v
    }

    fn eval_const_int(&self, start: ValueId) -> Option<(u128, TypeId)> {
        let mut chain: Vec<(bool, u32, u32, TypeId)> = Vec::new();
        let mut cur = start;
        let mut base: Option<(u128, TypeId)> = None;
        for _ in 0..16 {
            if let Some(op) = self.def_op(cur) {
                match op.kind {
                    OpKind::Const(ConstTree::Scalar { bits, bytes }) => {
                        base = Some((mask(bits, bytes), self.func.values[cur].ty));
                        break;
                    }
                    OpKind::Copy(s) | OpKind::Move(s) => cur = s,
                    OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v,
                        from,
                        to,
                    } => {
                        let (from_signed, from_bits) = self.table.int_info(from)?;
                        let (_, to_bits) = self.table.int_info(to)?;
                        chain.push((from_signed, from_bits, to_bits, to));
                        cur = v;
                    }
                    _ => return None,
                }
            } else {
                let src = self.single_edge.get(cur).copied().flatten()?;
                cur = src;
            }
        }
        let (mut val, mut val_ty) = base?;
        for (from_signed, from_bits, to_bits, to) in chain.into_iter().rev() {
            let extended = if from_signed {
                signed_value(val, from_bits) as u128
            } else {
                mask_bits(val, from_bits)
            };
            val = mask_bits(extended, to_bits);
            val_ty = to;
        }
        Some((val, val_ty))
    }

    fn is_signed_one(&self, v: ValueId, target_ty: TypeId) -> bool {
        let Some((true, bits)) = self.table.int_info(target_ty) else {
            return false;
        };
        if bits < 2 {
            return false;
        }
        let Some((val, val_ty)) = self.eval_const_int(v) else {
            return false;
        };
        val_ty == target_ty && signed_value(val, bits) == 1
    }

    /// Collects edge facts `(target_block, x_root, signed_ty)` where entering `target_block`
    /// proves `x_root < some_y` at `signed_ty`.
    fn collect_lt_edge_facts(&self) -> Vec<(RBlockId, ValueId, TypeId)> {
        let mut edge_facts: Vec<(RBlockId, ValueId, TypeId)> = Vec::new();
        for t_id in self.func.blocks.indices().skip(1) {
            if !self.reachable[t_id] || self.preds[t_id].len() != 1 {
                continue;
            }
            let pred_id = self.preds[t_id][0].0;
            if pred_id == t_id {
                continue;
            }
            let RTerm::Switch {
                scrut,
                scrut_ty,
                cases,
                default,
            } = &self.func.blocks[pred_id].term
            else {
                continue;
            };
            let width_bytes = self
                .table
                .int_info(*scrut_ty)
                .map_or(1, |(_, bits)| (bits / 8).max(1) as u8);
            let mut reaches_t = false;
            let mut all_nonzero = true;
            for case in cases {
                if case.target.block == t_id {
                    reaches_t = true;
                    if mask(case.value, width_bytes) == 0 {
                        all_nonzero = false;
                        break;
                    }
                }
            }
            if default.block == t_id {
                reaches_t = true;
                if !cases.iter().any(|case| mask(case.value, width_bytes) == 0) {
                    all_nonzero = false;
                }
            }
            if !reaches_t || !all_nonzero {
                continue;
            }
            let scrut_root = self.strip_aliases(*scrut);
            let Some(scrut_op) = self.def_op(scrut_root) else {
                continue;
            };
            let OpKind::Binary {
                op: cmp_op @ (BinaryOp::Lt | BinaryOp::Gt),
                l,
                r,
                ty: cmp_ty,
            } = scrut_op.kind
            else {
                continue;
            };
            if !matches!(self.table.int_info(cmp_ty), Some((true, bits)) if bits >= 2) {
                continue;
            }
            let x = if cmp_op == BinaryOp::Lt { l } else { r };
            edge_facts.push((t_id, self.strip_aliases(x), cmp_ty));
        }
        edge_facts
    }

    fn collect_proven_candidates(
        &self,
        doms: &Dominators,
        edge_facts: &[(RBlockId, ValueId, TypeId)],
    ) -> (IndexVec<ValueId, Option<StepCandidate>>, bool) {
        let mut candidates: IndexVec<ValueId, Option<StepCandidate>> =
            IndexVec::from_elem(None, self.func.values.len());
        let mut any = false;
        for (b_id, block) in self.func.blocks.iter_enumerated() {
            if !self.reachable[b_id] {
                continue;
            }
            for op in block.all_ops() {
                let (
                    Some(result),
                    OpKind::Binary {
                        op: BinaryOp::AddWithOverflow,
                        l,
                        r,
                        ty,
                    },
                ) = (op.result, &op.kind)
                else {
                    continue;
                };
                if !matches!(self.table.int_info(*ty), Some((true, bits)) if bits >= 2) {
                    continue;
                }
                let l_root = self.strip_aliases(*l);
                let r_root = self.strip_aliases(*r);
                let proven = (self.is_signed_one(*r, *ty)
                    && edge_facts.iter().any(|&(fact_b, fact_x, fact_ty)| {
                        fact_ty == *ty && fact_x == l_root && doms.dominates(fact_b, b_id)
                    }))
                    || (self.is_signed_one(*l, *ty)
                        && edge_facts.iter().any(|&(fact_b, fact_x, fact_ty)| {
                            fact_ty == *ty && fact_x == r_root && doms.dominates(fact_b, b_id)
                        }));
                if proven {
                    candidates[result] = Some(StepCandidate::Pending(*ty));
                    any = true;
                }
            }
        }
        (candidates, any)
    }

    fn validate_candidate_uses(
        &self,
        candidates: &mut IndexVec<ValueId, Option<StepCandidate>>,
    ) -> (IndexVec<ValueId, Option<TypeId>>, bool) {
        for block in &self.func.blocks {
            for op in block.all_ops() {
                op.kind.for_each_use(|used| {
                    let Some(Some(cand)) = candidates.get_mut(used) else {
                        return;
                    };
                    let Some(cand_ty) = cand.ty() else {
                        return;
                    };
                    match (&op.kind, op.result) {
                        (
                            OpKind::Field {
                                base,
                                variant: None,
                                field: 0,
                            },
                            Some(result),
                        ) if *base == used && self.func.values[result].ty == cand_ty => {}
                        (
                            OpKind::Field {
                                base,
                                variant: None,
                                field: 1,
                            },
                            Some(result),
                        ) if *base == used
                            && matches!(
                                self.table.get(self.func.values[result].ty).map(|d| &d.kind),
                                Some(TypeKind::Bool)
                            ) =>
                        {
                            *cand = StepCandidate::Ready(cand_ty);
                        }
                        _ => *cand = StepCandidate::Invalid,
                    }
                });
            }
            block.term.for_each_use(|used| {
                if let Some(Some(cand)) = candidates.get_mut(used) {
                    *cand = StepCandidate::Invalid;
                }
            });
        }
        let mut ready: IndexVec<ValueId, Option<TypeId>> =
            IndexVec::from_elem(None, self.func.values.len());
        let mut any = false;
        for (val, cand) in candidates.iter_enumerated() {
            if let Some(StepCandidate::Ready(ty)) = *cand {
                ready[val] = Some(ty);
                any = true;
            }
        }
        (ready, any)
    }
}

fn rewrite_signed_step_candidates(func: &mut Func, candidates: &IndexVec<ValueId, Option<TypeId>>) {
    for (pair, ty) in candidates.iter_enumerated() {
        if let Some(ty) = *ty {
            func.values[pair].ty = ty;
        }
    }
    for block in &mut func.blocks {
        for op in &mut block.plain_ops {
            if op
                .result
                .is_some_and(|r| candidates.get(r).copied().flatten().is_some())
            {
                if let OpKind::Binary {
                    op: BinaryOp::AddWithOverflow,
                    l,
                    r,
                    ty,
                } = op.kind
                {
                    op.kind = OpKind::Binary {
                        op: BinaryOp::Add,
                        l,
                        r,
                        ty,
                    };
                }
                continue;
            }
            if let OpKind::Field {
                base,
                variant: None,
                field,
            } = op.kind
            {
                if candidates.get(base).copied().flatten().is_some() {
                    op.kind = match field {
                        0 => OpKind::Copy(base),
                        1 => OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 1 }),
                        _ => unreachable!("candidate validation accepted only fields 0 and 1"),
                    };
                }
            }
        }
    }
}

/// Rewrites `AddWithOverflow(x, 1)` at signed `iN` (`N >= 2`) to `Add(x, 1)` + `overflow = false`
/// when dominated by a `Switch` edge proving `x < y` at the same signed type `iN`.
///
/// For any two's-complement signed integer `x < y` (`x, y: iN`), `x <= iN::MAX - 1` and
/// `x >= iN::MIN`, so `x + 1` is strictly within `[iN::MIN + 1, iN::MAX]` and cannot overflow.
/// This removes the `unreachable_unchecked` branch and panic payload inside `Range<iN>::next`.
pub(super) fn fold_signed_lt_step_overflow(
    func: &mut Func,
    table: &TypeTable,
    cfg: &mut CfgCache,
) -> bool {
    let (ready, any_ready) = {
        let Some(cx) = SignedStepCx::build(func, table, cfg.get_cached().map(|c| &c.doms)) else {
            return false;
        };
        let edge_facts = cx.collect_lt_edge_facts();
        if edge_facts.is_empty() {
            return false;
        }
        let doms = cfg.doms(func);
        let (mut candidates, any_cand) = cx.collect_proven_candidates(doms, &edge_facts);
        if !any_cand {
            return false;
        }
        cx.validate_candidate_uses(&mut candidates)
    };
    if !any_ready {
        return false;
    }
    rewrite_signed_step_candidates(func, &ready);
    true
}
