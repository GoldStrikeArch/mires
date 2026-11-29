//! Checked arithmetic lowering normalizations: unsigned `AddWithOverflow` tuple splitting and
//! dominance-proven signed step overflow folding.

use std::collections::BTreeMap;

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
    struct Candidate {
        lhs: ValueId,
        ty: TypeId,
        origin: crate::jir::origin::OriginId,
        bool_ty: Option<TypeId>,
        projected: bool,
        valid: bool,
    }

    let mut candidates: BTreeMap<ValueId, Candidate> = BTreeMap::new();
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
            candidates.insert(
                result,
                Candidate {
                    lhs: *l,
                    ty: *ty,
                    origin: op.origin,
                    bool_ty: None,
                    projected: false,
                    valid: true,
                },
            );
        }
    }
    if candidates.is_empty() {
        return false;
    }

    for block in &func.blocks {
        for op in block.all_ops() {
            op.kind.for_each_use(|used| {
                let Some(candidate) = candidates.get_mut(&used) else {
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
                    ) if *base == used && func.values[result].ty == candidate.ty => {
                        candidate.projected = true;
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
                        candidate.projected = true;
                        candidate.valid &= candidate.bool_ty.is_none_or(|known| known == ty);
                        candidate.bool_ty = Some(ty);
                    }
                    _ => candidate.valid = false,
                }
            });
        }
        block.term.for_each_use(|used| {
            if let Some(candidate) = candidates.get_mut(&used) {
                candidate.valid = false;
            }
        });
    }
    candidates.retain(|_, candidate| candidate.valid && candidate.projected);
    if candidates.is_empty() {
        return false;
    }

    let mut overflow_values: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    for (pair, candidate) in &candidates {
        func.values[*pair].ty = candidate.ty;
        if let Some(bool_ty) = candidate.bool_ty {
            let overflow = func.push_value(bool_ty, Carrier::Baseline, candidate.origin);
            overflow_values.insert(*pair, overflow);
        }
    }

    for block in &mut func.blocks {
        let mut rewritten = Vec::with_capacity(block.plain_ops.len() + overflow_values.len());
        for mut op in std::mem::take(&mut block.plain_ops) {
            let result = op.result;
            if let Some(pair) = result.filter(|pair| candidates.contains_key(pair)) {
                let candidate = candidates[&pair];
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
                if let Some(overflow) = overflow_values.get(&pair).copied() {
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
                if candidates.contains_key(&base) {
                    op.kind = match field {
                        0 => OpKind::Copy(base),
                        1 => OpKind::Copy(overflow_values[&base]),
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
struct SignedStepCandidate {
    ty: TypeId,
    has_ovf_proj: bool,
    valid: bool,
}

struct SignedStepCx<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    defs: Vec<Option<(RBlockId, usize)>>,
    reachable: Vec<bool>,
    preds: Vec<Vec<(RBlockId, Vec<ValueId>)>>,
    single_edge: Vec<Option<ValueId>>,
}

impl<'a> SignedStepCx<'a> {
    fn build(
        func: &'a Func,
        table: &'a TypeTable,
        cached_doms: Option<&Dominators>,
    ) -> Option<Self> {
        let n_values = func.values.len();
        let n_blocks = func.blocks.len();
        if n_blocks == 0 {
            return None;
        }

        let mut has_signed_add_ovf = false;
        let mut defs: Vec<Option<(RBlockId, usize)>> = vec![None; n_values];
        for (b_id, block) in func.blocks.iter_enumerated() {
            for (op_idx, op) in block.all_ops().enumerate() {
                if let Some(result) = op.result {
                    defs[result.0 as usize] = Some((b_id, op_idx));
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

        let reachable = if let Some(doms) = cached_doms {
            (0..n_blocks)
                .map(|i| doms.is_reachable(RBlockId(i as u32)))
                .collect()
        } else {
            let mut reachable = vec![false; n_blocks];
            reachable[0] = true;
            let mut stack = vec![RBlockId(0)];
            while let Some(b) = stack.pop() {
                func.blocks[b].term.for_each_succ(|succ| {
                    let s = succ.0 as usize;
                    if s < n_blocks && !reachable[s] {
                        reachable[s] = true;
                        stack.push(succ);
                    }
                });
            }
            reachable
        };

        let mut preds: Vec<Vec<(RBlockId, Vec<ValueId>)>> = vec![Vec::new(); n_blocks];
        for (pred_id, block) in func.blocks.iter_enumerated() {
            if !reachable[pred_id.0 as usize] {
                continue;
            }
            for (target, args) in block.term.edges() {
                let t = target.0 as usize;
                if t < n_blocks {
                    preds[t].push((pred_id, args.to_vec()));
                }
            }
        }

        let mut single_edge: Vec<Option<ValueId>> = vec![None; n_values];
        for (b_id, block) in func.blocks.iter_enumerated() {
            let b_idx = b_id.0 as usize;
            if b_idx == 0 || !reachable[b_idx] {
                continue;
            }
            if let [(pred_id, args)] = preds[b_idx].as_slice() {
                if *pred_id != b_id && args.len() == block.params.len() {
                    for (&param, &arg) in block.params.iter().zip(args.iter()) {
                        single_edge[param.0 as usize] = Some(arg);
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
        let (b, i) = self.defs.get(v.0 as usize).copied().flatten()?;
        self.func.blocks.get(b)?.op(i)
    }

    fn strip_aliases(&self, mut v: ValueId) -> ValueId {
        for _ in 0..16 {
            if let Some(op) = self.def_op(v) {
                match op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) => v = s,
                    _ => break,
                }
            } else if let Some(src) = self.single_edge.get(v.0 as usize).copied().flatten() {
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
                let src = self.single_edge.get(cur.0 as usize).copied().flatten()?;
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
        for t_idx in 1..self.func.blocks.len() {
            if !self.reachable[t_idx] || self.preds[t_idx].len() != 1 {
                continue;
            }
            let t_id = RBlockId(t_idx as u32);
            let pred_id = self.preds[t_idx][0].0;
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
            for (val, target, _) in cases {
                if *target == t_id {
                    reaches_t = true;
                    if mask(*val, width_bytes) == 0 {
                        all_nonzero = false;
                        break;
                    }
                }
            }
            if default.0 == t_id {
                reaches_t = true;
                if !cases.iter().any(|(val, _, _)| mask(*val, width_bytes) == 0) {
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
    ) -> BTreeMap<ValueId, SignedStepCandidate> {
        let mut candidates: BTreeMap<ValueId, SignedStepCandidate> = BTreeMap::new();
        for (b_idx, block) in self.func.blocks.iter().enumerate() {
            if !self.reachable[b_idx] {
                continue;
            }
            let b_id = RBlockId(b_idx as u32);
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
                    candidates.insert(
                        result,
                        SignedStepCandidate {
                            ty: *ty,
                            has_ovf_proj: false,
                            valid: true,
                        },
                    );
                }
            }
        }
        candidates
    }

    fn validate_candidate_uses(&self, candidates: &mut BTreeMap<ValueId, SignedStepCandidate>) {
        for block in &self.func.blocks {
            for op in block.all_ops() {
                op.kind.for_each_use(|used| {
                    let Some(cand) = candidates.get_mut(&used) else {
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
                        ) if *base == used && self.func.values[result].ty == cand.ty => {}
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
                            cand.has_ovf_proj = true;
                        }
                        _ => cand.valid = false,
                    }
                });
            }
            block.term.for_each_use(|used| {
                if let Some(cand) = candidates.get_mut(&used) {
                    cand.valid = false;
                }
            });
        }
        candidates.retain(|_, cand| cand.valid && cand.has_ovf_proj);
    }
}

fn rewrite_signed_step_candidates(
    func: &mut Func,
    candidates: &BTreeMap<ValueId, SignedStepCandidate>,
) {
    for (&pair, cand) in candidates {
        func.values[pair].ty = cand.ty;
    }
    for block in &mut func.blocks {
        for op in block.all_ops_mut() {
            if let Some(_pair) = op.result.filter(|r| candidates.contains_key(r)) {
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
                if candidates.contains_key(&base) {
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
    let candidates = {
        let Some(cx) = SignedStepCx::build(func, table, cfg.get_cached().map(|c| &c.doms)) else {
            return false;
        };
        let edge_facts = cx.collect_lt_edge_facts();
        if edge_facts.is_empty() {
            return false;
        }
        let doms = cfg.doms(func);
        let mut candidates = cx.collect_proven_candidates(doms, &edge_facts);
        if candidates.is_empty() {
            return false;
        }
        cx.validate_candidate_uses(&mut candidates);
        candidates
    };
    if candidates.is_empty() {
        return false;
    }
    rewrite_signed_step_candidates(func, &candidates);
    true
}
