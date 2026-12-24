//! Dominated-guard fact propagation, host-object predicate folding, switch folding with
//! [`ClosedWitness::BranchFold`], and lockstep induction-variable parameter unification.

use std::collections::BTreeMap;

use mires_marker_abi::host::HostIntrinsic;

use crate::jir::repr::{Carrier, Func, FuncMut, OpKind, RBlockId, RTerm, ValueId};
use crate::jir::semantic::{BinaryOp, ConstTree, TypeId, UnaryOp};

use crate::opt::cfg::{mask, Cfg};
use crate::opt::witness::{ClosedWitness, IntBytes};

use super::key::{host_marker_intrinsic, is_bool_ty, scrut_byte_width, OperandKey};
use super::rewrite::GvnState;

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
enum IvStep {
    Unchanged,
    Add(OperandKey),
    Sub(OperandKey),
}

impl GvnState<'_> {
    fn scalar_const_bits(&self, func: &Func, v: ValueId) -> Option<u128> {
        match self.def_kind(func, v) {
            Some(OpKind::Const(ConstTree::Scalar { bits, .. })) => Some(*bits),
            _ => None,
        }
    }

    pub(super) fn record_known_value(
        &mut self,
        func: &Func,
        key: ValueId,
        bits: u128,
        bytes: IntBytes,
    ) {
        self.record_known_value_depth(func, key, bits, bytes, 0);
    }

    fn record_known_value_depth(
        &mut self,
        func: &Func,
        key: ValueId,
        bits: u128,
        bytes: IntBytes,
        depth: u8,
    ) {
        self.known_val.insert(key, (bits, bytes));
        if bytes != IntBytes::B1 || depth >= 2 {
            return;
        }
        match self.def_kind(func, key) {
            Some(OpKind::Unary {
                op: UnaryOp::Not,
                v,
                ty,
            }) if is_bool_ty(self.table, *ty) => {
                let inner = self.key_val(func, *v);
                self.record_known_value_depth(
                    func,
                    inner,
                    u128::from(bits == 0),
                    IntBytes::B1,
                    depth + 1,
                );
            }
            Some(OpKind::Binary {
                op: bin @ (BinaryOp::Eq | BinaryOp::Ne),
                l,
                r,
                ty,
            }) if (*bin == BinaryOp::Eq && bits == 1) || (*bin == BinaryOp::Ne && bits == 0) => {
                let Some(elem_bytes) = scrut_byte_width(self.table, *ty) else {
                    return;
                };
                let l_val = *l;
                let r_val = *r;
                let (var, c_val, c_bits) = match (
                    self.scalar_const_bits(func, l_val),
                    self.scalar_const_bits(func, r_val),
                ) {
                    (None, Some(cb)) => (l_val, r_val, cb),
                    (Some(cb), None) => (r_val, l_val, cb),
                    _ => return,
                };
                let masked = mask(c_bits, elem_bytes.as_u8());
                let var_key = self.key_val(func, var);
                self.known_val.insert(var_key, (masked, elem_bytes));
                self.known_val.insert(c_val, (masked, elem_bytes));
                if var != c_val
                    && self.can_share_val(func, var)
                    && self.can_share_val(func, c_val)
                    && func.values[var].ty == func.values[c_val].ty
                    && func.values[var].carrier == func.values[c_val].carrier
                {
                    self.record_subst(func, var, c_val);
                    if var_key != var
                        && var_key != c_val
                        && self.can_share_val(func, var_key)
                        && func.values[var_key].ty == func.values[c_val].ty
                        && func.values[var_key].carrier == func.values[c_val].carrier
                    {
                        self.record_subst(func, var_key, c_val);
                    }
                }
            }
            Some(OpKind::Call {
                callee,
                semantic,
                args,
                ..
            }) if bits == 1
                && args.len() == 1
                && self
                    .interns
                    .and_then(|i| host_marker_intrinsic(callee, semantic, i))
                    == Some(HostIntrinsic::IsObject) =>
            {
                let arg = args[0];
                let arg_key = self.key_val(func, arg);
                self.known_host_obj.insert(arg_key, true);
                if arg != arg_key {
                    self.known_host_obj.insert(arg, true);
                }
            }
            _ => {}
        }
    }

    /// Folds dominated `HostIntrinsic` type predicates on values already proven to satisfy
    /// `HostIntrinsic::IsObject(v) == true` (`typeof v === "object" && v !== null`).
    pub(super) fn try_fold_known_host_predicate(
        &mut self,
        func: &mut FuncMut<'_>,
        bb: RBlockId,
        idx: usize,
        op_result: Option<ValueId>,
    ) -> bool {
        if self.known_host_obj.is_empty() {
            return false;
        }
        let (Some(res), Some(interns)) = (op_result, self.interns) else {
            return false;
        };
        if self.is_excluded(res) || !is_bool_ty(self.table, func.values[res].ty) {
            return false;
        }
        let OpKind::Call {
            callee,
            semantic,
            args,
            ..
        } = &func.blocks[bb].plain_ops[idx].kind
        else {
            return false;
        };
        if args.len() != 1 {
            return false;
        }
        let Some(intrinsic) = host_marker_intrinsic(callee, semantic, interns) else {
            return false;
        };
        let vk = self.key_val(func, args[0]);
        if self.known_host_obj.get(vk) != Some(true)
            && self.known_host_obj.get(args[0]) != Some(true)
        {
            return false;
        }
        let folded = match intrinsic {
            HostIntrinsic::IsObject => Some(true),
            HostIntrinsic::IsNull
            | HostIntrinsic::IsUndefined
            | HostIntrinsic::IsBoolean
            | HostIntrinsic::IsNumber
            | HostIntrinsic::IsInteger
            | HostIntrinsic::IsBigInt
            | HostIntrinsic::IsString
            | HostIntrinsic::IsFunction => Some(false),
            _ => None,
        };
        let Some(val) = folded else {
            return false;
        };
        let bits = u128::from(val);
        func.plain_ops_mut(bb)[idx].kind = OpKind::Const(ConstTree::Scalar {
            bits,
            width: crate::jir::types::IntWidth::W8,
        });
        self.known_val.insert(res, (bits, IntBytes::B1));
        self.changed = true;
        true
    }

    fn classify_iv_step(
        &self,
        func: &Func,
        param: ValueId,
        ty: TypeId,
        arg: ValueId,
    ) -> Option<IvStep> {
        let karg = self.key_val(func, arg);
        if karg == param {
            return Some(IvStep::Unchanged);
        }
        let match_add = |l: ValueId, r: ValueId| -> Option<IvStep> {
            if self.key_val(func, l) == param {
                Some(IvStep::Add(self.operand_key(func, r)))
            } else if self.key_val(func, r) == param {
                Some(IvStep::Add(self.operand_key(func, l)))
            } else {
                None
            }
        };
        let match_sub = |l: ValueId, r: ValueId| -> Option<IvStep> {
            if self.key_val(func, l) == param {
                Some(IvStep::Sub(self.operand_key(func, r)))
            } else {
                None
            }
        };
        match self.def_kind(func, karg)? {
            OpKind::Binary {
                op: BinaryOp::Add | BinaryOp::AddUnchecked,
                l,
                r,
                ty: op_ty,
            } if *op_ty == ty => match_add(*l, *r),
            OpKind::Binary {
                op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                l,
                r,
                ty: op_ty,
            } if *op_ty == ty => match_sub(*l, *r),
            OpKind::Field {
                base,
                variant: None,
                field: 0,
            } => match self.def_kind(func, self.key_val(func, *base))? {
                OpKind::Binary {
                    op: BinaryOp::AddWithOverflow,
                    l,
                    r,
                    ty: op_ty,
                } if *op_ty == ty => match_add(*l, *r),
                OpKind::Binary {
                    op: BinaryOp::SubWithOverflow,
                    l,
                    r,
                    ty: op_ty,
                } if *op_ty == ty => match_sub(*l, *r),
                _ => None,
            },
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 2
                    && func.values[args[0]].ty == ty
                    && func.values[args[1]].ty == ty =>
            {
                match self.interns.and_then(|i| i.str(*name)) {
                    Some("wrapping_add" | "unchecked_add") => match_add(args[0], args[1]),
                    Some("wrapping_sub" | "unchecked_sub") => match_sub(args[0], args[1]),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Unifies congruent lockstep loop-header induction-variable block parameters `(p1, p2)`
    /// that have identical integer type, identical entry arguments on every non-back-edge, and
    /// identical single-step `± k` (or unchanged) recurrences on every back-edge.
    pub(super) fn unify_lockstep_iv_params(&mut self, func: &Func, cfg: &Cfg, bb: RBlockId) {
        if bb.0 == 0 || func.blocks[bb].params.len() < 2 {
            return;
        }
        let mut entry_edges: Vec<&[ValueId]> = Vec::new();
        let mut back_edges: Vec<&[ValueId]> = Vec::new();
        for pred in cfg.reachable_preds(bb) {
            let is_back = cfg.doms.dominates(bb, pred);
            for (target, args) in func.blocks[pred].term.edges() {
                if target != bb {
                    continue;
                }
                if is_back {
                    back_edges.push(args);
                } else {
                    entry_edges.push(args);
                }
            }
        }
        if entry_edges.is_empty() || back_edges.is_empty() {
            return;
        }

        type LockstepKey = (TypeId, Vec<OperandKey>, Vec<IvStep>);
        let mut seen: BTreeMap<LockstepKey, ValueId> = BTreeMap::new();
        let mut unified: Vec<(ValueId, ValueId)> = Vec::new();
        for (pos, &param) in func.blocks[bb].params.iter().enumerate() {
            let def = func.values[param];
            if def.carrier != Carrier::Baseline
                || self.table.int_info(def.ty).is_none()
                || self.is_excluded(param)
                || self.shadow_vals.contains(&param)
            {
                continue;
            }
            let mut entry_keys = Vec::with_capacity(entry_edges.len());
            let mut ok = true;
            for args in &entry_edges {
                let Some(&a) = args.get(pos) else {
                    ok = false;
                    break;
                };
                entry_keys.push(self.operand_key(func, a));
            }
            if !ok {
                continue;
            }
            let mut back_steps = Vec::with_capacity(back_edges.len());
            for args in &back_edges {
                let Some(&a) = args.get(pos) else {
                    ok = false;
                    break;
                };
                let Some(step) = self.classify_iv_step(func, param, def.ty, a) else {
                    ok = false;
                    break;
                };
                back_steps.push(step);
            }
            if !ok {
                continue;
            }
            let key = (def.ty, entry_keys, back_steps);
            if let Some(&canon_param) = seen.get(&key) {
                unified.push((param, canon_param));
            } else {
                seen.insert(key, param);
            }
        }
        for (param, canon_param) in unified {
            self.record_subst(func, param, canon_param);
        }
    }

    pub(super) fn try_fold_switch(
        &self,
        func: &Func,
        bb: RBlockId,
    ) -> Option<(RBlockId, Vec<ValueId>, ClosedWitness)> {
        if self.shadow_blocks.contains(&bb) {
            return None;
        }
        let RTerm::Switch {
            scrut,
            scrut_ty,
            cases,
            default,
        } = &func.blocks[bb].term
        else {
            return None;
        };
        let expected_bytes = scrut_byte_width(self.table, *scrut_ty)?;
        let scrut_key = self.key_val(func, *scrut);
        let (bits, bytes) = self.known_val.get(scrut_key)?;
        if bytes != expected_bytes {
            return None;
        }
        let value = mask(bits, bytes.as_u8());
        let (target, args) = cases
            .iter()
            .find(|case| mask(case.value, bytes.as_u8()) == value)
            .map(|case| (case.target.block, case.target.args.clone()))
            .unwrap_or_else(|| (default.block, default.args.clone()));
        let witness = ClosedWitness::BranchFold {
            scrut: bits,
            bytes,
            cases: cases
                .iter()
                .map(|case| (case.value, case.target.block))
                .collect(),
            default: default.block,
            taken: target,
        };
        Some((target, args, witness))
    }

    pub(super) fn switch_edge_fact(
        &self,
        func: &Func,
        bb: RBlockId,
        child: RBlockId,
    ) -> Option<(ValueId, u128, IntBytes)> {
        if self.shadow_blocks.contains(&bb) {
            return None;
        }
        let RTerm::Switch {
            scrut,
            scrut_ty,
            cases,
            default,
        } = &func.blocks[bb].term
        else {
            return None;
        };
        let bytes = scrut_byte_width(self.table, *scrut_ty)?;
        let scrut_key = self.key_val(func, *scrut);
        let default_matches = default.block == child;

        let mut matched_case: Option<u128> = None;
        let mut multiple_cases = false;
        for case in cases {
            if case.target.block != child {
                continue;
            }
            let masked = mask(case.value, bytes.as_u8());
            match matched_case {
                None => matched_case = Some(masked),
                Some(prev) if prev == masked => {}
                Some(_) => {
                    multiple_cases = true;
                    break;
                }
            }
        }

        if !default_matches {
            return (!multiple_cases)
                .then_some(matched_case)
                .flatten()
                .map(|val| (scrut_key, val, bytes));
        }
        if matched_case.is_some() {
            return None;
        }
        // Unique `default` entry for a `bool` switch determines the exact opposite truth value
        // when the explicit cases cover exactly one of `{0, 1}`.
        if is_bool_ty(self.table, *scrut_ty) {
            let handles_false = cases.iter().any(|case| mask(case.value, 1) == 0);
            let handles_true = cases.iter().any(|case| mask(case.value, 1) == 1);
            if handles_false && !handles_true {
                return Some((scrut_key, 1, IntBytes::B1));
            }
            if handles_true && !handles_false {
                return Some((scrut_key, 0, IntBytes::B1));
            }
        }
        None
    }
}
