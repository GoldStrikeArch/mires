//! Dominated-guard fact propagation, host-object predicate folding, switch folding with
//! [`ClosedWitness::BranchFold`], and lockstep induction-variable parameter unification.

use std::collections::BTreeMap;

use mires_marker_abi::host::HostIntrinsic;
use mires_object::index_vec::IndexVec;

use crate::jir::repr::{
    BlockTarget, Carrier, CellId, Func, FuncMut, OpKind, Proj, RBlockId, RTerm, Root, ValueId,
};
use crate::jir::semantic::{BinaryOp, ConstTree, TypeId, UnaryOp};
use crate::jir::types::{AdtKind, TypeKind};

use crate::opt::cfg::{mask, Cfg};
use crate::opt::dynamic_witness::{ActualSource, GvnShadowSite, WitnessPass};
use crate::opt::witness::{ClosedWitness, IntBytes};

use super::key::{
    canonical_scalar_bits, host_marker_intrinsic, is_bool_ty, is_cse_result_ty, peeled_desc,
    scrut_byte_width, DiamondArmExpr, DiamondKey, DiamondNativeMapRead, DiamondProj, LoadKey,
    OperandKey, PlaceRoot, ProjKey, PureBinOp, PureCastKind, PureUnaryOp,
};
use super::memory::normalize_place_path;
use super::rewrite::GvnState;
use super::BlockMutation;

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

    /// Recursively constructs a canonical [`DiamondArmExpr`] for a value produced inside a clean
    /// diamond arm block `arm_bb` (or external to `arm_bb` / dominating `split_bb`), recording
    /// whether any memory is read and which local cells are read. Fails closed (`None`) on any
    /// impure, potentially trapping, union, raw-pointer, mutable-borrow, or deeply nested op.
    fn build_diamond_arm_expr(
        &self,
        func: &Func,
        arm_bb: Option<RBlockId>,
        val: ValueId,
        depth: u8,
        reads_mem: &mut bool,
        cells_read: &mut Vec<CellId>,
    ) -> Option<DiamondArmExpr> {
        if depth > 8 {
            return None;
        }
        let v = self.resolve_subst(val);
        let def_in_arm = arm_bb.and_then(|abb| {
            let (def_bb, def_idx) = self.defs.get(v).copied().flatten()?;
            (def_bb == abb).then(|| func.blocks[def_bb].op(def_idx as usize))?
        });
        let Some(op) = def_in_arm else {
            if self.is_mutated(v) {
                return None;
            }
            if let Some(expanded) =
                self.try_expand_live_outer_diamond_load(func, v, depth, reads_mem, cells_read)
            {
                return Some(expanded);
            }
            return Some(DiamondArmExpr::Operand(self.operand_key(func, v)));
        };
        let v_def = func.values[v];
        match &op.kind {
            OpKind::Const(ConstTree::Scalar { bits, width }) => {
                if !is_cse_result_ty(self.table, v_def) {
                    return None;
                }
                Some(DiamondArmExpr::Operand(OperandKey::Const {
                    bits: canonical_scalar_bits(self.table, v_def.ty, *bits, width.bytes()),
                    ty: v_def.ty,
                }))
            }
            OpKind::Const(ConstTree::Unit) => Some(DiamondArmExpr::UnitConst(v_def.ty)),
            OpKind::Const(ConstTree::Str(sid)) => Some(DiamondArmExpr::StrConst(*sid, v_def.ty)),
            OpKind::Const(ConstTree::Address(addr)) => {
                Some(DiamondArmExpr::AddrConst(*addr, v_def.ty))
            }
            OpKind::Copy(src) | OpKind::Move(src) => {
                let src_def = func.values[*src];
                if src_def.ty != v_def.ty || src_def.carrier != v_def.carrier {
                    return None;
                }
                self.build_diamond_arm_expr(func, arm_bb, *src, depth + 1, reads_mem, cells_read)
            }
            OpKind::Binary {
                op: bin,
                l,
                r,
                ty: op_ty,
            } => {
                let pure_op = PureBinOp::from_binary_typed(self.table, *bin, *op_ty)?;
                let le = self.build_diamond_arm_expr(
                    func,
                    arm_bb,
                    *l,
                    depth + 1,
                    reads_mem,
                    cells_read,
                )?;
                let re = self.build_diamond_arm_expr(
                    func,
                    arm_bb,
                    *r,
                    depth + 1,
                    reads_mem,
                    cells_read,
                )?;
                let (canon_op, l_expr, r_expr) = if func.values[*l].ty == func.values[*r].ty {
                    match pure_op {
                        PureBinOp::Gt => (PureBinOp::Lt, re, le),
                        PureBinOp::Ge => (PureBinOp::Le, re, le),
                        _ => (pure_op, le, re),
                    }
                } else {
                    (pure_op, le, re)
                };
                Some(DiamondArmExpr::Binary {
                    op: canon_op,
                    l: Box::new(l_expr),
                    r: Box::new(r_expr),
                    op_ty: *op_ty,
                    res_ty: v_def.ty,
                })
            }
            OpKind::Unary {
                op: un,
                v: inner,
                ty: op_ty,
            } => {
                let inner_e = self.build_diamond_arm_expr(
                    func,
                    arm_bb,
                    *inner,
                    depth + 1,
                    reads_mem,
                    cells_read,
                )?;
                Some(DiamondArmExpr::Unary {
                    op: PureUnaryOp::from(*un),
                    v: Box::new(inner_e),
                    op_ty: *op_ty,
                    res_ty: v_def.ty,
                })
            }
            OpKind::Cast {
                kind,
                v: inner,
                from,
                to,
            } => {
                let pure_kind = PureCastKind::from_cast_typed(self.table, *kind, *from, *to)?;
                let inner_e = self.build_diamond_arm_expr(
                    func,
                    arm_bb,
                    *inner,
                    depth + 1,
                    reads_mem,
                    cells_read,
                )?;
                Some(DiamondArmExpr::Cast {
                    kind: pure_kind,
                    v: Box::new(inner_e),
                    from: *from,
                    to: *to,
                })
            }
            OpKind::VtableEq { fat, vtable } => {
                let fat_e = self.build_diamond_arm_expr(
                    func,
                    arm_bb,
                    *fat,
                    depth + 1,
                    reads_mem,
                    cells_read,
                )?;
                Some(DiamondArmExpr::VtableEq {
                    fat: Box::new(fat_e),
                    vtable: *vtable,
                    res_ty: v_def.ty,
                })
            }
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                let base_ty = func.values[*base].ty;
                if self.table.crosses_transparent_union(base_ty)
                    || matches!(
                        peeled_desc(self.table, base_ty).map(|d| &d.kind),
                        Some(TypeKind::Adt {
                            kind: AdtKind::Union { .. },
                            ..
                        }) | None
                    )
                {
                    return None;
                }
                if self.table.is_indirect(base_ty) {
                    *reads_mem = true;
                }
                let base_e = self.build_diamond_arm_expr(
                    func,
                    arm_bb,
                    *base,
                    depth + 1,
                    reads_mem,
                    cells_read,
                )?;
                Some(DiamondArmExpr::Field {
                    base: Box::new(base_e),
                    variant: *variant,
                    field: *field,
                    ty: v_def.ty,
                })
            }
            OpKind::Discriminant(base) => {
                *reads_mem = true;
                let base_e = self.build_diamond_arm_expr(
                    func,
                    arm_bb,
                    *base,
                    depth + 1,
                    reads_mem,
                    cells_read,
                )?;
                Some(DiamondArmExpr::Discriminant {
                    base: Box::new(base_e),
                    ty: v_def.ty,
                })
            }
            OpKind::Deref(ptr) => {
                let ptr_ty = func.values[*ptr].ty;
                if self.table.crosses_transparent_union(ptr_ty)
                    || !matches!(
                        peeled_desc(self.table, ptr_ty).map(|d| &d.kind),
                        Some(TypeKind::Reference { pointee, .. })
                            if !self.table.crosses_transparent_union(*pointee)
                    )
                {
                    return None;
                }
                *reads_mem = true;
                let ptr_e = self.build_diamond_arm_expr(
                    func,
                    arm_bb,
                    *ptr,
                    depth + 1,
                    reads_mem,
                    cells_read,
                )?;
                Some(DiamondArmExpr::Deref {
                    ptr: Box::new(ptr_e),
                    ty: v_def.ty,
                })
            }
            OpKind::BorrowView {
                root,
                path,
                mutable: false,
            } => self.build_diamond_borrow_expr(
                func,
                arm_bb,
                (*root, path, v_def.ty),
                depth,
                reads_mem,
                cells_read,
            ),
            OpKind::CellLoad(c) => {
                *reads_mem = true;
                cells_read.push(*c);
                Some(DiamondArmExpr::CellLoad {
                    cell: *c,
                    ty: v_def.ty,
                })
            }
            OpKind::NativeMap(m) => self.build_diamond_native_map_expr(
                func,
                arm_bb,
                (m, v_def.ty),
                depth,
                reads_mem,
                cells_read,
            ),
            _ => None,
        }
    }

    fn build_diamond_borrow_expr(
        &self,
        func: &Func,
        arm_bb: Option<RBlockId>,
        borrow: (Root, &[Proj], TypeId),
        depth: u8,
        reads_mem: &mut bool,
        cells_read: &mut Vec<CellId>,
    ) -> Option<DiamondArmExpr> {
        let (root, path, res_ty) = borrow;
        let mut proj_steps = Vec::with_capacity(path.len());
        for &step in path {
            match step {
                Proj::Deref => {
                    *reads_mem = true;
                    proj_steps.push(DiamondProj::Deref);
                }
                Proj::Field { field, ty } => {
                    if self.table.crosses_transparent_union(ty) {
                        return None;
                    }
                    proj_steps.push(DiamondProj::Field { field, ty });
                }
                Proj::Downcast { variant } => {
                    proj_steps.push(DiamondProj::Downcast { variant });
                }
                Proj::ConstantIndex {
                    offset, from_end, ..
                } => {
                    proj_steps.push(DiamondProj::ConstIndex { offset, from_end });
                }
                Proj::Index(idx) => {
                    let idx_e = self.build_diamond_arm_expr(
                        func,
                        arm_bb,
                        idx,
                        depth + 1,
                        reads_mem,
                        cells_read,
                    )?;
                    proj_steps.push(DiamondProj::Index(Box::new(idx_e)));
                }
                Proj::Subslice { .. } => return None,
            }
        }
        match root {
            Root::Cell(c) => {
                *reads_mem = true;
                cells_read.push(c);
                Some(DiamondArmExpr::BorrowCell {
                    cell: c,
                    path: proj_steps,
                    ty: res_ty,
                })
            }
            Root::Value(rv) => {
                let base_e = self.build_diamond_arm_expr(
                    func,
                    arm_bb,
                    rv,
                    depth + 1,
                    reads_mem,
                    cells_read,
                )?;
                // Collapse chained `BorrowView(BorrowView(base, p1), [Deref, p2..])`.
                if proj_steps.first() == Some(&DiamondProj::Deref) {
                    match base_e {
                        DiamondArmExpr::BorrowVal {
                            base: inner_base,
                            path: mut inner_path,
                            ..
                        } => {
                            inner_path.extend(proj_steps.into_iter().skip(1));
                            return Some(DiamondArmExpr::BorrowVal {
                                base: inner_base,
                                path: inner_path,
                                ty: res_ty,
                            });
                        }
                        DiamondArmExpr::BorrowCell {
                            cell,
                            path: mut inner_path,
                            ..
                        } => {
                            inner_path.extend(proj_steps.into_iter().skip(1));
                            return Some(DiamondArmExpr::BorrowCell {
                                cell,
                                path: inner_path,
                                ty: res_ty,
                            });
                        }
                        _ => {}
                    }
                }
                Some(DiamondArmExpr::BorrowVal {
                    base: Box::new(base_e),
                    path: proj_steps,
                    ty: res_ty,
                })
            }
        }
    }

    fn build_diamond_native_map_expr(
        &self,
        func: &Func,
        arm_bb: Option<RBlockId>,
        native_map: (&mires_jir_ssa::repr::NativeMapOp, TypeId),
        depth: u8,
        reads_mem: &mut bool,
        cells_read: &mut Vec<CellId>,
    ) -> Option<DiamondArmExpr> {
        use mires_jir_ssa::repr::NativeMapAction as A;
        let (m, res_ty) = native_map;
        let read = match &m.action {
            A::Len { map } => {
                *reads_mem = true;
                DiamondNativeMapRead::Len(Box::new(self.build_diamond_arm_expr(
                    func,
                    arm_bb,
                    *map,
                    depth + 1,
                    reads_mem,
                    cells_read,
                )?))
            }
            A::IsEmpty { map } => {
                *reads_mem = true;
                DiamondNativeMapRead::IsEmpty(Box::new(self.build_diamond_arm_expr(
                    func,
                    arm_bb,
                    *map,
                    depth + 1,
                    reads_mem,
                    cells_read,
                )?))
            }
            A::SlotIsHit { slot } => DiamondNativeMapRead::SlotIsHit(Box::new(
                self.build_diamond_arm_expr(func, arm_bb, *slot, depth + 1, reads_mem, cells_read)?,
            )),
            A::SlotReadVal { map, slot } => {
                *reads_mem = true;
                DiamondNativeMapRead::SlotReadVal {
                    map: Box::new(self.build_diamond_arm_expr(
                        func,
                        arm_bb,
                        *map,
                        depth + 1,
                        reads_mem,
                        cells_read,
                    )?),
                    slot: Box::new(self.build_diamond_arm_expr(
                        func,
                        arm_bb,
                        *slot,
                        depth + 1,
                        reads_mem,
                        cells_read,
                    )?),
                }
            }
            A::SlotReadRef {
                map,
                slot,
                mutable: false,
            } => {
                *reads_mem = true;
                DiamondNativeMapRead::SlotReadRef {
                    map: Box::new(self.build_diamond_arm_expr(
                        func,
                        arm_bb,
                        *map,
                        depth + 1,
                        reads_mem,
                        cells_read,
                    )?),
                    slot: Box::new(self.build_diamond_arm_expr(
                        func,
                        arm_bb,
                        *slot,
                        depth + 1,
                        reads_mem,
                        cells_read,
                    )?),
                }
            }
            A::Tier1Field { map, field } => {
                *reads_mem = true;
                DiamondNativeMapRead::Tier1Field {
                    map: Box::new(self.build_diamond_arm_expr(
                        func,
                        arm_bb,
                        *map,
                        depth + 1,
                        reads_mem,
                        cells_read,
                    )?),
                    field: *field,
                }
            }
            _ => return None,
        };
        Some(DiamondArmExpr::NativeMapRead {
            op: read,
            ty: res_ty,
        })
    }

    /// Expands an outer (dominating) `OpKind::Field` or `OpKind::Deref` into its canonical
    /// [`DiamondArmExpr`] when the read is either purely functional (non-indirect, unmutated base)
    /// or currently proven live in `self.loads` with zero intervening clobbering writes.
    ///
    /// This unifies equivalent 2-arm diamonds even when one diamond computes `f.a.b` inside its
    /// branch while another reuses an outer-loaded `g = f.a` (`g.b`) across clean CFG regions.
    fn try_expand_live_outer_diamond_load(
        &self,
        func: &Func,
        val: ValueId,
        depth: u8,
        reads_mem: &mut bool,
        cells_read: &mut Vec<CellId>,
    ) -> Option<DiamondArmExpr> {
        if depth >= 8 {
            return None;
        }
        let vk = self.key_val(func, val);
        if self.is_mutated(vk) {
            return None;
        }
        let v_def = func.values[vk];
        let is_live_in_loads = |key: &LoadKey| -> bool {
            self.loads
                .get(key)
                .is_some_and(|&existing| self.key_val(func, existing) == vk)
        };
        match self.def_kind(func, vk)? {
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                let base_k = self.key_val(func, *base);
                let base_ty = func.values[base_k].ty;
                if self.table.crosses_transparent_union(base_ty)
                    || matches!(
                        peeled_desc(self.table, base_ty).map(|d| &d.kind),
                        Some(TypeKind::Adt {
                            kind: AdtKind::Union { .. },
                            ..
                        }) | None
                    )
                {
                    return None;
                }
                if self.table.is_indirect(base_ty) {
                    let mut path = Vec::with_capacity(if variant.is_some() { 2 } else { 1 });
                    if let Some(v) = *variant {
                        path.push(ProjKey::Downcast { variant: v });
                    }
                    path.push(ProjKey::Field {
                        field: *field,
                        ty: v_def.ty,
                    });
                    let place_key = LoadKey::Place {
                        root: PlaceRoot::Value(base_k),
                        path,
                        ty: v_def.ty,
                    };
                    let live = is_live_in_loads(&place_key)
                        || self
                            .alias_place_load_key(func, &place_key)
                            .is_some_and(|ak| is_live_in_loads(&ak))
                        || (variant.is_none()
                            && self.deref_alias.get(&base_k).is_some_and(|(ar, ap)| {
                                let mut full_path = Vec::with_capacity(ap.len() + 1);
                                full_path.extend_from_slice(ap);
                                full_path.push(ProjKey::Field {
                                    field: *field,
                                    ty: v_def.ty,
                                });
                                normalize_place_path(func, self.table, *ar, &mut full_path);
                                is_live_in_loads(&LoadKey::IndirectObjectField {
                                    root: *ar,
                                    path: full_path,
                                    ty: v_def.ty,
                                })
                            }));
                    if !live {
                        return None;
                    }
                    *reads_mem = true;
                } else if self.is_mutated(base_k) {
                    return None;
                }
                let base_e = self.build_diamond_arm_expr(
                    func,
                    None,
                    base_k,
                    depth + 1,
                    reads_mem,
                    cells_read,
                )?;
                Some(DiamondArmExpr::Field {
                    base: Box::new(base_e),
                    variant: *variant,
                    field: *field,
                    ty: v_def.ty,
                })
            }
            OpKind::Deref(ptr) => {
                let ptr_k = self.key_val(func, *ptr);
                let ptr_ty = func.values[ptr_k].ty;
                if self.table.crosses_transparent_union(ptr_ty)
                    || !matches!(
                        peeled_desc(self.table, ptr_ty).map(|d| &d.kind),
                        Some(TypeKind::Reference { pointee, .. })
                            if !self.table.crosses_transparent_union(*pointee)
                    )
                {
                    return None;
                }
                let (root, path) = self.resolve_safe_deref_place(func, ptr_k)?;
                let place_key = LoadKey::Place {
                    root,
                    path,
                    ty: v_def.ty,
                };
                let live = is_live_in_loads(&place_key)
                    || self
                        .alias_place_load_key(func, &place_key)
                        .is_some_and(|ak| is_live_in_loads(&ak));
                if !live {
                    return None;
                }
                *reads_mem = true;
                let ptr_e = self.build_diamond_arm_expr(
                    func,
                    None,
                    ptr_k,
                    depth + 1,
                    reads_mem,
                    cells_read,
                )?;
                Some(DiamondArmExpr::Deref {
                    ptr: Box::new(ptr_e),
                    ty: v_def.ty,
                })
            }
            _ => None,
        }
    }

    /// Deduplicates identical dominating pure/read-only 2-arm diamond merges
    /// (`Switch(scrut) -> arm_a(expr_a) | arm_b(expr_b) -> join(phi)`) when no clobbering memory
    /// write intervenes between the first and subsequent diamonds.
    pub(super) fn try_cse_diamond_params(
        &mut self,
        func: &Func,
        cfg: &Cfg,
        block_mutations: &IndexVec<RBlockId, BlockMutation>,
        bb: RBlockId,
    ) {
        if bb.0 == 0 || func.blocks[bb].params.is_empty() || self.shadow_blocks.contains(&bb) {
            return;
        }
        let Some(idom) = cfg.doms.idom[bb] else {
            return;
        };
        let RTerm::Switch {
            scrut,
            scrut_ty,
            cases,
            default,
        } = &func.blocks[idom].term
        else {
            return;
        };
        let [only_case] = cases.as_slice() else {
            return;
        };
        let Some(scrut_bytes) = scrut_byte_width(self.table, *scrut_ty) else {
            return;
        };
        if only_case.target.block == default.block {
            return;
        }

        let resolve_arm = |tgt: &BlockTarget| -> Option<(Option<RBlockId>, Vec<ValueId>)> {
            if tgt.block == bb {
                return Some((None, tgt.args.clone()));
            }
            let arm_bb = tgt.block;
            if !func.blocks[arm_bb].params.is_empty()
                || block_mutations[arm_bb] != BlockMutation::Clean
            {
                return None;
            }
            let mut arm_preds = cfg.reachable_preds(arm_bb);
            if !matches!((arm_preds.next(), arm_preds.next()), (Some(p), None) if p == idom) {
                return None;
            }
            let RTerm::Goto(goto_tgt) = &func.blocks[arm_bb].term else {
                return None;
            };
            (goto_tgt.block == bb).then_some((Some(arm_bb), goto_tgt.args.clone()))
        };

        let Some((case_arm, case_args)) = resolve_arm(&only_case.target) else {
            return;
        };
        let Some((def_arm, def_args)) = resolve_arm(default) else {
            return;
        };
        let src_a = case_arm.unwrap_or(idom);
        let src_b = def_arm.unwrap_or(idom);
        if src_a == src_b {
            return;
        }
        let mut join_preds = cfg.reachable_preds(bb);
        let (Some(p0), Some(p1), None) = (join_preds.next(), join_preds.next(), join_preds.next())
        else {
            return;
        };
        if !((p0 == src_a && p1 == src_b) || (p0 == src_b && p1 == src_a)) {
            return;
        }

        let mut scrut_key = self.key_val(func, *scrut);
        let mut case_val = mask(only_case.value, scrut_bytes.as_u8());
        let (mut then_arm, mut then_args) = (case_arm, case_args);
        let (mut else_arm, mut else_args) = (def_arm, def_args);
        if is_bool_ty(self.table, *scrut_ty) {
            if case_val == 0 {
                case_val = 1;
                std::mem::swap(&mut then_arm, &mut else_arm);
                std::mem::swap(&mut then_args, &mut else_args);
            }
            // Canonicalize `if (!b) A else B` into `if (b) B else A`.
            if case_val == 1 {
                if let Some(OpKind::Unary {
                    op: UnaryOp::Not,
                    v: inner,
                    ty,
                }) = self.def_kind(func, scrut_key)
                {
                    if is_bool_ty(self.table, *ty) {
                        scrut_key = self.key_val(func, *inner);
                        std::mem::swap(&mut then_arm, &mut else_arm);
                        std::mem::swap(&mut then_args, &mut else_args);
                    }
                }
            }
        }

        for (pos, &param) in func.blocks[bb].params.iter().enumerate() {
            let param_def = func.values[param];
            if !self.can_share_val(func, param)
                || !is_cse_result_ty(self.table, param_def)
                || self.shadow_vals.contains(&param)
                || matches!(
                    peeled_desc(self.table, param_def.ty).map(|d| &d.kind),
                    Some(TypeKind::Reference { mutable: true, .. })
                )
            {
                continue;
            }
            let (Some(&t_arg), Some(&e_arg)) = (then_args.get(pos), else_args.get(pos)) else {
                continue;
            };
            let mut reads_mem = false;
            let mut cells_read = Vec::new();
            let Some(then_expr) = self.build_diamond_arm_expr(
                func,
                then_arm,
                t_arg,
                0,
                &mut reads_mem,
                &mut cells_read,
            ) else {
                continue;
            };
            let Some(else_expr) = self.build_diamond_arm_expr(
                func,
                else_arm,
                e_arg,
                0,
                &mut reads_mem,
                &mut cells_read,
            ) else {
                continue;
            };
            let key = DiamondKey {
                scrut: scrut_key,
                scrut_ty: *scrut_ty,
                case_val,
                then_expr,
                else_expr,
                res_ty: param_def.ty,
            };
            if !reads_mem {
                if let Some(&existing) = self.diamond_exprs.get(&key) {
                    let target = self.resolve_subst(existing);
                    if target != param
                        && func.values[target].ty == param_def.ty
                        && func.values[target].carrier == param_def.carrier
                    {
                        self.record_subst(func, param, target);
                    }
                } else {
                    self.diamond_exprs.insert(key, param);
                }
            } else {
                cells_read.sort_unstable_by_key(|c| c.0);
                cells_read.dedup();
                if let Some(&(existing, _)) = self.diamond_loads.get(&key) {
                    let target = self.resolve_subst(existing);
                    if target != param
                        && func.values[target].ty == param_def.ty
                        && func.values[target].carrier == param_def.carrier
                    {
                        self.record_subst(func, param, target);
                        if self.can_emit_gvn_shadow(func, param, target) {
                            self.changed = true;
                            self.shadow_checks.push(GvnShadowSite {
                                pass: WitnessPass::Gvn,
                                block: bb,
                                anchor_val: param,
                                actual: ActualSource::Existing(param),
                                expected: target,
                                ty: param_def.ty,
                                origin: param_def.origin,
                            });
                        }
                    }
                } else {
                    self.diamond_loads.insert(key, (param, cells_read));
                }
            }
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
