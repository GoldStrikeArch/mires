//! Path-sensitive correlated-branch provenance refinement for `dealloc`/`realloc` sinks.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::jir::decline::Decline;
use mires_jir_ssa::repr::{
    BlockTarget, Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId,
};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{BinaryOp, CastKind, ConstTree, DropGlue, UnaryOp};
use mires_object::jir::types::{IntWidth, TypeId, TypeKind};

use crate::analysis::graph::Lattice;
use crate::analysis::reach::InterceptedOpPolicy;
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;
use crate::opt::cfg::Cfg;
use crate::plan::pod_flat::PodFlatPlan;

use super::dyn_bytes::{is_fieldless_enum_to_thin_raw_ptr, is_wide_to_byte_scale_cast};
use super::prov::{
    adt_target_and_single_field, is_intercepted_tier_a_call, is_single_field_wrapper,
    refine_prov_tuple_elem, trace_immutable_aggregate_field, FnProvInfo,
};
use super::{AdtTarget, KnownProv, PtrProv};
use crate::analysis::heap::{item_std_op, peel_ptr_pointee};

const MAX_REFINE_CALL_DEPTH: u8 = 2;
const MAX_CONST_CALL_DEPTH: u8 = 4;

pub(super) struct RefineCx<'a, F> {
    pub(super) link_table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) funcs: &'a BTreeMap<JsName, Result<F, Decline>>,
    pub(super) policy: InterceptedOpPolicy,
    pub(super) prov_info_map: &'a BTreeMap<JsName, FnProvInfo>,
    pub(super) val_prov_map: &'a BTreeMap<JsName, Vec<PtrProv>>,
    pub(super) pod_flat: Option<&'a PodFlatPlan>,
}

/// Lightweight per-function handle grouping CFG and definition tables for predicate refinement.
#[derive(Clone, Copy)]
struct FnRefineEnv<'a> {
    func: &'a Func,
    interns: &'a Interns,
    cfg: &'a Cfg,
    prov_info: &'a FnProvInfo,
    param_defs: &'a [Option<(RBlockId, usize)>],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PredOrigin {
    DerefSite(RBlockId, usize),
    EntryParam,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StructuralFieldPred {
    base_ptr: ValueId,
    pointee_ty: TypeId,
    origin: PredOrigin,
    field_idx: u32,
    int_ty: (bool, IntWidth),
    cmp_op: BinaryOp,
    rhs_const: u128,
    expect_true: bool,
}

fn build_param_defs(func: &Func) -> Vec<Option<(RBlockId, usize)>> {
    let mut param_defs: Vec<Option<(RBlockId, usize)>> = vec![None; func.values.len()];
    for (bb, block) in func.blocks.iter_enumerated() {
        for (p_idx, &bp) in block.params.iter().enumerate() {
            param_defs[bp.0 as usize] = Some((bb, p_idx));
        }
    }
    param_defs
}

impl<'a> FnRefineEnv<'a> {
    fn single_pred_incoming_arg(&self, v: ValueId) -> Option<ValueId> {
        let (blk, pos) = self.param_defs.get(v.0 as usize).copied().flatten()?;
        if blk == RBlockId(0) || self.cfg.preds[blk].len() != 1 {
            return None;
        }
        let pred = self.cfg.preds[blk][0];
        if pred == blk {
            return None;
        }
        let mut unique_arg: Option<ValueId> = None;
        for (target, args) in self.func.blocks[pred].term.edges() {
            if target == blk {
                let &arg = args.get(pos)?;
                match unique_arg {
                    None => unique_arg = Some(arg),
                    Some(prev) if prev == arg => {}
                    Some(_) => return None,
                }
            }
        }
        unique_arg
    }

    fn eval_const_u128<F: std::borrow::Borrow<Func>>(
        &self,
        cx: &RefineCx<'_, F>,
        mut cur: ValueId,
        call_depth: u8,
    ) -> Option<u128> {
        let mut visited: BTreeSet<ValueId> = BTreeSet::new();
        for _ in 0..12 {
            if !visited.insert(cur) {
                return None;
            }
            if let Some((bb, oi)) = self
                .prov_info
                .op_defs
                .get(cur.0 as usize)
                .copied()
                .flatten()
            {
                let kind = &self.func.blocks[bb].op(oi)?.kind;
                if let OpKind::Copy(x) | OpKind::Move(x) = kind {
                    cur = *x;
                } else if let OpKind::Const(ConstTree::Scalar { bits, width }) = kind {
                    return Some(width.truncate(*bits));
                } else if let OpKind::Call {
                    callee: callee @ RCallee::Direct { link_name, .. },
                    semantic,
                    ..
                } = kind
                {
                    if !is_intercepted_tier_a_call(
                        semantic,
                        callee,
                        self.interns,
                        cx.link_table,
                        cx.policy,
                    ) {
                        return eval_pure_const_callee(
                            cx,
                            self.interns.str(*link_name)?,
                            call_depth,
                        );
                    }
                    return None;
                } else {
                    return None;
                }
            } else {
                cur = self.single_pred_incoming_arg(cur)?;
            }
        }
        None
    }

    fn normalize_bool_val<F: std::borrow::Borrow<Func>>(
        &self,
        cx: &RefineCx<'_, F>,
        mut v: ValueId,
        mut expect_true: bool,
    ) -> (ValueId, bool) {
        let types = &self.interns.types;
        let mut visited: BTreeSet<ValueId> = BTreeSet::new();
        for _ in 0..16 {
            if !visited.insert(v) {
                break;
            }
            let Some((bb, oi)) = self.prov_info.op_defs.get(v.0 as usize).copied().flatten() else {
                if let Some(incoming) = self.single_pred_incoming_arg(v) {
                    v = incoming;
                    continue;
                }
                break;
            };
            let Some(op) = self.func.blocks[bb].op(oi) else {
                break;
            };
            if let OpKind::Copy(x) | OpKind::Move(x) = &op.kind {
                v = *x;
            } else if let OpKind::Unary {
                op: UnaryOp::Not,
                v: inner,
                ..
            } = &op.kind
            {
                if matches!(
                    self.func
                        .ty(*inner)
                        .and_then(|t| value::kind(types, types.peeled(t))),
                    Some(TypeKind::Bool)
                ) {
                    v = *inner;
                    expect_true = !expect_true;
                } else {
                    break;
                }
            } else if let OpKind::Binary { op: bop, l, r, .. } = &op.kind {
                if !matches!(
                    self.func
                        .ty(*l)
                        .and_then(|t| value::kind(types, types.peeled(t))),
                    Some(TypeKind::Bool)
                ) {
                    break;
                }
                if *bop == BinaryOp::BitXor {
                    if self.eval_const_u128(cx, *r, 0) == Some(1) {
                        v = *l;
                        expect_true = !expect_true;
                    } else if self.eval_const_u128(cx, *l, 0) == Some(1) {
                        v = *r;
                        expect_true = !expect_true;
                    } else {
                        break;
                    }
                } else if *bop == BinaryOp::Eq {
                    if self.eval_const_u128(cx, *r, 0) == Some(0) {
                        v = *l;
                        expect_true = !expect_true;
                    } else if self.eval_const_u128(cx, *l, 0) == Some(0) {
                        v = *r;
                        expect_true = !expect_true;
                    } else if self.eval_const_u128(cx, *r, 0) == Some(1) {
                        v = *l;
                    } else if self.eval_const_u128(cx, *l, 0) == Some(1) {
                        v = *r;
                    } else {
                        break;
                    }
                } else if *bop == BinaryOp::Ne {
                    if self.eval_const_u128(cx, *r, 0) == Some(0) {
                        v = *l;
                    } else if self.eval_const_u128(cx, *l, 0) == Some(0) {
                        v = *r;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        (v, expect_true)
    }

    fn edge_bool_fact<F: std::borrow::Borrow<Func>>(
        &self,
        cx: &RefineCx<'_, F>,
        pred: RBlockId,
        target: RBlockId,
    ) -> Option<(ValueId, bool)> {
        let types = &self.interns.types;
        let RTerm::Switch {
            scrut,
            scrut_ty,
            cases,
            default,
        } = &self.func.blocks[pred].term
        else {
            return None;
        };
        if !matches!(
            value::kind(types, types.peeled(*scrut_ty)),
            Some(TypeKind::Bool)
        ) || cases.len() != 1
        {
            return None;
        }
        let case_val = cases[0].value;
        if case_val > 1 {
            return None;
        }
        let in_case = cases[0].target.block == target;
        let in_def = default.block == target;
        if in_case == in_def {
            return None;
        }
        let scrut_is_true = if in_case {
            case_val != 0
        } else {
            case_val == 0
        };
        Some(self.normalize_bool_val(cx, *scrut, scrut_is_true))
    }

    fn canonical_ptr_root(&self, mut v: ValueId) -> ValueId {
        let mut visited: BTreeSet<ValueId> = BTreeSet::new();
        for _ in 0..12 {
            if !visited.insert(v) {
                break;
            }
            if let Some((bb, oi)) = self.prov_info.op_defs.get(v.0 as usize).copied().flatten() {
                let Some(op) = self.func.blocks[bb].op(oi) else {
                    break;
                };
                if let OpKind::Copy(x) | OpKind::Move(x) = &op.kind {
                    v = *x;
                } else if let OpKind::BorrowView {
                    root: Root::Value(rv),
                    path,
                    ..
                } = &op.kind
                {
                    if path.as_slice() == [Proj::Deref] {
                        v = *rv;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            } else if let Some(incoming) = self.single_pred_incoming_arg(v) {
                v = incoming;
            } else {
                break;
            }
        }
        v
    }

    fn extract_deref_field_load(
        &self,
        mut v: ValueId,
    ) -> Option<(ValueId, TypeId, (RBlockId, usize), u32)> {
        let op_defs = &self.prov_info.op_defs;
        let mut visited: BTreeSet<ValueId> = BTreeSet::new();
        let (field_base, field_idx) = loop {
            if !visited.insert(v) || visited.len() > 12 {
                return None;
            }
            if let Some((bb, oi)) = op_defs.get(v.0 as usize).copied().flatten() {
                let kind = &self.func.blocks[bb].op(oi)?.kind;
                if let OpKind::Copy(x) | OpKind::Move(x) = kind {
                    v = *x;
                } else if let OpKind::Field {
                    base,
                    variant: None,
                    field,
                } = kind
                {
                    break (*base, *field);
                } else {
                    return None;
                }
            } else {
                v = self.single_pred_incoming_arg(v)?;
            }
        };

        let mut cur = field_base;
        visited.clear();
        let (deref_site, deref_ptr) = loop {
            if !visited.insert(cur) || visited.len() > 12 {
                return None;
            }
            if self
                .prov_info
                .set_field_mutated
                .get(cur.0 as usize)
                .copied()
                .unwrap_or(true)
                || self
                    .prov_info
                    .val_addr_escaped
                    .get(cur.0 as usize)
                    .copied()
                    .unwrap_or(true)
            {
                return None;
            }
            if let Some((bb, oi)) = op_defs.get(cur.0 as usize).copied().flatten() {
                let kind = &self.func.blocks[bb].op(oi)?.kind;
                if let OpKind::Copy(x) | OpKind::Move(x) = kind {
                    cur = *x;
                } else if let OpKind::Deref(ptr) = kind {
                    break ((bb, oi), *ptr);
                } else {
                    return None;
                }
            } else {
                cur = self.single_pred_incoming_arg(cur)?;
            }
        };

        let base_ptr = self.canonical_ptr_root(deref_ptr);
        let pointee_ty = self
            .func
            .ty(base_ptr)
            .and_then(|t| peel_ptr_pointee(&self.interns.types, t))?;
        let deref_pt = self
            .func
            .ty(deref_ptr)
            .and_then(|t| peel_ptr_pointee(&self.interns.types, t))?;
        if deref_pt != pointee_ty {
            return None;
        }
        Some((base_ptr, pointee_ty, deref_site, field_idx))
    }

    fn extract_structural_field_pred<F: std::borrow::Borrow<Func>>(
        &self,
        cx: &RefineCx<'_, F>,
        bool_val: ValueId,
        expect_true: bool,
    ) -> Option<StructuralFieldPred> {
        let (bb, oi) = self
            .prov_info
            .op_defs
            .get(bool_val.0 as usize)
            .copied()
            .flatten()?;
        let OpKind::Binary { op, l, r, ty } = &self.func.blocks[bb].op(oi)?.kind else {
            return None;
        };
        let flipped_op = flip_cmp_op(*op)?;
        let Some(TypeKind::Integer { signed, width }) =
            value::kind(&self.interns.types, self.interns.types.peeled(*ty))
        else {
            return None;
        };
        if let (Some((base_ptr, pointee_ty, deref_site, field_idx)), Some(rhs_const)) = (
            self.extract_deref_field_load(*l),
            self.eval_const_u128(cx, *r, 0),
        ) {
            return Some(StructuralFieldPred {
                base_ptr,
                pointee_ty,
                origin: PredOrigin::DerefSite(deref_site.0, deref_site.1),
                field_idx,
                int_ty: (*signed, *width),
                cmp_op: *op,
                rhs_const,
                expect_true,
            });
        }
        if let (Some((base_ptr, pointee_ty, deref_site, field_idx)), Some(rhs_const)) = (
            self.extract_deref_field_load(*r),
            self.eval_const_u128(cx, *l, 0),
        ) {
            return Some(StructuralFieldPred {
                base_ptr,
                pointee_ty,
                origin: PredOrigin::DerefSite(deref_site.0, deref_site.1),
                field_idx,
                int_ty: (*signed, *width),
                cmp_op: flipped_op,
                rhs_const,
                expect_true,
            });
        }
        None
    }

    fn collect_dominating_bool_facts<F: std::borrow::Borrow<Func>>(
        &self,
        cx: &RefineCx<'_, F>,
        mut cur_b: RBlockId,
        known_bool: &mut BTreeMap<ValueId, bool>,
    ) {
        while cur_b != RBlockId(0) {
            if self.cfg.preds[cur_b].len() == 1 {
                let pred = self.cfg.preds[cur_b][0];
                if let Some((bv, expect)) = self.edge_bool_fact(cx, pred, cur_b) {
                    known_bool.entry(bv).or_insert(expect);
                }
            }
            let Some(idom) = self.cfg.doms.idom[cur_b] else {
                break;
            };
            if idom == cur_b {
                break;
            }
            cur_b = idom;
        }
    }
}

/// Evaluates a pure, non-diverging direct callee whose return value is provably a single
/// compile-time integer/bool constant independent of its parameter values (e.g. `const fn` /
/// `if const { return false; }` helpers such as `alloc::vec::in_place_collect::needs_realloc`
/// when `size_of::<SRC>() % size_of::<DEST>() == 0`).
///
/// Follows only statically live arms of constant `Switch` terminators so unreachable panic or
/// runtime-fallback arms never poison the constant result, and fails closed (`None`) on loops,
/// non-constant branches, side-effecting ops, or parameter-dependent returns.
fn eval_pure_const_callee<F: std::borrow::Borrow<Func>>(
    cx: &RefineCx<'_, F>,
    callee_name: &str,
    depth: u8,
) -> Option<u128> {
    if depth >= MAX_CONST_CALL_DEPTH {
        return None;
    }
    let item = cx.link_table.get(callee_name)?;
    if item_std_op(Some(item)).is_some_and(|sop| cx.policy.is_dead_hook_item(sop)) {
        return None;
    }
    let interns = item.jir.interns()?;
    let func: &Func = cx.funcs.get(callee_name)?.as_ref().ok()?.borrow();
    let _prov_info = cx.prov_info_map.get(callee_name)?;
    let types = &interns.types;

    // Forward walk from `bb0` along statically live branches only; fail closed on any cycle.
    let mut consts: BTreeMap<ValueId, u128> = BTreeMap::new();
    let mut visited: BTreeSet<RBlockId> = BTreeSet::new();
    let mut work: VecDeque<RBlockId> = VecDeque::new();
    let mut result: Option<u128> = None;
    visited.insert(RBlockId(0));
    work.push_back(RBlockId(0));

    while let Some(b_id) = work.pop_front() {
        let block = func.blocks.get(b_id)?;
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Const(ConstTree::Scalar { bits, width }) => {
                    if let Some(res) = op.result {
                        consts.insert(res, width.truncate(*bits));
                    }
                }
                OpKind::Const(_) | OpKind::CellAlloc(_) => {}
                OpKind::Copy(x)
                | OpKind::Move(x)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: x,
                    ..
                } => {
                    if let (Some(res), Some(&c)) = (op.result, consts.get(x)) {
                        consts.insert(res, c);
                    }
                }
                OpKind::Unary {
                    op: UnaryOp::Not,
                    v,
                    ..
                } => {
                    if let (Some(res), Some(&c)) = (op.result, consts.get(v)) {
                        if matches!(
                            func.ty(*v)
                                .and_then(|t| value::kind(types, types.peeled(t))),
                            Some(TypeKind::Bool)
                        ) {
                            consts.insert(res, u128::from(c == 0));
                        }
                    }
                }
                OpKind::Binary {
                    op: bop @ (BinaryOp::Eq | BinaryOp::Ne | BinaryOp::BitXor),
                    l,
                    r,
                    ..
                } => {
                    if let (Some(res), Some(&lc), Some(&rc)) =
                        (op.result, consts.get(l), consts.get(r))
                    {
                        let out = if matches!(bop, BinaryOp::Eq) {
                            u128::from(lc == rc)
                        } else if matches!(bop, BinaryOp::Ne) {
                            u128::from(lc != rc)
                        } else {
                            lc ^ rc
                        };
                        consts.insert(res, out);
                    }
                }
                OpKind::Drop { glue, .. } => {
                    if !matches!(glue, DropGlue::None) {
                        return None;
                    }
                }
                OpKind::Call {
                    callee, semantic, ..
                } => {
                    let RCallee::Direct { link_name, .. } = callee else {
                        return None;
                    };
                    if is_intercepted_tier_a_call(
                        semantic,
                        callee,
                        interns,
                        cx.link_table,
                        cx.policy,
                    ) {
                        return None;
                    }
                    let nested = interns.str(*link_name)?;
                    let c = eval_pure_const_callee(cx, nested, depth + 1)?;
                    if let Some(res) = op.result {
                        consts.insert(res, c);
                    }
                }
                // Any other op disqualifies pure-constant callee evaluation (fail closed).
                OpKind::Aggregate { .. }
                | OpKind::Repeat { .. }
                | OpKind::Field { .. }
                | OpKind::SetField { .. }
                | OpKind::Discriminant(_)
                | OpKind::SetDiscriminant { .. }
                | OpKind::CellLoad(_)
                | OpKind::CellStore { .. }
                | OpKind::BorrowView { .. }
                | OpKind::RawView { .. }
                | OpKind::SliceView { .. }
                | OpKind::Deref(_)
                | OpKind::StoreThrough { .. }
                | OpKind::Binary { .. }
                | OpKind::Unary { .. }
                | OpKind::Cast { .. }
                | OpKind::Intrinsic { .. }
                | OpKind::Host { .. }
                | OpKind::Assert { .. }
                | OpKind::SpillRead(_)
                | OpKind::SpillWrite { .. }
                | OpKind::NativeMap(_)
                | OpKind::NativeRc(_)
                | OpKind::NativeVec(_)
                | OpKind::SoaVec(_)
                | OpKind::VtableEq { .. } => return None,
            }
        }
        let chosen_target = match &block.term {
            RTerm::Goto(target) => Some(target),
            RTerm::Switch {
                scrut,
                cases,
                default,
                ..
            } => {
                let &c = consts.get(scrut)?;
                Some(
                    cases
                        .iter()
                        .find(|case| case.value == c)
                        .map_or(default, |case| &case.target),
                )
            }
            RTerm::Return(Some(ret_v)) => {
                let &c = consts.get(ret_v)?;
                match result {
                    None => result = Some(c),
                    Some(prev) if prev == c => {}
                    Some(_) => return None,
                }
                None
            }
            RTerm::Invoke { op, normal, .. } => {
                // `op` was already verified by `block.all_ops()` above as a pure, non-panicking
                // constant-returning call, so `unwind` is unreachable and execution continues to
                // `normal`.
                let OpKind::Call { .. } = &op.kind else {
                    return None;
                };
                Some(normal)
            }
            RTerm::Return(None) | RTerm::Throw(_) | RTerm::Unreachable => {
                return None;
            }
        };
        if let Some(target) = chosen_target {
            let tblock = func.blocks.get(target.block)?;
            for (&param, &arg) in tblock.params.iter().zip(&target.args) {
                if let Some(&c) = consts.get(&arg) {
                    if let Some(&prev) = consts.get(&param) {
                        if prev != c {
                            consts.remove(&param);
                        }
                    } else {
                        consts.insert(param, c);
                    }
                } else {
                    consts.remove(&param);
                }
            }
            if !visited.insert(target.block) {
                // Fail closed on cycles/revisited merge blocks.
                return None;
            }
            work.push_back(target.block);
        }
    }
    result
}

/// Computes the set of blocks in `func` reachable from `bb0` after folding `Switch` terminators
/// whose scrutinee evaluates to a compile-time constant (including calls to pure constant-returning
/// helpers via [`eval_pure_const_callee`]). Any block outside this set is statically dead.
pub(super) fn const_folded_live_blocks<F: std::borrow::Borrow<Func>>(
    cx: &RefineCx<'_, F>,
    func: &Func,
    interns: &Interns,
    prov_info: &FnProvInfo,
) -> BTreeSet<RBlockId> {
    let cfg = Cfg::of(func);
    let param_defs = build_param_defs(func);
    let env = FnRefineEnv {
        func,
        interns,
        cfg: &cfg,
        prov_info,
        param_defs: &param_defs,
    };
    let mut live: BTreeSet<RBlockId> = BTreeSet::new();
    let mut work: VecDeque<RBlockId> = VecDeque::new();
    if func.blocks.get(RBlockId(0)).is_some() {
        live.insert(RBlockId(0));
        work.push_back(RBlockId(0));
    }
    while let Some(b_id) = work.pop_front() {
        let Some(block) = func.blocks.get(b_id) else {
            continue;
        };
        match &block.term {
            RTerm::Switch {
                scrut,
                cases,
                default,
                ..
            } => {
                if let Some(c) = env.eval_const_u128(cx, *scrut, 0) {
                    let chosen = cases
                        .iter()
                        .find(|case| case.value == c)
                        .map_or(default.block, |case| case.target.block);
                    if live.insert(chosen) {
                        work.push_back(chosen);
                    }
                    continue;
                }
            }
            RTerm::Goto(_)
            | RTerm::Invoke { .. }
            | RTerm::Return(_)
            | RTerm::Throw(_)
            | RTerm::Unreachable => {}
        }
        for (target, _) in block.term.edges() {
            if live.insert(target) {
                work.push_back(target);
            }
        }
    }
    live
}

fn flip_cmp_op(op: BinaryOp) -> Option<BinaryOp> {
    match op {
        BinaryOp::Eq => Some(BinaryOp::Eq),
        BinaryOp::Ne => Some(BinaryOp::Ne),
        BinaryOp::Lt => Some(BinaryOp::Gt),
        BinaryOp::Le => Some(BinaryOp::Ge),
        BinaryOp::Gt => Some(BinaryOp::Lt),
        BinaryOp::Ge => Some(BinaryOp::Le),
        BinaryOp::Add
        | BinaryOp::AddUnchecked
        | BinaryOp::AddWithOverflow
        | BinaryOp::Sub
        | BinaryOp::SubUnchecked
        | BinaryOp::SubWithOverflow
        | BinaryOp::Mul
        | BinaryOp::MulUnchecked
        | BinaryOp::MulWithOverflow
        | BinaryOp::Div
        | BinaryOp::Rem
        | BinaryOp::BitXor
        | BinaryOp::BitAnd
        | BinaryOp::BitOr
        | BinaryOp::Shl
        | BinaryOp::ShlUnchecked
        | BinaryOp::Shr
        | BinaryOp::ShrUnchecked
        | BinaryOp::Cmp
        | BinaryOp::Offset => None,
    }
}

fn negate_int_cmp(op: BinaryOp) -> Option<BinaryOp> {
    match op {
        BinaryOp::Eq => Some(BinaryOp::Ne),
        BinaryOp::Ne => Some(BinaryOp::Eq),
        BinaryOp::Lt => Some(BinaryOp::Ge),
        BinaryOp::Le => Some(BinaryOp::Gt),
        BinaryOp::Gt => Some(BinaryOp::Le),
        BinaryOp::Ge => Some(BinaryOp::Lt),
        BinaryOp::Add
        | BinaryOp::AddUnchecked
        | BinaryOp::AddWithOverflow
        | BinaryOp::Sub
        | BinaryOp::SubUnchecked
        | BinaryOp::SubWithOverflow
        | BinaryOp::Mul
        | BinaryOp::MulUnchecked
        | BinaryOp::MulWithOverflow
        | BinaryOp::Div
        | BinaryOp::Rem
        | BinaryOp::BitXor
        | BinaryOp::BitAnd
        | BinaryOp::BitOr
        | BinaryOp::Shl
        | BinaryOp::ShlUnchecked
        | BinaryOp::Shr
        | BinaryOp::ShrUnchecked
        | BinaryOp::Cmp
        | BinaryOp::Offset => None,
    }
}

fn eval_cmp_implication(
    known_op: BinaryOp,
    known_rhs: u128,
    known_true: bool,
    query_op: BinaryOp,
    query_rhs: u128,
) -> Option<bool> {
    let eff_known = if known_true {
        known_op
    } else {
        negate_int_cmp(known_op)?
    };
    if known_rhs != query_rhs {
        return None;
    }
    if eff_known == query_op {
        Some(true)
    } else if negate_int_cmp(eff_known) == Some(query_op) {
        Some(false)
    } else {
        None
    }
}

struct FnRefineState<'a> {
    env: FnRefineEnv<'a>,
    val_prov: &'a [PtrProv],
    known_bool: BTreeMap<ValueId, bool>,
    structural_preds: Vec<StructuralFieldPred>,
    reachable_filter: Option<&'a BTreeSet<RBlockId>>,
}

impl<'a> FnRefineState<'a> {
    fn bool_fact_contradicts<F: std::borrow::Borrow<Func>>(
        &self,
        cx: &RefineCx<'_, F>,
        bv: ValueId,
        expect: bool,
    ) -> bool {
        if self.known_bool.get(&bv) == Some(&!expect) {
            return true;
        }
        if self.structural_preds.is_empty() {
            return false;
        }
        let Some(q) = self.env.extract_structural_field_pred(cx, bv, true) else {
            return false;
        };
        let PredOrigin::DerefSite(q_bb, q_oi) = q.origin else {
            return false;
        };
        let q_deref_ptr = if let Some(OpKind::Deref(ptr)) =
            self.env.func.blocks[q_bb].op(q_oi).map(|o| &o.kind)
        {
            Some(*ptr)
        } else {
            None
        };
        for sp in &self.structural_preds {
            if q.base_ptr != sp.base_ptr
                || q.pointee_ty != sp.pointee_ty
                || q.field_idx != sp.field_idx
                || q.int_ty != sp.int_ty
            {
                continue;
            }
            if eval_cmp_implication(
                sp.cmp_op,
                sp.rhs_const,
                sp.expect_true,
                q.cmp_op,
                q.rhs_const,
            ) != Some(!expect)
            {
                continue;
            }
            if sp.origin == q.origin {
                return true;
            }
            if no_mutation_between(self.env.func, self.env.cfg, sp.origin, q_bb, q_oi, |o| {
                op_is_non_mutating_for_pred(cx, self.env.interns, o, q_deref_ptr)
            }) {
                return true;
            }
            if let PredOrigin::DerefSite(sp_bb, sp_oi) = sp.origin {
                let sp_deref_ptr = if let Some(OpKind::Deref(ptr)) =
                    self.env.func.blocks[sp_bb].op(sp_oi).map(|o| &o.kind)
                {
                    Some(*ptr)
                } else {
                    None
                };
                if no_mutation_between(self.env.func, self.env.cfg, q.origin, sp_bb, sp_oi, |o| {
                    op_is_non_mutating_for_pred(cx, self.env.interns, o, sp_deref_ptr)
                }) {
                    return true;
                }
            }
        }
        false
    }

    fn edge_infeasible<F: std::borrow::Borrow<Func>>(
        &self,
        cx: &RefineCx<'_, F>,
        pred: RBlockId,
        join_blk: RBlockId,
    ) -> bool {
        if self.reachable_filter.is_some_and(|rf| !rf.contains(&pred)) {
            return true;
        }
        // A loop backedge (`join_blk` dominates `pred`) carries values from an earlier iteration
        // than predicates holding at `sink_blk`; never prune backedges using current-iteration facts.
        if self.env.cfg.doms.dominates(join_blk, pred) {
            return false;
        }
        if let Some((bv, expect)) = self.env.edge_bool_fact(cx, pred, join_blk) {
            if self.bool_fact_contradicts(cx, bv, expect) {
                return true;
            }
        }
        let mut b = pred;
        while b != RBlockId(0) {
            if self.env.cfg.preds[b].len() == 1 {
                let p = self.env.cfg.preds[b][0];
                if let Some((bv, expect)) = self.env.edge_bool_fact(cx, p, b) {
                    if self.bool_fact_contradicts(cx, bv, expect) {
                        return true;
                    }
                }
            }
            let Some(idom) = self.env.cfg.doms.idom[b] else {
                break;
            };
            if idom == b {
                break;
            }
            b = idom;
        }
        false
    }
}

#[derive(Clone, Copy)]
struct ResolveQuery {
    sink_blk: RBlockId,
    proj_tuple_elem: Option<u32>,
    depth: u8,
    call_depth: u8,
}

impl ResolveQuery {
    fn deeper(self, proj_tuple_elem: Option<u32>) -> Self {
        Self {
            proj_tuple_elem,
            depth: self.depth + 1,
            ..self
        }
    }
}

fn collect_callee_entry_preds<F: std::borrow::Borrow<Func>>(
    cx: &RefineCx<'_, F>,
    st: &FnRefineState<'_>,
    call_site: (RBlockId, usize),
    callee_func: &Func,
    callee_interns: &Interns,
    args: &[ValueId],
) -> Vec<StructuralFieldPred> {
    let mut callee_entry_preds = Vec::new();
    for sp in &st.structural_preds {
        for (arg_idx, &arg) in args.iter().enumerate() {
            let arg_root = st.env.canonical_ptr_root(arg);
            if arg_root != sp.base_ptr {
                continue;
            }
            let Some(&callee_param) = callee_func.params().get(arg_idx) else {
                continue;
            };
            let callee_pt = callee_func
                .ty(callee_param)
                .and_then(|t| peel_ptr_pointee(&callee_interns.types, t));
            if callee_pt != Some(sp.pointee_ty) {
                continue;
            }
            if !no_mutation_between(
                st.env.func,
                st.env.cfg,
                sp.origin,
                call_site.0,
                call_site.1,
                |o| op_is_non_mutating_for_pred(cx, st.env.interns, o, Some(arg)),
            ) {
                continue;
            }
            callee_entry_preds.push(StructuralFieldPred {
                base_ptr: callee_param,
                pointee_ty: sp.pointee_ty,
                origin: PredOrigin::EntryParam,
                field_idx: sp.field_idx,
                int_ty: sp.int_ty,
                cmp_op: sp.cmp_op,
                rhs_const: sp.rhs_const,
                expect_true: sp.expect_true,
            });
        }
    }
    callee_entry_preds
}

fn analyze_callee_pred_implications<F: std::borrow::Borrow<Func>>(
    cx: &RefineCx<'_, F>,
    callee_env: &FnRefineEnv<'_>,
    callee_entry_preds: &[StructuralFieldPred],
    call_depth: u8,
) -> (BTreeMap<ValueId, bool>, bool) {
    let mut callee_known_bool: BTreeMap<ValueId, bool> = BTreeMap::new();
    let mut has_forwarding_call = false;
    for &cb_id in &callee_env.prov_info.rpo_blocks {
        let Some(cblock) = callee_env.func.blocks.get(cb_id) else {
            continue;
        };
        for cop in cblock.all_ops() {
            if let OpKind::Binary { .. } = &cop.kind {
                let Some(res) = cop.result else { continue };
                let Some(q) = callee_env.extract_structural_field_pred(cx, res, true) else {
                    continue;
                };
                let PredOrigin::DerefSite(dbb, doi) = q.origin else {
                    continue;
                };
                for mp in callee_entry_preds {
                    if q.base_ptr == mp.base_ptr
                        && q.pointee_ty == mp.pointee_ty
                        && q.field_idx == mp.field_idx
                        && q.int_ty == mp.int_ty
                    {
                        if let Some(implied) = eval_cmp_implication(
                            mp.cmp_op,
                            mp.rhs_const,
                            mp.expect_true,
                            q.cmp_op,
                            q.rhs_const,
                        ) {
                            if no_mutation_between(
                                callee_env.func,
                                callee_env.cfg,
                                PredOrigin::EntryParam,
                                dbb,
                                doi,
                                |o| op_is_non_mutating_for_pred(cx, callee_env.interns, o, None),
                            ) {
                                callee_known_bool.entry(res).or_insert(implied);
                                break;
                            }
                        }
                    }
                }
            } else if let OpKind::Call {
                callee: callee @ RCallee::Direct { .. },
                args: cargs,
                semantic,
                ..
            } = &cop.kind
            {
                if call_depth + 1 < MAX_REFINE_CALL_DEPTH
                    && !has_forwarding_call
                    && !is_intercepted_tier_a_call(
                        semantic,
                        callee,
                        callee_env.interns,
                        cx.link_table,
                        cx.policy,
                    )
                {
                    for &ca in cargs {
                        let root = callee_env.canonical_ptr_root(ca);
                        if callee_entry_preds.iter().any(|mp| mp.base_ptr == root) {
                            has_forwarding_call = true;
                            break;
                        }
                    }
                }
            }
        }
    }
    (callee_known_bool, has_forwarding_call)
}

fn filter_callee_reachable_blocks<F: std::borrow::Borrow<Func>>(
    cx: &RefineCx<'_, F>,
    callee_env: &FnRefineEnv<'_>,
    callee_known_bool: &BTreeMap<ValueId, bool>,
) -> BTreeSet<RBlockId> {
    let mut callee_reachable: BTreeSet<RBlockId> = BTreeSet::new();
    let mut bfs: VecDeque<RBlockId> = VecDeque::new();
    callee_reachable.insert(RBlockId(0));
    bfs.push_back(RBlockId(0));
    while let Some(b) = bfs.pop_front() {
        let Some(block) = callee_env.func.blocks.get(b) else {
            continue;
        };
        if let RTerm::Switch {
            scrut,
            scrut_ty,
            cases,
            default,
        } = &block.term
        {
            if matches!(
                value::kind(
                    &callee_env.interns.types,
                    callee_env.interns.types.peeled(*scrut_ty)
                ),
                Some(TypeKind::Bool)
            ) {
                let (norm_v, expect_true) = callee_env.normalize_bool_val(cx, *scrut, true);
                if let Some(&known_val) = callee_known_bool.get(&norm_v) {
                    let scrut_val = u128::from(known_val == expect_true);
                    let target = cases
                        .iter()
                        .find(|c| c.value == scrut_val)
                        .map_or(default.block, |c| c.target.block);
                    if callee_reachable.insert(target) {
                        bfs.push_back(target);
                    }
                    continue;
                }
            }
        }
        for (target, _) in block.term.edges() {
            if callee_reachable.insert(target) {
                bfs.push_back(target);
            }
        }
    }
    callee_reachable
}

fn map_callee_ret_prov<F: std::borrow::Borrow<Func>>(
    cx: &RefineCx<'_, F>,
    st: &FnRefineState<'_>,
    query: ResolveQuery,
    args: &[ValueId],
    callee_ret: PtrProv,
) -> PtrProv {
    match callee_ret {
        PtrProv::Top => PtrProv::Top,
        PtrProv::Finite(known) => {
            let mut out = PtrProv::Finite(KnownProv {
                flags: known.flags,
                fields: known.fields,
                scaled_fields: known.scaled_fields,
                params: 0,
                scaled_params: 0,
            });
            let mut mask = known.params;
            while mask != 0 {
                let idx = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                if let Some(&arg) = args.get(idx) {
                    let ap = resolve_val(cx, st, arg, query.deeper(None));
                    out.join(&ap);
                } else {
                    out.join(&PtrProv::Top);
                }
            }
            let mut smask = known.scaled_params;
            while smask != 0 {
                let idx = smask.trailing_zeros() as usize;
                smask &= smask - 1;
                if let Some(&arg) = args.get(idx) {
                    let ap = resolve_val(cx, st, arg, query.deeper(None));
                    out.join(&PtrProv::scaled_from(&ap));
                } else {
                    out.join(&PtrProv::scaled_from(&PtrProv::Top));
                }
            }
            out
        }
    }
}

fn refine_direct_call_with_preds<F: std::borrow::Borrow<Func>>(
    cx: &RefineCx<'_, F>,
    st: &FnRefineState<'_>,
    call_site: (RBlockId, usize),
    callee_name: &str,
    args: &[ValueId],
    query: ResolveQuery,
) -> Option<PtrProv> {
    if query.call_depth >= MAX_REFINE_CALL_DEPTH || st.structural_preds.is_empty() {
        return None;
    }
    let callee_item = cx.link_table.get(callee_name)?;
    let callee_interns = callee_item.jir.interns()?;
    let callee_func: &Func = cx.funcs.get(callee_name)?.as_ref().ok()?.borrow();
    let callee_prov_info = cx.prov_info_map.get(callee_name)?;
    let callee_val_prov = cx.val_prov_map.get(callee_name)?;

    let callee_entry_preds =
        collect_callee_entry_preds(cx, st, call_site, callee_func, callee_interns, args);
    if callee_entry_preds.is_empty() {
        return None;
    }

    let callee_cfg = Cfg::of(callee_func);
    let callee_param_defs = build_param_defs(callee_func);
    let callee_env = FnRefineEnv {
        func: callee_func,
        interns: callee_interns,
        cfg: &callee_cfg,
        prov_info: callee_prov_info,
        param_defs: &callee_param_defs,
    };

    let (callee_known_bool, has_forwarding_call) =
        analyze_callee_pred_implications(cx, &callee_env, &callee_entry_preds, query.call_depth);
    if callee_known_bool.is_empty() && !has_forwarding_call {
        return None;
    }

    let callee_reachable = filter_callee_reachable_blocks(cx, &callee_env, &callee_known_bool);

    let mut acc = PtrProv::bottom();
    for &ret_blk in &callee_reachable {
        let Some(block) = callee_func.blocks.get(ret_blk) else {
            continue;
        };
        let RTerm::Return(ret_opt) = &block.term else {
            continue;
        };
        match ret_opt {
            None => {
                acc.join(&PtrProv::const_or_dangling());
            }
            Some(ret_v) => {
                let mut ret_known_bool = callee_known_bool.clone();
                callee_env.collect_dominating_bool_facts(cx, ret_blk, &mut ret_known_bool);
                let mut ret_preds = callee_entry_preds.clone();
                for (&bv, &expect) in &ret_known_bool {
                    if let Some(sp) = callee_env.extract_structural_field_pred(cx, bv, expect) {
                        ret_preds.push(sp);
                    }
                }
                let callee_state = FnRefineState {
                    env: callee_env,
                    val_prov: callee_val_prov,
                    known_bool: ret_known_bool,
                    structural_preds: ret_preds,
                    reachable_filter: Some(&callee_reachable),
                };
                let callee_ret = resolve_val(
                    cx,
                    &callee_state,
                    *ret_v,
                    ResolveQuery {
                        sink_blk: ret_blk,
                        proj_tuple_elem: query.proj_tuple_elem,
                        depth: 0,
                        call_depth: query.call_depth + 1,
                    },
                );
                let mapped = map_callee_ret_prov(cx, st, query, args, callee_ret);
                acc.join(&mapped);
            }
        }
    }
    Some(acc)
}

fn visit_block_pred_edges(
    func: &Func,
    pred: RBlockId,
    join_blk: RBlockId,
    mut on_target: impl FnMut(&BlockTarget),
) -> usize {
    let mut hits = 0usize;
    let mut check = |t: &BlockTarget| {
        if t.block == join_blk {
            hits += 1;
            on_target(t);
        }
    };
    match &func.blocks[pred].term {
        RTerm::Goto(t) => check(t),
        RTerm::Switch { cases, default, .. } => {
            for c in cases {
                check(&c.target);
            }
            check(default);
        }
        RTerm::Invoke { normal, unwind, .. } => {
            check(normal);
            check(unwind);
        }
        RTerm::Return(_) | RTerm::Unreachable | RTerm::Throw(_) => {}
    }
    hits
}

fn resolve_block_param_prov<F: std::borrow::Borrow<Func>>(
    cx: &RefineCx<'_, F>,
    st: &FnRefineState<'_>,
    join_blk: RBlockId,
    pos: usize,
    query: ResolveQuery,
) -> Option<PtrProv> {
    if join_blk == RBlockId(0) || !st.env.cfg.doms.dominates(join_blk, query.sink_blk) {
        return None;
    }
    let is_single_pred =
        st.env.cfg.preds[join_blk].len() == 1 && st.env.cfg.preds[join_blk][0] != join_blk;
    let mut filtered_any = false;
    let mut acc = PtrProv::bottom();
    for &pred in &st.env.cfg.preds[join_blk] {
        if st.edge_infeasible(cx, pred, join_blk) {
            filtered_any = true;
            continue;
        }
        if st.env.cfg.doms.dominates(join_blk, pred) {
            acc = PtrProv::Top;
            continue;
        }
        let edge_hits = visit_block_pred_edges(st.env.func, pred, join_blk, |t| {
            if let Some(&arg) = t.args.get(pos) {
                let ap = resolve_val(cx, st, arg, query.deeper(query.proj_tuple_elem));
                acc.join(&ap);
            } else {
                acc = PtrProv::Top;
            }
        });
        if edge_hits == 0 {
            acc = PtrProv::Top;
        }
    }
    (filtered_any || is_single_pred).then_some(acc)
}

fn resolve_deref_prov<F: std::borrow::Borrow<Func>>(
    cx: &RefineCx<'_, F>,
    st: &FnRefineState<'_>,
    ptr: ValueId,
    query: ResolveQuery,
) -> Option<PtrProv> {
    if let Some(af) = st.env.prov_info.view_field[ptr.0 as usize] {
        let p = PtrProv::field(af);
        return Some(match query.proj_tuple_elem {
            Some(elem) => refine_prov_tuple_elem(&p, elem),
            None => p,
        });
    }
    // Correlated phi of field-view pointers (e.g. `if spilled { &self.data.heap.0 } else { ... }`).
    let (join_blk, pos) = st.env.param_defs[ptr.0 as usize]?;
    if join_blk == RBlockId(0) || !st.env.cfg.doms.dominates(join_blk, query.sink_blk) {
        return None;
    }
    let mut filtered_any = false;
    let mut acc = PtrProv::bottom();
    for &pred in &st.env.cfg.preds[join_blk] {
        if st.edge_infeasible(cx, pred, join_blk) {
            filtered_any = true;
            continue;
        }
        if st.env.cfg.doms.dominates(join_blk, pred) {
            acc = PtrProv::Top;
            continue;
        }
        let edge_hits = visit_block_pred_edges(st.env.func, pred, join_blk, |t| {
            if let Some(&arg) = t.args.get(pos) {
                let ap = if let Some(af) = st.env.prov_info.view_field[arg.0 as usize] {
                    let p = PtrProv::field(af);
                    match query.proj_tuple_elem {
                        Some(elem) => refine_prov_tuple_elem(&p, elem),
                        None => p,
                    }
                } else {
                    PtrProv::Top
                };
                acc.join(&ap);
            } else {
                acc = PtrProv::Top;
            }
        });
        if edge_hits == 0 {
            acc = PtrProv::Top;
        }
    }
    filtered_any.then_some(acc)
}

fn resolve_val<F: std::borrow::Borrow<Func>>(
    cx: &RefineCx<'_, F>,
    st: &FnRefineState<'_>,
    v: ValueId,
    query: ResolveQuery,
) -> PtrProv {
    let cur = &st.val_prov[v.0 as usize];
    let fallback = || match query.proj_tuple_elem {
        Some(elem) => refine_prov_tuple_elem(cur, elem),
        None => cur.clone(),
    };
    let needs_refine = matches!(cur, PtrProv::Top)
        || matches!(cur, PtrProv::Finite(known) if known.has_scaled_top());
    if (!needs_refine && query.proj_tuple_elem.is_none()) || query.depth >= 12 {
        return fallback();
    }
    if let Some((join_blk, pos)) = st.env.param_defs[v.0 as usize] {
        return resolve_block_param_prov(cx, st, join_blk, pos, query).unwrap_or_else(fallback);
    }
    let Some((bb, oi)) = st.env.prov_info.op_defs[v.0 as usize] else {
        return fallback();
    };
    let Some(op) = st.env.func.blocks[bb].op(oi) else {
        return fallback();
    };
    resolve_op_prov(cx, st, v, (bb, oi), op, query, fallback)
}

fn resolve_op_prov<F: std::borrow::Borrow<Func>>(
    cx: &RefineCx<'_, F>,
    st: &FnRefineState<'_>,
    v: ValueId,
    op_site: (RBlockId, usize),
    op: &Op,
    query: ResolveQuery,
    fallback: impl FnOnce() -> PtrProv,
) -> PtrProv {
    let types = &st.env.interns.types;
    match &op.kind {
        OpKind::Copy(x) | OpKind::Move(x) => {
            resolve_val(cx, st, *x, query.deeper(query.proj_tuple_elem))
        }
        OpKind::SliceView { ptr: x, .. } => {
            if query.proj_tuple_elem.is_none() {
                resolve_val(cx, st, *x, query.deeper(None))
            } else {
                fallback()
            }
        }
        OpKind::Binary { op: bop, l: x, .. } => {
            if *bop == BinaryOp::Offset && query.proj_tuple_elem.is_none() {
                resolve_val(cx, st, *x, query.deeper(None))
            } else {
                fallback()
            }
        }
        OpKind::Deref(ptr) => resolve_deref_prov(cx, st, *ptr, query).unwrap_or_else(fallback),
        OpKind::Cast {
            kind,
            v: x,
            from,
            to,
            ..
        } => {
            if query.proj_tuple_elem.is_some() {
                return fallback();
            }
            if is_wide_to_byte_scale_cast(types, cx.pod_flat, *kind, *from, *to) {
                let inner = resolve_val(cx, st, *x, query.deeper(None));
                PtrProv::scaled_from(&inner)
            } else if matches!(kind, CastKind::PtrToPtr | CastKind::PointerCoercion)
                || (*kind == CastKind::Transmute
                    && peel_ptr_pointee(types, *from).is_some()
                    && peel_ptr_pointee(types, *to).is_some())
            {
                resolve_val(cx, st, *x, query.deeper(None))
            } else if *kind == CastKind::Transmute
                && is_fieldless_enum_to_thin_raw_ptr(types, *from, *to)
            {
                PtrProv::no_prov_dangling()
            } else {
                fallback()
            }
        }
        OpKind::Aggregate {
            ty,
            active_field,
            fields,
            ..
        } => {
            if let Some(elem) = query.proj_tuple_elem {
                if active_field.is_none()
                    && !st
                        .env
                        .prov_info
                        .set_field_mutated
                        .get(v.0 as usize)
                        .copied()
                        .unwrap_or(true)
                    && matches!(
                        value::kind(types, types.peeled(*ty)),
                        Some(TypeKind::Tuple(_))
                    )
                {
                    return match fields.get(elem as usize) {
                        Some(&f) => resolve_val(cx, st, f, query.deeper(None)),
                        None => PtrProv::Top,
                    };
                }
                fallback()
            } else if is_single_field_wrapper(types, *ty) {
                let mut acc = PtrProv::bottom();
                for &f in fields {
                    if st.env.func.ty(f).is_none_or(|t| !types.is_zst(t)) {
                        let fp = resolve_val(cx, st, f, query.deeper(None));
                        acc.join(&fp);
                    }
                }
                acc
            } else {
                fallback()
            }
        }
        OpKind::Field {
            base,
            variant,
            field,
        } => {
            if query.proj_tuple_elem.is_some() {
                return fallback();
            }
            if let Some(bt) = st.env.func.ty(*base) {
                if variant.is_none() && is_single_field_wrapper(types, bt) {
                    return resolve_val(cx, st, *base, query.deeper(None));
                }
                if let Some((target, is_single)) = adt_target_and_single_field(types, bt, *variant)
                {
                    if is_single {
                        return resolve_val(cx, st, *base, query.deeper(None));
                    }
                    if matches!(target, AdtTarget::Enum(_)) {
                        if let Some(f_val) = trace_immutable_aggregate_field(
                            st.env.func,
                            st.env.prov_info,
                            *base,
                            *variant,
                            *field,
                        ) {
                            return resolve_val(cx, st, f_val, query.deeper(None));
                        }
                    }
                }
                if variant.is_none()
                    && types.peeled(bt) == bt
                    && matches!(value::kind(types, bt), Some(TypeKind::Tuple(_)))
                {
                    return resolve_val(cx, st, *base, query.deeper(Some(*field)));
                }
            }
            fallback()
        }
        OpKind::Intrinsic { name, args, .. } => {
            if query.proj_tuple_elem.is_none()
                && matches!(
                    st.env.interns.str(*name),
                    Some("offset" | "arith_offset" | "ptr_mask")
                )
            {
                args.first()
                    .map_or_else(fallback, |&a| resolve_val(cx, st, a, query.deeper(None)))
            } else {
                fallback()
            }
        }
        OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } => {
            if let RCallee::Direct { link_name, .. } = callee {
                if !is_intercepted_tier_a_call(
                    semantic,
                    callee,
                    st.env.interns,
                    cx.link_table,
                    cx.policy,
                ) {
                    if let Some(cname) = st.env.interns.str(*link_name) {
                        if let Some(refined) =
                            refine_direct_call_with_preds(cx, st, op_site, cname, args, query)
                        {
                            return refined;
                        }
                    }
                }
            }
            fallback()
        }
        // Any other op falls back conservatively to the flow-insensitive provenance.
        OpKind::Const(_)
        | OpKind::Repeat { .. }
        | OpKind::SetField { .. }
        | OpKind::Discriminant(_)
        | OpKind::SetDiscriminant { .. }
        | OpKind::CellAlloc(_)
        | OpKind::CellLoad(_)
        | OpKind::CellStore { .. }
        | OpKind::BorrowView { .. }
        | OpKind::RawView { .. }
        | OpKind::StoreThrough { .. }
        | OpKind::Unary { .. }
        | OpKind::Host { .. }
        | OpKind::Drop { .. }
        | OpKind::Assert { .. }
        | OpKind::SpillRead(_)
        | OpKind::SpillWrite { .. }
        | OpKind::NativeMap(_)
        | OpKind::NativeRc(_)
        | OpKind::NativeVec(_)
        | OpKind::SoaVec(_)
        | OpKind::VtableEq { .. } => fallback(),
    }
}

/// Path-sensitive correlated-branch refinement for `dealloc`/`realloc` sinks: when a value has
/// `Top` (or `scaled_top`) flow-insensitive provenance because it passed through a merge block
/// split on a boolean `Switch(b)` (e.g. `SmallVec`'s `if spilled { heap_ptr } else { inline_ptr }`)
/// or a predicate-correlated direct callee (e.g. `SmallVec::triple_mut`), and `sink_blk` is
/// dominated by a correlated `Switch` on `b` or `!b` that makes the non-heap predecessor provably
/// infeasible along every path to `sink_blk`, evaluates `val` using only feasible incoming edge(s).
pub(super) fn refine_dealloc_prov_at_block<F: std::borrow::Borrow<Func>>(
    cx: &RefineCx<'_, F>,
    func: &Func,
    interns: &Interns,
    prov_info: &FnProvInfo,
    sink_blk: RBlockId,
    val: ValueId,
    val_prov: &[PtrProv],
) -> PtrProv {
    if !const_folded_live_blocks(cx, func, interns, prov_info).contains(&sink_blk) {
        return PtrProv::bottom();
    }
    let base = &val_prov[val.0 as usize];
    let needs_refine = matches!(base, PtrProv::Top)
        || matches!(base, PtrProv::Finite(known) if known.has_scaled_top());
    if !needs_refine {
        return base.clone();
    }
    let cfg = Cfg::of(func);
    let param_defs = build_param_defs(func);
    let env = FnRefineEnv {
        func,
        interns,
        cfg: &cfg,
        prov_info,
        param_defs: &param_defs,
    };

    let mut known_bool: BTreeMap<ValueId, bool> = BTreeMap::new();
    env.collect_dominating_bool_facts(cx, sink_blk, &mut known_bool);
    if known_bool.is_empty() {
        return base.clone();
    }

    let mut structural_preds: Vec<StructuralFieldPred> = Vec::new();
    for (&bv, &expect) in &known_bool {
        if let Some(sp) = env.extract_structural_field_pred(cx, bv, expect) {
            structural_preds.push(sp);
        }
    }

    let st = FnRefineState {
        env,
        val_prov,
        known_bool,
        structural_preds,
        reachable_filter: None,
    };
    resolve_val(
        cx,
        &st,
        val,
        ResolveQuery {
            sink_blk,
            proj_tuple_elem: None,
            depth: 0,
            call_depth: 0,
        },
    )
}

fn op_is_non_mutating_for_pred<F: std::borrow::Borrow<Func>>(
    cx: &RefineCx<'_, F>,
    interns: &Interns,
    op: &mires_jir_ssa::repr::Op,
    allowed_reborrow_val: Option<ValueId>,
) -> bool {
    match &op.kind {
        OpKind::Const(_)
        | OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Aggregate { .. }
        | OpKind::Repeat { .. }
        | OpKind::Field { .. }
        | OpKind::Discriminant(_)
        | OpKind::CellAlloc(_)
        | OpKind::CellLoad(_)
        | OpKind::Deref(_)
        | OpKind::SliceView { .. }
        | OpKind::Binary { .. }
        | OpKind::Unary { .. }
        | OpKind::Cast { .. }
        | OpKind::Assert { .. }
        | OpKind::VtableEq { .. } => true,
        OpKind::Drop { glue, .. } => matches!(glue, DropGlue::None),
        OpKind::BorrowView {
            root,
            path,
            mutable,
        } => {
            if !*mutable {
                true
            } else {
                matches!(root, Root::Value(_))
                    && path.as_slice() == [Proj::Deref]
                    && allowed_reborrow_val.is_some()
                    && op.result == allowed_reborrow_val
            }
        }
        OpKind::Call {
            callee, semantic, ..
        } => {
            if let RCallee::Direct { link_name, .. } = callee {
                !is_intercepted_tier_a_call(semantic, callee, interns, cx.link_table, cx.policy)
                    && interns
                        .str(*link_name)
                        .and_then(|s| eval_pure_const_callee(cx, s, 0))
                        .is_some()
            } else {
                false
            }
        }
        // Fail closed on mutating/address-taking/side-effecting ops.
        OpKind::SetField { .. }
        | OpKind::SetDiscriminant { .. }
        | OpKind::CellStore { .. }
        | OpKind::RawView { .. }
        | OpKind::StoreThrough { .. }
        | OpKind::Intrinsic { .. }
        | OpKind::Host { .. }
        | OpKind::SpillRead(_)
        | OpKind::SpillWrite { .. }
        | OpKind::NativeMap(_)
        | OpKind::NativeRc(_)
        | OpKind::NativeVec(_)
        | OpKind::SoaVec(_) => false,
    }
}

/// Fail-closed check that every execution path from `origin` (a dominating `Deref` site or
/// function entry `bb0`) to `(end_bb, end_before_oi)` contains exclusively `is_allowed` ops and
/// never cycles back through `end_bb` without re-executing `origin`.
fn no_mutation_between(
    func: &Func,
    cfg: &Cfg,
    origin: PredOrigin,
    end_bb: RBlockId,
    end_before_oi: usize,
    is_allowed: impl Fn(&mires_jir_ssa::repr::Op) -> bool,
) -> bool {
    let (start_bb, start_after_oi) = match origin {
        PredOrigin::DerefSite(bb, oi) => (bb, Some(oi)),
        PredOrigin::EntryParam => (RBlockId(0), None),
    };
    if start_after_oi.is_none() && !cfg.preds[RBlockId(0)].is_empty() {
        return false;
    }
    if !cfg.doms.dominates(start_bb, end_bb) {
        return false;
    }
    if start_bb == end_bb {
        let lo = match start_after_oi {
            Some(oi) if oi < end_before_oi => oi + 1,
            Some(_) => return false,
            None => 0,
        };
        for op in func.blocks[start_bb]
            .all_ops()
            .skip(lo)
            .take(end_before_oi - lo)
        {
            if !is_allowed(op) {
                return false;
            }
        }
        return true;
    }
    for op in func.blocks[end_bb].all_ops().take(end_before_oi) {
        if !is_allowed(op) {
            return false;
        }
    }
    if cfg.preds[end_bb].is_empty() {
        return false;
    }
    let mut visited: BTreeSet<RBlockId> = BTreeSet::new();
    let mut work: Vec<RBlockId> = Vec::new();
    for &p in &cfg.preds[end_bb] {
        if p == end_bb {
            return false;
        }
        if visited.insert(p) {
            work.push(p);
        }
    }
    while let Some(b) = work.pop() {
        if b == end_bb {
            return false;
        }
        if b == start_bb {
            let lo = start_after_oi.map_or(0, |oi| oi + 1);
            for op in func.blocks[b].all_ops().skip(lo) {
                if !is_allowed(op) {
                    return false;
                }
            }
            continue;
        }
        for op in func.blocks[b].all_ops() {
            if !is_allowed(op) {
                return false;
            }
        }
        if cfg.preds[b].is_empty() {
            return false;
        }
        for &p in &cfg.preds[b] {
            if p == end_bb {
                return false;
            }
            if visited.insert(p) {
                work.push(p);
            }
        }
    }
    true
}
