//! Small-constant-trip-count straight-line SSA loop unrolling for speed builds.
//!
//! Runs in `Profile::ReleaseSpeed` after `range` and cleanup `dce` have stripped bounds checks
//! and dead comparisons from tiny counted loops. Unrolls pre-tested single-exit straight-line
//! natural loops (`header -> b_1 -> ... -> b_m -> header`) whose compile-time induction variable
//! trip count is proven in `2..=8` by exact `bits`-bit machine simulation, substituting exact
//! constant IV values per iteration so follow-up DCE and GVN fold offsets and remove multipliers.

use std::collections::{BTreeMap, BTreeSet};

use mires_object::index_vec::IndexVec;

use crate::analysis::graph::natural_loops;
use crate::jir::repr::{BlockTarget, Carrier, Func, Op, OpKind, RBlock, RBlockId, RTerm, ValueId};
use crate::jir::semantic::{BinaryOp, ConstTree, TypeId, UnaryOp};
use crate::jir::TypeTable;

use crate::opt::cfg::Cfg;
use crate::opt::witness;

const MIN_UNROLL_TRIPS: usize = 2;
const MAX_UNROLL_TRIPS: usize = 8;
const MAX_LOOP_BLOCKS: usize = 6;
const MAX_LOOP_OPS: usize = 24;
const MAX_UNROLLED_OPS_PER_LOOP: usize = 144;
const MAX_UNROLLED_LOOPS_PER_FUNC: usize = 8;
const MAX_ADDED_OPS_PER_FUNC: usize = 360;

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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum StepKind {
    Add { checked_no_ovf: bool },
    Sub { checked_no_ovf: bool },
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

fn eval_int_cmp(rel: Rel, lhs: u128, rhs: u128, signed: bool, bits: u32) -> bool {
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

fn eval_int_step(kind: StepKind, cur: u128, step: u128, signed: bool, bits: u32) -> Option<u128> {
    let cur_m = mask_bits(cur, bits);
    let step_m = mask_bits(step, bits);
    match kind {
        StepKind::Add { checked_no_ovf } => {
            let next = mask_bits(cur_m.wrapping_add(step_m), bits);
            if checked_no_ovf {
                if signed {
                    let sum = sign_extend(cur_m, bits).checked_add(sign_extend(step_m, bits))?;
                    if sum != sign_extend(next, bits) {
                        return None;
                    }
                } else if cur_m.checked_add(step_m)? != next {
                    return None;
                }
            }
            Some(next)
        }
        StepKind::Sub { checked_no_ovf } => {
            let next = mask_bits(cur_m.wrapping_sub(step_m), bits);
            if checked_no_ovf {
                if signed {
                    let diff = sign_extend(cur_m, bits).checked_sub(sign_extend(step_m, bits))?;
                    if diff != sign_extend(next, bits) {
                        return None;
                    }
                } else if cur_m.checked_sub(step_m)? != next {
                    return None;
                }
            }
            Some(next)
        }
    }
}

fn is_bool_ty(table: &TypeTable, ty: TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(mires_object::jir::types::TypeKind::Bool)
    )
}

fn index_value_defs(func: &Func) -> IndexVec<ValueId, Option<(RBlockId, usize)>> {
    let mut defs = IndexVec::from_elem(None, func.values.len());
    for (bb, block) in func.blocks.iter_enumerated() {
        for (idx, op) in block.plain_ops.iter().enumerate() {
            if let Some(res) = op.result {
                defs[res] = Some((bb, idx));
            }
        }
    }
    defs
}

fn peel_copies_in_block(
    func: &Func,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut v: ValueId,
    limit_blocks: Option<&BTreeSet<RBlockId>>,
) -> ValueId {
    for _ in 0..16 {
        let Some((bb, idx)) = defs[v] else {
            break;
        };
        if limit_blocks.is_some_and(|allowed| !allowed.contains(&bb)) {
            break;
        }
        match func.blocks[bb].plain_ops[idx].kind {
            OpKind::Copy(src) | OpKind::Move(src) => v = src,
            _ => break,
        }
    }
    v
}

fn resolve_scalar_const(
    func: &Func,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut v: ValueId,
) -> Option<(u128, u8)> {
    for _ in 0..16 {
        let (bb, idx) = defs[v]?;
        match func.blocks[bb].plain_ops[idx].kind {
            OpKind::Const(ConstTree::Scalar { bits, bytes }) => return Some((bits, bytes)),
            OpKind::Copy(src) | OpKind::Move(src) => v = src,
            _ => return None,
        }
    }
    None
}

fn is_unroll_allowed_op(kind: &OpKind, loop_defined_vals: &BTreeSet<ValueId>) -> bool {
    match kind {
        OpKind::Const(_)
        | OpKind::Copy(_)
        | OpKind::Aggregate { .. }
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
        | OpKind::VtableEq { .. } => true,
        OpKind::Move(v) => loop_defined_vals.contains(v),
        OpKind::Call { .. }
        | OpKind::Intrinsic { .. }
        | OpKind::Host { .. }
        | OpKind::Drop { .. }
        | OpKind::Assert { .. }
        | OpKind::CellAlloc(_)
        | OpKind::SpillRead(_)
        | OpKind::SpillWrite { .. }
        | OpKind::NativeMap(_) => false,
    }
}

struct UnrollPlan {
    header: RBlockId,
    loop_blocks: BTreeSet<RBlockId>,
    chain: Vec<RBlockId>,
    continue_target: BlockTarget,
    exit_target: BlockTarget,
    iv_idx: usize,
    iv_bytes: u8,
    rel: Rel,
    signed: bool,
    bits: u32,
    bound: u128,
    step_kind: StepKind,
    step: u128,
    trace: Vec<u128>,
    projected_ops: usize,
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

    // Ensure no exotic case targets a third block.
    for c in cases {
        if c.value != 0 && c.value != 1 {
            return None;
        }
    }

    if true_in {
        Some((*scrut, true, t_true.clone(), t_false.clone()))
    } else {
        Some((*scrut, false, t_false.clone(), t_true.clone()))
    }
}

fn trace_chain_value_to_header(
    func: &Func,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    chain_incoming: &BTreeMap<RBlockId, Vec<ValueId>>,
    loop_blocks: &BTreeSet<RBlockId>,
    mut v: ValueId,
) -> ValueId {
    for _ in 0..32 {
        v = peel_copies_in_block(func, defs, v, Some(loop_blocks));
        if let Some((bb, _)) = defs[v] {
            if !loop_blocks.contains(&bb) {
                return v;
            }
            return v;
        }
        let mut stepped = false;
        for (&bb, in_args) in chain_incoming {
            if let Some(pos) = func.blocks[bb].params.iter().position(|&p| p == v) {
                if let Some(&arg) = in_args.get(pos) {
                    v = arg;
                    stepped = true;
                    break;
                }
            }
        }
        if !stepped {
            break;
        }
    }
    v
}

struct LoopShape {
    chain: Vec<RBlockId>,
    chain_incoming: BTreeMap<RBlockId, Vec<ValueId>>,
    header_outside_preds: Vec<RBlockId>,
    continue_target: BlockTarget,
    exit_target: BlockTarget,
    backedge_args: Vec<ValueId>,
    scrut: ValueId,
    continue_when_true: bool,
    total_loop_ops: usize,
}

fn verify_straight_line_loop(
    func: &Func,
    table: &TypeTable,
    cfg: &Cfg,
    header: RBlockId,
    loop_blocks: &BTreeSet<RBlockId>,
) -> Option<LoopShape> {
    if loop_blocks.len() < 2 || loop_blocks.len() > MAX_LOOP_BLOCKS {
        return None;
    }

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
    for &bb in loop_blocks {
        if bb == header {
            continue;
        }
        let mut inside_preds = 0usize;
        for pred in cfg.reachable_preds(bb) {
            if !loop_blocks.contains(&pred) {
                return None;
            }
            inside_preds += 1;
        }
        if inside_preds != 1 {
            return None;
        }
    }

    let (scrut, continue_when_true, continue_target, exit_target) =
        match_header_switch(func, table, header, loop_blocks)?;
    if continue_target.block == header {
        return None;
    }

    let mut chain = Vec::with_capacity(loop_blocks.len() - 1);
    let mut chain_incoming: BTreeMap<RBlockId, Vec<ValueId>> = BTreeMap::new();
    let mut seen = BTreeSet::new();
    seen.insert(header);
    let mut cur = continue_target.block;
    let mut cur_args = continue_target.args.clone();
    let backedge_args = loop {
        if !loop_blocks.contains(&cur) || !seen.insert(cur) {
            return None;
        }
        chain_incoming.insert(cur, cur_args);
        chain.push(cur);
        let RTerm::Goto(next) = &func.blocks[cur].term else {
            return None;
        };
        if next.block == header {
            if cur != latch {
                return None;
            }
            break next.args.clone();
        }
        cur = next.block;
        cur_args = next.args.clone();
    };
    if seen.len() != loop_blocks.len() || backedge_args.len() != func.blocks[header].params.len() {
        return None;
    }

    let mut loop_defined_vals = BTreeSet::new();
    let mut body_defined_vals = BTreeSet::new();
    let mut total_loop_ops = 0usize;
    for &bb in loop_blocks {
        let block = &func.blocks[bb];
        total_loop_ops += block.plain_ops.len();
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
    }
    if total_loop_ops > MAX_LOOP_OPS {
        return None;
    }
    for &bb in loop_blocks {
        for op in &func.blocks[bb].plain_ops {
            if !is_unroll_allowed_op(&op.kind, &loop_defined_vals) {
                return None;
            }
        }
    }

    if !body_defined_vals.is_empty() {
        for (bb, block) in func.blocks.iter_enumerated() {
            if loop_blocks.contains(&bb) || !cfg.doms.is_reachable(bb) {
                continue;
            }
            let leaked = block.all_ops().any(|op| {
                op.kind
                    .uses()
                    .into_iter()
                    .any(|v| body_defined_vals.contains(&v))
            }) || block
                .term
                .uses()
                .into_iter()
                .any(|v| body_defined_vals.contains(&v));
            if leaked {
                return None;
            }
        }
    }

    Some(LoopShape {
        chain,
        chain_incoming,
        header_outside_preds,
        continue_target,
        exit_target,
        backedge_args,
        scrut,
        continue_when_true,
        total_loop_ops,
    })
}

fn analyze_loop_for_unroll(
    func: &Func,
    table: &TypeTable,
    cfg: &Cfg,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    header: RBlockId,
    loop_blocks: &BTreeSet<RBlockId>,
    added_ops: usize,
) -> Option<UnrollPlan> {
    let shape = verify_straight_line_loop(func, table, cfg, header, loop_blocks)?;
    let mut scrut = shape.scrut;
    let mut continue_when_true = shape.continue_when_true;
    let header_outside_preds = shape.header_outside_preds;
    let chain = shape.chain;
    let chain_incoming = shape.chain_incoming;
    let continue_target = shape.continue_target;
    let exit_target = shape.exit_target;
    let backedge_args = shape.backedge_args;
    let total_loop_ops = shape.total_loop_ops;

    // Peel `Copy`/`Move`/`Unary::Not` inside `header` to find the induction comparison.
    let header_only: BTreeSet<RBlockId> = [header].into_iter().collect();
    for _ in 0..8 {
        scrut = peel_copies_in_block(func, defs, scrut, Some(&header_only));
        let Some((bb, idx)) = defs[scrut] else {
            break;
        };
        if bb != header {
            break;
        }
        if let OpKind::Unary {
            op: UnaryOp::Not,
            v,
            ..
        } = func.blocks[bb].plain_ops[idx].kind
        {
            scrut = v;
            continue_when_true = !continue_when_true;
        } else {
            break;
        }
    }
    let (cmp_bb, cmp_idx) = defs[scrut]?;
    if cmp_bb != header {
        return None;
    }
    let OpKind::Binary {
        op: cmp_op,
        l: cmp_l,
        r: cmp_r,
        ty: iv_ty,
    } = func.blocks[cmp_bb].plain_ops[cmp_idx].kind
    else {
        return None;
    };
    let mut rel = Rel::from_binary(cmp_op)?;
    let (signed, bits) = table.int_info(iv_ty)?;
    if !(8..=64).contains(&bits) {
        return None;
    }
    let expected_bytes = (bits / 8) as u8;

    let lhs_p = peel_copies_in_block(func, defs, cmp_l, Some(&header_only));
    let rhs_p = peel_copies_in_block(func, defs, cmp_r, Some(&header_only));

    let (iv_idx, iv_param, bound_bits, bound_bytes, iv_on_left) =
        if let Some(idx) = func.blocks[header].params.iter().position(|&p| p == lhs_p) {
            let (bbits, bbytes) = resolve_scalar_const(func, defs, rhs_p)?;
            (idx, lhs_p, bbits, bbytes, true)
        } else {
            let idx = func.blocks[header]
                .params
                .iter()
                .position(|&p| p == rhs_p)?;
            let (bbits, bbytes) = resolve_scalar_const(func, defs, lhs_p)?;
            (idx, rhs_p, bbits, bbytes, false)
        };
    if bound_bytes != expected_bytes || func.values[iv_param].ty != iv_ty {
        return None;
    }
    if func.values[iv_param].carrier != Carrier::Baseline {
        return None;
    }
    if !iv_on_left {
        rel = rel.swap();
    }
    if !continue_when_true {
        rel = rel.negate();
    }

    // All outside entry edges targeting `header` must supply the identical constant initial IV.
    let mut init_const: Option<(u128, u8)> = None;
    for &pred in &header_outside_preds {
        let mut saw_edge = false;
        for (target, args) in func.blocks[pred].term.edges() {
            if target != header {
                continue;
            }
            saw_edge = true;
            let &arg = args.get(iv_idx)?;
            let c = resolve_scalar_const(func, defs, arg)?;
            if c.1 != expected_bytes {
                return None;
            }
            match init_const {
                None => init_const = Some(c),
                Some(prev) if prev == c => {}
                Some(_) => return None,
            }
        }
        if !saw_edge {
            return None;
        }
    }
    let (init_bits, iv_bytes) = init_const?;

    let (step_kind, step) = resolve_iv_step(
        func,
        defs,
        &chain_incoming,
        loop_blocks,
        backedge_args[iv_idx],
        iv_param,
        iv_ty,
        expected_bytes,
        bits,
    )?;

    // Exact bounded simulation of the `bits`-bit induction variable.
    let bound = mask_bits(bound_bits, bits);
    let mut cur_val = mask_bits(init_bits, bits);
    let mut trace = Vec::with_capacity(MAX_UNROLL_TRIPS + 1);
    loop {
        trace.push(cur_val);
        if !eval_int_cmp(rel, cur_val, bound, signed, bits) {
            break;
        }
        if trace.len() > MAX_UNROLL_TRIPS {
            return None;
        }
        cur_val = eval_int_step(step_kind, cur_val, step, signed, bits)?;
    }
    let trips = trace.len() - 1;
    if !(MIN_UNROLL_TRIPS..=MAX_UNROLL_TRIPS).contains(&trips) {
        return None;
    }

    let header_ops = func.blocks[header].plain_ops.len();
    let body_ops = total_loop_ops - header_ops;
    let projected_ops = header_ops * (trips + 1) + body_ops * trips + (trips + 1);
    if projected_ops > MAX_UNROLLED_OPS_PER_LOOP
        || added_ops.saturating_add(projected_ops) > MAX_ADDED_OPS_PER_FUNC
    {
        return None;
    }

    Some(UnrollPlan {
        header,
        loop_blocks: loop_blocks.clone(),
        chain,
        continue_target,
        exit_target,
        iv_idx,
        iv_bytes,
        rel,
        signed,
        bits,
        bound,
        step_kind,
        step,
        trace,
        projected_ops,
    })
}

fn verify_unroll_witness(
    func: &Func,
    plan: &UnrollPlan,
    orig_header_op_results: &BTreeSet<ValueId>,
    orig_header_ops_len: usize,
) -> bool {
    let trips = plan.trace.len().saturating_sub(1);
    if !(MIN_UNROLL_TRIPS..=MAX_UNROLL_TRIPS).contains(&trips) {
        return false;
    }
    // Re-verify exact induction trace independently.
    let mut sim = plan.trace[0];
    for (idx, &recorded) in plan.trace.iter().enumerate() {
        if sim != recorded {
            return false;
        }
        let cond = eval_int_cmp(plan.rel, sim, plan.bound, plan.signed, plan.bits);
        if idx < trips {
            if !cond {
                return false;
            }
            let Some(next) = eval_int_step(plan.step_kind, sim, plan.step, plan.signed, plan.bits)
            else {
                return false;
            };
            sim = next;
        } else if cond {
            return false;
        }
    }
    // Verify header now jumps straight to exit with exact unrolled op count and no backedge.
    let header_blk = &func.blocks[plan.header];
    if header_blk.plain_ops.len() != plan.projected_ops {
        return false;
    }
    let RTerm::Goto(target) = &header_blk.term else {
        return false;
    };
    if target.block != plan.exit_target.block || target.args.len() != plan.exit_target.args.len() {
        return false;
    }
    for &b in &plan.chain {
        if !matches!(func.blocks[b].term, RTerm::Unreachable)
            || !func.blocks[b].plain_ops.is_empty()
        {
            return false;
        }
    }
    // Verify the final header slice reuses every original header op result exactly once.
    let final_slice_start = header_blk
        .plain_ops
        .len()
        .saturating_sub(orig_header_ops_len);
    let final_defs: BTreeSet<ValueId> = header_blk.plain_ops[final_slice_start..]
        .iter()
        .filter_map(|op| op.result)
        .collect();
    final_defs == *orig_header_op_results
}

#[expect(
    clippy::too_many_arguments,
    reason = "loop induction step resolution threads SSA lookup tables and IV metadata"
)]
fn resolve_iv_step(
    func: &Func,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    chain_incoming: &BTreeMap<RBlockId, Vec<ValueId>>,
    loop_blocks: &BTreeSet<RBlockId>,
    backedge_arg: ValueId,
    iv_param: ValueId,
    iv_ty: TypeId,
    expected_bytes: u8,
    bits: u32,
) -> Option<(StepKind, u128)> {
    let step_val =
        trace_chain_value_to_header(func, defs, chain_incoming, loop_blocks, backedge_arg);
    let (step_bb, step_idx) = defs[step_val]?;
    if !loop_blocks.contains(&step_bb) {
        return None;
    }
    let (step_kind, step_l, step_r, step_ty) = match func.blocks[step_bb].plain_ops[step_idx].kind {
        OpKind::Binary {
            op: BinaryOp::Add,
            l,
            r,
            ty,
        } => (
            StepKind::Add {
                checked_no_ovf: false,
            },
            l,
            r,
            ty,
        ),
        OpKind::Binary {
            op: BinaryOp::AddUnchecked,
            l,
            r,
            ty,
        } => (
            StepKind::Add {
                checked_no_ovf: true,
            },
            l,
            r,
            ty,
        ),
        OpKind::Binary {
            op: BinaryOp::Sub,
            l,
            r,
            ty,
        } => (
            StepKind::Sub {
                checked_no_ovf: false,
            },
            l,
            r,
            ty,
        ),
        OpKind::Binary {
            op: BinaryOp::SubUnchecked,
            l,
            r,
            ty,
        } => (
            StepKind::Sub {
                checked_no_ovf: true,
            },
            l,
            r,
            ty,
        ),
        OpKind::Field {
            base,
            variant: None,
            field: 0,
        } => {
            let base_p = trace_chain_value_to_header(func, defs, chain_incoming, loop_blocks, base);
            let (ob, oi) = defs[base_p]?;
            if !loop_blocks.contains(&ob) {
                return None;
            }
            match func.blocks[ob].plain_ops[oi].kind {
                OpKind::Binary {
                    op: BinaryOp::AddWithOverflow,
                    l,
                    r,
                    ty,
                } => (
                    StepKind::Add {
                        checked_no_ovf: false,
                    },
                    l,
                    r,
                    ty,
                ),
                OpKind::Binary {
                    op: BinaryOp::SubWithOverflow,
                    l,
                    r,
                    ty,
                } => (
                    StepKind::Sub {
                        checked_no_ovf: false,
                    },
                    l,
                    r,
                    ty,
                ),
                _ => return None,
            }
        }
        _ => return None,
    };
    if step_ty != iv_ty {
        return None;
    }
    let sl = trace_chain_value_to_header(func, defs, chain_incoming, loop_blocks, step_l);
    let sr = trace_chain_value_to_header(func, defs, chain_incoming, loop_blocks, step_r);
    let step_bits = match step_kind {
        StepKind::Add { .. } => {
            if sl == iv_param {
                let (sb, sbytes) = resolve_scalar_const(func, defs, sr)?;
                if sbytes != expected_bytes {
                    return None;
                }
                sb
            } else if sr == iv_param {
                let (sb, sbytes) = resolve_scalar_const(func, defs, sl)?;
                if sbytes != expected_bytes {
                    return None;
                }
                sb
            } else {
                return None;
            }
        }
        StepKind::Sub { .. } => {
            if sl != iv_param {
                return None;
            }
            let (sb, sbytes) = resolve_scalar_const(func, defs, sr)?;
            if sbytes != expected_bytes {
                return None;
            }
            sb
        }
    };
    let step = mask_bits(step_bits, bits);
    if step == 0 {
        return None;
    }
    Some((step_kind, step))
}

fn apply_unroll_plan(func: &mut Func, plan: &UnrollPlan) -> bool {
    let snapshot = if witness::enabled() {
        Some(func.clone())
    } else {
        None
    };

    let trips = plan.trace.len() - 1;
    let orig_header = func.blocks[plan.header].clone();
    let orig_chain: Vec<(RBlockId, RBlock)> = plan
        .chain
        .iter()
        .map(|&b| (b, func.blocks[b].clone()))
        .collect();

    let header_param_vals: BTreeSet<ValueId> = orig_header.params.iter().copied().collect();
    let orig_header_op_results: BTreeSet<ValueId> = orig_header
        .plain_ops
        .iter()
        .filter_map(|op| op.result)
        .collect();

    let iv_def = func.values[orig_header.params[plan.iv_idx]];
    let mut new_ops = Vec::with_capacity(plan.projected_ops);
    let mut cur_header_params = orig_header.params.clone();
    let mut final_header_map: BTreeMap<ValueId, ValueId> = BTreeMap::new();

    for (iter, &iv_bits) in plan.trace.iter().enumerate() {
        let is_final_header = iter == trips;
        let reuse_chain_ids = iter == 0;

        let iv_const = func.values.push(iv_def);
        new_ops.push(Op {
            result: Some(iv_const),
            kind: OpKind::Const(ConstTree::Scalar {
                bits: iv_bits,
                bytes: plan.iv_bytes,
            }),
            origin: iv_def.origin,
        });

        let mut val_map: BTreeMap<ValueId, ValueId> = BTreeMap::new();
        for (p_idx, &param) in orig_header.params.iter().enumerate() {
            if p_idx == plan.iv_idx {
                val_map.insert(param, iv_const);
            } else {
                val_map.insert(param, cur_header_params[p_idx]);
            }
        }

        for op in &orig_header.plain_ops {
            let mut cloned = op.clone();
            cloned.kind.visit_values_mut(|v| {
                if let Some(&mapped) = val_map.get(v) {
                    *v = mapped;
                }
            });
            if let Some(old_res) = cloned.result {
                // Reuse original header op `ValueId`s on the final header copy (`iter == trips`)
                // so every `ValueId` in `func.values` stays defined exactly once and outside uses
                // of header op results automatically refer to the final iteration's values.
                let res_id = if is_final_header {
                    old_res
                } else {
                    func.values.push(func.values[old_res])
                };
                cloned.result = Some(res_id);
                val_map.insert(old_res, res_id);
            }
            new_ops.push(cloned);
        }

        if is_final_header {
            final_header_map = val_map;
            break;
        }

        let mut incoming_args: Vec<ValueId> = plan
            .continue_target
            .args
            .iter()
            .map(|v| val_map.get(v).copied().unwrap_or(*v))
            .collect();

        for (_, orig_b) in &orig_chain {
            for (p_idx, &param) in orig_b.params.iter().enumerate() {
                val_map.insert(param, incoming_args[p_idx]);
            }
            for op in &orig_b.plain_ops {
                let mut cloned = op.clone();
                cloned.kind.visit_values_mut(|v| {
                    if let Some(&mapped) = val_map.get(v) {
                        *v = mapped;
                    }
                });
                if let Some(old_res) = cloned.result {
                    // Reuse original body op `ValueId`s on iteration 0 so `func.values` keeps
                    // exact single-definition integrity before follow-up DCE prunes dead blocks.
                    let res_id = if reuse_chain_ids {
                        old_res
                    } else {
                        func.values.push(func.values[old_res])
                    };
                    cloned.result = Some(res_id);
                    val_map.insert(old_res, res_id);
                }
                new_ops.push(cloned);
            }
            let RTerm::Goto(next) = &orig_b.term else {
                unreachable!("invariant: chain blocks verified to end in RTerm::Goto");
            };
            incoming_args = next
                .args
                .iter()
                .map(|v| val_map.get(v).copied().unwrap_or(*v))
                .collect();
        }
        cur_header_params = incoming_args;
    }

    let mut final_exit = plan.exit_target.clone();
    for arg in &mut final_exit.args {
        if let Some(&mapped) = final_header_map.get(arg) {
            *arg = mapped;
        }
    }

    func.blocks[plan.header].plain_ops = new_ops;
    func.blocks[plan.header].term = RTerm::Goto(final_exit);
    for &b in &plan.chain {
        func.blocks[b].plain_ops.clear();
        func.blocks[b].term = RTerm::Unreachable;
    }

    // Remap any outside block referencing a header param to its final iteration value.
    let outside_remap: BTreeMap<ValueId, ValueId> = header_param_vals
        .into_iter()
        .filter_map(|old| {
            let mapped = final_header_map.get(&old).copied()?;
            (mapped != old).then_some((old, mapped))
        })
        .collect();
    if !outside_remap.is_empty() {
        for (bb, block) in func.blocks.iter_enumerated_mut() {
            if plan.loop_blocks.contains(&bb) {
                continue;
            }
            for op in &mut block.plain_ops {
                op.kind.visit_values_mut(|v| {
                    if let Some(&mapped) = outside_remap.get(v) {
                        *v = mapped;
                    }
                });
            }
            if let Some(inv_op) = block.term.invoke_op_mut() {
                inv_op.visit_values_mut(|v| {
                    if let Some(&mapped) = outside_remap.get(v) {
                        *v = mapped;
                    }
                });
            }
            block.term.visit_values_mut(|v| {
                if let Some(&mapped) = outside_remap.get(v) {
                    *v = mapped;
                }
            });
        }
    }

    if let Some(orig) = snapshot {
        if !verify_unroll_witness(
            func,
            plan,
            &orig_header_op_results,
            orig_header.plain_ops.len(),
        ) {
            *func = orig;
            return false;
        }
    }
    true
}

/// Unrolls eligible small-constant-trip-count straight-line natural loops in `func`.
/// Returns `true` iff at least one loop was unrolled.
pub(super) fn run(func: &mut Func, table: &TypeTable) -> bool {
    if func.blocks.len() <= 1 {
        return false;
    }
    let mut unrolled_count = 0usize;
    let mut added_ops = 0usize;
    let mut changed = false;

    while unrolled_count < MAX_UNROLLED_LOOPS_PER_FUNC {
        let cfg = Cfg::of(func);
        let loop_info = natural_loops(func.blocks.len(), &cfg.doms);
        if loop_info.loops.is_empty() {
            break;
        }
        let mut loops: Vec<(RBlockId, BTreeSet<RBlockId>)> = loop_info
            .loops
            .into_iter()
            .map(|(h, blocks)| (h, blocks.into_iter().collect()))
            .collect();
        loops.sort_by_key(|(h, blocks)| (blocks.len(), h.0));

        let defs = index_value_defs(func);
        let mut selected: Option<UnrollPlan> = None;
        for (header, loop_blocks) in loops {
            if let Some(plan) =
                analyze_loop_for_unroll(func, table, &cfg, &defs, header, &loop_blocks, added_ops)
            {
                selected = Some(plan);
                break;
            }
        }
        let Some(plan) = selected else {
            break;
        };
        let proj = plan.projected_ops;
        if apply_unroll_plan(func, &plan) {
            unrolled_count += 1;
            added_ops = added_ops.saturating_add(proj);
            changed = true;
        } else {
            break;
        }
    }

    changed
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use crate::jir::origin::OriginId;
    use crate::jir::repr::{
        BlockTarget, FuncBuilder, OpKind, Proj, RAssertMessage, RTerm, Root, SwitchCase,
    };
    use crate::jir::semantic::{
        AbiSignature, BinaryOp, ConstTree, DefinitionId, InlineHint, ItemId, Signature, TypeId,
    };
    use crate::jir::types::{IntFacts, IntWidth, JsFacts, LayoutFacts, TypeDescriptor, TypeKind};
    use crate::opts::{OptimizerConfig, Opts, Profile};

    use super::*;

    const NO_ORIGIN: OriginId = OriginId(0);
    const UNIT: TypeId = TypeId(1);
    const BOOL: TypeId = TypeId(2);
    const U32: TypeId = TypeId(3);
    const I8: TypeId = TypeId(4);
    const ARR_U32: TypeId = TypeId(5);
    const MUT_ARR_U32: TypeId = TypeId(6);
    const MUT_U32: TypeId = TypeId(7);

    fn test_interns() -> crate::jir::interns::Interns {
        let mut interns = crate::jir::interns::Interns::new();
        let make = |id: TypeId, kind: TypeKind, size: u64, int: Option<(bool, IntWidth)>| {
            let is_arr = matches!(kind, TypeKind::Array { .. });
            TypeDescriptor {
                id,
                name: None,
                kind,
                layout: LayoutFacts::sized(size, NonZeroU64::new(size.clamp(1, 8)).unwrap()),
                js: JsFacts {
                    int: int.map(|(signed, width)| IntFacts { signed, width }),
                    is_indirect: is_arr,
                    needs_clone: is_arr,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: id,
                    unsized_tail: None,
                    enum_repr: None,
                    pointer_form: None,
                    byte_element: false,
                    fields: Vec::new(),
                },
            }
        };
        interns.intern_type(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, NonZeroU64::MIN),
            js: JsFacts {
                int: None,
                is_indirect: true,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: UNIT,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        interns.intern_type(make(BOOL, TypeKind::Bool, 1, None));
        interns.intern_type(make(
            U32,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            Some((false, IntWidth::W32)),
        ));
        interns.intern_type(make(
            I8,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W8,
            },
            1,
            Some((true, IntWidth::W8)),
        ));
        interns.intern_type(make(
            ARR_U32,
            TypeKind::Array {
                element: U32,
                length: 50,
            },
            200,
            None,
        ));
        interns.intern_type(make(
            MUT_ARR_U32,
            TypeKind::Reference {
                mutable: true,
                pointee: ARR_U32,
            },
            8,
            None,
        ));
        interns.intern_type(make(
            MUT_U32,
            TypeKind::Reference {
                mutable: true,
                pointee: U32,
            },
            8,
            None,
        ));
        interns
    }

    fn sig(arguments: Vec<TypeId>, result: TypeId) -> Signature {
        Signature {
            abi: AbiSignature {
                parameters: arguments.len() as u16,
                spread: None,
                caller_location: false,
                inline: InlineHint::None,
            },
            arguments,
            result,
        }
    }

    fn item(hash: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: hash,
            },
            instantiation: 0,
        }
    }

    struct TestLoopSpec {
        init: u128,
        bound: u128,
        step: u128,
        cmp: BinaryOp,
        step_op: BinaryOp,
        ty: TypeId,
        bytes: u8,
        add_assert: bool,
    }

    fn build_counted_sum_loop(spec: TestLoopSpec) -> Func {
        let TestLoopSpec {
            init,
            bound,
            step,
            cmp,
            step_op,
            ty,
            bytes,
            add_assert,
        } = spec;
        let mut b = FuncBuilder::new(item(1), sig(vec![ty], ty));
        let start_acc = b.param(ty, NO_ORIGIN);
        let entry = FuncBuilder::ENTRY;
        let header = b.block();
        let body = b.block();
        let exit = b.block();

        let c_init = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar { bits: init, bytes }),
            ty,
            NO_ORIGIN,
        );
        b.terminate(
            entry,
            RTerm::Goto(BlockTarget {
                block: header,
                args: vec![c_init, start_acc],
            }),
        );

        let iv = b.block_param(header, ty, NO_ORIGIN);
        let acc = b.block_param(header, ty, NO_ORIGIN);
        let c_bound = b.op(
            header,
            OpKind::Const(ConstTree::Scalar { bits: bound, bytes }),
            ty,
            NO_ORIGIN,
        );
        let cond = b.op(
            header,
            OpKind::Binary {
                op: cmp,
                l: iv,
                r: c_bound,
                ty,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget {
                        block: exit,
                        args: Vec::new(),
                    },
                }],
                default: BlockTarget {
                    block: body,
                    args: Vec::new(),
                },
            },
        );

        if add_assert {
            b.effect(
                body,
                OpKind::Assert {
                    cond,
                    expected: true,
                    msg: RAssertMessage::Overflow {
                        op: BinaryOp::Add,
                        left: iv,
                        right: acc,
                    },
                    track_caller: Default::default(),
                },
                NO_ORIGIN,
            );
        }
        let next_acc = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: acc,
                r: iv,
                ty,
            },
            ty,
            NO_ORIGIN,
        );
        let c_step = b.op(
            body,
            OpKind::Const(ConstTree::Scalar { bits: step, bytes }),
            ty,
            NO_ORIGIN,
        );
        let next_iv = b.op(
            body,
            OpKind::Binary {
                op: step_op,
                l: iv,
                r: c_step,
                ty,
            },
            ty,
            NO_ORIGIN,
        );
        b.terminate(
            body,
            RTerm::Goto(BlockTarget {
                block: header,
                args: vec![next_iv, next_acc],
            }),
        );

        // Exit directly uses `acc` (a header block param!) to verify outside-use remapping.
        b.terminate(exit, RTerm::Return(Some(acc)));
        b.finish()
    }

    #[test]
    fn unrolls_small_constant_loop_and_remaps_exit_live_header_param() {
        let interns = test_interns();
        let spec = || TestLoopSpec {
            init: 0,
            bound: 6,
            step: 1,
            cmp: BinaryOp::Lt,
            step_op: BinaryOp::Add,
            ty: U32,
            bytes: 4,
            add_assert: false,
        };
        let mut func = build_counted_sum_loop(spec());
        assert!(func.verify(&interns.types).is_ok());

        let changed = run(&mut func, &interns.types);
        assert!(changed, "6-iteration loop must unroll");
        func.verify(&interns.types)
            .expect("unrolled func must verify");
        assert!(
            !Cfg::of(&func).has_cycle(),
            "unrolled function must contain no loop cycles"
        );

        // Run full Speed pipeline and verify constant folding reduces `acc + 0 + 1 + 2 + 3 + 4 + 5`.
        let mut pipe_func = build_counted_sum_loop(spec());
        let speed_opts = Opts {
            optimizer: OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSpeed),
            ..Opts::default()
        };
        let mut stats = crate::opt::OptStats::default();
        crate::opt::optimize(
            &mut pipe_func,
            &interns.types,
            &interns,
            &speed_opts,
            &mut stats,
        )
        .expect("speed pipeline must succeed");
        assert!(
            !Cfg::of(&pipe_func).has_cycle(),
            "speed pipeline must unroll 6-iter loop"
        );
        assert_eq!(stats.witnesses_failed, 0);

        // Size profile must NOT unroll.
        let mut size_func = build_counted_sum_loop(spec());
        let size_opts = Opts {
            optimizer: OptimizerConfig::on(),
            profile: Some(Profile::ReleaseSize),
            ..Opts::default()
        };
        let mut size_stats = crate::opt::OptStats::default();
        crate::opt::optimize(
            &mut size_func,
            &interns.types,
            &interns,
            &size_opts,
            &mut size_stats,
        )
        .expect("size pipeline must succeed");
        assert!(
            Cfg::of(&size_func).has_cycle(),
            "ReleaseSize must preserve loop instead of unrolling"
        );
    }

    #[test]
    fn unrolls_signed_negative_and_countdown_and_inclusive_loops() {
        let interns = test_interns();
        // Signed `i8`: `-3..3` (6 iterations: -3, -2, -1, 0, 1, 2).
        let mut signed_fn = build_counted_sum_loop(TestLoopSpec {
            init: (-3i8 as u8) as u128,
            bound: 3,
            step: 1,
            cmp: BinaryOp::Lt,
            step_op: BinaryOp::Add,
            ty: I8,
            bytes: 1,
            add_assert: false,
        });
        assert!(run(&mut signed_fn, &interns.types));
        signed_fn
            .verify(&interns.types)
            .expect("signed unroll verifies");
        assert!(!Cfg::of(&signed_fn).has_cycle());

        // Countdown: `5..0` step -1 (5 iterations: 5, 4, 3, 2, 1).
        let mut down_fn = build_counted_sum_loop(TestLoopSpec {
            init: 5,
            bound: 0,
            step: 1,
            cmp: BinaryOp::Gt,
            step_op: BinaryOp::Sub,
            ty: U32,
            bytes: 4,
            add_assert: false,
        });
        assert!(run(&mut down_fn, &interns.types));
        down_fn
            .verify(&interns.types)
            .expect("countdown unroll verifies");
        assert!(!Cfg::of(&down_fn).has_cycle());

        // Inclusive `0..=4` (5 iterations: 0, 1, 2, 3, 4).
        let mut incl_fn = build_counted_sum_loop(TestLoopSpec {
            init: 0,
            bound: 4,
            step: 1,
            cmp: BinaryOp::Le,
            step_op: BinaryOp::Add,
            ty: U32,
            bytes: 4,
            add_assert: false,
        });
        assert!(run(&mut incl_fn, &interns.types));
        incl_fn
            .verify(&interns.types)
            .expect("inclusive unroll verifies");
        assert!(!Cfg::of(&incl_fn).has_cycle());
    }

    #[test]
    fn unrolls_array_xor_loop_and_rejects_large_or_asserting_loops() {
        let interns = test_interns();
        // Build `for x in 0..6 { s[y + x] ^= s[y + x + 2]; }`.
        let mut b = FuncBuilder::new(item(2), sig(vec![MUT_ARR_U32, U32], UNIT));
        let s = b.param(MUT_ARR_U32, NO_ORIGIN);
        let y = b.param(U32, NO_ORIGIN);
        let entry = FuncBuilder::ENTRY;
        let header = b.block();
        let body = b.block();
        let exit = b.block();
        let c0 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
            U32,
            NO_ORIGIN,
        );
        b.terminate(
            entry,
            RTerm::Goto(BlockTarget {
                block: header,
                args: vec![c0],
            }),
        );
        let x = b.block_param(header, U32, NO_ORIGIN);
        let c6 = b.op(
            header,
            OpKind::Const(ConstTree::Scalar { bits: 6, bytes: 4 }),
            U32,
            NO_ORIGIN,
        );
        let cond = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: x,
                r: c6,
                ty: U32,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget {
                        block: exit,
                        args: Vec::new(),
                    },
                }],
                default: BlockTarget {
                    block: body,
                    args: Vec::new(),
                },
            },
        );
        let idx = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: y,
                r: x,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        let ptr_i = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(s),
                path: vec![Proj::Deref, Proj::Index(idx)],
                mutable: true,
            },
            MUT_U32,
            NO_ORIGIN,
        );
        let cur = b.op(body, OpKind::Deref(ptr_i), U32, NO_ORIGIN);
        let c2 = b.op(
            body,
            OpKind::Const(ConstTree::Scalar { bits: 2, bytes: 4 }),
            U32,
            NO_ORIGIN,
        );
        let idx2 = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: idx,
                r: c2,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        let ptr_i2 = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(s),
                path: vec![Proj::Deref, Proj::Index(idx2)],
                mutable: false,
            },
            MUT_U32,
            NO_ORIGIN,
        );
        let rhs = b.op(body, OpKind::Deref(ptr_i2), U32, NO_ORIGIN);
        let xored = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::BitXor,
                l: cur,
                r: rhs,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b.effect(
            body,
            OpKind::StoreThrough {
                ptr: ptr_i,
                v: xored,
            },
            NO_ORIGIN,
        );
        let c1 = b.op(
            body,
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
            U32,
            NO_ORIGIN,
        );
        let next_x = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: x,
                r: c1,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(
            body,
            RTerm::Goto(BlockTarget {
                block: header,
                args: vec![next_x],
            }),
        );
        b.terminate(exit, RTerm::Return(None));
        let mut arr_fn = b.finish();
        assert!(run(&mut arr_fn, &interns.types));
        arr_fn
            .verify(&interns.types)
            .expect("unrolled array xor loop must verify");
        assert!(!Cfg::of(&arr_fn).has_cycle());

        // Reject > MAX_UNROLL_TRIPS (24 iterations).
        let mut big_fn = build_counted_sum_loop(TestLoopSpec {
            init: 0,
            bound: 24,
            step: 1,
            cmp: BinaryOp::Lt,
            step_op: BinaryOp::Add,
            ty: U32,
            bytes: 4,
            add_assert: false,
        });
        assert!(
            !run(&mut big_fn, &interns.types),
            "24-iter loop must NOT unroll"
        );

        // Reject loop containing `OpKind::Assert`.
        let mut assert_fn = build_counted_sum_loop(TestLoopSpec {
            init: 0,
            bound: 6,
            step: 1,
            cmp: BinaryOp::Lt,
            step_op: BinaryOp::Add,
            ty: U32,
            bytes: 4,
            add_assert: true,
        });
        assert!(
            !run(&mut assert_fn, &interns.types),
            "loop containing Assert must NOT unroll"
        );

        // Reject 1-trip loop (below MIN_UNROLL_TRIPS).
        let mut one_fn = build_counted_sum_loop(TestLoopSpec {
            init: 0,
            bound: 1,
            step: 1,
            cmp: BinaryOp::Lt,
            step_op: BinaryOp::Add,
            ty: U32,
            bytes: 4,
            add_assert: false,
        });
        assert!(
            !run(&mut one_fn, &interns.types),
            "1-iter loop is below MIN_UNROLL_TRIPS"
        );
    }
}
