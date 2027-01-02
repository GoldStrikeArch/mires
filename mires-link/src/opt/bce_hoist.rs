//! Witness-verified loop versioning / bounds-check hoisting (`bce-hoist`).
//!
//! Runs in `ReleaseSpeed` right after LICM + GVN and immediately before [`super::range`].
//! For an eligible natural loop with a single outside preheader and uneliminated loop-invariant
//! bounds checks, synthesizes a pure loop-invariant precondition chain (`m < len`, `lim <= len`,
//! `iv_init <= lim`, `lim <= i32::MAX - headroom`) and versions the loop into two structurally
//! isomorphic clones:
//!
//! ```text
//! preheader -> guard_0 -> ... -> guard_{k-1} -> fast_loop (all preconditions hold as Edge facts)
//!                  \      ...       \
//!                   +--------> slow_entry -> slow_loop (exact original panic/side-effect semantics)
//! ```
//!
//! Because `if (pure_cond) L_clone else L_orig` is a tautological equivalence, [`AnchoredWitness::LoopVersioned`]
//! verifies guard purity and exact structural isomorphism in its own witness epoch before `range`
//! specializes `fast_loop` using normal `AnchoredWitness::BoundsRemoved` proofs.

use std::collections::{BTreeMap, BTreeSet};

use mires_object::index_vec::IndexVec;

use crate::analysis::graph::natural_loops;
use crate::analysis::heap::is_global_vec_ty;
use crate::jir::origin::OriginId;
use crate::jir::repr::{
    BlockTarget, Carrier, Func, FuncMut, Op, OpKind, Proj, RAssertMessage, RBlock, RBlockId,
    RCallee, RTerm, Root, SwitchCase, ValueDef, ValueId,
};
use crate::jir::semantic::{
    BinaryOp, CallSemantic, CastKind, ConstTree, StandardOperation, TypeId, UnaryOp,
};
use crate::jir::types::{IntWidth, TypeKind};
use crate::jir::TypeTable;

use super::cfg::{mask, Cfg};
use super::dynamic_witness::find_bool_ty;
use super::witness::AnchoredWitness;

const MAX_LOOP_BLOCKS: usize = 160;
const MAX_LOOP_OPS: usize = 650;
const MAX_MULTI_CHECK_LOOP_BLOCKS: usize = 220;
const MAX_MULTI_CHECK_LOOP_OPS: usize = 900;
const MAX_UNSWITCH_LOOP_BLOCKS: usize = 24;
const MAX_UNSWITCH_LOOP_OPS: usize = 160;
const MAX_PRECONDS_PER_LOOP: usize = 8;
const MAX_VERSIONED_LOOPS_PER_FUNC: usize = 8;
/// Headroom below `i32::MAX` for 32-bit trip-limit bounds so stepped backedges (`iv + step` with
/// `step <= 65536`, e.g. match lengths or unrolled chunks) stay strictly within `[0, i32::MAX]`
/// without unsigned wrap while keeping every buffer up to 2.147 GB on the fast path.
const SAFE_I31_HEADROOM: u128 = 65_536;

#[derive(Clone, Copy, Debug)]
enum PreheaderEdge {
    Goto(RBlockId),
    SwitchCase { pred: RBlockId, case_idx: usize },
    SwitchDefault(RBlockId),
}

impl PreheaderEdge {
    const fn pred(self) -> RBlockId {
        match self {
            Self::Goto(p) | Self::SwitchCase { pred: p, .. } | Self::SwitchDefault(p) => p,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum PrecondOperand {
    Val(ValueId),
    Const(u128),
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum PrecondOp {
    Lt,
    Le,
}

impl PrecondOp {
    const fn to_binary(self) -> BinaryOp {
        match self {
            Self::Lt => BinaryOp::Lt,
            Self::Le => BinaryOp::Le,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct Precond {
    lhs: PrecondOperand,
    op: PrecondOp,
    rhs: PrecondOperand,
    int_ty: TypeId,
    width: IntWidth,
}

#[derive(Clone, Copy, Debug)]
struct TripGuard {
    iv: ValueId,
    iv_init: ValueId,
    k: u128,
    cmp_op: BinaryOp,
    lim: ValueId,
    lim_const: Option<u128>,
    int_ty: TypeId,
    bits: u32,
}

impl TripGuard {
    const fn lim_operand(self) -> PrecondOperand {
        match self.lim_const {
            Some(c) => PrecondOperand::Const(c),
            None => PrecondOperand::Val(self.lim),
        }
    }
}

fn width_max(bits: u32) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

/// Runs witness-verified loop versioning over eligible natural loops in `func`.
/// Returns `true` iff at least one loop was versioned.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "raw &mut Func wrapper kept for unit tests and direct callers"
    )
)]
pub fn run(func: &mut Func, table: &TypeTable, witnesses: &mut Vec<AnchoredWitness>) -> bool {
    let (changed, _) = FuncMut::track(func, |fm| run_tracked(fm, table, witnesses));
    changed
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CandidateKind {
    BoundsChecks(usize),
    VtableEqUnswitch,
}

enum VersionTrigger {
    BoundsChecks {
        preconds: Vec<Precond>,
        guard_origin: OriginId,
    },
    VtableEqUnswitch {
        scrut: ValueId,
    },
}

struct ClonedLoopTrial {
    trial: Func,
    slow_to_fast_blk: BTreeMap<RBlockId, RBlockId>,
    block_pairs: Vec<(RBlockId, RBlockId)>,
    fast_entry: RBlockId,
    fast_header: RBlockId,
    slow_entry: RBlockId,
}

/// Dirty-tracking [`FuncMut`] entry point for witness-verified loop versioning (`bce-hoist`).
pub(crate) fn run_tracked(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    witnesses: &mut Vec<AnchoredWitness>,
) -> bool {
    if func.blocks.len() <= 1 {
        return false;
    }
    let Some(bool_ty) = find_bool_ty(table) else {
        return false;
    };
    let mut has_bounds_assert = false;
    let mut has_vtable_eq = false;
    for b in &func.blocks {
        for op in b.all_ops() {
            match &op.kind {
                OpKind::Assert {
                    expected: true,
                    msg: RAssertMessage::BoundsCheck { .. },
                    ..
                } => has_bounds_assert = true,
                OpKind::VtableEq { .. } => has_vtable_eq = true,
                _ => {}
            }
        }
        if has_bounds_assert && has_vtable_eq {
            break;
        }
    }
    if !has_bounds_assert && !has_vtable_eq {
        return false;
    }

    let cfg = Cfg::of(func);
    let loop_info = natural_loops(func.blocks.len(), &cfg.doms);
    if loop_info.loops.is_empty() {
        return false;
    }
    let all_headers: BTreeSet<RBlockId> = loop_info.loops.iter().map(|(&h, _)| h).collect();

    let (init_defs, init_def_block) = index_defs(func);
    let mut candidates: Vec<(CandidateKind, RBlockId, BTreeSet<RBlockId>)> = Vec::new();
    for (header, blocks_vec) in loop_info.loops {
        let loop_blocks: BTreeSet<RBlockId> = blocks_vec.into_iter().collect();
        if loop_blocks.len() > MAX_MULTI_CHECK_LOOP_BLOCKS {
            continue;
        }
        let total_ops: usize = loop_blocks
            .iter()
            .map(|&b| {
                func.blocks[b].plain_ops.len()
                    + usize::from(func.blocks[b].term.invoke_op().is_some())
            })
            .sum();
        if total_ops > MAX_MULTI_CHECK_LOOP_OPS {
            continue;
        }
        let Some((preheader_edge, init_args)) =
            find_single_preheader_edge(func, &cfg, header, &loop_blocks)
        else {
            continue;
        };
        let pred_block = preheader_edge.pred();
        if !cfg.doms.dominates(pred_block, header) {
            continue;
        }
        if loop_blocks.iter().any(|&b| {
            matches!(
                &func.blocks[b].term,
                RTerm::Invoke { normal, .. } if !loop_blocks.contains(&normal.block)
            )
        }) {
            continue;
        }
        let loop_ctx = LoopContext {
            func,
            table,
            cfg: &cfg,
            header,
            pred_block,
            loop_blocks: &loop_blocks,
            defs: &init_defs,
            def_block: &init_def_block,
        };
        if has_bounds_assert {
            let trip_guard = find_trip_guard(&loop_ctx, &init_args);
            let (preconds, _, hoistable_checks) = synthesize_preconds(&loop_ctx, trip_guard);
            if !preconds.is_empty()
                && preconds.len() <= MAX_PRECONDS_PER_LOOP
                && hoistable_checks > 0
            {
                let (max_blocks, max_ops) = if hoistable_checks >= 2 {
                    (MAX_MULTI_CHECK_LOOP_BLOCKS, MAX_MULTI_CHECK_LOOP_OPS)
                } else {
                    (MAX_LOOP_BLOCKS, MAX_LOOP_OPS)
                };
                if loop_blocks.len() <= max_blocks && total_ops <= max_ops {
                    candidates.push((
                        CandidateKind::BoundsChecks(hoistable_checks),
                        header,
                        loop_blocks,
                    ));
                    continue;
                }
            }
        }
        if has_vtable_eq
            && loop_blocks.len() <= MAX_UNSWITCH_LOOP_BLOCKS
            && total_ops <= MAX_UNSWITCH_LOOP_OPS
            && !loop_blocks
                .iter()
                .any(|&b| b != header && all_headers.contains(&b))
            && find_vtable_eq_unswitch_scrut(&loop_ctx, bool_ty).is_some()
        {
            candidates.push((CandidateKind::VtableEqUnswitch, header, loop_blocks));
        }
    }

    // Prioritize loops with the most hoistable bounds checks, then outermost (largest block count)
    // first so hot multi-check loops are never starved by cold 1-check loops, followed by
    // loop-invariant `VtableEq` unswitching candidates.
    candidates.sort_by(|a, b| {
        let key = |k: CandidateKind| match k {
            CandidateKind::BoundsChecks(n) => (1u8, n),
            CandidateKind::VtableEqUnswitch => (0u8, 0),
        };
        key(b.0)
            .cmp(&key(a.0))
            .then_with(|| b.2.len().cmp(&a.2.len()))
            .then_with(|| a.1.cmp(&b.1))
    });

    let mut versioned_blocks: BTreeSet<RBlockId> = BTreeSet::new();
    let mut versioned_count = 0usize;

    for (kind, header, loop_blocks) in candidates {
        if versioned_count >= MAX_VERSIONED_LOOPS_PER_FUNC {
            break;
        }
        if versioned_blocks.contains(&header)
            || loop_blocks.iter().any(|b| versioned_blocks.contains(b))
        {
            continue;
        }

        // Recompute CFG only after an earlier loop mutated `func`.
        let cur_cfg = if versioned_count == 0 {
            None
        } else {
            Some(Cfg::of(func))
        };
        let active_cfg = cur_cfg.as_ref().unwrap_or(&cfg);

        if version_one_loop(
            func,
            table,
            active_cfg,
            bool_ty,
            kind,
            header,
            &loop_blocks,
            witnesses,
        ) {
            versioned_blocks.extend(loop_blocks);
            versioned_count += 1;
        }
    }

    versioned_count > 0
}

/// Checks whether a dominating `Switch` above `cx.pred_block` already establishes an exact truth
/// value for `scrut_p`, preventing redundant re-unswitching of an already-guarded `VtableEq`.
fn is_bool_already_decided_at(cx: &LoopContext<'_>, scrut_p: ValueId, bool_ty: TypeId) -> bool {
    let mut cur = Some(cx.pred_block);
    while let Some(b) = cur {
        if b.0 != 0 {
            if let [pred] = cx.cfg.preds[b].as_slice() {
                if let RTerm::Switch {
                    scrut,
                    scrut_ty,
                    cases,
                    default,
                } = &cx.func.blocks[*pred].term
                {
                    if *scrut_ty == bool_ty && peel_copy(cx.func, cx.defs, *scrut) == scrut_p {
                        let mut entering: Vec<Option<u128>> = cases
                            .iter()
                            .filter(|c| c.target.block == b)
                            .map(|c| Some(c.value))
                            .collect();
                        if default.block == b {
                            entering.push(None);
                        }
                        let decided = match entering.as_slice() {
                            [Some(0)] | [Some(1)] => true,
                            [None] if !cases.is_empty() => {
                                let has_0 = cases.iter().any(|c| c.value == 0);
                                let has_1 = cases.iter().any(|c| c.value == 1);
                                has_0 ^ has_1
                            }
                            _ => false,
                        };
                        if decided {
                            return true;
                        }
                    }
                }
            }
        }
        cur = cx.cfg.doms.idom[b];
    }
    false
}

/// Finds a loop-invariant `OpKind::VtableEq` switch inside `cx.loop_blocks` whose hot (`true`)
/// arm contains zero `RCallee::Virtual` / `RCallee::Indirect` calls while its fallback (`false`)
/// arm contains at least one `RCallee::Virtual` or `RCallee::Indirect` call.
fn find_vtable_eq_unswitch_scrut(cx: &LoopContext<'_>, bool_ty: TypeId) -> Option<ValueId> {
    let LoopContext {
        func,
        cfg,
        loop_blocks,
        defs,
        ..
    } = *cx;
    for &bb in loop_blocks {
        let RTerm::Switch {
            scrut,
            scrut_ty,
            cases,
            default,
        } = &func.blocks[bb].term
        else {
            continue;
        };
        if *scrut_ty != bool_ty || cases.len() != 1 {
            continue;
        }
        let (true_target, false_target) = match cases[0].value {
            1 => (cases[0].target.block, default.block),
            0 => (default.block, cases[0].target.block),
            _ => continue,
        };
        if true_target == false_target {
            continue;
        }
        let scrut_p = peel_copy(func, defs, *scrut);
        if func.values[scrut_p].ty != bool_ty
            || !matches!(def_kind(func, defs, scrut_p), Some(OpKind::VtableEq { .. }))
            || !cx.is_invariant(scrut_p)
            || is_bool_already_decided_at(cx, scrut_p, bool_ty)
        {
            continue;
        }
        let arm_has_virtual_or_indirect = |arm_entry: RBlockId| -> bool {
            if !loop_blocks.contains(&arm_entry) || cfg.preds[arm_entry].as_slice() != [bb] {
                return false;
            }
            loop_blocks.iter().any(|&b| {
                cfg.doms.dominates(arm_entry, b)
                    && func.blocks[b].all_ops().any(|op| {
                        matches!(
                            op.kind,
                            OpKind::Call {
                                callee: RCallee::Virtual { .. } | RCallee::Indirect { .. },
                                ..
                            }
                        )
                    })
            })
        };
        if !arm_has_virtual_or_indirect(true_target) && arm_has_virtual_or_indirect(false_target) {
            return Some(scrut_p);
        }
    }
    None
}

fn clone_loop_into_trial(
    func: &Func,
    header: RBlockId,
    loop_blocks: &BTreeSet<RBlockId>,
    lcssa_plan: &BTreeMap<RBlockId, Vec<ValueId>>,
    init_args: Vec<ValueId>,
) -> ClonedLoopTrial {
    let mut trial = func.clone();
    apply_lcssa_plan(&mut trial, loop_blocks, lcssa_plan);

    let ordered_loop_blocks: Vec<RBlockId> = loop_blocks.iter().copied().collect();
    let mut slow_to_fast_blk: BTreeMap<RBlockId, RBlockId> = BTreeMap::new();
    let mut block_pairs: Vec<(RBlockId, RBlockId)> = Vec::with_capacity(ordered_loop_blocks.len());
    for &slow_b in &ordered_loop_blocks {
        let fast_b = RBlockId(trial.blocks.len() as u32);
        trial.blocks.push(RBlock {
            params: Vec::new(),
            plain_ops: Vec::new(),
            term: RTerm::Unreachable,
        });
        slow_to_fast_blk.insert(slow_b, fast_b);
        block_pairs.push((fast_b, slow_b));
    }

    let mut slow_to_fast_val: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    for &slow_b in &ordered_loop_blocks {
        let params = trial.blocks[slow_b].params.clone();
        for pv in params {
            let def = trial.values[pv];
            let nv = trial.values.push(def);
            slow_to_fast_val.insert(pv, nv);
        }
        let op_results: Vec<ValueId> = trial.blocks[slow_b]
            .all_ops()
            .filter_map(|op| op.result)
            .collect();
        for rv in op_results {
            let def = trial.values[rv];
            let nv = trial.values.push(def);
            slow_to_fast_val.insert(rv, nv);
        }
    }

    let remap_val = |v: &mut ValueId| {
        if let Some(&mapped) = slow_to_fast_val.get(v) {
            *v = mapped;
        }
    };
    let remap_blk = |b: &mut RBlockId| {
        if let Some(&mapped) = slow_to_fast_blk.get(b) {
            *b = mapped;
        }
    };
    for &slow_b in &ordered_loop_blocks {
        let fast_b = slow_to_fast_blk[&slow_b];
        let mut cloned = trial.blocks[slow_b].clone();
        for p in &mut cloned.params {
            remap_val(p);
        }
        for op in &mut cloned.plain_ops {
            op.kind.visit_values_mut(remap_val);
            if let Some(res) = &mut op.result {
                remap_val(res);
            }
        }
        if let Some(inv_op) = cloned.term.invoke_op_mut() {
            inv_op.visit_values_mut(remap_val);
            if let Some(res) = inv_op.result_mut() {
                remap_val(res);
            }
        }
        cloned.term.visit_values_mut(remap_val);
        cloned.term.targets_mut(remap_blk);
        trial.blocks[fast_b] = cloned;
    }

    let fast_header = slow_to_fast_blk[&header];
    let fast_entry = RBlockId(trial.blocks.len() as u32);
    trial.blocks.push(RBlock {
        params: Vec::new(),
        plain_ops: Vec::new(),
        term: RTerm::Goto(BlockTarget::new(fast_header, init_args.clone())),
    });
    let slow_entry = RBlockId(trial.blocks.len() as u32);
    trial.blocks.push(RBlock {
        params: Vec::new(),
        plain_ops: Vec::new(),
        term: RTerm::Goto(BlockTarget::new(header, init_args)),
    });

    ClonedLoopTrial {
        trial,
        slow_to_fast_blk,
        block_pairs,
        fast_entry,
        fast_header,
        slow_entry,
    }
}

fn build_bce_guard_blocks(
    trial: &mut Func,
    preconds: &[Precond],
    guard_origin: OriginId,
    bool_ty: TypeId,
    fast_entry: RBlockId,
    slow_entry: RBlockId,
) -> Vec<RBlockId> {
    let mut guard_blocks: Vec<RBlockId> = Vec::with_capacity(preconds.len());
    for _ in 0..preconds.len() {
        let gb = RBlockId(trial.blocks.len() as u32);
        trial.blocks.push(RBlock {
            params: Vec::new(),
            plain_ops: Vec::new(),
            term: RTerm::Unreachable,
        });
        guard_blocks.push(gb);
    }
    for (i, pc) in preconds.iter().enumerate() {
        let gb = guard_blocks[i];
        let mut ops = Vec::with_capacity(3);
        let lhs_v = match pc.lhs {
            PrecondOperand::Val(v) => v,
            PrecondOperand::Const(bits) => {
                let cv = trial.values.push(ValueDef {
                    ty: pc.int_ty,
                    origin: guard_origin,
                    carrier: Carrier::Baseline,
                });
                ops.push(Op {
                    result: Some(cv),
                    kind: OpKind::Const(ConstTree::Scalar {
                        bits,
                        width: pc.width,
                    }),
                    origin: guard_origin,
                });
                cv
            }
        };
        let rhs_v = match pc.rhs {
            PrecondOperand::Val(v) => v,
            PrecondOperand::Const(bits) => {
                let cv = trial.values.push(ValueDef {
                    ty: pc.int_ty,
                    origin: guard_origin,
                    carrier: Carrier::Baseline,
                });
                ops.push(Op {
                    result: Some(cv),
                    kind: OpKind::Const(ConstTree::Scalar {
                        bits,
                        width: pc.width,
                    }),
                    origin: guard_origin,
                });
                cv
            }
        };
        let cond_v = trial.values.push(ValueDef {
            ty: bool_ty,
            origin: guard_origin,
            carrier: Carrier::Baseline,
        });
        ops.push(Op {
            result: Some(cond_v),
            kind: OpKind::Binary {
                op: pc.op.to_binary(),
                l: lhs_v,
                r: rhs_v,
                ty: pc.int_ty,
            },
            origin: guard_origin,
        });
        let next_target = if i + 1 < guard_blocks.len() {
            BlockTarget::bare(guard_blocks[i + 1])
        } else {
            BlockTarget::bare(fast_entry)
        };
        trial.blocks[gb] = RBlock {
            params: Vec::new(),
            plain_ops: ops,
            term: RTerm::Switch {
                scrut: cond_v,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase::bare(0, slow_entry)],
                default: next_target,
            },
        };
    }
    guard_blocks
}

fn redirect_preheader_edge(trial: &mut Func, preheader_edge: PreheaderEdge, guard_entry: RBlockId) {
    match preheader_edge {
        PreheaderEdge::Goto(pred) => {
            if let RTerm::Goto(target) = &mut trial.blocks[pred].term {
                target.block = guard_entry;
                target.args.clear();
            }
        }
        PreheaderEdge::SwitchCase { pred, case_idx } => {
            if let RTerm::Switch { cases, .. } = &mut trial.blocks[pred].term {
                cases[case_idx].target.block = guard_entry;
                cases[case_idx].target.args.clear();
            }
        }
        PreheaderEdge::SwitchDefault(pred) => {
            if let RTerm::Switch { default, .. } = &mut trial.blocks[pred].term {
                default.block = guard_entry;
                default.args.clear();
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal loop-versioning orchestrator threading CFG, type table, trigger kind, and witness sink"
)]
fn version_one_loop(
    func: &mut FuncMut<'_>,
    table: &TypeTable,
    cfg: &Cfg,
    bool_ty: TypeId,
    kind: CandidateKind,
    header: RBlockId,
    loop_blocks: &BTreeSet<RBlockId>,
    witnesses: &mut Vec<AnchoredWitness>,
) -> bool {
    // Require a single outside preheader edge (`Goto` or unique `Switch` arm).
    let Some((preheader_edge, init_args)) =
        find_single_preheader_edge(func, cfg, header, loop_blocks)
    else {
        return false;
    };
    let pred_block = preheader_edge.pred();
    if !cfg.doms.dominates(pred_block, header) {
        return false;
    }

    // Refuse loops with an `Invoke` whose private `normal` target exits the loop.
    for &b in loop_blocks {
        if let RTerm::Invoke { normal, .. } = &func.blocks[b].term {
            if !loop_blocks.contains(&normal.block) {
                return false;
            }
        }
    }

    let (defs, def_block) = index_defs(func);

    // Check LCSSA closure feasibility for any loop-defined value used outside `loop_blocks`.
    let Some(lcssa_plan) = plan_lcssa_exits(func, cfg, loop_blocks, &def_block) else {
        return false;
    };

    let loop_ctx = LoopContext {
        func,
        table,
        cfg,
        header,
        pred_block,
        loop_blocks,
        defs: &defs,
        def_block: &def_block,
    };
    let trigger = match kind {
        CandidateKind::BoundsChecks(_) => {
            let trip_guard = find_trip_guard(&loop_ctx, &init_args);
            let (preconds, guard_origin, _) = synthesize_preconds(&loop_ctx, trip_guard);
            if preconds.is_empty() || preconds.len() > MAX_PRECONDS_PER_LOOP {
                return false;
            }
            VersionTrigger::BoundsChecks {
                preconds,
                guard_origin,
            }
        }
        CandidateKind::VtableEqUnswitch => {
            let Some(scrut) = find_vtable_eq_unswitch_scrut(&loop_ctx, bool_ty) else {
                return false;
            };
            VersionTrigger::VtableEqUnswitch { scrut }
        }
    };

    // Clone `func` into a speculative `trial` with isomorphic `fast_loop` / `slow_loop` clones
    // and dedicated 1-predecessor `fast_entry` / `slow_entry` trampolines so `LoopVersioned`
    // structural isomorphism verifies cleanly before downstream specialization folds guards.
    let ClonedLoopTrial {
        mut trial,
        slow_to_fast_blk,
        block_pairs,
        fast_entry,
        fast_header,
        slow_entry,
    } = clone_loop_into_trial(func.as_func(), header, loop_blocks, &lcssa_plan, init_args);

    let (guard_blocks, verify_bce) = match trigger {
        VersionTrigger::BoundsChecks {
            preconds,
            guard_origin,
        } => (
            build_bce_guard_blocks(
                &mut trial,
                &preconds,
                guard_origin,
                bool_ty,
                fast_entry,
                slow_entry,
            ),
            true,
        ),
        VersionTrigger::VtableEqUnswitch { scrut } => {
            let gb = RBlockId(trial.blocks.len() as u32);
            trial.blocks.push(RBlock {
                params: Vec::new(),
                plain_ops: Vec::new(),
                term: RTerm::Switch {
                    scrut,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase::bare(0, slow_entry)],
                    default: BlockTarget::bare(fast_entry),
                },
            });
            (vec![gb], false)
        }
    };

    redirect_preheader_edge(&mut trial, preheader_edge, guard_blocks[0]);

    // For BCE versioning, verify `range` actually eliminates strictly more bounds checks in
    // `fast_loop` than in `slow_loop`; otherwise roll back the no-op clone.
    if verify_bce
        && !versioning_eliminates_bounds_checks(
            &trial,
            table,
            header,
            loop_blocks,
            &slow_to_fast_blk,
        )
    {
        return false;
    }

    *func.raw_mut() = trial;
    witnesses.push(AnchoredWitness::LoopVersioned {
        guard_blocks,
        fast_entry,
        fast_header,
        slow_entry,
        slow_header: header,
        block_pairs,
    });
    true
}

fn versioning_eliminates_bounds_checks(
    trial: &Func,
    table: &TypeTable,
    header: RBlockId,
    loop_blocks: &BTreeSet<RBlockId>,
    slow_to_fast_blk: &BTreeMap<RBlockId, RBlockId>,
) -> bool {
    let elim = super::range::probe_eliminable_bounds_sites(trial, table);
    let fast_blocks: BTreeSet<RBlockId> = slow_to_fast_blk.values().copied().collect();
    let fast_elim = elim
        .iter()
        .filter(|&&(b, _)| fast_blocks.contains(&b))
        .count();
    let slow_elim = elim
        .iter()
        .filter(|&&(b, _)| loop_blocks.contains(&b))
        .count();
    if fast_elim > slow_elim {
        return true;
    }
    let total_checks: usize = loop_blocks
        .iter()
        .map(|&b| {
            trial.blocks[b]
                .all_ops()
                .filter(|op| {
                    matches!(
                        op.kind,
                        OpKind::Assert {
                            expected: true,
                            msg: RAssertMessage::BoundsCheck { .. },
                            ..
                        }
                    )
                })
                .count()
        })
        .sum();
    // If `slow_elim == total_checks`, every bounds check already vanishes without versioning.
    // Otherwise only preserve an unconfirmed clone if a header backedge depends on an unsigned
    // `OpKind::Intrinsic` (e.g. `wrapping_add`) whose name `interns: None` could not inspect.
    slow_elim < total_checks && has_unsigned_backedge_intrinsic(trial, table, header, loop_blocks)
}

fn has_unsigned_backedge_intrinsic(
    func: &Func,
    table: &TypeTable,
    header: RBlockId,
    loop_blocks: &BTreeSet<RBlockId>,
) -> bool {
    let (defs, _) = index_defs(func);
    for &b in loop_blocks {
        for (target, args) in func.blocks[b].term.edges() {
            if target != header {
                continue;
            }
            for &arg in args {
                let p = peel_copy(func, &defs, arg);
                if matches!(def_kind(func, &defs, p), Some(OpKind::Intrinsic { .. }))
                    && matches!(table.int_info(func.values[p].ty), Some((false, _)))
                {
                    return true;
                }
            }
        }
    }
    false
}

fn find_single_preheader_edge(
    func: &Func,
    cfg: &Cfg,
    header: RBlockId,
    loop_blocks: &BTreeSet<RBlockId>,
) -> Option<(PreheaderEdge, Vec<ValueId>)> {
    let outside_preds: Vec<RBlockId> = cfg.preds[header]
        .iter()
        .copied()
        .filter(|p| !loop_blocks.contains(p))
        .collect();
    let [pred] = outside_preds.as_slice() else {
        return None;
    };
    let pred = *pred;
    match &func.blocks[pred].term {
        RTerm::Goto(target) if target.block == header => {
            Some((PreheaderEdge::Goto(pred), target.args.clone()))
        }
        RTerm::Switch { cases, default, .. } => {
            let mut found: Option<(PreheaderEdge, &[ValueId])> = None;
            for (idx, case) in cases.iter().enumerate() {
                if case.target.block == header {
                    if found.is_some() {
                        return None;
                    }
                    found = Some((
                        PreheaderEdge::SwitchCase {
                            pred,
                            case_idx: idx,
                        },
                        case.target.args.as_slice(),
                    ));
                }
            }
            if default.block == header {
                if found.is_some() {
                    return None;
                }
                found = Some((PreheaderEdge::SwitchDefault(pred), default.args.as_slice()));
            }
            found.map(|(edge, args)| (edge, args.to_vec()))
        }
        _ => None,
    }
}

type OpDefMap = IndexVec<ValueId, Option<(RBlockId, usize)>>;

fn index_defs(func: &Func) -> (OpDefMap, IndexVec<ValueId, RBlockId>) {
    let n = func.values.len();
    let mut defs = IndexVec::from_elem(None, n);
    let mut def_block = IndexVec::from_elem(RBlockId(0), n);
    for (bb, block) in func.blocks.iter_enumerated() {
        for &p in &block.params {
            def_block[p] = bb;
        }
        for (idx, op) in block.all_ops().enumerate() {
            if let Some(res) = op.result {
                defs[res] = Some((bb, idx));
                def_block[res] = bb;
            }
        }
    }
    (defs, def_block)
}

fn def_kind<'f>(
    func: &'f Func,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    v: ValueId,
) -> Option<&'f OpKind> {
    let (b, i) = defs[v]?;
    func.blocks[b].op(i).map(|op| &op.kind)
}

fn peel_copy(
    func: &Func,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut v: ValueId,
) -> ValueId {
    for _ in 0..8 {
        match def_kind(func, defs, v) {
            Some(OpKind::Copy(src) | OpKind::Move(src)) => v = *src,
            _ => break,
        }
    }
    v
}

fn const_u128(
    func: &Func,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    v: ValueId,
) -> Option<u128> {
    match def_kind(func, defs, peel_copy(func, defs, v)) {
        Some(OpKind::Const(ConstTree::Scalar { bits, width })) => Some(mask(*bits, width.bytes())),
        _ => None,
    }
}

fn plan_lcssa_exits(
    func: &Func,
    cfg: &Cfg,
    loop_blocks: &BTreeSet<RBlockId>,
    def_block: &IndexVec<ValueId, RBlockId>,
) -> Option<BTreeMap<RBlockId, Vec<ValueId>>> {
    let mut ext_uses: BTreeMap<ValueId, BTreeSet<RBlockId>> = BTreeMap::new();
    for (bb, block) in func.blocks.iter_enumerated() {
        if loop_blocks.contains(&bb) {
            continue;
        }
        let mut record = |v: ValueId| {
            if loop_blocks.contains(&def_block[v]) {
                ext_uses.entry(v).or_default().insert(bb);
            }
        };
        for op in block.all_ops() {
            op.kind.for_each_use(&mut record);
        }
        block.term.for_each_use(&mut record);
    }
    if ext_uses.is_empty() {
        return Some(BTreeMap::new());
    }

    // Candidate dedicated exit blocks whose predecessors all lie inside `loop_blocks`.
    let mut dedicated_exits: BTreeSet<RBlockId> = BTreeSet::new();
    for &b in loop_blocks {
        func.blocks[b].term.for_each_succ(|succ| {
            if !loop_blocks.contains(&succ)
                && !cfg.preds[succ].is_empty()
                && cfg.preds[succ].iter().all(|p| loop_blocks.contains(p))
            {
                dedicated_exits.insert(succ);
            }
        });
    }

    let mut plan: BTreeMap<RBlockId, Vec<ValueId>> = BTreeMap::new();
    for (val, users) in ext_uses {
        let exit = dedicated_exits
            .iter()
            .copied()
            .find(|&e| users.iter().all(|&u| cfg.doms.dominates(e, u)))?;
        plan.entry(exit).or_default().push(val);
    }
    Some(plan)
}

fn apply_lcssa_plan(
    func: &mut Func,
    loop_blocks: &BTreeSet<RBlockId>,
    plan: &BTreeMap<RBlockId, Vec<ValueId>>,
) {
    if plan.is_empty() {
        return;
    }
    let mut rewrite_ext: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    for (&exit_blk, vals) in plan {
        for &v in vals {
            let def = func.values[v];
            let param = func.values.push(def);
            func.blocks[exit_blk].params.push(param);
            rewrite_ext.insert(v, param);
        }
        for &b in loop_blocks {
            func.blocks[b].term.edges_mut(|target, args| {
                if *target == exit_blk {
                    args.extend_from_slice(vals);
                }
            });
        }
    }
    for (bb, block) in func.blocks.iter_enumerated_mut() {
        if loop_blocks.contains(&bb) {
            continue;
        }
        let subst = |v: &mut ValueId| {
            if let Some(&nv) = rewrite_ext.get(v) {
                *v = nv;
            }
        };
        for op in &mut block.plain_ops {
            op.kind.visit_values_mut(subst);
        }
        if let Some(inv_op) = block.term.invoke_op_mut() {
            inv_op.visit_values_mut(subst);
        }
        block.term.visit_values_mut(subst);
    }
}

/// Read-only loop analysis context shared by [`find_trip_guard`] and [`synthesize_preconds`].
struct LoopContext<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    cfg: &'a Cfg,
    header: RBlockId,
    pred_block: RBlockId,
    loop_blocks: &'a BTreeSet<RBlockId>,
    defs: &'a IndexVec<ValueId, Option<(RBlockId, usize)>>,
    def_block: &'a IndexVec<ValueId, RBlockId>,
}

impl LoopContext<'_> {
    fn is_invariant(&self, v: ValueId) -> bool {
        let db = self.def_block[v];
        !self.loop_blocks.contains(&db) && self.cfg.doms.dominates(db, self.pred_block)
    }
}

fn find_trip_guard(cx: &LoopContext<'_>, init_args: &[ValueId]) -> Option<TripGuard> {
    let LoopContext {
        func,
        table,
        cfg,
        header,
        loop_blocks,
        defs,
        ..
    } = *cx;
    let is_invariant = |v: ValueId| cx.is_invariant(v);
    let guard_blk = match &func.blocks[header].term {
        RTerm::Switch { .. } => header,
        RTerm::Goto(target)
            if loop_blocks.contains(&target.block) && cfg.preds[target.block] == [header] =>
        {
            target.block
        }
        _ => return None,
    };
    let RTerm::Switch {
        scrut,
        cases,
        default,
        ..
    } = &func.blocks[guard_blk].term
    else {
        return None;
    };
    if cases.len() != 1 {
        return None;
    }
    let case_in = loop_blocks.contains(&cases[0].target.block);
    let def_in = loop_blocks.contains(&default.block);
    let body_is_true = match (cases[0].value, case_in, def_in) {
        (0, false, true) | (1, true, false) => true,
        (0, true, false) | (1, false, true) => false,
        _ => return None,
    };
    let OpKind::Binary { op, l, r, ty } = def_kind(func, defs, peel_copy(func, defs, *scrut))?
    else {
        return None;
    };
    let (false, bits) = table.int_info(*ty)? else {
        return None;
    };
    if !(8..=64).contains(&bits) {
        return None;
    }
    let (lhs, cmp_op, rhs) = match (op, body_is_true) {
        (BinaryOp::Lt, true) | (BinaryOp::Ge, false) => (*l, BinaryOp::Lt, *r),
        (BinaryOp::Gt, true) | (BinaryOp::Le, false) => (*r, BinaryOp::Lt, *l),
        (BinaryOp::Le, true) | (BinaryOp::Gt, false) => (*l, BinaryOp::Le, *r),
        (BinaryOp::Ge, true) | (BinaryOp::Lt, false) => (*r, BinaryOp::Le, *l),
        _ => return None,
    };
    let lim = peel_copy(func, defs, rhs);
    let max = width_max(bits);
    let lim_const = const_u128(func, defs, lim).map(|c| c.min(max));
    if lim_const.is_none() && !is_invariant(lim) {
        return None;
    }
    let (iv, k) = peel_iv_plus_const(func, table, defs, header, lhs, *ty)?;
    let iv_pos = func.blocks[header].params.iter().position(|&p| p == iv)?;
    let iv_init = peel_copy(func, defs, *init_args.get(iv_pos)?);
    if !is_invariant(iv_init) {
        return None;
    }
    Some(TripGuard {
        iv,
        iv_init,
        k,
        cmp_op,
        lim,
        lim_const,
        int_ty: *ty,
        bits,
    })
}

fn peel_iv_plus_const(
    func: &Func,
    table: &TypeTable,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    header: RBlockId,
    v: ValueId,
    expected_ty: TypeId,
) -> Option<(ValueId, u128)> {
    let vp = peel_copy(func, defs, v);
    if func.blocks[header].params.contains(&vp) {
        return Some((vp, 0));
    }
    let extract_add = |op_v: ValueId| -> Option<(ValueId, ValueId)> {
        match def_kind(func, defs, op_v) {
            Some(OpKind::Binary {
                op: BinaryOp::Add | BinaryOp::AddUnchecked,
                l,
                r,
                ty,
            }) if *ty == expected_ty => Some((*l, *r)),
            Some(OpKind::Field {
                base,
                variant: None,
                field: 0,
            }) => match def_kind(func, defs, peel_copy(func, defs, *base)) {
                Some(OpKind::Binary {
                    op: BinaryOp::AddWithOverflow,
                    l,
                    r,
                    ty,
                }) if *ty == expected_ty => Some((*l, *r)),
                _ => None,
            },
            _ => None,
        }
    };
    let (al, ar) = extract_add(vp)?;
    let (false, bits) = table.int_info(expected_ty)? else {
        return None;
    };
    let max = if bits == 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    };
    let (al_p, ar_p) = (peel_copy(func, defs, al), peel_copy(func, defs, ar));
    if func.blocks[header].params.contains(&al_p) {
        let k = const_u128(func, defs, ar_p)?.min(max);
        if k <= 64 {
            return Some((al_p, k));
        }
    }
    if func.blocks[header].params.contains(&ar_p) {
        let k = const_u128(func, defs, al_p)?.min(max);
        if k <= 64 {
            return Some((ar_p, k));
        }
    }
    None
}

fn is_slice_or_str_ptr(table: &TypeTable, ty: TypeId) -> bool {
    let peeled = table.peeled(ty);
    let pointee = match table.get(peeled).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
            *pointee
        }
        _ => return false,
    };
    matches!(
        table.get(table.peeled(pointee)).map(|d| &d.kind),
        Some(TypeKind::Slice(_) | TypeKind::Str)
    )
}

fn peel_identity_val(func: &Func, table: &TypeTable, defs: &OpDefMap, mut v: ValueId) -> ValueId {
    for _ in 0..8 {
        match def_kind(func, defs, v) {
            Some(OpKind::Copy(src) | OpKind::Move(src)) => v = *src,
            Some(OpKind::Cast {
                kind: CastKind::IntToInt | CastKind::Subtype | CastKind::Transmute,
                v: inner,
                from,
                to,
            }) if from == to && !table.crosses_transparent_union(*from) => v = *inner,
            Some(OpKind::Field {
                base,
                variant: None,
                field,
            }) if table
                .transparent_field(func.values[*base].ty)
                .is_some_and(|tf| tf.field.0 == *field) =>
            {
                v = *base;
            }
            Some(OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice,
                ..
            }) => match peel_slice_ptr(func, table, defs, *slice) {
                Ok(len_v) => v = len_v,
                Err(_) => break,
            },
            _ => break,
        }
    }
    v
}

/// Peels length-preserving slice pointer wrappers. Returns `Ok(len_v)` when the slice was built
/// directly from an explicit length (`SliceView { len }` or 2-field slice `Aggregate`), or
/// `Err(peeled_slice_ptr)` otherwise.
fn peel_slice_ptr(
    func: &Func,
    table: &TypeTable,
    defs: &OpDefMap,
    slice: ValueId,
) -> Result<ValueId, ValueId> {
    let mut cur = peel_copy(func, defs, slice);
    for _ in 0..8 {
        let Some(cur_ty) = func.values.get(cur).map(|d| d.ty) else {
            break;
        };
        match def_kind(func, defs, cur) {
            Some(OpKind::Copy(src) | OpKind::Move(src)) => cur = *src,
            Some(OpKind::SliceView { len, .. }) => return Ok(peel_copy(func, defs, *len)),
            Some(OpKind::Aggregate { ty, fields, .. })
                if fields.len() == 2 && is_slice_or_str_ptr(table, *ty) =>
            {
                return Ok(peel_copy(func, defs, fields[1]));
            }
            Some(
                OpKind::BorrowView {
                    root: Root::Value(inner),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(inner),
                    path,
                    ..
                },
            ) if path.as_slice() == [Proj::Deref]
                && is_slice_or_str_ptr(table, cur_ty)
                && is_slice_or_str_ptr(table, func.values[*inner].ty) =>
            {
                cur = peel_copy(func, defs, *inner);
            }
            Some(OpKind::Cast {
                kind:
                    CastKind::PtrToPtr
                    | CastKind::PointerCoercion
                    | CastKind::Subtype
                    | CastKind::Transmute,
                v: inner,
                from,
                to,
            }) if is_slice_or_str_ptr(table, *to) && is_slice_or_str_ptr(table, *from) => {
                cur = peel_copy(func, defs, *inner);
            }
            _ => break,
        }
    }
    Err(cur)
}

fn peel_ref_root(func: &Func, table: &TypeTable, defs: &OpDefMap, mut v: ValueId) -> ValueId {
    for _ in 0..8 {
        match def_kind(func, defs, v) {
            Some(OpKind::Copy(src) | OpKind::Move(src)) => v = *src,
            Some(OpKind::Field {
                base,
                variant: None,
                field,
            }) if table
                .transparent_field(func.values[*base].ty)
                .is_some_and(|tf| tf.field.0 == *field) =>
            {
                v = *base;
            }
            Some(
                OpKind::BorrowView {
                    root: Root::Value(inner),
                    path,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Value(inner),
                    path,
                    ..
                },
            ) if path.as_slice() == [Proj::Deref] => {
                v = *inner;
            }
            Some(OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
                v: inner,
                ..
            }) => {
                v = *inner;
            }
            _ => break,
        }
    }
    v
}

/// Extracts `(container_root, memory_read_val)` when `v` reads a `Vec`/`str` container's length
/// (`VecLen`, `StrLen`, `PtrMetadata(VecAsSlice|NativeVecAsSlice|...)`, or `Field(vec, len)`).
/// `memory_read_val` is the op that actually observes container memory (e.g. the `VecAsSlice`
/// snapshot rather than the later `PtrMetadata` extraction).
fn vec_len_container_root(
    func: &Func,
    table: &TypeTable,
    defs: &OpDefMap,
    v: ValueId,
) -> Option<(ValueId, ValueId)> {
    let vp = peel_identity_val(func, table, defs, v);
    match def_kind(func, defs, vp)? {
        OpKind::NativeVec(nv) => match nv.action {
            mires_jir_ssa::repr::NativeVecAction::Len { vec } => {
                Some((peel_ref_root(func, table, defs, vec), vp))
            }
            _ => None,
        },
        OpKind::Call {
            semantic: CallSemantic::Standard(StandardOperation::VecLen | StandardOperation::StrLen),
            args,
            ..
        } => args
            .first()
            .map(|&a| (peel_ref_root(func, table, defs, a), vp)),
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: slice,
            ..
        } => {
            let Err(sp) = peel_slice_ptr(func, table, defs, *slice) else {
                return None;
            };
            match def_kind(func, defs, sp)? {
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
                } => args
                    .first()
                    .map(|&a| (peel_ref_root(func, table, defs, a), sp)),
                OpKind::NativeVec(nv) => match nv.action {
                    mires_jir_ssa::repr::NativeVecAction::AsSlice { vec }
                    | mires_jir_ssa::repr::NativeVecAction::AsMutSlice { vec } => {
                        Some((peel_ref_root(func, table, defs, vec), sp))
                    }
                    _ => None,
                },
                OpKind::SoaVec(soa) => match soa.action {
                    mires_jir_ssa::repr::SoaVecAction::AsSlice { vec }
                    | mires_jir_ssa::repr::SoaVecAction::AsMutSlice { vec } => {
                        Some((peel_ref_root(func, table, defs, vec), sp))
                    }
                    _ => None,
                },
                _ => None,
            }
        }
        OpKind::Field {
            base,
            variant: None,
            ..
        } if is_global_vec_ty(table, func.values[*base].ty)
            && matches!(table.int_info(func.values[vp].ty), Some((false, _))) =>
        {
            let bp = peel_copy(func, defs, *base);
            if let Some(OpKind::Deref(ptr)) = def_kind(func, defs, bp) {
                Some((peel_ref_root(func, table, defs, *ptr), bp))
            } else {
                Some((peel_ref_root(func, table, defs, bp), vp))
            }
        }
        _ => None,
    }
}

fn is_readonly_between_len_reads(kind: &OpKind) -> bool {
    crate::opt::copy_elide::is_pure_op_no_memory_write(kind)
        || matches!(
            kind,
            OpKind::Call {
                semantic: CallSemantic::Standard(
                    StandardOperation::VecLen
                        | StandardOperation::StrLen
                        | StandardOperation::VecAsSlice
                        | StandardOperation::NativeVecAsSlice,
                ),
                ..
            }
        )
        || matches!(
            kind,
            OpKind::NativeVec(nv)
                if matches!(
                    nv.action,
                    mires_jir_ssa::repr::NativeVecAction::Len { .. }
                        | mires_jir_ssa::repr::NativeVecAction::AsSlice { .. }
                )
        )
        || matches!(
            kind,
            OpKind::SoaVec(soa)
                if matches!(
                    soa.action,
                    mires_jir_ssa::repr::SoaVecAction::Capacity { .. }
                        | mires_jir_ssa::repr::SoaVecAction::AsPtr { .. }
                        | mires_jir_ssa::repr::SoaVecAction::AsSlice { .. }
                        | mires_jir_ssa::repr::SoaVecAction::SliceGetUnchecked { .. }
                )
        )
}

/// Returns `true` iff no potentially memory-writing op can execute on any path between the
/// definitions of `a` and `b` (both dominating `cx.pred_block`). Fails closed if either value has
/// no op definition, dominance does not order them, or the path graph exceeds 64 blocks.
fn no_memory_write_between(cx: &LoopContext<'_>, a: ValueId, b: ValueId) -> bool {
    let (Some((ba, ia)), Some((bb, ib))) = (cx.defs[a], cx.defs[b]) else {
        return false;
    };
    if ba == bb {
        let (lo, hi) = if ia <= ib { (ia, ib) } else { (ib, ia) };
        let blk = &cx.func.blocks[ba];
        for idx in (lo + 1)..hi {
            let Some(op) = blk.op(idx) else {
                return false;
            };
            if !is_readonly_between_len_reads(&op.kind) {
                return false;
            }
        }
        return true;
    }
    let (early_b, early_i, late_b, late_i) = if cx.cfg.doms.dominates(ba, bb) {
        (ba, ia, bb, ib)
    } else if cx.cfg.doms.dominates(bb, ba) {
        (bb, ib, ba, ia)
    } else {
        return false;
    };
    // Check ops after `early_i` in `early_b`.
    let early_blk = &cx.func.blocks[early_b];
    let early_total = early_blk.plain_ops.len() + usize::from(early_blk.invoke_op().is_some());
    for idx in (early_i + 1)..early_total {
        let Some(op) = early_blk.op(idx) else {
            return false;
        };
        if !is_readonly_between_len_reads(&op.kind) {
            return false;
        }
    }
    // Check ops before `late_i` in `late_b`.
    let late_blk = &cx.func.blocks[late_b];
    for idx in 0..late_i {
        let Some(op) = late_blk.op(idx) else {
            return false;
        };
        if !is_readonly_between_len_reads(&op.kind) {
            return false;
        }
    }
    // Walk backward from `late_b` stopping at `early_b` to audit all intermediate blocks.
    let mut visited: BTreeSet<RBlockId> = BTreeSet::new();
    let mut work: Vec<RBlockId> = Vec::new();
    for &p in &cx.cfg.preds[late_b] {
        if p != early_b && visited.insert(p) {
            work.push(p);
        }
    }
    while let Some(cur) = work.pop() {
        if visited.len() > 64 {
            return false;
        }
        if !cx.cfg.doms.dominates(early_b, cur) {
            return false;
        }
        if cx.func.blocks[cur]
            .all_ops()
            .any(|op| !is_readonly_between_len_reads(&op.kind))
        {
            return false;
        }
        for &p in &cx.cfg.preds[cur] {
            if p != early_b && visited.insert(p) {
                work.push(p);
            }
        }
    }
    true
}

fn same_invariant_len_rich(cx: &LoopContext<'_>, a: ValueId, b: ValueId, depth: u8) -> bool {
    if depth >= 6 {
        return false;
    }
    let func = cx.func;
    let table = cx.table;
    let defs = cx.defs;
    let ap = peel_identity_val(func, table, defs, a);
    let bp = peel_identity_val(func, table, defs, b);
    if ap == bp {
        return true;
    }
    if let (Some(ca), Some(cb)) = (const_u128(func, defs, ap), const_u128(func, defs, bp)) {
        return ca == cb;
    }
    match (def_kind(func, defs, ap), def_kind(func, defs, bp)) {
        (
            Some(OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: va,
                ..
            }),
            Some(OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: vb,
                ..
            }),
        ) => {
            if let (Err(sa), Err(sb)) = (
                peel_slice_ptr(func, table, defs, *va),
                peel_slice_ptr(func, table, defs, *vb),
            ) {
                if sa == sb {
                    return true;
                }
            }
        }
        (
            Some(OpKind::Unary {
                op: op1,
                v: v1,
                ty: t1,
            }),
            Some(OpKind::Unary {
                op: op2,
                v: v2,
                ty: t2,
            }),
        ) if op1 == op2 && t1 == t2 && *op1 != UnaryOp::PtrMetadata => {
            return same_invariant_len_rich(cx, *v1, *v2, depth + 1);
        }
        (
            Some(OpKind::Binary {
                op: op1,
                l: l1,
                r: r1,
                ty: t1,
            }),
            Some(OpKind::Binary {
                op: op2,
                l: l2,
                r: r2,
                ty: t2,
            }),
        ) if op1 == op2 && t1 == t2 => {
            if same_invariant_len_rich(cx, *l1, *l2, depth + 1)
                && same_invariant_len_rich(cx, *r1, *r2, depth + 1)
            {
                return true;
            }
            if matches!(
                op1,
                BinaryOp::Add
                    | BinaryOp::AddUnchecked
                    | BinaryOp::Mul
                    | BinaryOp::MulUnchecked
                    | BinaryOp::BitAnd
                    | BinaryOp::BitOr
                    | BinaryOp::BitXor
            ) && same_invariant_len_rich(cx, *l1, *r2, depth + 1)
                && same_invariant_len_rich(cx, *r1, *l2, depth + 1)
            {
                return true;
            }
        }
        (
            Some(OpKind::Cast {
                kind: k1,
                v: v1,
                from: f1,
                to: t1,
            }),
            Some(OpKind::Cast {
                kind: k2,
                v: v2,
                from: f2,
                to: t2,
            }),
        ) if k1 == k2
            && f1 == f2
            && t1 == t2
            && matches!(
                k1,
                CastKind::IntToInt | CastKind::Subtype | CastKind::Transmute
            )
            && table.int_info(*f1).is_some()
            && table.int_info(*t1).is_some()
            && !table.crosses_transparent_union(*f1)
            && !table.crosses_transparent_union(*t1) =>
        {
            return same_invariant_len_rich(cx, *v1, *v2, depth + 1);
        }
        (
            Some(OpKind::Field {
                base: b1,
                variant: v1,
                field: f1,
            }),
            Some(OpKind::Field {
                base: b2,
                variant: v2,
                field: f2,
            }),
        ) if v1 == v2
            && f1 == f2
            && peel_ref_root(func, table, defs, *b1) == peel_ref_root(func, table, defs, *b2)
            && no_memory_write_between(cx, ap, bp) =>
        {
            return true;
        }
        _ => {}
    }
    if let (Some((ra, site_a)), Some((rb, site_b))) = (
        vec_len_container_root(func, table, defs, ap),
        vec_len_container_root(func, table, defs, bp),
    ) {
        if ra == rb && no_memory_write_between(cx, site_a, site_b) {
            return true;
        }
    }
    false
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PrecondTruth {
    AlwaysTrue,
    AlwaysFalse,
    Unknown,
}

fn operand_matches(cx: &LoopContext<'_>, a: PrecondOperand, b: PrecondOperand, max: u128) -> bool {
    match (a, b) {
        (PrecondOperand::Const(ca), PrecondOperand::Const(cb)) => ca.min(max) == cb.min(max),
        (PrecondOperand::Val(va), PrecondOperand::Val(vb)) => {
            same_invariant_len_rich(cx, va, vb, 0)
        }
        (PrecondOperand::Val(v), PrecondOperand::Const(c))
        | (PrecondOperand::Const(c), PrecondOperand::Val(v)) => const_u128(
            cx.func,
            cx.defs,
            peel_identity_val(cx.func, cx.table, cx.defs, v),
        )
        .is_some_and(|cv| cv.min(max) == c.min(max)),
    }
}

/// Checks whether a dominating `Switch` edge above `cx.pred_block` already proves `pc` true or
/// false.
fn dominating_precond_truth(cx: &LoopContext<'_>, pc: Precond, max: u128) -> PrecondTruth {
    let mut cur = Some(cx.pred_block);
    while let Some(b) = cur {
        if b.0 != 0 {
            if let [pred] = cx.cfg.preds[b].as_slice() {
                if let RTerm::Switch {
                    scrut,
                    cases,
                    default,
                    ..
                } = &cx.func.blocks[*pred].term
                {
                    let mut entering: Vec<Option<u128>> = cases
                        .iter()
                        .filter(|c| c.target.block == b)
                        .map(|c| Some(c.value))
                        .collect();
                    if default.block == b {
                        entering.push(None);
                    }
                    let positive = match entering.as_slice() {
                        [Some(0)] => Some(false),
                        [Some(1)] => Some(true),
                        [None] if cases.iter().all(|c| c.value == 0) => Some(true),
                        _ => None,
                    };
                    if let (Some(pos), Some(OpKind::Binary { op, l, r, ty })) = (
                        positive,
                        def_kind(cx.func, cx.defs, peel_copy(cx.func, cx.defs, *scrut)),
                    ) {
                        if *ty == pc.int_ty {
                            let (el, er) = (PrecondOperand::Val(*l), PrecondOperand::Val(*r));
                            let same_dir = operand_matches(cx, el, pc.lhs, max)
                                && operand_matches(cx, er, pc.rhs, max);
                            let swap_dir = operand_matches(cx, el, pc.rhs, max)
                                && operand_matches(cx, er, pc.lhs, max);
                            // Normalize the dominating edge fact to `(pc.lhs) REL (pc.rhs)`.
                            let rel: Option<BinaryOp> = if same_dir {
                                Some(if pos {
                                    *op
                                } else {
                                    match op {
                                        BinaryOp::Lt => BinaryOp::Ge,
                                        BinaryOp::Le => BinaryOp::Gt,
                                        BinaryOp::Gt => BinaryOp::Le,
                                        BinaryOp::Ge => BinaryOp::Lt,
                                        BinaryOp::Eq => BinaryOp::Ne,
                                        BinaryOp::Ne => BinaryOp::Eq,
                                        _ => *op,
                                    }
                                })
                            } else if swap_dir {
                                Some(if pos {
                                    match op {
                                        BinaryOp::Lt => BinaryOp::Gt,
                                        BinaryOp::Le => BinaryOp::Ge,
                                        BinaryOp::Gt => BinaryOp::Lt,
                                        BinaryOp::Ge => BinaryOp::Le,
                                        BinaryOp::Eq => BinaryOp::Eq,
                                        BinaryOp::Ne => BinaryOp::Ne,
                                        _ => *op,
                                    }
                                } else {
                                    match op {
                                        BinaryOp::Lt => BinaryOp::Le,
                                        BinaryOp::Le => BinaryOp::Lt,
                                        BinaryOp::Gt => BinaryOp::Ge,
                                        BinaryOp::Ge => BinaryOp::Gt,
                                        BinaryOp::Eq => BinaryOp::Ne,
                                        BinaryOp::Ne => BinaryOp::Eq,
                                        _ => *op,
                                    }
                                })
                            } else {
                                None
                            };
                            if let Some(rel) = rel {
                                match (pc.op, rel) {
                                    (PrecondOp::Le, BinaryOp::Le | BinaryOp::Lt | BinaryOp::Eq)
                                    | (PrecondOp::Lt, BinaryOp::Lt) => {
                                        return PrecondTruth::AlwaysTrue;
                                    }
                                    (PrecondOp::Le, BinaryOp::Gt)
                                    | (PrecondOp::Lt, BinaryOp::Ge | BinaryOp::Gt | BinaryOp::Eq) =>
                                    {
                                        return PrecondTruth::AlwaysFalse;
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                }
            }
        }
        cur = cx.cfg.doms.idom[b];
    }
    PrecondTruth::Unknown
}

/// Classifies whether an unsigned BCE precondition `pc` is provably tautological (`AlwaysTrue`),
/// provably unsatisfiable (`AlwaysFalse`), or genuinely runtime-dependent (`Unknown`).
fn classify_precond(cx: &LoopContext<'_>, pc: Precond) -> PrecondTruth {
    let Some((false, bits)) = cx.table.int_info(pc.int_ty) else {
        return PrecondTruth::Unknown;
    };
    let max = width_max(bits);
    let resolve = |op: PrecondOperand| -> PrecondOperand {
        match op {
            PrecondOperand::Const(c) => PrecondOperand::Const(c.min(max)),
            PrecondOperand::Val(v) => {
                let vp = peel_identity_val(cx.func, cx.table, cx.defs, v);
                if let Some(c) = const_u128(cx.func, cx.defs, vp) {
                    PrecondOperand::Const(c.min(max))
                } else {
                    PrecondOperand::Val(vp)
                }
            }
        }
    };
    let lhs = resolve(pc.lhs);
    let rhs = resolve(pc.rhs);
    match (lhs, pc.op, rhs) {
        (PrecondOperand::Const(a), PrecondOp::Le, PrecondOperand::Const(b)) => {
            return if a <= b {
                PrecondTruth::AlwaysTrue
            } else {
                PrecondTruth::AlwaysFalse
            };
        }
        (PrecondOperand::Const(a), PrecondOp::Lt, PrecondOperand::Const(b)) => {
            return if a < b {
                PrecondTruth::AlwaysTrue
            } else {
                PrecondTruth::AlwaysFalse
            };
        }
        (PrecondOperand::Const(0), PrecondOp::Le, _) => return PrecondTruth::AlwaysTrue,
        (_, PrecondOp::Le, PrecondOperand::Const(b)) if b >= max => {
            return PrecondTruth::AlwaysTrue;
        }
        (_, PrecondOp::Lt, PrecondOperand::Const(0)) => return PrecondTruth::AlwaysFalse,
        (PrecondOperand::Const(a), PrecondOp::Lt, _) if a >= max => {
            return PrecondTruth::AlwaysFalse;
        }
        (PrecondOperand::Val(va), PrecondOp::Le, PrecondOperand::Val(vb))
            if same_invariant_len_rich(cx, va, vb, 0) =>
        {
            return PrecondTruth::AlwaysTrue;
        }
        (PrecondOperand::Val(va), PrecondOp::Lt, PrecondOperand::Val(vb))
            if same_invariant_len_rich(cx, va, vb, 0) =>
        {
            return PrecondTruth::AlwaysFalse;
        }
        _ => {}
    }
    dominating_precond_truth(cx, pc, max)
}

fn same_invariant_len(
    func: &Func,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    a: ValueId,
    b: ValueId,
) -> bool {
    let ap = peel_copy(func, defs, a);
    let bp = peel_copy(func, defs, b);
    if ap == bp {
        return true;
    }
    if let (Some(ca), Some(cb)) = (const_u128(func, defs, ap), const_u128(func, defs, bp)) {
        return ca == cb;
    }
    matches!(
        (def_kind(func, defs, ap), def_kind(func, defs, bp)),
        (
            Some(OpKind::Unary { op: UnaryOp::PtrMetadata, v: va, .. }),
            Some(OpKind::Unary { op: UnaryOp::PtrMetadata, v: vb, .. }),
        ) if peel_copy(func, defs, *va) == peel_copy(func, defs, *vb)
    )
}

fn is_len_minus_one(
    func: &Func,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mask_v: ValueId,
    len_v: ValueId,
) -> bool {
    matches!(
        def_kind(func, defs, peel_copy(func, defs, mask_v)),
        Some(OpKind::Binary {
            op: BinaryOp::Sub | BinaryOp::SubUnchecked,
            l,
            r,
            ..
        }) if same_invariant_len(func, defs, *l, len_v) && const_u128(func, defs, *r) == Some(1)
    )
}

fn loop_has_lim_minus_iv(
    func: &Func,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    loop_blocks: &BTreeSet<RBlockId>,
    tg: TripGuard,
) -> bool {
    for &bb in loop_blocks {
        for op in func.blocks[bb].all_ops() {
            let Some(res) = op.result else { continue };
            if let Some((l, r)) = extract_sub_operands(func, defs, res, tg.int_ty) {
                if same_invariant_len(func, defs, l, tg.lim) && peel_copy(func, defs, r) == tg.iv {
                    return true;
                }
            }
        }
    }
    false
}

fn idx_matches_trip_iv(
    func: &Func,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    idx: ValueId,
    tg: TripGuard,
    has_lim_minus_iv: bool,
    depth: u8,
) -> bool {
    if depth >= 3 {
        return false;
    }
    let p = peel_copy(func, defs, idx);
    if p == tg.iv {
        return true;
    }
    if let Some((l, r)) = extract_add_operands(func, defs, p, tg.int_ty) {
        let (lp, rp) = (peel_copy(func, defs, l), peel_copy(func, defs, r));
        if lp == tg.iv {
            if const_u128(func, defs, rp).is_some_and(|d| d <= tg.k) {
                return true;
            }
            if has_lim_minus_iv {
                return true;
            }
        }
        if rp == tg.iv {
            if const_u128(func, defs, lp).is_some_and(|d| d <= tg.k) {
                return true;
            }
            if has_lim_minus_iv {
                return true;
            }
        }
        return false;
    }
    if let Some((l, _)) = extract_sub_operands(func, defs, p, tg.int_ty) {
        return idx_matches_trip_iv(func, defs, l, tg, has_lim_minus_iv, depth + 1);
    }
    false
}

fn peel_sub_base(
    func: &Func,
    defs: &OpDefMap,
    v: ValueId,
    base: ValueId,
    int_ty: TypeId,
) -> Option<ValueId> {
    let (l, r) = extract_sub_operands(func, defs, v, int_ty)?;
    if peel_copy(func, defs, r) == base {
        Some(peel_copy(func, defs, l))
    } else {
        None
    }
}

/// Checks whether `lim` equals `hi - base` (directly or as a 2-edge acyclic merge such as
/// `min(hi - base, C)` dominating `header`) for a loop-invariant `hi`.
fn find_sum_cancel_hi(
    func: &Func,
    cfg: &Cfg,
    header: RBlockId,
    def_info: (&OpDefMap, &IndexVec<ValueId, RBlockId>),
    tg: TripGuard,
    base: ValueId,
    is_invariant: &impl Fn(ValueId) -> bool,
) -> Option<ValueId> {
    let (defs, def_block) = def_info;
    if tg.lim_const.is_some() || !is_invariant(tg.lim) {
        return None;
    }
    let lim = tg.lim;
    let int_ty = tg.int_ty;
    if let Some(hi) = peel_sub_base(func, defs, lim, base, int_ty) {
        if is_invariant(hi) {
            return Some(hi);
        }
    }
    let mb = def_block[lim];
    let preds = &cfg.preds[mb];
    if !cfg.doms.dominates(mb, header)
        || preds.is_empty()
        || preds.len() > 2
        || preds.iter().any(|&p| cfg.doms.dominates(mb, p))
    {
        return None;
    }
    let pos = func.blocks[mb].params.iter().position(|&p| p == lim)?;
    let mut edge_count = 0usize;
    let mut found_hi = None;
    for &pred in preds {
        for (target, args) in func.blocks[pred].term.edges() {
            if target == mb {
                edge_count += 1;
                if found_hi.is_none() {
                    if let Some(&arg) = args.get(pos) {
                        if let Some(hi) = peel_sub_base(func, defs, arg, base, int_ty) {
                            if is_invariant(hi) {
                                found_hi = Some(hi);
                            }
                        }
                    }
                }
            }
        }
    }
    (edge_count == 2).then_some(found_hi).flatten()
}

/// Extracts a sound constant upper bound from `(x & K)`, `((x & K) as T)`, `(x & K) + C`, or
/// `((x & K) as T) + C` when the result cannot wrap and stays strictly below `width_max(bits)`.
fn peel_bitmask_const_upper_bound(
    func: &Func,
    table: &TypeTable,
    defs: &OpDefMap,
    idx: ValueId,
    int_ty: TypeId,
    bits: u32,
) -> Option<u128> {
    let max = width_max(bits);
    let idx_p = peel_copy(func, defs, idx);
    let (inner, offset) = if let Some((al, ar)) = extract_add_operands(func, defs, idx_p, int_ty) {
        let (alp, arp) = (peel_copy(func, defs, al), peel_copy(func, defs, ar));
        if let Some(c) = const_u128(func, defs, arp) {
            (alp, c.min(max))
        } else if let Some(c) = const_u128(func, defs, alp) {
            (arp, c.min(max))
        } else {
            (idx_p, 0)
        }
    } else {
        (idx_p, 0)
    };
    let mut cur = peel_copy(func, defs, inner);
    if let Some(OpKind::Cast {
        kind: CastKind::IntToInt,
        v,
        from,
        to,
    }) = def_kind(func, defs, cur)
    {
        if *to == int_ty && matches!(table.int_info(*from), Some((false, _))) {
            cur = peel_copy(func, defs, *v);
        }
    }
    let OpKind::Binary {
        op: BinaryOp::BitAnd,
        l,
        r,
        ty,
    } = def_kind(func, defs, cur)?
    else {
        return None;
    };
    let (false, mask_bits) = table.int_info(*ty)? else {
        return None;
    };
    let mask_max = width_max(mask_bits);
    let m = const_u128(func, defs, *l)
        .or_else(|| const_u128(func, defs, *r))?
        .min(mask_max);
    if m > max {
        return None;
    }
    m.checked_add(offset).filter(|&hi| hi < max)
}

fn extract_add_operands(
    func: &Func,
    defs: &OpDefMap,
    v: ValueId,
    expected_ty: TypeId,
) -> Option<(ValueId, ValueId)> {
    match def_kind(func, defs, peel_copy(func, defs, v)) {
        Some(OpKind::Binary {
            op: BinaryOp::Add | BinaryOp::AddUnchecked,
            l,
            r,
            ty,
        }) if *ty == expected_ty => Some((*l, *r)),
        Some(OpKind::Field {
            base,
            variant: None,
            field: 0,
        }) => match def_kind(func, defs, peel_copy(func, defs, *base)) {
            Some(OpKind::Binary {
                op: BinaryOp::AddWithOverflow,
                l,
                r,
                ty,
            }) if *ty == expected_ty => Some((*l, *r)),
            _ => None,
        },
        _ => None,
    }
}

fn extract_sub_operands(
    func: &Func,
    defs: &OpDefMap,
    v: ValueId,
    expected_ty: TypeId,
) -> Option<(ValueId, ValueId)> {
    match def_kind(func, defs, peel_copy(func, defs, v)) {
        Some(OpKind::Binary {
            op: BinaryOp::Sub | BinaryOp::SubUnchecked,
            l,
            r,
            ty,
        }) if *ty == expected_ty => Some((*l, *r)),
        Some(OpKind::Field {
            base,
            variant: None,
            field: 0,
        }) => match def_kind(func, defs, peel_copy(func, defs, *base)) {
            Some(OpKind::Binary {
                op: BinaryOp::SubWithOverflow,
                l,
                r,
                ty,
            }) if *ty == expected_ty => Some((*l, *r)),
            _ => None,
        },
        _ => None,
    }
}

fn extract_mul_operands(
    func: &Func,
    defs: &OpDefMap,
    v: ValueId,
    expected_ty: TypeId,
) -> Option<(ValueId, ValueId)> {
    match def_kind(func, defs, peel_copy(func, defs, v)) {
        Some(OpKind::Binary {
            op: BinaryOp::Mul | BinaryOp::MulUnchecked,
            l,
            r,
            ty,
        }) if *ty == expected_ty => Some((*l, *r)),
        Some(OpKind::Field {
            base,
            variant: None,
            field: 0,
        }) => match def_kind(func, defs, peel_copy(func, defs, *base)) {
            Some(OpKind::Binary {
                op: BinaryOp::MulWithOverflow,
                l,
                r,
                ty,
            }) if *ty == expected_ty => Some((*l, *r)),
            _ => None,
        },
        _ => None,
    }
}

/// Recognizes strided affine indices `s * iv + d` (`s >= 1`, `d >= 0`) over `tg.iv`.
fn peel_strided_affine(
    func: &Func,
    defs: &OpDefMap,
    idx: ValueId,
    tg: TripGuard,
) -> Option<(u128, u128)> {
    let max = width_max(tg.bits);
    let idx_p = peel_copy(func, defs, idx);
    let (inner, d) = if let Some((al, ar)) = extract_add_operands(func, defs, idx_p, tg.int_ty) {
        let (alp, arp) = (peel_copy(func, defs, al), peel_copy(func, defs, ar));
        if let Some(c) = const_u128(func, defs, arp) {
            (alp, c.min(max))
        } else if let Some(c) = const_u128(func, defs, alp) {
            (arp, c.min(max))
        } else {
            (idx_p, 0)
        }
    } else {
        (idx_p, 0)
    };
    let inner_p = peel_copy(func, defs, inner);
    if inner_p == tg.iv {
        return Some((1, d));
    }
    if let Some((ml, mr)) = extract_mul_operands(func, defs, inner_p, tg.int_ty) {
        let (mlp, mrp) = (peel_copy(func, defs, ml), peel_copy(func, defs, mr));
        if mlp == tg.iv {
            let s = const_u128(func, defs, mrp)?.min(max);
            if s >= 1 {
                return Some((s, d));
            }
        }
        if mrp == tg.iv {
            let s = const_u128(func, defs, mlp)?.min(max);
            if s >= 1 {
                return Some((s, d));
            }
        }
    }
    if let Some(OpKind::Binary {
        op: BinaryOp::Shl | BinaryOp::ShlUnchecked,
        l,
        r,
        ty,
    }) = def_kind(func, defs, inner_p)
    {
        if *ty == tg.int_ty && peel_copy(func, defs, *l) == tg.iv {
            let sh = (const_u128(func, defs, *r)? as u32) & (tg.bits - 1);
            if sh < tg.bits && sh < 128 {
                return Some((1u128 << sh, d));
            }
        }
    }
    if let Some((al, ar)) = extract_add_operands(func, defs, inner_p, tg.int_ty) {
        if peel_copy(func, defs, al) == tg.iv && peel_copy(func, defs, ar) == tg.iv {
            return Some((2, d));
        }
    }
    None
}

/// Recognizes backward offset `iv - const_k` (`k >= 1`) over `tg.iv`.
fn peel_iv_minus_const(func: &Func, defs: &OpDefMap, idx: ValueId, tg: TripGuard) -> Option<u128> {
    let max = width_max(tg.bits);
    let (sl, sr) = extract_sub_operands(func, defs, idx, tg.int_ty)?;
    if peel_copy(func, defs, sl) != tg.iv {
        return None;
    }
    const_u128(func, defs, sr)
        .map(|k| k.min(max))
        .filter(|&k| k >= 1)
}

/// Checks whether every backedge into `header` advances `tg.iv` by a constant step `>= 1` that
/// cannot wrap given `tg.iv <= iv_max` (or leaves `tg.iv` unchanged), certifying `tg.iv >= iv_init`.
fn is_upward_nonwrapping_iv(
    func: &Func,
    cfg: &Cfg,
    header: RBlockId,
    loop_blocks: &BTreeSet<RBlockId>,
    defs: &OpDefMap,
    tg: TripGuard,
    iv_max: u128,
) -> bool {
    let Some(iv_pos) = func.blocks[header].params.iter().position(|&p| p == tg.iv) else {
        return false;
    };
    let max = width_max(tg.bits);
    let mut saw_back = false;
    for &pred in &cfg.preds[header] {
        if !loop_blocks.contains(&pred) {
            continue;
        }
        for (target, args) in func.blocks[pred].term.edges() {
            if target != header {
                continue;
            }
            let Some(&arg) = args.get(iv_pos) else {
                return false;
            };
            let arg_p = peel_copy(func, defs, arg);
            if arg_p == tg.iv {
                saw_back = true;
                continue;
            }
            let Some((al, ar)) = extract_add_operands(func, defs, arg_p, tg.int_ty) else {
                return false;
            };
            let (alp, arp) = (peel_copy(func, defs, al), peel_copy(func, defs, ar));
            let step = if alp == tg.iv {
                const_u128(func, defs, arp).map(|c| c.min(max))
            } else if arp == tg.iv {
                const_u128(func, defs, alp).map(|c| c.min(max))
            } else {
                None
            };
            let Some(step) = step.filter(|&s| s >= 1) else {
                return false;
            };
            if iv_max.checked_add(step).is_none_or(|s| s > max) {
                return false;
            }
            saw_back = true;
        }
    }
    saw_back
}

/// Checks whether a dominating guard inside `func` proves `tg.iv >= k` at `block`.
fn dominating_iv_ge_const(
    func: &Func,
    cfg: &Cfg,
    defs: &OpDefMap,
    block: RBlockId,
    tg: TripGuard,
    k: u128,
) -> bool {
    let max = width_max(tg.bits);
    let mut cur = Some(block);
    while let Some(b) = cur {
        if b.0 != 0 {
            if let [pred] = cfg.preds[b].as_slice() {
                if let RTerm::Switch {
                    scrut,
                    cases,
                    default,
                    ..
                } = &func.blocks[*pred].term
                {
                    let mut entering: Vec<Option<u128>> = cases
                        .iter()
                        .filter(|c| c.target.block == b)
                        .map(|c| Some(c.value))
                        .collect();
                    if default.block == b {
                        entering.push(None);
                    }
                    let positive = match entering.as_slice() {
                        [Some(0)] => Some(false),
                        [Some(1)] => Some(true),
                        [None] if cases.iter().all(|c| c.value == 0) => Some(true),
                        _ => None,
                    };
                    if let (Some(pos), Some(OpKind::Binary { op, l, r, ty })) = (
                        positive,
                        def_kind(func, defs, peel_copy(func, defs, *scrut)),
                    ) {
                        if *ty == tg.int_ty {
                            let (lp, rp) = (peel_copy(func, defs, *l), peel_copy(func, defs, *r));
                            let ge_bound = match (op, pos) {
                                (BinaryOp::Ge, true) | (BinaryOp::Lt, false) if lp == tg.iv => {
                                    const_u128(func, defs, rp).map(|c| c.min(max))
                                }
                                (BinaryOp::Le, true) | (BinaryOp::Gt, false) if rp == tg.iv => {
                                    const_u128(func, defs, lp).map(|c| c.min(max))
                                }
                                (BinaryOp::Gt, true) | (BinaryOp::Le, false) if lp == tg.iv => {
                                    const_u128(func, defs, rp)
                                        .and_then(|c| c.min(max).checked_add(1))
                                }
                                (BinaryOp::Lt, true) | (BinaryOp::Ge, false) if rp == tg.iv => {
                                    const_u128(func, defs, lp)
                                        .and_then(|c| c.min(max).checked_add(1))
                                }
                                _ => None,
                            };
                            if ge_bound.is_some_and(|lo| lo >= k) {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        cur = cfg.doms.idom[b];
    }
    false
}

#[expect(
    clippy::too_many_lines,
    reason = "single-pass synthesis across bitmask, trip-limit, strided/backward constant-limit, and sum-cancel families"
)]
fn synthesize_preconds(
    cx: &LoopContext<'_>,
    trip_guard: Option<TripGuard>,
) -> (Vec<Precond>, OriginId, usize) {
    let LoopContext {
        func,
        table,
        cfg,
        header,
        loop_blocks,
        defs,
        def_block,
        ..
    } = *cx;
    let is_invariant = &|v: ValueId| cx.is_invariant(v);
    let mut preconds: Vec<Precond> = Vec::new();
    let mut seen: BTreeSet<Precond> = BTreeSet::new();
    let mut has_contradiction = false;
    let mut push = |p: Precond| match classify_precond(cx, p) {
        PrecondTruth::AlwaysTrue => {}
        PrecondTruth::AlwaysFalse => {
            has_contradiction = true;
        }
        PrecondTruth::Unknown => {
            if seen.insert(p) {
                preconds.push(p);
            }
        }
    };
    let mut const_len_guards: Vec<(ValueId, u128, TypeId, IntWidth)> = Vec::new();
    let mut record_const_len_guard =
        |len_p: ValueId, max_idx: u128, int_ty: TypeId, width: IntWidth| {
            if let Some(entry) =
                const_len_guards
                    .iter_mut()
                    .find(|(existing_len, _, existing_ty, _)| {
                        *existing_ty == int_ty
                            && same_invariant_len_rich(cx, *existing_len, len_p, 0)
                    })
            {
                entry.1 = entry.1.max(max_idx);
            } else {
                const_len_guards.push((len_p, max_idx, int_ty, width));
            }
        };

    let mut first_origin = OriginId(0);
    let mut saw_origin = false;
    let has_lim_minus_iv =
        trip_guard.is_some_and(|tg| loop_has_lim_minus_iv(func, defs, loop_blocks, tg));
    let mut trip_triggered = false;
    let mut hoistable_checks = 0usize;

    let const_iv_max = trip_guard.and_then(|tg| {
        let c_lim = tg.lim_const?;
        if tg.k != 0 {
            return None;
        }
        match tg.cmp_op {
            BinaryOp::Lt => c_lim.checked_sub(1),
            BinaryOp::Le => Some(c_lim),
            _ => None,
        }
    });
    let upward_nonwrap = trip_guard.zip(const_iv_max).is_some_and(|(tg, iv_max)| {
        is_upward_nonwrapping_iv(func, cfg, header, loop_blocks, defs, tg, iv_max)
    });
    let iv_init_const = trip_guard
        .and_then(|tg| const_u128(func, defs, tg.iv_init).map(|c| c.min(width_max(tg.bits))));

    for &bb in loop_blocks {
        for op in func.blocks[bb].all_ops() {
            let OpKind::Assert {
                cond,
                expected: true,
                msg: RAssertMessage::BoundsCheck { .. },
                ..
            } = &op.kind
            else {
                continue;
            };
            if !saw_origin {
                first_origin = op.origin;
                saw_origin = true;
            }
            let (idx, len, int_ty) = match def_kind(func, defs, peel_copy(func, defs, *cond)) {
                Some(OpKind::Binary {
                    op: BinaryOp::Lt,
                    l,
                    r,
                    ty,
                }) => (*l, *r, *ty),
                Some(OpKind::Binary {
                    op: BinaryOp::Gt,
                    l,
                    r,
                    ty,
                }) => (*r, *l, *ty),
                _ => continue,
            };
            let Some((false, bits)) = table.int_info(int_ty) else {
                continue;
            };
            if !(8..=64).contains(&bits) {
                continue;
            }
            let Some(width) = IntWidth::from_bits(bits) else {
                continue;
            };
            let len_p = peel_copy(func, defs, len);
            if !is_invariant(len_p) || const_u128(func, defs, len_p).is_some() {
                continue;
            }
            let max = width_max(bits);
            let mut check_hoisted = false;

            // Family 1: Bitmask bound `(x & m) < len` -> `m < len`, and `(x & K) + C < len`
            // (including unsigned `IntToInt` casts of `x & K`) -> `Const(K + C) < len`.
            let idx_p = peel_copy(func, defs, idx);
            if let Some(OpKind::Binary {
                op: BinaryOp::BitAnd,
                l: al,
                r: ar,
                ty: aty,
            }) = def_kind(func, defs, idx_p)
            {
                if *aty == int_ty {
                    let (al_p, ar_p) = (peel_copy(func, defs, *al), peel_copy(func, defs, *ar));
                    let al_inv = is_invariant(al_p) || const_u128(func, defs, al_p).is_some();
                    let ar_inv = is_invariant(ar_p) || const_u128(func, defs, ar_p).is_some();
                    if al_inv ^ ar_inv {
                        let mask_v = if al_inv { al_p } else { ar_p };
                        if let Some(mc) = const_u128(func, defs, mask_v) {
                            let m = mc.min(max);
                            if m < max {
                                record_const_len_guard(len_p, m, int_ty, width);
                                check_hoisted = true;
                            }
                        } else if !is_len_minus_one(func, defs, mask_v, len_p) {
                            push(Precond {
                                lhs: PrecondOperand::Val(mask_v),
                                op: PrecondOp::Lt,
                                rhs: PrecondOperand::Val(len_p),
                                int_ty,
                                width,
                            });
                            check_hoisted = true;
                        }
                    }
                }
            }
            if !check_hoisted {
                if let Some(max_idx) =
                    peel_bitmask_const_upper_bound(func, table, defs, idx_p, int_ty, bits)
                {
                    record_const_len_guard(len_p, max_idx, int_ty, width);
                    check_hoisted = true;
                }
            }

            // Family 2: Trip-limit bound `iv + k < lim` + body index depending on `iv`.
            if let Some(tg) = trip_guard {
                if int_ty == tg.int_ty {
                    let needed_op = if tg.cmp_op == BinaryOp::Lt {
                        PrecondOp::Le
                    } else {
                        PrecondOp::Lt
                    };
                    if let Some(iv_max) = const_iv_max {
                        // Constant-limit trip guard with `k == 0`: coalesce strided affine
                        // `s * iv + d` and proven non-underflowing `iv - const_k` into a single
                        // `Const(max_idx) < len` guard per slice length.
                        if let Some((s, d)) = peel_strided_affine(func, defs, idx, tg) {
                            if let Some(max_idx) = s
                                .checked_mul(iv_max)
                                .and_then(|v| v.checked_add(d))
                                .filter(|&m| m < max)
                            {
                                record_const_len_guard(len_p, max_idx, int_ty, width);
                                trip_triggered = true;
                                check_hoisted = true;
                            }
                        } else if tg.cmp_op == BinaryOp::Lt {
                            if let Some(sub_k) = peel_iv_minus_const(func, defs, idx, tg) {
                                let ge_proven = (upward_nonwrap
                                    && iv_init_const.is_some_and(|c0| c0 >= sub_k))
                                    || dominating_iv_ge_const(func, cfg, defs, bb, tg, sub_k);
                                if ge_proven && sub_k <= iv_max {
                                    let max_idx = iv_max - sub_k;
                                    if max_idx < max {
                                        record_const_len_guard(len_p, max_idx, int_ty, width);
                                        trip_triggered = true;
                                        check_hoisted = true;
                                    }
                                }
                            }
                        }
                    }
                    if !check_hoisted
                        && idx_matches_trip_iv(func, defs, idx, tg, has_lim_minus_iv, 0)
                    {
                        if !same_invariant_len_rich(cx, tg.lim, len_p, 0) {
                            let pc = Precond {
                                lhs: tg.lim_operand(),
                                op: needed_op,
                                rhs: PrecondOperand::Val(len_p),
                                int_ty,
                                width,
                            };
                            match classify_precond(cx, pc) {
                                PrecondTruth::AlwaysTrue => {
                                    if tg.k > 0 || tg.cmp_op == BinaryOp::Le {
                                        trip_triggered = true;
                                        check_hoisted = true;
                                    }
                                }
                                PrecondTruth::AlwaysFalse => {}
                                PrecondTruth::Unknown => {
                                    push(pc);
                                    trip_triggered = true;
                                    check_hoisted = true;
                                }
                            }
                        } else if tg.k > 0 || tg.cmp_op == BinaryOp::Le {
                            trip_triggered = true;
                            check_hoisted = true;
                        }
                    } else if !check_hoisted {
                        if let Some((al, ar)) = extract_add_operands(func, defs, idx_p, int_ty) {
                            // Family 2b: Affine `base + iv < len` where `lim <= hi - base`
                            // (or `base = sub_base - dist` with `lim <= hi - sub_base`). Hoists
                            // `dist <= sub_base`, `sub_base <= hi`, `hi <= len`, and 32-bit Smi
                            // headroom so `range` proves `SumCancel` without wrap.
                            if tg.k == 0 {
                                let (alp, arp) =
                                    (peel_copy(func, defs, al), peel_copy(func, defs, ar));
                                let other_opt = if alp == tg.iv {
                                    Some(arp)
                                } else if arp == tg.iv {
                                    Some(alp)
                                } else {
                                    None
                                };
                                if let Some(base_v) = other_opt {
                                    let resolved = if is_invariant(base_v) {
                                        find_sum_cancel_hi(
                                            func,
                                            cfg,
                                            header,
                                            (defs, def_block),
                                            tg,
                                            base_v,
                                            is_invariant,
                                        )
                                        .map(|hi_v| (base_v, hi_v, None))
                                    } else {
                                        None
                                    }
                                    .or_else(|| {
                                        let (sub_base, dist) =
                                            extract_sub_operands(func, defs, base_v, int_ty)?;
                                        let sb = peel_copy(func, defs, sub_base);
                                        let dp = peel_copy(func, defs, dist);
                                        if !is_invariant(sb) || !is_invariant(dp) {
                                            return None;
                                        }
                                        let hi_v = find_sum_cancel_hi(
                                            func,
                                            cfg,
                                            header,
                                            (defs, def_block),
                                            tg,
                                            sb,
                                            is_invariant,
                                        )?;
                                        Some((sb, hi_v, Some(dp)))
                                    });
                                    if let Some((sub_base, hi_v, dist_opt)) = resolved {
                                        if let Some(dist_v) = dist_opt {
                                            push(Precond {
                                                lhs: PrecondOperand::Val(dist_v),
                                                op: PrecondOp::Le,
                                                rhs: PrecondOperand::Val(sub_base),
                                                int_ty,
                                                width,
                                            });
                                        }
                                        push(Precond {
                                            lhs: PrecondOperand::Val(sub_base),
                                            op: PrecondOp::Le,
                                            rhs: PrecondOperand::Val(hi_v),
                                            int_ty,
                                            width,
                                        });
                                        if !same_invariant_len_rich(cx, hi_v, len_p, 0) {
                                            push(Precond {
                                                lhs: PrecondOperand::Val(hi_v),
                                                op: needed_op,
                                                rhs: PrecondOperand::Val(len_p),
                                                int_ty,
                                                width,
                                            });
                                        }
                                        if tg.bits == 32 {
                                            let max_hi = (i32::MAX as u128)
                                                .saturating_sub(SAFE_I31_HEADROOM);
                                            if !const_u128(func, defs, hi_v)
                                                .is_some_and(|c| c <= max_hi)
                                            {
                                                push(Precond {
                                                    lhs: PrecondOperand::Val(hi_v),
                                                    op: PrecondOp::Le,
                                                    rhs: PrecondOperand::Const(max_hi),
                                                    int_ty,
                                                    width,
                                                });
                                            }
                                        }
                                        trip_triggered = true;
                                        check_hoisted = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if check_hoisted {
                hoistable_checks += 1;
            }
        }
    }

    for (len_p, max_idx, int_ty, width) in const_len_guards {
        push(Precond {
            lhs: PrecondOperand::Const(max_idx),
            op: PrecondOp::Lt,
            rhs: PrecondOperand::Val(len_p),
            int_ty,
            width,
        });
    }

    if trip_triggered {
        if let Some(tg) = trip_guard {
            if let Some(width) = IntWidth::from_bits(tg.bits) {
                let init_le_lim_static = iv_init_const == Some(0)
                    || iv_init_const.zip(tg.lim_const).is_some_and(|(a, b)| a <= b);
                if !init_le_lim_static {
                    let lhs = match iv_init_const {
                        Some(c) => PrecondOperand::Const(c),
                        None => PrecondOperand::Val(tg.iv_init),
                    };
                    push(Precond {
                        lhs,
                        op: PrecondOp::Le,
                        rhs: tg.lim_operand(),
                        int_ty: tg.int_ty,
                        width,
                    });
                }
                if tg.bits == 32 {
                    let max_lim = (i32::MAX as u128).saturating_sub(SAFE_I31_HEADROOM.max(tg.k));
                    if tg.lim_const.is_none() {
                        push(Precond {
                            lhs: PrecondOperand::Val(tg.lim),
                            op: PrecondOp::Le,
                            rhs: PrecondOperand::Const(max_lim),
                            int_ty: tg.int_ty,
                            width,
                        });
                    }
                }
            }
        }
    }

    if has_contradiction {
        return (Vec::new(), first_origin, 0);
    }
    (preconds, first_origin, hoistable_checks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::interns::Interns;
    use crate::jir::origin::CallerLocation;
    use crate::jir::repr::FuncBuilder;
    use crate::jir::semantic::{AbiSignature, DefinitionId, InlineHint, ItemId, Signature};
    use crate::jir::types::{
        IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, PointerForm, TypeDescriptor, TypeKind,
    };
    use crate::opt::{range, witness};

    const O: OriginId = OriginId(0);
    const U32: TypeId = TypeId(1);
    const BOOL: TypeId = TypeId(2);
    const U8: TypeId = TypeId(3);
    const SLICE_U8: TypeId = TypeId(4);
    const REF_SLICE_U8: TypeId = TypeId(5);

    fn base_js(id: TypeId) -> JsFacts {
        JsFacts::plain(id)
    }

    fn make_table() -> TypeTable {
        let mut t = TypeTable::new();
        let sized = LayoutFacts::unknown(true);
        let mut u32_js = base_js(U32);
        u32_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        t.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: sized,
            js: u32_js,
        });
        t.insert(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: sized,
            js: base_js(BOOL),
        });
        let mut u8_js = base_js(U8);
        u8_js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W8,
        });
        u8_js.byte_element = true;
        t.insert(TypeDescriptor {
            id: U8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: sized,
            js: u8_js,
        });
        t.insert(TypeDescriptor {
            id: SLICE_U8,
            name: None,
            kind: TypeKind::Slice(U8),
            layout: LayoutFacts::default(),
            js: base_js(SLICE_U8),
        });
        let mut ref_js = base_js(REF_SLICE_U8);
        ref_js.shape = JsShape::Pointer(PointerForm::FatSlice);
        t.insert(TypeDescriptor {
            id: REF_SLICE_U8,
            name: None,
            kind: TypeKind::Reference {
                pointee: SLICE_U8,
                mutable: false,
            },
            layout: sized,
            js: ref_js,
        });
        t
    }

    fn make_builder(args: Vec<TypeId>, result: TypeId) -> FuncBuilder {
        FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 42,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: args.len() as u16,
                    spread: None,
                    caller_location: false,
                    inline: InlineHint::None,
                },
                arguments: args,
                result,
            },
        )
    }

    #[test]
    fn versions_trip_and_bitmask_loop_with_verified_witness_and_range_elision() {
        let table = make_table();
        let interns = Interns::default();
        // fn scan(dat: &[u8], start: u32, lim: u32, msk: u32, head: &[u8]) -> u32
        //   let mut i = start;
        //   while i + 2 < lim {
        //     assert!(i < dat.len());
        //     assert!(dat.len() > i + 1); // Gt canonicalization!
        //     assert!((i & msk) < head.len());
        //     i += 1;
        //   }
        //   i
        let mut b = make_builder(vec![REF_SLICE_U8, U32, U32, U32, REF_SLICE_U8], U32);
        let entry = FuncBuilder::ENTRY;
        let dat = b.param(REF_SLICE_U8, O);
        let start = b.param(U32, O);
        let lim = b.param(U32, O);
        let msk = b.param(U32, O);
        let head = b.param(REF_SLICE_U8, O);
        let dat_len = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: dat,
                ty: REF_SLICE_U8,
            },
            U32,
            O,
        );
        let head_len = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: head,
                ty: REF_SLICE_U8,
            },
            U32,
            O,
        );
        let header = b.block();
        let body = b.block();
        let exit = b.block();
        let i = b.block_param(header, U32, O);
        b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![start])));

        let two = b.op(
            header,
            OpKind::Const(ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let i_plus_2 = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: two,
                ty: U32,
            },
            U32,
            O,
        );
        let cond = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i_plus_2,
                r: lim,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );

        let c0 = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: dat_len,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.effect(
            body,
            OpKind::Assert {
                cond: c0,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    index: i,
                    length: dat_len,
                },
                track_caller: CallerLocation::NotTracked,
            },
            O,
        );
        let one = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let i_plus_1 = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        let c1 = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Gt,
                l: dat_len,
                r: i_plus_1,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.effect(
            body,
            OpKind::Assert {
                cond: c1,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    index: i_plus_1,
                    length: dat_len,
                },
                track_caller: CallerLocation::NotTracked,
            },
            O,
        );
        let hv = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::BitAnd,
                l: i,
                r: msk,
                ty: U32,
            },
            U32,
            O,
        );
        let c2 = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: hv,
                r: head_len,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.effect(
            body,
            OpKind::Assert {
                cond: c2,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    index: hv,
                    length: head_len,
                },
                track_caller: CallerLocation::NotTracked,
            },
            O,
        );
        b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![i_plus_1])));
        // External use of loop-defined `i` exercises LCSSA param insertion!
        b.terminate(exit, RTerm::Return(Some(i)));

        let mut func = b.finish();
        func.verify(&table).expect("pre-version verifies");

        let mut hoist_witnesses = Vec::new();
        assert!(run(&mut func, &table, &mut hoist_witnesses));
        func.verify(&table).expect("post-version verifies");
        assert_eq!(hoist_witnesses.len(), 1);
        witness::check_anchored(&hoist_witnesses, &func, &table)
            .expect("LoopVersioned witness verifies");

        // Corrupted LoopVersioned witness must be rejected!
        let mut bad = hoist_witnesses.clone();
        if let AnchoredWitness::LoopVersioned { fast_header, .. } = &mut bad[0] {
            *fast_header = RBlockId(u32::MAX);
        }
        assert!(witness::check_anchored(&bad, &func, &table).is_err());

        // Now run `range`: all 3 bounds checks inside the fast clone must be eliminated with valid
        // witnesses, while the 3 slow-loop checks remain intact!
        let mut range_witnesses = witness::WitnessBatch::new();
        let stats = range::run(&mut func, &table, &mut range_witnesses);
        func.verify(&table).expect("post-range verifies");
        assert_eq!(
            stats.asserts_removed, 3,
            "all 3 fast-loop bounds checks must be eliminated (got {stats:?})"
        );
        range_witnesses
            .check(&func, &table)
            .expect("all fast-loop BoundsRemoved witnesses verify");

        // Verify Smi analysis proves `i_plus_2` and `i_plus_1` inside the fast clone lie in [0, i32::MAX]!
        let smi = range::nonneg_i31_u32_values(&func, &table, &interns, None);
        let AnchoredWitness::LoopVersioned { fast_header, .. } = &hoist_witnesses[0] else {
            unreachable!();
        };
        let fast_i_plus_2 = func.blocks[*fast_header]
            .plain_ops
            .iter()
            .find_map(|op| {
                matches!(
                    op.kind,
                    OpKind::Binary {
                        op: BinaryOp::Add,
                        ..
                    }
                )
                .then_some(op.result?)
            })
            .expect("fast header has i + 2");
        assert!(
            smi.contains(&fast_i_plus_2),
            "fast-loop `i + 2` must be proven non-negative Smi <= i32::MAX"
        );
    }

    #[test]
    fn merge_param_lim_and_add_sub_monotone_elide_with_inductive_loop_witness() {
        let table = make_table();
        let interns = Interns::default();
        // `lim` is a non-entry merge block parameter (`if custom == 0 { dat.len() } else { custom }`),
        // and the loop checks `i < dat.len()`, `i + 1 < dat.len()`, and `if dif <= i { (i - dif) + 1 < dat.len() }`.
        let mut b = make_builder(vec![REF_SLICE_U8, U32, U32, U32], U32);
        let entry = FuncBuilder::ENTRY;
        let dat = b.param(REF_SLICE_U8, O);
        let start = b.param(U32, O);
        let custom = b.param(U32, O);
        let dif = b.param(U32, O);
        let dat_len = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: dat,
                ty: REF_SLICE_U8,
            },
            U32,
            O,
        );
        let merge = b.block();
        let lim = b.block_param(merge, U32, O);
        b.terminate(
            entry,
            RTerm::Switch {
                scrut: custom,
                scrut_ty: U32,
                cases: vec![SwitchCase::new(0, BlockTarget::new(merge, vec![dat_len]))],
                default: BlockTarget::new(merge, vec![custom]),
            },
        );
        let header = b.block();
        let body = b.block();
        let sub_blk = b.block();
        let latch = b.block();
        let exit = b.block();
        let i = b.block_param(header, U32, O);
        b.terminate(merge, RTerm::Goto(BlockTarget::new(header, vec![start])));

        let two = b.op(
            header,
            OpKind::Const(ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let i_plus_2 = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: two,
                ty: U32,
            },
            U32,
            O,
        );
        let cond = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i_plus_2,
                r: lim,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );

        let c0 = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: dat_len,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.effect(
            body,
            OpKind::Assert {
                cond: c0,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    index: i,
                    length: dat_len,
                },
                track_caller: CallerLocation::NotTracked,
            },
            O,
        );
        let one = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let i_plus_1 = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        let c1 = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i_plus_1,
                r: dat_len,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.effect(
            body,
            OpKind::Assert {
                cond: c1,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    index: i_plus_1,
                    length: dat_len,
                },
                track_caller: CallerLocation::NotTracked,
            },
            O,
        );
        let ge = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Ge,
                l: i,
                r: dif,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            body,
            RTerm::Switch {
                scrut: ge,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, latch)],
                default: BlockTarget::bare(sub_blk),
            },
        );

        let prev = b.op(
            sub_blk,
            OpKind::Binary {
                op: BinaryOp::Sub,
                l: i,
                r: dif,
                ty: U32,
            },
            U32,
            O,
        );
        let prev_plus_1 = b.op(
            sub_blk,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: prev,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        let c2 = b.op(
            sub_blk,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: prev_plus_1,
                r: dat_len,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.effect(
            sub_blk,
            OpKind::Assert {
                cond: c2,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    index: prev_plus_1,
                    length: dat_len,
                },
                track_caller: CallerLocation::NotTracked,
            },
            O,
        );
        b.terminate(sub_blk, RTerm::Goto(BlockTarget::bare(latch)));
        b.terminate(latch, RTerm::Goto(BlockTarget::new(header, vec![i_plus_1])));
        b.terminate(exit, RTerm::Return(Some(i)));

        let mut func = b.finish();
        let mut hoist_witnesses = Vec::new();
        assert!(run(&mut func, &table, &mut hoist_witnesses));
        witness::check_anchored(&hoist_witnesses, &func, &table).expect("LoopVersioned verifies");

        let mut range_witnesses = witness::WitnessBatch::new();
        let stats = range::run(&mut func, &table, &mut range_witnesses);
        assert_eq!(
            stats.asserts_removed, 4,
            "all 3 fast-loop bounds checks plus slow-loop AddSubMonotone must elide (got {stats:?})"
        );
        range_witnesses
            .check(&func, &table)
            .expect("inductive loop-header upper bound must certify AddSubMonotone witness");

        let smi = range::nonneg_i31_u32_values(&func, &table, &interns, None);
        let AnchoredWitness::LoopVersioned { fast_header, .. } = &hoist_witnesses[0] else {
            unreachable!();
        };
        let fast_i_plus_2 = func.blocks[*fast_header]
            .plain_ops
            .iter()
            .find_map(|op| {
                matches!(
                    op.kind,
                    OpKind::Binary {
                        op: BinaryOp::Add,
                        ..
                    }
                )
                .then_some(op.result?)
            })
            .expect("fast header has i + 2");
        assert!(smi.contains(&fast_i_plus_2));
    }

    #[test]
    fn hoists_const_lim_strided_affine_0_to_16_and_eliminates_with_witness() {
        let table = make_table();
        let mut b = make_builder(vec![REF_SLICE_U8], U32);
        let entry = FuncBuilder::ENTRY;
        let sl = b.param(REF_SLICE_U8, O);
        let len = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: sl,
                ty: REF_SLICE_U8,
            },
            U32,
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
        let c16 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 16,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let c1 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let c2 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let c3 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 3,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let c4 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 4,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );

        let header = b.block();
        let body = b.block();
        let exit = b.block();
        let iv = b.block_param(header, U32, O);
        b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![c0])));

        let cond = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: iv,
                r: c16,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );

        // `4 * iv` via Mul and `(iv << 2) + 3` via Shl + Add (max index = 63).
        let idx0 = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Mul,
                l: iv,
                r: c4,
                ty: U32,
            },
            U32,
            O,
        );
        let chk0 = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: idx0,
                r: len,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.effect(
            body,
            OpKind::Assert {
                cond: chk0,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    index: idx0,
                    length: len,
                },
                track_caller: CallerLocation::NotTracked,
            },
            O,
        );
        let shl = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Shl,
                l: iv,
                r: c2,
                ty: U32,
            },
            U32,
            O,
        );
        let idx3 = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: shl,
                r: c3,
                ty: U32,
            },
            U32,
            O,
        );
        let chk3 = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: idx3,
                r: len,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.effect(
            body,
            OpKind::Assert {
                cond: chk3,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    index: idx3,
                    length: len,
                },
                track_caller: CallerLocation::NotTracked,
            },
            O,
        );
        let next = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: iv,
                r: c1,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next])));
        b.terminate(exit, RTerm::Return(Some(c0)));

        let mut func = b.finish();
        func.verify(&table).expect("pre-hoist verifies");

        let mut hoist_w = Vec::new();
        assert!(run(&mut func, &table, &mut hoist_w));
        func.verify(&table).expect("post-hoist verifies");
        assert_eq!(hoist_w.len(), 1);
        witness::check_anchored(&hoist_w, &func, &table).expect("LoopVersioned witness verifies");
        // Single coalesced guard `63 < len` (no headroom guard for const lim = 16).
        let AnchoredWitness::LoopVersioned { guard_blocks, .. } = &hoist_w[0] else {
            unreachable!();
        };
        assert_eq!(
            guard_blocks.len(),
            1,
            "strided 0..16 loop should coalesce into 1 guard `Const(63) < len`"
        );

        let mut range_w = witness::WitnessBatch::new();
        let stats = range::run(&mut func, &table, &mut range_w);
        assert_eq!(
            stats.asserts_removed, 2,
            "both strided fast-loop bounds checks must be eliminated: {stats:?}"
        );
        range_w
            .check(&func, &table)
            .expect("strided fast-loop BoundsRemoved witnesses verify");
    }

    #[test]
    fn hoists_const_lim_backward_offset_16_to_64_and_eliminates_with_witness() {
        let table = make_table();
        let mut b = make_builder(vec![REF_SLICE_U8], U32);
        let entry = FuncBuilder::ENTRY;
        let sl = b.param(REF_SLICE_U8, O);
        let len = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: sl,
                ty: REF_SLICE_U8,
            },
            U32,
            O,
        );
        let c16 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 16,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let c64 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 64,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let c1 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let c2 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let c15 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 15,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );

        let header = b.block();
        let body = b.block();
        let exit = b.block();
        let j = b.block_param(header, U32, O);
        b.terminate(entry, RTerm::Goto(BlockTarget::new(header, vec![c16])));

        let cond = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: j,
                r: c64,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );

        for k in [c15, c2, c16] {
            let idx = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Sub,
                    l: j,
                    r: k,
                    ty: U32,
                },
                U32,
                O,
            );
            let chk = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: idx,
                    r: len,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.effect(
                body,
                OpKind::Assert {
                    cond: chk,
                    expected: true,
                    msg: RAssertMessage::BoundsCheck {
                        index: idx,
                        length: len,
                    },
                    track_caller: CallerLocation::NotTracked,
                },
                O,
            );
        }
        let next = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: j,
                r: c1,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next])));
        b.terminate(exit, RTerm::Return(Some(c16)));

        let mut func = b.finish();
        func.verify(&table).expect("pre-hoist verifies");

        let mut hoist_w = Vec::new();
        assert!(run(&mut func, &table, &mut hoist_w));
        func.verify(&table).expect("post-hoist verifies");
        witness::check_anchored(&hoist_w, &func, &table).expect("LoopVersioned witness verifies");

        let mut range_w = witness::WitnessBatch::new();
        let stats = range::run(&mut func, &table, &mut range_w);
        assert!(
            stats.asserts_removed >= 3,
            "all 3 backward-offset fast-loop bounds checks must be eliminated: {stats:?}"
        );
        let AnchoredWitness::LoopVersioned { block_pairs, .. } = &hoist_w[0] else {
            unreachable!();
        };
        let fast_asserts: usize = block_pairs
            .iter()
            .map(|&(fb, _)| {
                func.blocks[fb]
                    .all_ops()
                    .filter(|op| matches!(op.kind, OpKind::Assert { .. }))
                    .count()
            })
            .sum();
        assert_eq!(
            fast_asserts, 0,
            "fast loop must have 0 remaining bounds-check asserts"
        );
        range_w
            .check(&func, &table)
            .expect("backward-offset fast-loop BoundsRemoved witnesses verify");
    }

    #[test]
    fn prioritizes_multi_check_loops_when_hitting_per_func_budget() {
        let table = make_table();
        let mut b = make_builder(vec![REF_SLICE_U8, REF_SLICE_U8, REF_SLICE_U8, U32], U32);
        let entry = FuncBuilder::ENTRY;
        let sl0 = b.param(REF_SLICE_U8, O);
        let sl1 = b.param(REF_SLICE_U8, O);
        let sl2 = b.param(REF_SLICE_U8, O);
        let n = b.param(U32, O);
        let lens = [sl0, sl1, sl2].map(|sl| {
            b.op(
                entry,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: sl,
                    ty: REF_SLICE_U8,
                },
                U32,
                O,
            )
        });
        let c0 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let c1 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );

        // Chain 9 sequential loops: first 8 have 1 hoistable check each, 9th has 3 hoistable
        // checks (against 3 distinct slices). With MAX_VERSIONED_LOOPS_PER_FUNC = 8, prioritizing
        // by hoistable check count must pick the 9th loop (3 checks) + 7 single-check loops = 10.
        let mut prev_exit = entry;
        let mut hot_loop_checks_total = 0u32;
        for loop_idx in 0..9usize {
            let header = b.block();
            let body = b.block();
            let exit = b.block();
            let iv = b.block_param(header, U32, O);
            b.terminate(prev_exit, RTerm::Goto(BlockTarget::new(header, vec![c0])));
            let cond = b.op(
                header,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: iv,
                    r: n,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(body),
                },
            );
            let n_checks = if loop_idx == 8 { 3 } else { 1 };
            hot_loop_checks_total += n_checks;
            for k in 0..n_checks {
                let len = lens[k as usize];
                let chk = b.op(
                    body,
                    OpKind::Binary {
                        op: BinaryOp::Lt,
                        l: iv,
                        r: len,
                        ty: U32,
                    },
                    BOOL,
                    O,
                );
                b.effect(
                    body,
                    OpKind::Assert {
                        cond: chk,
                        expected: true,
                        msg: RAssertMessage::BoundsCheck {
                            index: iv,
                            length: len,
                        },
                        track_caller: CallerLocation::NotTracked,
                    },
                    O,
                );
            }
            let next = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: iv,
                    r: c1,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next])));
            prev_exit = exit;
        }
        b.terminate(prev_exit, RTerm::Return(Some(c0)));
        assert_eq!(hot_loop_checks_total, 11);

        let mut func = b.finish();
        func.verify(&table).expect("pre-hoist verifies");
        let mut hoist_w = Vec::new();
        assert!(run(&mut func, &table, &mut hoist_w));
        assert_eq!(
            hoist_w.len(),
            MAX_VERSIONED_LOOPS_PER_FUNC,
            "should version exactly MAX_VERSIONED_LOOPS_PER_FUNC=8 loops"
        );
        witness::check_anchored(&hoist_w, &func, &table)
            .expect("all LoopVersioned witnesses verify");

        let mut range_w = witness::WitnessBatch::new();
        let stats = range::run(&mut func, &table, &mut range_w);
        assert_eq!(
            stats.asserts_removed, 10,
            "3-check loop + 7 single-check loops = 10 hoisted checks (not 8!): {stats:?}"
        );
        range_w
            .check(&func, &table)
            .expect("all range witnesses verify");
    }

    #[test]
    fn hoists_bitmask_plus_const_with_witness() {
        let mut table = make_table();
        const TUP_U32_BOOL: TypeId = TypeId(90);
        table.insert(TypeDescriptor {
            id: TUP_U32_BOOL,
            name: None,
            kind: TypeKind::Tuple(vec![U32, BOOL]),
            layout: LayoutFacts::unknown(true),
            js: base_js(TUP_U32_BOOL),
        });

        // 1. Family 1: `((s >>> 18) & 31) + 257 < slice.len()` inside a loop hoists `288 < len`
        //    so `range::run` eliminates the fast-loop check and verifies all witnesses.
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 910,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 3,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                    arguments: vec![REF_SLICE_U8, U32, U32],
                    result: U32,
                },
            );
            let e = FuncBuilder::ENTRY;
            let slice = b.param(REF_SLICE_U8, O);
            let n = b.param(U32, O);
            let seed = b.param(U32, O);
            let len = b.op(
                e,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: slice,
                    ty: REF_SLICE_U8,
                },
                U32,
                O,
            );
            let c0 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let c1 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let c18 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 18,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let m31 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 31,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let c257 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 257,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );

            let header = b.block();
            let iv = b.block_param(header, U32, O);
            let body = b.block();
            let exit = b.block();
            b.terminate(e, RTerm::Goto(BlockTarget::new(header, vec![c0])));
            let cond = b.op(
                header,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: iv,
                    r: n,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(body),
                },
            );
            let mixed = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: seed,
                    r: iv,
                    ty: U32,
                },
                U32,
                O,
            );
            let sh = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Shr,
                    l: mixed,
                    r: c18,
                    ty: U32,
                },
                U32,
                O,
            );
            let masked = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::BitAnd,
                    l: sh,
                    r: m31,
                    ty: U32,
                },
                U32,
                O,
            );
            let idx_p = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::AddWithOverflow,
                    l: masked,
                    r: c257,
                    ty: U32,
                },
                TUP_U32_BOOL,
                O,
            );
            let idx = b.op(
                body,
                OpKind::Field {
                    base: idx_p,
                    variant: None,
                    field: 0,
                },
                U32,
                O,
            );
            let chk = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: idx,
                    r: len,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.effect(
                body,
                OpKind::Assert {
                    cond: chk,
                    expected: true,
                    msg: RAssertMessage::BoundsCheck {
                        index: idx,
                        length: len,
                    },
                    track_caller: CallerLocation::NotTracked,
                },
                O,
            );
            let next = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: iv,
                    r: c1,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next])));
            b.terminate(exit, RTerm::Return(Some(iv)));

            let mut func = b.finish();
            func.verify(&table).expect("pre-hoist verifies");
            let mut hoist_w = Vec::new();
            assert!(
                run(&mut func, &table, &mut hoist_w),
                "Family 1 must hoist `(x & 31) + 257 < len`"
            );
            witness::check_anchored(&hoist_w, &func, &table)
                .expect("LoopVersioned witness verifies");
            let mut range_w = witness::WitnessBatch::new();
            let stats = range::run(&mut func, &table, &mut range_w);
            assert_eq!(
                stats.asserts_removed, 1,
                "hoisted `(x & 31) + 257 < len` must elide in fast loop: {stats:?}"
            );
            range_w
                .check(&func, &table)
                .expect("range witness verifies");
        }
    }

    #[test]
    fn hoists_single_pred_switch_min_lz77_sub_base_with_witness() {
        let mut table = make_table();
        const TUP_U32_BOOL: TypeId = TypeId(90);
        table.insert(TypeDescriptor {
            id: TUP_U32_BOOL,
            name: None,
            kind: TypeKind::Tuple(vec![U32, BOOL]),
            layout: LayoutFacts::unknown(true),
            js: base_js(TUP_U32_BOOL),
        });

        // Family 2b: single-pred 2-way `Switch` `min(258, r - i)` + `h < g` with BOTH
        // `buf[i + h]` AND `buf[(i - dist) + h]` (`SubWithOverflow`/`AddWithOverflow`)!
        {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 911,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature {
                        parameters: 4,
                        spread: None,
                        caller_location: false,
                        inline: InlineHint::None,
                    },
                    arguments: vec![REF_SLICE_U8, U32, U32, U32],
                    result: U32,
                },
            );
            let e = FuncBuilder::ENTRY;
            let slice = b.param(REF_SLICE_U8, O);
            let r = b.param(U32, O);
            let i = b.param(U32, O);
            let dist = b.param(U32, O);
            let len = b.op(
                e,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: slice,
                    ty: REF_SLICE_U8,
                },
                U32,
                O,
            );
            let c0 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let c1 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let c258 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 258,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );

            let b_min_sw = b.block();
            let b_merge = b.block();
            let g = b.block_param(b_merge, U32, O);
            let header = b.block();
            let h = b.block_param(header, U32, O);
            let body = b.block();
            let exit = b.block();

            // Establish `i <= r` before computing `r - i`.
            let i_le_r = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Le,
                    l: i,
                    r,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: i_le_r,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(b_min_sw),
                },
            );

            let checked_f0 =
                |b: &mut FuncBuilder, blk: RBlockId, op: BinaryOp, l: ValueId, r: ValueId| {
                    let pair = b.op(blk, OpKind::Binary { op, l, r, ty: U32 }, TUP_U32_BOOL, O);
                    b.op(
                        blk,
                        OpKind::Field {
                            base: pair,
                            variant: None,
                            field: 0,
                        },
                        U32,
                        O,
                    )
                };
            let assert_lt = |b: &mut FuncBuilder, blk: RBlockId, idx: ValueId, length: ValueId| {
                let chk = b.op(
                    blk,
                    OpKind::Binary {
                        op: BinaryOp::Lt,
                        l: idx,
                        r: length,
                        ty: U32,
                    },
                    BOOL,
                    O,
                );
                b.effect(
                    blk,
                    OpKind::Assert {
                        cond: chk,
                        expected: true,
                        msg: RAssertMessage::BoundsCheck { index: idx, length },
                        track_caller: CallerLocation::NotTracked,
                    },
                    O,
                );
            };

            let diff = checked_f0(&mut b, b_min_sw, BinaryOp::SubWithOverflow, r, i);
            let lt_min = b.op(
                b_min_sw,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: diff,
                    r: c258,
                    ty: U32,
                },
                BOOL,
                O,
            );
            // Single-predecessor 2-way Switch diamond directly into `b_merge(g)`!
            b.terminate(
                b_min_sw,
                RTerm::Switch {
                    scrut: lt_min,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase {
                        value: 0,
                        target: BlockTarget::new(b_merge, vec![c258]),
                    }],
                    default: BlockTarget::new(b_merge, vec![diff]),
                },
            );
            b.terminate(b_merge, RTerm::Goto(BlockTarget::new(header, vec![c0])));

            let cond = b.op(
                header,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: h,
                    r: g,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(body),
                },
            );

            // Check 1: `buf[i + h]`
            let idx1 = checked_f0(&mut b, body, BinaryOp::AddWithOverflow, i, h);
            assert_lt(&mut b, body, idx1, len);

            // Check 2: `buf[(i - dist) + h]`
            let prev = checked_f0(&mut b, body, BinaryOp::SubWithOverflow, i, dist);
            let idx2 = checked_f0(&mut b, body, BinaryOp::AddWithOverflow, prev, h);
            assert_lt(&mut b, body, idx2, len);

            let next = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: h,
                    r: c1,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next])));
            b.terminate(exit, RTerm::Return(Some(c0)));

            let mut func = b.finish();
            func.verify(&table).expect("pre-hoist verifies");
            let mut hoist_w = Vec::new();
            assert!(
                run(&mut func, &table, &mut hoist_w),
                "Family 2b must hoist r <= len and dist <= i for single-pred Switch min + sub_base"
            );
            witness::check_anchored(&hoist_w, &func, &table)
                .expect("LoopVersioned witness verifies");
            let mut range_w = witness::WitnessBatch::new();
            let stats = range::run(&mut func, &table, &mut range_w);
            assert_eq!(
                stats.asserts_removed, 2,
                "both buf[i + h] and buf[(i - dist) + h] checks must elide in fast loop: {stats:?}"
            );
            range_w
                .check(&func, &table)
                .expect("all range witnesses verify");
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "multi-subcase IR fixture testing speculative BCE hoist rollback"
    )]
    fn noop_hoist_rolls_back_when_no_bounds_check_eliminated() {
        let table = make_table();
        // Loop `i = 0; while i < lim { assert!(i < len); i = next_unknown_val; }` where
        // `synthesize_preconds` emits `lim <= len` + `0 <= lim`, yet `fast_loop` eliminates 0
        // bounds checks because `i` jumps to an arbitrary opaque value on the backedge
        // (and a second check tests a loop whose check is already proven without versioning).
        // Subcase 1: `i` is already bounded by `i < len` (so `slow_elim == total_checks`).
        {
            let mut b = make_builder(vec![REF_SLICE_U8, U32], U32);
            let e = FuncBuilder::ENTRY;
            let s = b.param(REF_SLICE_U8, O);
            let _extra = b.param(U32, O);
            let len = b.op(
                e,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: s,
                    ty: REF_SLICE_U8,
                },
                U32,
                O,
            );
            let c0 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let c1 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let header = b.block();
            let body = b.block();
            let exit = b.block();
            let i = b.block_param(header, U32, O);
            b.terminate(e, RTerm::Goto(BlockTarget::new(header, vec![c0])));
            let cond = b.op(
                header,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i,
                    r: len,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(body),
                },
            );
            let chk = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i,
                    r: len,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.effect(
                body,
                OpKind::Assert {
                    cond: chk,
                    expected: true,
                    msg: RAssertMessage::BoundsCheck {
                        index: i,
                        length: len,
                    },
                    track_caller: CallerLocation::NotTracked,
                },
                O,
            );
            let next = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: i,
                    r: c1,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next])));
            b.terminate(exit, RTerm::Return(Some(i)));

            let mut func = b.finish();
            func.verify(&table).expect("pre-hoist verifies");
            let blocks_before = func.blocks.len();
            let values_before = func.values.len();
            let exit_params_before = func.blocks[exit].params.len();
            let mut hoist_w = Vec::new();
            assert!(
                !run(&mut func, &table, &mut hoist_w),
                "already-eliminable loop must NOT be cloned"
            );
            assert!(hoist_w.is_empty());
            assert_eq!(func.blocks.len(), blocks_before);
            assert_eq!(func.values.len(), values_before);
            assert_eq!(func.blocks[exit].params.len(), exit_params_before);
            func.verify(&table).expect("post-rollback verifies");
        }

        // Subcase 2: `lim <= len` is synthesized for `i < lim` + `assert!(i + 1 < len)`, where
        // `i + 1` can exceed `len` when `i == lim - 1 == len - 1`, so `fast_loop` eliminates 0
        // checks -> must roll back cleanly (including LCSSA exit param on `exit`!).
        {
            let mut b = make_builder(vec![REF_SLICE_U8, U32, U32], U32);
            let e = FuncBuilder::ENTRY;
            let s = b.param(REF_SLICE_U8, O);
            let lim = b.param(U32, O);
            let lim2 = b.param(U32, O);
            let len = b.op(
                e,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: s,
                    ty: REF_SLICE_U8,
                },
                U32,
                O,
            );
            let c0 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let c1 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let header = b.block();
            let body = b.block();
            let exit = b.block();
            let i = b.block_param(header, U32, O);
            b.terminate(e, RTerm::Goto(BlockTarget::new(header, vec![c0])));
            let cond = b.op(
                header,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i,
                    r: lim,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.terminate(
                header,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(body),
                },
            );
            // Check uses `i` against `len`, BUT `lim` is compared while an opaque call
            // re-reads `len2` inside the loop, OR `i` is masked by a non-invariant value
            // that still triggers `lim <= len` via `i` check while `len` is re-read across an
            // opaque call.
            let idx_bad = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: i,
                    r: lim2,
                    ty: U32,
                },
                U32,
                O,
            );
            // Re-read `len2` after an opaque call so `fast_loop` cannot prove `idx_bad < len2`,
            // while `i < lim` + `lim <= len` still gets synthesized for `assert!(idx_bad < len)`.
            // To guarantee `synthesize_preconds` fires, use `i` on a check where `i < len` is
            // preceded by an opaque call mutating an unrelated slice? No: `len` is same SSA val,
            // so `i < len` WOULD elide. Instead, use `i_plus_k` with `k = 0` on `header` (`tg.k == 0`)
            // and `idx = i - 1` where `i` starts at 0 (can underflow to `u32::MAX`!).
            let _ = idx_bad;
            let i_sub = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Sub,
                    l: i,
                    r: c1,
                    ty: U32,
                },
                U32,
                O,
            );
            let chk = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i_sub,
                    r: len,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.effect(
                body,
                OpKind::Assert {
                    cond: chk,
                    expected: true,
                    msg: RAssertMessage::BoundsCheck {
                        index: i_sub,
                        length: len,
                    },
                    track_caller: CallerLocation::NotTracked,
                },
                O,
            );
            let next = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: i,
                    r: c1,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next])));
            // External use of `i` in `exit` forces LCSSA planning before cloning.
            b.terminate(exit, RTerm::Return(Some(i)));

            let mut func = b.finish();
            func.verify(&table).expect("pre-hoist verifies");
            let blocks_before = func.blocks.len();
            let values_before = func.values.len();
            let exit_params_before = func.blocks[exit].params.len();
            let mut hoist_w = Vec::new();
            assert!(
                !run(&mut func, &table, &mut hoist_w),
                "no-op clone where `i - 1` can underflow must roll back cleanly"
            );
            assert!(hoist_w.is_empty());
            assert_eq!(func.blocks.len(), blocks_before);
            assert_eq!(func.values.len(), values_before);
            assert_eq!(
                func.blocks[exit].params.len(),
                exit_params_before,
                "rolled-back clone must not leave LCSSA params behind"
            );
            func.verify(&table).expect("post-rollback verifies");
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests tautological precondition filtering across SliceView/Cast/VecLen equalities, partial filtering, and fail-closed intervening call"
    )]
    fn filters_tautological_preconds_without_cloning_and_fails_closed_across_effect_call() {
        use crate::jir::repr::RCallee;
        use crate::jir::semantic::{CallSemantic, StandardOperation};
        use crate::jir::types::{
            AdtKind, HeapAllocator, NominalAbi, PinnedBoundary, StructCandidate, StructMeta,
        };
        use mires_object::jir::interns::StrId;

        const VEC_U8: TypeId = TypeId(20);
        const REF_VEC_U8: TypeId = TypeId(21);
        const PTR_SLICE_U8: TypeId = TypeId(22);
        const UNIT: TypeId = TypeId(23);

        let mut table = make_table();
        let sized = LayoutFacts::unknown(true);
        table.insert(TypeDescriptor {
            id: VEC_U8,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 100,
                },
                args: vec![U8],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: sized,
            js: base_js(VEC_U8),
        });
        let mut rvec_js = base_js(REF_VEC_U8);
        rvec_js.shape = JsShape::Pointer(PointerForm::Thin);
        table.insert(TypeDescriptor {
            id: REF_VEC_U8,
            name: None,
            kind: TypeKind::Reference {
                pointee: VEC_U8,
                mutable: true,
            },
            layout: sized,
            js: rvec_js,
        });
        let mut pslice_js = base_js(PTR_SLICE_U8);
        pslice_js.shape = JsShape::Pointer(PointerForm::FatSlice);
        table.insert(TypeDescriptor {
            id: PTR_SLICE_U8,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: SLICE_U8,
                mutable: false,
            },
            layout: sized,
            js: pslice_js,
        });
        table.insert(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: base_js(UNIT),
        });

        let mk_item = |h: u64| ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: h,
            },
            instantiation: 0,
        };

        // 1. Positive: `lim = PtrMetadata(s)` and `len = PtrMetadata(Cast(s as *const [u8]))`:
        //    tautological `r <= l` must be recognized as identical so ZERO loop cloning happens
        //    and `range` eliminates the bounds check in-place!
        {
            let mut b = make_builder(vec![REF_SLICE_U8], U32);
            let e = FuncBuilder::ENTRY;
            let s = b.param(REF_SLICE_U8, O);
            let lim = b.op(
                e,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: s,
                    ty: REF_SLICE_U8,
                },
                U32,
                O,
            );
            let s_raw = b.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: s,
                    from: REF_SLICE_U8,
                    to: PTR_SLICE_U8,
                },
                PTR_SLICE_U8,
                O,
            );
            let len = b.op(
                e,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: s_raw,
                    ty: PTR_SLICE_U8,
                },
                U32,
                O,
            );
            let c0 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let c1 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let hdr = b.block();
            let body = b.block();
            let exit = b.block();
            let i = b.block_param(hdr, U32, O);
            b.terminate(e, RTerm::Goto(BlockTarget::new(hdr, vec![c0])));
            let cond = b.op(
                hdr,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i,
                    r: lim,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(body),
                },
            );
            let chk = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i,
                    r: len,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.effect(
                body,
                OpKind::Assert {
                    cond: chk,
                    expected: true,
                    msg: RAssertMessage::BoundsCheck {
                        index: i,
                        length: len,
                    },
                    track_caller: CallerLocation::NotTracked,
                },
                O,
            );
            let next = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: i,
                    r: c1,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::new(hdr, vec![next])));
            b.terminate(exit, RTerm::Return(Some(i)));

            let mut func = b.finish();
            func.verify(&table).expect("pre-hoist verifies");
            let blocks_before = func.blocks.len();
            let mut hoist_w = Vec::new();
            assert!(
                !run(&mut func, &table, &mut hoist_w),
                "tautological PtrMetadata(s) <= PtrMetadata(Cast(s)) must NOT clone the loop"
            );
            assert_eq!(func.blocks.len(), blocks_before);
        }

        // 1b. Positive: `lim` vs `len = PtrMetadata(SliceView { ptr, len: lim })`:
        //     tautological `r <= l` must NOT clone the loop, and `range` eliminates the bounds
        //     check in-place with a verified witness!
        {
            const PTR_U8: TypeId = TypeId(24);
            let mut ptr_u8_js = base_js(PTR_U8);
            ptr_u8_js.shape = JsShape::Pointer(PointerForm::Thin);
            table.insert(TypeDescriptor {
                id: PTR_U8,
                name: None,
                kind: TypeKind::RawPointer {
                    pointee: U8,
                    mutable: false,
                },
                layout: sized,
                js: ptr_u8_js,
            });
            let mut b = make_builder(vec![PTR_U8, U32], U32);
            let e = FuncBuilder::ENTRY;
            let p = b.param(PTR_U8, O);
            let lim = b.param(U32, O);
            let sv = b.op(e, OpKind::SliceView { ptr: p, len: lim }, REF_SLICE_U8, O);
            let len = b.op(
                e,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: sv,
                    ty: REF_SLICE_U8,
                },
                U32,
                O,
            );
            let c0 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let c1 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let hdr = b.block();
            let body = b.block();
            let exit = b.block();
            let i = b.block_param(hdr, U32, O);
            b.terminate(e, RTerm::Goto(BlockTarget::new(hdr, vec![c0])));
            let cond = b.op(
                hdr,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i,
                    r: lim,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(body),
                },
            );
            let chk = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i,
                    r: len,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.effect(
                body,
                OpKind::Assert {
                    cond: chk,
                    expected: true,
                    msg: RAssertMessage::BoundsCheck {
                        index: i,
                        length: len,
                    },
                    track_caller: CallerLocation::NotTracked,
                },
                O,
            );
            let next = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: i,
                    r: c1,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::new(hdr, vec![next])));
            b.terminate(exit, RTerm::Return(Some(i)));

            let mut func = b.finish();
            func.verify(&table).expect("pre-hoist verifies");
            let blocks_before = func.blocks.len();
            let mut hoist_w = Vec::new();
            assert!(
                !run(&mut func, &table, &mut hoist_w),
                "tautological lim <= PtrMetadata(SliceView {{ len: lim }}) must NOT clone the loop"
            );
            assert_eq!(func.blocks.len(), blocks_before);
            let mut range_w = witness::WitnessBatch::new();
            let stats = range::run(&mut func, &table, &mut range_w);
            assert_eq!(
                stats.asserts_removed, 1,
                "range eliminates SliceView bounds check in-place"
            );
            range_w
                .check(&func, &table)
                .expect("range witness verifies");
        }

        // 2. Positive & Negative: `lim = VecLen(v)` vs `len = PtrMetadata(NativeVecAsSlice(v))`
        //    (a) With no intervening write -> `AlwaysTrue`, empty preconditions, ZERO loop clone!
        //    (b) With an intervening opaque call between `VecLen` and `NativeVecAsSlice` ->
        //        `Unknown`, MUST synthesize the runtime `lim <= len` precondition!
        //    (c) With `NativeVecAsSlice` BEFORE the opaque call and `PtrMetadata` + `VecLen`
        //        AFTER -> MUST still fail closed (`Unknown`), because the slice snapshot occurred
        //        before the opaque call!
        for mode in [0u8, 1, 2] {
            let mut b = make_builder(vec![REF_VEC_U8], U32);
            let e = FuncBuilder::ENTRY;
            let v = b.param(REF_VEC_U8, O);
            let (lim, len) = if mode == 2 {
                let slice = b.op(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(103),
                            link_name: StrId(0),
                        },
                        args: vec![v],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
                    },
                    REF_SLICE_U8,
                    O,
                );
                let _eff = b.op(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(102),
                            link_name: StrId(0),
                        },
                        args: vec![v],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    UNIT,
                    O,
                );
                let len = b.op(
                    e,
                    OpKind::Unary {
                        op: UnaryOp::PtrMetadata,
                        v: slice,
                        ty: REF_SLICE_U8,
                    },
                    U32,
                    O,
                );
                let lim = b.op(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(101),
                            link_name: StrId(0),
                        },
                        args: vec![v],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::VecLen),
                    },
                    U32,
                    O,
                );
                (lim, len)
            } else {
                let lim = b.op(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(101),
                            link_name: StrId(0),
                        },
                        args: vec![v],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::VecLen),
                    },
                    U32,
                    O,
                );
                if mode == 1 {
                    let _eff = b.op(
                        e,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: mk_item(102),
                                link_name: StrId(0),
                            },
                            args: vec![v],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        UNIT,
                        O,
                    );
                }
                let slice = b.op(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(103),
                            link_name: StrId(0),
                        },
                        args: vec![v],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
                    },
                    REF_SLICE_U8,
                    O,
                );
                let len = b.op(
                    e,
                    OpKind::Unary {
                        op: UnaryOp::PtrMetadata,
                        v: slice,
                        ty: REF_SLICE_U8,
                    },
                    U32,
                    O,
                );
                (lim, len)
            };
            let c0 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let c1 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let hdr = b.block();
            let body = b.block();
            let exit = b.block();
            let i = b.block_param(hdr, U32, O);
            b.terminate(e, RTerm::Goto(BlockTarget::new(hdr, vec![c0])));
            let cond = b.op(
                hdr,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i,
                    r: lim,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(body),
                },
            );
            let chk = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i,
                    r: len,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.effect(
                body,
                OpKind::Assert {
                    cond: chk,
                    expected: true,
                    msg: RAssertMessage::BoundsCheck {
                        index: i,
                        length: len,
                    },
                    track_caller: CallerLocation::NotTracked,
                },
                O,
            );
            let next = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: i,
                    r: c1,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::new(hdr, vec![next])));
            b.terminate(exit, RTerm::Return(Some(i)));

            let mut func = b.finish();
            func.verify(&table).expect("pre-hoist verifies");
            let cfg = Cfg::of(&func);
            let (defs, def_block) = index_defs(&func);
            let loop_blocks: BTreeSet<RBlockId> = [hdr, body].into_iter().collect();
            let cx = LoopContext {
                func: &func,
                table: &table,
                cfg: &cfg,
                header: hdr,
                pred_block: e,
                loop_blocks: &loop_blocks,
                defs: &defs,
                def_block: &def_block,
            };
            let tg = find_trip_guard(&cx, &[c0]);
            let (preconds, _, _) = synthesize_preconds(&cx, tg);
            let lim_le_len = Precond {
                lhs: PrecondOperand::Val(lim),
                op: PrecondOp::Le,
                rhs: PrecondOperand::Val(len),
                int_ty: U32,
                width: IntWidth::W32,
            };
            if mode == 0 {
                assert_eq!(classify_precond(&cx, lim_le_len), PrecondTruth::AlwaysTrue);
                assert!(
                    preconds.is_empty(),
                    "tautological VecLen(v) <= PtrMetadata(NativeVecAsSlice(v)) must synthesize no preconditions"
                );
                let mut hoist_w = Vec::new();
                assert!(
                    !run(&mut func, &table, &mut hoist_w) && hoist_w.is_empty(),
                    "tautological VecLen(v) <= PtrMetadata(NativeVecAsSlice(v)) with no intervening write must NOT clone"
                );
            } else {
                assert_eq!(
                    classify_precond(&cx, lim_le_len),
                    PrecondTruth::Unknown,
                    "intervening opaque call (mode={mode}) MUST fail closed on VecLen vs NativeVecAsSlice"
                );
                assert!(
                    preconds.contains(&lim_le_len),
                    "intervening opaque call (mode={mode}) MUST synthesize runtime lim <= len guard (got {preconds:?})"
                );
            }
        }

        // 2d. Negative: two distinct Vecs `v1, v2` (`lim = VecLen(v1)`, `len = PtrMetadata(NativeVecAsSlice(v2))`)
        //     must NOT be treated as tautological and MUST version with verified witness!
        {
            let mut b = make_builder(vec![REF_VEC_U8, REF_VEC_U8], U32);
            let e = FuncBuilder::ENTRY;
            let v1 = b.param(REF_VEC_U8, O);
            let v2 = b.param(REF_VEC_U8, O);
            let lim = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(101),
                        link_name: StrId(0),
                    },
                    args: vec![v1],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::VecLen),
                },
                U32,
                O,
            );
            let slice = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item(103),
                        link_name: StrId(0),
                    },
                    args: vec![v2],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
                },
                REF_SLICE_U8,
                O,
            );
            let len = b.op(
                e,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: slice,
                    ty: REF_SLICE_U8,
                },
                U32,
                O,
            );
            let c0 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let c1 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let hdr = b.block();
            let body = b.block();
            let exit = b.block();
            let i = b.block_param(hdr, U32, O);
            b.terminate(e, RTerm::Goto(BlockTarget::new(hdr, vec![c0])));
            let cond = b.op(
                hdr,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i,
                    r: lim,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(body),
                },
            );
            let chk = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i,
                    r: len,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.effect(
                body,
                OpKind::Assert {
                    cond: chk,
                    expected: true,
                    msg: RAssertMessage::BoundsCheck {
                        index: i,
                        length: len,
                    },
                    track_caller: CallerLocation::NotTracked,
                },
                O,
            );
            let next = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: i,
                    r: c1,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::new(hdr, vec![next])));
            b.terminate(exit, RTerm::Return(Some(i)));

            let mut func = b.finish();
            func.verify(&table).expect("pre-hoist verifies");
            let mut hoist_w = Vec::new();
            assert!(
                run(&mut func, &table, &mut hoist_w),
                "distinct Vec lengths MUST still version with runtime lim <= len guard"
            );
            witness::check_anchored(&hoist_w, &func, &table)
                .expect("LoopVersioned witness verifies");
        }

        // 3. Positive: partial tautology (`iv_init == lim` is tautological `lim <= lim`, while
        //    `lim <= len` is a real precondition) -> versions with ONLY the real guards, NEVER
        //    emitting a tautological `lim <= lim` guard block!
        {
            let mut b = make_builder(vec![REF_SLICE_U8, U32], U32);
            let e = FuncBuilder::ENTRY;
            let s = b.param(REF_SLICE_U8, O);
            let lim = b.param(U32, O);
            let len = b.op(
                e,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: s,
                    ty: REF_SLICE_U8,
                },
                U32,
                O,
            );
            let c1 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let hdr = b.block();
            let body = b.block();
            let exit = b.block();
            let i = b.block_param(hdr, U32, O);
            // `iv_init = lim` so `iv_init <= lim` is literally `lim <= lim` (tautological!).
            b.terminate(e, RTerm::Goto(BlockTarget::new(hdr, vec![lim])));
            let cond = b.op(
                hdr,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i,
                    r: lim,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(0, exit)],
                    default: BlockTarget::bare(body),
                },
            );
            let chk = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Lt,
                    l: i,
                    r: len,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.effect(
                body,
                OpKind::Assert {
                    cond: chk,
                    expected: true,
                    msg: RAssertMessage::BoundsCheck {
                        index: i,
                        length: len,
                    },
                    track_caller: CallerLocation::NotTracked,
                },
                O,
            );
            let next = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: i,
                    r: c1,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(body, RTerm::Goto(BlockTarget::new(hdr, vec![next])));
            b.terminate(exit, RTerm::Return(Some(i)));

            let mut func = b.finish();
            func.verify(&table).expect("pre-hoist verifies");
            let mut hoist_w = Vec::new();
            assert!(run(&mut func, &table, &mut hoist_w));
            witness::check_anchored(&hoist_w, &func, &table)
                .expect("LoopVersioned witness verifies");
            let [AnchoredWitness::LoopVersioned { guard_blocks, .. }] = hoist_w.as_slice() else {
                panic!("expected one LoopVersioned witness");
            };
            for &gb in guard_blocks {
                for op in &func.blocks[gb].plain_ops {
                    if let OpKind::Binary {
                        op: BinaryOp::Le,
                        l,
                        r,
                        ..
                    } = op.kind
                    {
                        assert_ne!(l, r, "must never emit tautological `x <= x` guard block");
                    }
                }
            }
        }
    }

    fn build_vtable_eq_unswitch_test_func() -> (TypeTable, Interns, Func) {
        let mut table = make_table();
        let mut interns = Interns::new();
        let vt_sym = interns.intern_str("vt_hot");
        let direct_sym = interns.intern_str("direct_hot");

        const DYN_TRAIT: TypeId = TypeId(70);
        const REF_DYN_TRAIT: TypeId = TypeId(71);
        let sized = LayoutFacts::unknown(true);

        table.insert(TypeDescriptor {
            id: DYN_TRAIT,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    DefinitionId {
                        crate_id: 7,
                        local_hash: 70,
                    },
                )),
                auto: Vec::new(),
            },
            layout: LayoutFacts::default(),
            js: base_js(DYN_TRAIT),
        });
        let mut ref_dyn_js = base_js(REF_DYN_TRAIT);
        ref_dyn_js.shape = JsShape::Pointer(PointerForm::FatDyn);
        table.insert(TypeDescriptor {
            id: REF_DYN_TRAIT,
            name: None,
            kind: TypeKind::Reference {
                pointee: DYN_TRAIT,
                mutable: false,
            },
            layout: sized,
            js: ref_dyn_js,
        });
        interns.types = table.clone();

        // Loop with a pre-hoisted loop-invariant `OpKind::VtableEq` selecting between a
        // devirtualized direct call (`case 1`) and a `RCallee::Virtual` fallback (`default`).
        let mut b = make_builder(vec![REF_DYN_TRAIT, U32], U32);
        let entry = FuncBuilder::ENTRY;
        let fat = b.param(REF_DYN_TRAIT, O);
        let n = b.param(U32, O);
        let vt_eq = b.op(
            entry,
            OpKind::VtableEq {
                fat,
                vtable: vt_sym,
            },
            BOOL,
            O,
        );
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let one = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );

        let header = b.block();
        let body = b.block();
        let hot_arm = b.block();
        let fallback_arm = b.block();
        let latch = b.block();
        let exit = b.block();
        let i = b.block_param(header, U32, O);
        let acc = b.block_param(header, U32, O);
        let val_param = b.block_param(latch, U32, O);

        b.terminate(
            entry,
            RTerm::Goto(BlockTarget::new(header, vec![zero, zero])),
        );
        let cond = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: n,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(body),
            },
        );
        b.terminate(
            body,
            RTerm::Switch {
                scrut: vt_eq,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, hot_arm)],
                default: BlockTarget::bare(fallback_arm),
            },
        );

        let res_hot = b.op(
            hot_arm,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 7,
                            local_hash: 71,
                        },
                        instantiation: 0,
                    },
                    link_name: direct_sym,
                },
                args: vec![fat],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            O,
        );
        b.terminate(hot_arm, RTerm::Goto(BlockTarget::new(latch, vec![res_hot])));

        let res_virt = b.op(
            fallback_arm,
            OpKind::Call {
                callee: RCallee::Virtual {
                    slot: 3,
                    receiver: DYN_TRAIT,
                },
                args: vec![fat],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            O,
        );
        b.terminate(
            fallback_arm,
            RTerm::Goto(BlockTarget::new(latch, vec![res_virt])),
        );

        let next_acc = b.op(
            latch,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: acc,
                r: val_param,
                ty: U32,
            },
            U32,
            O,
        );
        let next_i = b.op(
            latch,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(
            latch,
            RTerm::Goto(BlockTarget::new(header, vec![next_i, next_acc])),
        );
        b.terminate(exit, RTerm::Return(Some(acc)));

        (table, interns, b.finish())
    }

    #[test]
    fn bce_hoist_unswitches_loop_invariant_vtable_eq_with_valid_witness() {
        use crate::opt::{dce, gvn};

        let (table, interns, mut func) = build_vtable_eq_unswitch_test_func();
        func.verify(&table).expect("pre-unswitch verifies");

        // 1. Version the loop with `bce_hoist` and check the `LoopVersioned` witness.
        let mut hoist_w = Vec::new();
        assert!(
            run(&mut func, &table, &mut hoist_w),
            "loop-invariant VtableEq switch must trigger loop unswitching"
        );
        func.verify(&table).expect("post-unswitch verifies");
        assert_eq!(hoist_w.len(), 1);
        let hoist_batch = witness::WitnessBatch {
            closed: Vec::new(),
            anchored: hoist_w,
        };
        hoist_batch
            .check_with_interns(&func, &table, Some(&interns), None)
            .expect("LoopVersioned witness verifies under strict checking");

        // Corrupted witness must be rejected.
        let mut bad_batch = hoist_batch;
        if let AnchoredWitness::LoopVersioned { fast_header, .. } = &mut bad_batch.anchored[0] {
            *fast_header = RBlockId(u32::MAX);
        }
        assert!(bad_batch
            .check_with_interns(&func, &table, Some(&interns), None)
            .is_err());

        // Re-running `bce_hoist` must NOT re-unswitch loops already dominated by `Switch(vt_eq)`.
        let mut second_w = Vec::new();
        assert!(
            !run(&mut func, &table, &mut second_w),
            "already-guarded fast/slow loops must not be re-versioned"
        );

        // 2. Dominated-guard folding (GVN) + DCE eliminates the `RCallee::Virtual` fallback in the
        //    fast loop while keeping it in the slow loop, with all witnesses verified.
        let mut gvn_w = Vec::new();
        assert!(
            gvn::run_with_interns_and_effects(&mut func, &table, Some(&interns), None, &mut gvn_w,),
            "GVN must fold dominated inner Switch(VtableEq) arms"
        );
        let gvn_batch = witness::WitnessBatch {
            closed: gvn_w,
            anchored: Vec::new(),
        };
        gvn_batch
            .check_with_interns(&func, &table, Some(&interns), None)
            .expect("GVN BranchFold witnesses verify");

        let mut dce_w = Vec::new();
        assert!(
            dce::run_with(&mut func, &table, &dce::Options::default(), &mut dce_w),
            "DCE must sweep unreachable virtual fallback arm"
        );
        func.verify(&table).expect("post-GVN+DCE verifies");
        let dce_batch = witness::WitnessBatch {
            closed: dce_w,
            anchored: Vec::new(),
        };
        dce_batch
            .check_with_interns(&func, &table, Some(&interns), None)
            .expect("DCE witnesses verify");

        // Locate the surviving pre-loop `Switch(VtableEq)` guard and verify the fast path
        // (`default` arm, `vt_eq == 1`) contains the direct call and ZERO virtual calls.
        let mut vtable_switches = Vec::new();
        let mut direct_calls = 0usize;
        let mut virtual_calls = 0usize;
        for (bb, block) in func.blocks.iter_enumerated() {
            for op in block.all_ops() {
                if let OpKind::Call { callee, .. } = &op.kind {
                    match callee {
                        RCallee::Direct { .. } => direct_calls += 1,
                        RCallee::Virtual { .. } => virtual_calls += 1,
                        _ => {}
                    }
                }
            }
            if let RTerm::Switch { scrut, default, .. } = &block.term {
                let is_vt = func.blocks.iter().any(|blk| {
                    blk.plain_ops.iter().any(|op| {
                        op.result == Some(*scrut) && matches!(op.kind, OpKind::VtableEq { .. })
                    })
                });
                if is_vt {
                    vtable_switches.push((bb, default.block));
                }
            }
        }
        assert_eq!(
            vtable_switches.len(),
            1,
            "only the single pre-loop VtableEq guard switch must remain"
        );
        assert_eq!(direct_calls, 1, "fast loop retains direct call");
        assert_eq!(virtual_calls, 1, "slow loop retains virtual fallback call");

        let fast_root = vtable_switches[0].1;
        let mut visited: BTreeSet<RBlockId> = BTreeSet::from([fast_root]);
        let mut work: Vec<RBlockId> = vec![fast_root];
        let mut fast_direct = 0usize;
        let mut fast_virtual = 0usize;
        while let Some(cur) = work.pop() {
            for op in func.blocks[cur].all_ops() {
                if let OpKind::Call { callee, .. } = &op.kind {
                    match callee {
                        RCallee::Direct { .. } => fast_direct += 1,
                        RCallee::Virtual { .. } => fast_virtual += 1,
                        _ => {}
                    }
                }
            }
            func.blocks[cur].term.for_each_succ(|s| {
                if visited.insert(s) {
                    work.push(s);
                }
            });
        }
        assert_eq!(fast_direct, 1, "fast loop must execute direct call");
        assert_eq!(
            fast_virtual, 0,
            "fast loop must have ZERO RCallee::Virtual calls"
        );
    }
}
