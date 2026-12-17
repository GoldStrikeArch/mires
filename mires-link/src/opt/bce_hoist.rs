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
//! Because `if (pure_cond) L_clone else L_orig` is a tautological equivalence, [`Witness::LoopVersioned`]
//! verifies guard purity and exact structural isomorphism in its own witness epoch before `range`
//! specializes `fast_loop` using normal `Witness::BoundsRemoved` proofs.

use std::collections::{BTreeMap, BTreeSet};

use mires_object::index_vec::IndexVec;

use crate::analysis::graph::natural_loops;
use crate::jir::origin::OriginId;
use crate::jir::repr::{
    BlockTarget, Carrier, Func, Op, OpKind, RAssertMessage, RBlock, RBlockId, RTerm, SwitchCase,
    ValueDef, ValueId,
};
use crate::jir::semantic::{BinaryOp, ConstTree, TypeId, UnaryOp};
use crate::jir::TypeTable;

use super::cfg::{mask, Cfg};
use super::dynamic_witness::find_bool_ty;
use super::witness::Witness;

const MAX_LOOP_BLOCKS: usize = 160;
const MAX_LOOP_OPS: usize = 650;
const MAX_PRECONDS_PER_LOOP: usize = 8;
const MAX_VERSIONED_LOOPS_PER_FUNC: usize = 4;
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
    bytes: u8,
}

#[derive(Clone, Copy, Debug)]
struct TripGuard {
    iv: ValueId,
    iv_init: ValueId,
    k: u128,
    cmp_op: BinaryOp,
    lim: ValueId,
    int_ty: TypeId,
    bits: u32,
}

/// Runs witness-verified loop versioning over eligible natural loops in `func`.
/// Returns `true` iff at least one loop was versioned.
pub fn run(func: &mut Func, table: &TypeTable, witnesses: &mut Vec<Witness>) -> bool {
    if func.blocks.len() <= 1 {
        return false;
    }
    let Some(bool_ty) = find_bool_ty(table) else {
        return false;
    };
    let has_bounds_assert = func.blocks.iter().any(|b| {
        b.all_ops().any(|op| {
            matches!(
                op.kind,
                OpKind::Assert {
                    expected: true,
                    msg: RAssertMessage::BoundsCheck { .. },
                    ..
                }
            )
        })
    });
    if !has_bounds_assert {
        return false;
    }

    let cfg = Cfg::of(func);
    let loop_info = natural_loops(func.blocks.len(), &cfg.doms);
    if loop_info.loops.is_empty() {
        return false;
    }

    // Order outermost-first so versioning an outer loop covers its inner loops without duplicating
    // inner loops twice.
    let mut loops: Vec<(RBlockId, BTreeSet<RBlockId>)> = loop_info
        .loops
        .into_iter()
        .map(|(header, blocks)| (header, blocks.into_iter().collect()))
        .collect();
    loops.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));

    let mut versioned_blocks: BTreeSet<RBlockId> = BTreeSet::new();
    let mut versioned_count = 0usize;

    for (header, loop_blocks) in loops {
        if versioned_count >= MAX_VERSIONED_LOOPS_PER_FUNC {
            break;
        }
        if versioned_blocks.contains(&header)
            || loop_blocks.len() > MAX_LOOP_BLOCKS
            || loop_blocks.iter().any(|b| versioned_blocks.contains(b))
        {
            continue;
        }
        let total_ops: usize = loop_blocks
            .iter()
            .map(|&b| {
                func.blocks[b].plain_ops.len()
                    + usize::from(func.blocks[b].term.invoke_op().is_some())
            })
            .sum();
        if total_ops > MAX_LOOP_OPS {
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

fn version_one_loop(
    func: &mut Func,
    table: &TypeTable,
    cfg: &Cfg,
    bool_ty: TypeId,
    header: RBlockId,
    loop_blocks: &BTreeSet<RBlockId>,
    witnesses: &mut Vec<Witness>,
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
    let is_invariant = |v: ValueId| -> bool {
        let db = def_block[v];
        !loop_blocks.contains(&db) && cfg.doms.dominates(db, pred_block)
    };

    // Check LCSSA closure feasibility for any loop-defined value used outside `loop_blocks`.
    let Some(lcssa_plan) = plan_lcssa_exits(func, cfg, loop_blocks, &def_block) else {
        return false;
    };

    // Synthesize loop-invariant preconditions.
    let trip_guard = find_trip_guard(
        func,
        table,
        cfg,
        header,
        loop_blocks,
        &defs,
        &init_args,
        &is_invariant,
    );
    let (preconds, guard_origin) = synthesize_preconds(
        func,
        table,
        cfg,
        header,
        loop_blocks,
        &defs,
        &def_block,
        trip_guard,
        &is_invariant,
    );
    if preconds.is_empty() || preconds.len() > MAX_PRECONDS_PER_LOOP {
        return false;
    }

    // Step 1: Apply LCSSA exit block params on external exit blocks before cloning so both the
    // original slow loop and the cloned fast loop pass matching exit arguments.
    apply_lcssa_plan(func, loop_blocks, &lcssa_plan);

    // Step 2: Allocate cloned blocks and cloned SSA values for `fast_loop`.
    let ordered_loop_blocks: Vec<RBlockId> = loop_blocks.iter().copied().collect();
    let mut slow_to_fast_blk: BTreeMap<RBlockId, RBlockId> = BTreeMap::new();
    let mut block_pairs: Vec<(RBlockId, RBlockId)> = Vec::with_capacity(ordered_loop_blocks.len());
    for &slow_b in &ordered_loop_blocks {
        let fast_b = RBlockId(func.blocks.len() as u32);
        func.blocks.push(RBlock {
            params: Vec::new(),
            plain_ops: Vec::new(),
            term: RTerm::Unreachable,
        });
        slow_to_fast_blk.insert(slow_b, fast_b);
        block_pairs.push((fast_b, slow_b));
    }

    let mut slow_to_fast_val: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    for &slow_b in &ordered_loop_blocks {
        let params = func.blocks[slow_b].params.clone();
        for pv in params {
            let def = func.values[pv];
            let nv = func.values.push(def);
            slow_to_fast_val.insert(pv, nv);
        }
        let op_results: Vec<ValueId> = func.blocks[slow_b]
            .all_ops()
            .filter_map(|op| op.result)
            .collect();
        for rv in op_results {
            let def = func.values[rv];
            let nv = func.values.push(def);
            slow_to_fast_val.insert(rv, nv);
        }
    }

    // Populate each cloned fast block with remapped params, ops, and terminators.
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
        let mut cloned = func.blocks[slow_b].clone();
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
        func.blocks[fast_b] = cloned;
    }

    let fast_header = slow_to_fast_blk[&header];

    // Step 3: Allocate dedicated 1-predecessor `fast_entry` and `slow_entry` trampolines plus the
    // short-circuiting pure guard chain. Giving `fast_entry` a sole predecessor (`guard_{k-1}`)
    // lets `range/facts.rs` extract the final guard's `Site::Edge` fact and expose all `k` facts
    // in `term_facts(fast_entry)` on the loop entry edge.
    let fast_entry = RBlockId(func.blocks.len() as u32);
    func.blocks.push(RBlock {
        params: Vec::new(),
        plain_ops: Vec::new(),
        term: RTerm::Goto(BlockTarget::new(fast_header, init_args.clone())),
    });

    let slow_entry = RBlockId(func.blocks.len() as u32);
    func.blocks.push(RBlock {
        params: Vec::new(),
        plain_ops: Vec::new(),
        term: RTerm::Goto(BlockTarget::new(header, init_args)),
    });

    let mut guard_blocks: Vec<RBlockId> = Vec::with_capacity(preconds.len());
    for _ in 0..preconds.len() {
        let gb = RBlockId(func.blocks.len() as u32);
        func.blocks.push(RBlock {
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
                let cv = func.values.push(ValueDef {
                    ty: pc.int_ty,
                    origin: guard_origin,
                    carrier: Carrier::Baseline,
                });
                ops.push(Op {
                    result: Some(cv),
                    kind: OpKind::Const(ConstTree::Scalar {
                        bits,
                        bytes: pc.bytes,
                    }),
                    origin: guard_origin,
                });
                cv
            }
        };
        let rhs_v = match pc.rhs {
            PrecondOperand::Val(v) => v,
            PrecondOperand::Const(bits) => {
                let cv = func.values.push(ValueDef {
                    ty: pc.int_ty,
                    origin: guard_origin,
                    carrier: Carrier::Baseline,
                });
                ops.push(Op {
                    result: Some(cv),
                    kind: OpKind::Const(ConstTree::Scalar {
                        bits,
                        bytes: pc.bytes,
                    }),
                    origin: guard_origin,
                });
                cv
            }
        };
        let cond_v = func.values.push(ValueDef {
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
        func.blocks[gb] = RBlock {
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

    // Step 4: Redirect the sole outside preheader edge to `guard_blocks[0]`.
    let guard_entry = guard_blocks[0];
    match preheader_edge {
        PreheaderEdge::Goto(pred) => {
            if let RTerm::Goto(target) = &mut func.blocks[pred].term {
                target.block = guard_entry;
                target.args.clear();
            }
        }
        PreheaderEdge::SwitchCase { pred, case_idx } => {
            if let RTerm::Switch { cases, .. } = &mut func.blocks[pred].term {
                cases[case_idx].target.block = guard_entry;
                cases[case_idx].target.args.clear();
            }
        }
        PreheaderEdge::SwitchDefault(pred) => {
            if let RTerm::Switch { default, .. } = &mut func.blocks[pred].term {
                default.block = guard_entry;
                default.args.clear();
            }
        }
    }

    witnesses.push(Witness::LoopVersioned {
        guard_blocks,
        fast_entry,
        fast_header,
        slow_entry,
        slow_header: header,
        block_pairs,
    });
    true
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
        Some(OpKind::Const(ConstTree::Scalar { bits, bytes })) => Some(mask(*bits, *bytes)),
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

#[expect(
    clippy::too_many_arguments,
    reason = "inspects loop header switch guard against header params and invariant limit"
)]
fn find_trip_guard(
    func: &Func,
    table: &TypeTable,
    cfg: &Cfg,
    header: RBlockId,
    loop_blocks: &BTreeSet<RBlockId>,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    init_args: &[ValueId],
    is_invariant: &impl Fn(ValueId) -> bool,
) -> Option<TripGuard> {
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
    if !is_invariant(lim) {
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
            if let OpKind::Binary {
                op: BinaryOp::Sub | BinaryOp::SubUnchecked,
                l,
                r,
                ty,
            } = &op.kind
            {
                if *ty == tg.int_ty
                    && same_invariant_len(func, defs, *l, tg.lim)
                    && peel_copy(func, defs, *r) == tg.iv
                {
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
    match def_kind(func, defs, p) {
        Some(OpKind::Binary {
            op: BinaryOp::Add | BinaryOp::AddUnchecked,
            l,
            r,
            ty,
        }) if *ty == tg.int_ty => {
            let (lp, rp) = (peel_copy(func, defs, *l), peel_copy(func, defs, *r));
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
            false
        }
        Some(OpKind::Binary {
            op: BinaryOp::Sub | BinaryOp::SubUnchecked,
            l,
            ty,
            ..
        }) if *ty == tg.int_ty => {
            idx_matches_trip_iv(func, defs, *l, tg, has_lim_minus_iv, depth + 1)
        }
        _ => false,
    }
}

fn peel_sub_base(
    func: &Func,
    defs: &OpDefMap,
    v: ValueId,
    base: ValueId,
    int_ty: TypeId,
) -> Option<ValueId> {
    let vp = peel_copy(func, defs, v);
    let OpKind::Binary {
        op: BinaryOp::Sub | BinaryOp::SubUnchecked,
        l,
        r,
        ty,
    } = def_kind(func, defs, vp)?
    else {
        return None;
    };
    if *ty == int_ty && peel_copy(func, defs, *r) == base {
        Some(peel_copy(func, defs, *l))
    } else {
        None
    }
}

/// Checks whether `lim` equals `hi - base` (directly or as a 2-predecessor acyclic merge such as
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
    let lim = tg.lim;
    let int_ty = tg.int_ty;
    if let Some(hi) = peel_sub_base(func, defs, lim, base, int_ty) {
        if is_invariant(hi) {
            return Some(hi);
        }
    }
    let mb = def_block[lim];
    if !cfg.doms.dominates(mb, header) || cfg.preds[mb].len() != 2 {
        return None;
    }
    let pos = func.blocks[mb].params.iter().position(|&p| p == lim)?;
    for &pred in &cfg.preds[mb] {
        let check_target = |target: &BlockTarget| {
            if target.block == mb {
                if let Some(&arg) = target.args.get(pos) {
                    if let Some(hi) = peel_sub_base(func, defs, arg, base, int_ty) {
                        if is_invariant(hi) {
                            return Some(hi);
                        }
                    }
                }
            }
            None
        };
        match &func.blocks[pred].term {
            RTerm::Goto(t) => {
                if let Some(hi) = check_target(t) {
                    return Some(hi);
                }
            }
            RTerm::Switch { cases, default, .. } => {
                for c in cases {
                    if let Some(hi) = check_target(&c.target) {
                        return Some(hi);
                    }
                }
                if let Some(hi) = check_target(default) {
                    return Some(hi);
                }
            }
            _ => {}
        }
    }
    None
}

#[expect(
    clippy::too_many_arguments,
    reason = "synthesizes loop-invariant bitmask, trip-limit, and sum-cancel preconditions"
)]
fn synthesize_preconds(
    func: &Func,
    table: &TypeTable,
    cfg: &Cfg,
    header: RBlockId,
    loop_blocks: &BTreeSet<RBlockId>,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    def_block: &IndexVec<ValueId, RBlockId>,
    trip_guard: Option<TripGuard>,
    is_invariant: &impl Fn(ValueId) -> bool,
) -> (Vec<Precond>, OriginId) {
    let mut preconds: Vec<Precond> = Vec::new();
    let mut seen: BTreeSet<Precond> = BTreeSet::new();
    let mut push = |p: Precond| {
        if seen.insert(p) {
            preconds.push(p);
        }
    };
    let mut first_origin = OriginId(0);
    let mut saw_origin = false;
    let has_lim_minus_iv =
        trip_guard.is_some_and(|tg| loop_has_lim_minus_iv(func, defs, loop_blocks, tg));
    let mut trip_triggered = false;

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
            let bytes = (bits / 8) as u8;
            let len_p = peel_copy(func, defs, len);
            if !is_invariant(len_p) || const_u128(func, defs, len_p).is_some() {
                continue;
            }
            let max = if bits == 128 {
                u128::MAX
            } else {
                (1u128 << bits) - 1
            };

            // Family 1: Bitmask bound `(x & m) < len` -> `m < len`.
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
                                push(Precond {
                                    lhs: PrecondOperand::Const(m),
                                    op: PrecondOp::Lt,
                                    rhs: PrecondOperand::Val(len_p),
                                    int_ty,
                                    bytes,
                                });
                            }
                        } else if !is_len_minus_one(func, defs, mask_v, len_p) {
                            push(Precond {
                                lhs: PrecondOperand::Val(mask_v),
                                op: PrecondOp::Lt,
                                rhs: PrecondOperand::Val(len_p),
                                int_ty,
                                bytes,
                            });
                        }
                    }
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
                    if idx_matches_trip_iv(func, defs, idx, tg, has_lim_minus_iv, 0) {
                        if !same_invariant_len(func, defs, tg.lim, len_p) {
                            push(Precond {
                                lhs: PrecondOperand::Val(tg.lim),
                                op: needed_op,
                                rhs: PrecondOperand::Val(len_p),
                                int_ty,
                                bytes,
                            });
                            trip_triggered = true;
                        } else if tg.k > 0 || tg.cmp_op == BinaryOp::Le {
                            trip_triggered = true;
                        }
                    } else if let Some(OpKind::Binary {
                        op: BinaryOp::Add | BinaryOp::AddUnchecked,
                        l: al,
                        r: ar,
                        ty: aty,
                    }) = def_kind(func, defs, idx_p)
                    {
                        // Family 2b: Affine `base + iv < len` where `lim <= hi - base`
                        // (e.g. `lim = min(hi - base, C)`). Hoists `base <= hi`, `hi <= len`,
                        // and 32-bit Smi headroom `hi <= i32::MAX - headroom` so `range` proves
                        // `SumCancel` (`base + iv < hi <= len`) and non-wrapping Smi arithmetic.
                        if *aty == int_ty && tg.k == 0 {
                            let (alp, arp) =
                                (peel_copy(func, defs, *al), peel_copy(func, defs, *ar));
                            let base_opt = if alp == tg.iv && is_invariant(arp) {
                                Some(arp)
                            } else if arp == tg.iv && is_invariant(alp) {
                                Some(alp)
                            } else {
                                None
                            };
                            if let Some(base_v) = base_opt {
                                if let Some(hi_v) = find_sum_cancel_hi(
                                    func,
                                    cfg,
                                    header,
                                    (defs, def_block),
                                    tg,
                                    base_v,
                                    is_invariant,
                                ) {
                                    push(Precond {
                                        lhs: PrecondOperand::Val(base_v),
                                        op: PrecondOp::Le,
                                        rhs: PrecondOperand::Val(hi_v),
                                        int_ty,
                                        bytes,
                                    });
                                    if !same_invariant_len(func, defs, hi_v, len_p) {
                                        push(Precond {
                                            lhs: PrecondOperand::Val(hi_v),
                                            op: needed_op,
                                            rhs: PrecondOperand::Val(len_p),
                                            int_ty,
                                            bytes,
                                        });
                                    }
                                    if tg.bits == 32 {
                                        let max_hi =
                                            (i32::MAX as u128).saturating_sub(SAFE_I31_HEADROOM);
                                        if !const_u128(func, defs, hi_v)
                                            .is_some_and(|c| c <= max_hi)
                                        {
                                            push(Precond {
                                                lhs: PrecondOperand::Val(hi_v),
                                                op: PrecondOp::Le,
                                                rhs: PrecondOperand::Const(max_hi),
                                                int_ty,
                                                bytes,
                                            });
                                        }
                                    }
                                    trip_triggered = true;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if trip_triggered {
        if let Some(tg) = trip_guard {
            let bytes = (tg.bits / 8) as u8;
            if const_u128(func, defs, tg.iv_init) != Some(0) {
                push(Precond {
                    lhs: PrecondOperand::Val(tg.iv_init),
                    op: PrecondOp::Le,
                    rhs: PrecondOperand::Val(tg.lim),
                    int_ty: tg.int_ty,
                    bytes,
                });
            }
            if tg.bits == 32 {
                let max_lim = (i32::MAX as u128).saturating_sub(SAFE_I31_HEADROOM.max(tg.k));
                if !const_u128(func, defs, tg.lim).is_some_and(|c| c <= max_lim) {
                    push(Precond {
                        lhs: PrecondOperand::Val(tg.lim),
                        op: PrecondOp::Le,
                        rhs: PrecondOperand::Const(max_lim),
                        int_ty: tg.int_ty,
                        bytes,
                    });
                }
            }
        }
    }

    (preconds, first_origin)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::interns::Interns;
    use crate::jir::origin::CallerLocation;
    use crate::jir::repr::FuncBuilder;
    use crate::jir::semantic::{AbiSignature, DefinitionId, InlineHint, ItemId, Signature};
    use crate::jir::types::{
        IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm, TypeDescriptor, TypeKind,
    };
    use crate::opt::{range, witness};

    const O: OriginId = OriginId(0);
    const U32: TypeId = TypeId(1);
    const BOOL: TypeId = TypeId(2);
    const U8: TypeId = TypeId(3);
    const SLICE_U8: TypeId = TypeId(4);
    const REF_SLICE_U8: TypeId = TypeId(5);

    fn base_js(id: TypeId) -> JsFacts {
        JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        }
    }

    fn make_table() -> TypeTable {
        let mut t = TypeTable::new();
        let sized = LayoutFacts::unknown(true);
        let mut u32_js = base_js(U32);
        u32_js.int = Some(IntFacts {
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
        u8_js.int = Some(IntFacts {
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
        ref_js.pointer_form = Some(PointerForm::FatSlice);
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
            OpKind::Const(ConstTree::Scalar { bits: 2, bytes: 4 }),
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
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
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
        witness::check_all(&hoist_witnesses, &func, &table)
            .expect("LoopVersioned witness verifies");

        // Corrupted LoopVersioned witness must be rejected!
        let mut bad = hoist_witnesses.clone();
        if let Witness::LoopVersioned { fast_header, .. } = &mut bad[0] {
            *fast_header = RBlockId(u32::MAX);
        }
        assert!(witness::check_all(&bad, &func, &table).is_err());

        // Now run `range`: all 3 bounds checks inside the fast clone must be eliminated with valid
        // witnesses, while the 3 slow-loop checks remain intact!
        let mut range_witnesses = Vec::new();
        let stats = range::run(&mut func, &table, &mut range_witnesses);
        func.verify(&table).expect("post-range verifies");
        assert_eq!(
            stats.asserts_removed, 3,
            "all 3 fast-loop bounds checks must be eliminated (got {stats:?})"
        );
        witness::check_all(&range_witnesses, &func, &table)
            .expect("all fast-loop BoundsRemoved witnesses verify");

        // Verify Smi analysis proves `i_plus_2` and `i_plus_1` inside the fast clone lie in [0, i32::MAX]!
        let smi = range::nonneg_i31_u32_values(&func, &table, &interns, None);
        let Witness::LoopVersioned { fast_header, .. } = &hoist_witnesses[0] else {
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
}
