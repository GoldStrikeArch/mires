//! Native-map `SlotReadRef` folding pass.
//!
//! Rewrites `Deref(SlotReadRef)` -> `SlotReadVal` (for non-cloning values),
//! `StoreThrough(SlotReadRef, v)` -> `SlotWriteVal` (for in-place writable mutable slots), and
//! `StoreThrough(SlotReadRef, v)` -> `Insert { map, key, val }` (for unboxed Tier-2 `JsMap`
//! mutable slots) when no potentially rehashing map op, key-memory mutation, or opaque call
//! intervenes between `Probe`/`SlotReadRef` and its use.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use mires_jir_ssa::repr::{
    BlockTarget, Decision, Func, FuncMut, FuncStage, NativeMapAction, NativeMapKey, NativeMapMeta,
    NativeMapOp, OpKind, Proj, RBlockId, RTerm, Root, ValueId, VerifiedFunc,
};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::DropGlue;
use mires_object::jir::verify::VerifyError;

use crate::jir::TypeTable;

/// Maximum number of fixpoint propagation rounds across copy/reborrow/Option-unpack chains.
const MAX_CHAIN_HOPS: usize = 16;
/// Maximum number of CFG blocks explored by reverse-BFS barrier checks per fold site.
const MAX_BFS_BLOCKS: usize = 32;

/// Guard describing a `Some(slot_ref)` / `None` phi merge at `merge_bb` whose `Switch(Discriminant)`
/// routes `some_variant` exclusively into `bb_some`.
#[derive(Clone, Debug, Eq, PartialEq)]
struct OptionGuard {
    merge_bb: RBlockId,
    bb_some: RBlockId,
    /// Predecessors of `merge_bb` that pass `WrappedSlotRef` (every other predecessor passes a
    /// fieldless `None` variant with discriminant `!= some_variant`).
    some_preds: Vec<RBlockId>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct SlotRefInfo {
    meta: NativeMapMeta,
    map: ValueId,
    slot: ValueId,
    mutable: bool,
    def_bb: RBlockId,
    def_idx: usize,
    guard: Option<OptionGuard>,
}

#[derive(Clone)]
struct ProbeInfo {
    map: ValueId,
    key: NativeMapKey,
    def_bb: RBlockId,
    def_idx: usize,
}

/// SSA facts tracked per `ValueId`. `SlotReadRef` (a reference to a slot value), `Option`-wrapped
/// `SlotReadRef` values, and `Probe` (an opaque `Carrier::NativeMap` slot token) are disjoint by
/// op kind and SSA definition.
#[derive(Clone)]
enum ValueFact {
    Unknown,
    SlotRef(SlotRefInfo),
    /// `Aggregate { variant: Some(variant), fields: [slot_ref] }` (e.g. `Option::Some(slot_ref)`).
    WrappedSlotRef {
        variant: u32,
        info: SlotRefInfo,
    },
    /// Reference to the `slot_ref` field inside a `WrappedSlotRef` (e.g. `BorrowView([Downcast, Field(0)])`),
    /// whose `Deref` yields `SlotRef(info)`.
    DoubleSlotRef(SlotRefInfo),
    /// Fieldless enum variant (`Aggregate { variant: Some(v), fields: [] }`, e.g. `Option::None`).
    FieldlessVariant(u32),
    /// Block parameter at `merge_bb` combining `WrappedSlotRef(some_variant, info)` edges with
    /// fieldless `!= some_variant` edges, switched on by `Discriminant` into `bb_some`.
    OptionMerge {
        some_variant: u32,
        info: SlotRefInfo,
        guard: OptionGuard,
    },
    Probe(ProbeInfo),
}

/// Incoming edge multiplicity for a basic block.
///
/// Block `0` starts as `Entry` so any CFG backedge to block `0` transitions to `Multiple`
/// rather than treating block `0` as single-predecessor. Likewise, two edges from the *same*
/// predecessor block (e.g., two `Switch` arms to the same target) transition `One(bb)` ->
/// `Multiple` because they may pass different block-parameter arguments.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Incoming {
    None,
    Entry,
    One(RBlockId),
    Multiple,
}

impl Incoming {
    fn record_edge(&mut self, pred: RBlockId) {
        *self = match *self {
            Self::None => Self::One(pred),
            Self::Entry | Self::One(_) | Self::Multiple => Self::Multiple,
        };
    }

    const fn single_pred(self) -> Option<RBlockId> {
        match self {
            Self::One(pred) => Some(pred),
            Self::None | Self::Entry | Self::Multiple => None,
        }
    }
}

struct SlotRewrite {
    block: RBlockId,
    op_idx: usize,
    kind: OpKind,
}

struct OptionThread {
    merge_bb: RBlockId,
    /// `(pred_bb, edge_idx, replacement_target)` where `edge_idx` is the zero-based target index
    /// visited by `RTerm::for_each_target_mut` on `pred_bb`.
    edge_rewrites: Vec<(RBlockId, usize, BlockTarget)>,
    /// Values disconnected from `merge_bb` edge arguments (candidates for pure dead-def cleanup).
    disconnected_args: Vec<ValueId>,
}

pub(crate) struct SlotRewritePlan {
    rewrites: Vec<SlotRewrite>,
    dead_ops: BTreeSet<(RBlockId, usize)>,
    option_threads: Vec<OptionThread>,
}

struct FoldAnalysis {
    facts: IndexVec<ValueId, ValueFact>,
    preds: IndexVec<RBlockId, Vec<RBlockId>>,
    /// Immediate dominator per reachable block (`None` for entry block `0` and unreachable blocks).
    idom: IndexVec<RBlockId, Option<RBlockId>>,
    /// Defining block and op index (`None` for block params) for each `ValueId`.
    val_def: IndexVec<ValueId, Option<(RBlockId, Option<usize>)>>,
    block_has_barrier: IndexVec<RBlockId, bool>,
    block_has_key_mem_barrier: IndexVec<RBlockId, bool>,
}

/// Read-only analysis phase for native-map `SlotReadRef` folding.
///
/// Returns [`Decision::Skip(false)`] when no eligible `Deref` / `StoreThrough` sites exist, or
/// [`Decision::Rewrite`] carrying the validated rewrite plan.
pub(crate) fn plan_slot_ref_folds(
    func: &Func,
    table: &TypeTable,
) -> Decision<bool, SlotRewritePlan> {
    let plan = analyze(func, table);
    if plan.rewrites.is_empty() && plan.option_threads.is_empty() {
        Decision::Skip(false)
    } else {
        Decision::Rewrite(plan)
    }
}

/// Applies a non-empty [`SlotRewritePlan`] produced by [`plan_slot_ref_folds`].
pub(crate) fn apply_slot_ref_folds(func: &mut Func, plan: SlotRewritePlan) -> bool {
    apply(func, plan)
}

/// Runs native-map `SlotReadRef` folding through a dirty-tracking [`FuncMut`] handle, leaving the
/// handle clean (zero re-verification) whenever [`plan_slot_ref_folds`] returns [`Decision::Skip`].
pub(crate) fn fold_native_map_slot_refs_tracked(func: &mut FuncMut<'_>, table: &TypeTable) -> bool {
    match plan_slot_ref_folds(func, table) {
        Decision::Skip(changed) => changed,
        Decision::Rewrite(plan) => apply_slot_ref_folds(func.raw_mut(), plan),
    }
}

/// Outcome of [`run_verified`]: either `(updated_func, changed)` or the unverified function and
/// verification error.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "verified plan-based entry point exercised by unit tests and standalone callers"
    )
)]
pub(crate) type FoldVerifiedResult<S> = Result<(VerifiedFunc<S>, bool), Box<(Func, VerifyError)>>;

/// Runs native-map `SlotReadRef` folding over a [`VerifiedFunc<S>`] via
/// [`VerifiedFunc::run_plan_with_interns`]: skips re-verification with zero cost on
/// [`Decision::Skip`] and unconditionally re-verifies under `func.carrier_policy()` on
/// [`Decision::Rewrite`].
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "verified plan-based entry point exercised by unit tests and standalone callers"
    )
)]
pub(crate) fn run_verified<S: FuncStage>(
    func: VerifiedFunc<S>,
    interns: &Interns,
) -> FoldVerifiedResult<S> {
    func.run_plan_with_interns(
        interns,
        |f| plan_slot_ref_folds(f, &interns.types),
        apply_slot_ref_folds,
    )
}

/// Folds eligible `Deref` and `StoreThrough` operations on native-map `SlotReadRef` values.
#[cfg(test)]
pub(crate) fn fold_native_map_slot_refs(func: &mut Func, table: &TypeTable) -> bool {
    let (changed, _) = FuncMut::track(func, |fm| fold_native_map_slot_refs_tracked(fm, table));
    changed
}

fn has_slot_read_ref(func: &Func) -> bool {
    func.blocks.iter().any(|b| {
        b.plain_ops.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::NativeMap(m) if matches!(m.action, NativeMapAction::SlotReadRef { .. })
            )
        })
    })
}

fn analyze(func: &Func, table: &TypeTable) -> SlotRewritePlan {
    if !has_slot_read_ref(func) {
        return SlotRewritePlan {
            rewrites: Vec::new(),
            dead_ops: BTreeSet::new(),
            option_threads: Vec::new(),
        };
    }
    let analysis = collect_analysis(func, table);
    let mut rewrites = Vec::new();
    for (bb, block) in func.blocks.iter_enumerated() {
        for (op_idx, op) in block.plain_ops.iter().enumerate() {
            let folded = match &op.kind {
                OpKind::Deref(ptr) => {
                    try_fold_deref(func, table, &analysis, bb, op_idx, *ptr, op.result)
                }
                OpKind::StoreThrough { ptr, v } => {
                    try_fold_store_through(func, table, &analysis, bb, op_idx, *ptr, *v)
                }
                _ => None,
            };
            if let Some(kind) = folded {
                rewrites.push(SlotRewrite {
                    block: bb,
                    op_idx,
                    kind,
                });
            }
        }
    }
    let (dead_ops, option_threads) = plan_option_threads(func, &analysis, &rewrites);
    SlotRewritePlan {
        rewrites,
        dead_ops,
        option_threads,
    }
}

/// Traces `scrut` through `Copy`/`Move` inside `block` to `Discriminant(opt)` and traces `opt`
/// through `Copy`/`Move` inside `block` back to `param`.
fn block_scrut_is_param_discriminant(
    block: &mires_jir_ssa::repr::RBlock,
    mut scrut: ValueId,
    param: ValueId,
) -> bool {
    for _ in 0..8 {
        let mut stepped = false;
        for op in &block.plain_ops {
            if op.result == Some(scrut) {
                match op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) => {
                        scrut = s;
                        stepped = true;
                        break;
                    }
                    OpKind::Discriminant(mut opt) => {
                        for _ in 0..8 {
                            if opt == param {
                                return true;
                            }
                            let mut opt_stepped = false;
                            for op2 in &block.plain_ops {
                                if op2.result == Some(opt) {
                                    if let OpKind::Copy(s2) | OpKind::Move(s2) = op2.kind {
                                        opt = s2;
                                        opt_stepped = true;
                                        break;
                                    }
                                }
                            }
                            if !opt_stepped {
                                return false;
                            }
                        }
                        return false;
                    }
                    _ => return false,
                }
            }
        }
        if !stepped {
            break;
        }
    }
    false
}

/// Plans jump-threading of `Option<&V>` merge blocks whose payload unpacks were folded away (or
/// never existed, e.g. `map.get(&k).is_some()`), so that `SlotReadRef` (`{$b:[v],$o:0}` /
/// `Object.defineProperty`) and `Option` construction become completely dead.
fn plan_option_threads(
    func: &Func,
    analysis: &FoldAnalysis,
    rewrites: &[SlotRewrite],
) -> (BTreeSet<(RBlockId, usize)>, Vec<OptionThread>) {
    let rewrite_map: BTreeMap<(RBlockId, usize), &OpKind> = rewrites
        .iter()
        .map(|rw| ((rw.block, rw.op_idx), &rw.kind))
        .collect();
    let mut all_dead_ops: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    let mut option_threads: Vec<OptionThread> = Vec::new();
    let mut threaded_blocks: BTreeSet<RBlockId> = BTreeSet::new();
    let mut protected_blocks: BTreeSet<RBlockId> = BTreeSet::new();

    for (merge_bb, block) in func.blocks.iter_enumerated() {
        if merge_bb == RBlockId(0)
            || block.params.len() != 1
            || threaded_blocks.contains(&merge_bb)
            || protected_blocks.contains(&merge_bb)
        {
            continue;
        }
        let param = block.params[0];
        if analysis.preds[merge_bb].is_empty() || analysis.preds[merge_bb].contains(&merge_bb) {
            continue;
        }
        let RTerm::Switch {
            scrut,
            cases,
            default,
            ..
        } = &block.term
        else {
            continue;
        };
        if !block_scrut_is_param_discriminant(block, *scrut, param) {
            continue;
        }
        let merge_ops_pure = block.plain_ops.iter().all(|op| {
            matches!(
                &op.kind,
                OpKind::Copy(_) | OpKind::Move(_) | OpKind::Discriminant(_)
            ) || matches!(
                &op.kind,
                OpKind::Drop {
                    path,
                    glue: DropGlue::None,
                    ..
                } if path.is_empty()
            )
        });
        if !merge_ops_pure {
            continue;
        }

        let mut merge_defs: BTreeSet<ValueId> = BTreeSet::new();
        merge_defs.insert(param);
        for op in &block.plain_ops {
            if let Some(res) = op.result {
                merge_defs.insert(res);
            }
        }

        let mut targets_valid = true;
        block.term.for_each_target(|target| {
            if target.block == merge_bb
                || threaded_blocks.contains(&target.block)
                || target.args.iter().any(|a| merge_defs.contains(a))
            {
                targets_valid = false;
            }
        });
        if !targets_valid {
            continue;
        }

        // Verify every incoming edge to `merge_bb` supplies a statically known enum variant
        // discriminant, with at least one `WrappedSlotRef` so we strictly target `SlotReadRef`
        // Option merges.
        let mut saw_wrapped_slot_ref = false;
        let mut edge_rewrites: Vec<(RBlockId, usize, BlockTarget)> = Vec::new();
        let mut disconnected_args: Vec<ValueId> = Vec::new();
        let mut preds_ok = true;
        for (pred_bb, pred_blk) in func.blocks.iter_enumerated() {
            if threaded_blocks.contains(&pred_bb) {
                continue;
            }
            let mut edge_idx = 0usize;
            pred_blk.term.for_each_target(|target| {
                if target.block == merge_bb {
                    if pred_bb == merge_bb || target.args.len() != 1 {
                        preds_ok = false;
                    } else {
                        let arg = target.args[0];
                        let variant =
                            match fact_in_block(&analysis.facts, &analysis.idom, pred_bb, arg) {
                                ValueFact::WrappedSlotRef { variant, .. } => {
                                    saw_wrapped_slot_ref = true;
                                    Some(variant)
                                }
                                ValueFact::FieldlessVariant(variant) => Some(variant),
                                _ => None,
                            };
                        if let Some(v) = variant {
                            let new_target = cases
                                .iter()
                                .find(|c| c.value == u128::from(v))
                                .map(|c| c.target.clone())
                                .unwrap_or_else(|| default.clone());
                            edge_rewrites.push((pred_bb, edge_idx, new_target));
                            disconnected_args.push(arg);
                        } else {
                            preds_ok = false;
                        }
                    }
                }
                edge_idx += 1;
            });
            if !preds_ok {
                break;
            }
        }
        if !preds_ok || !saw_wrapped_slot_ref || edge_rewrites.is_empty() {
            continue;
        }

        // Collect all pure unpack values outside `merge_bb` derived from `merge_defs`.
        let mut derived = merge_defs.clone();
        for _ in 0..MAX_CHAIN_HOPS {
            let mut changed = false;
            for (bb, blk) in func.blocks.iter_enumerated() {
                if bb == merge_bb || threaded_blocks.contains(&bb) {
                    continue;
                }
                for (op_idx, op) in blk.plain_ops.iter().enumerate() {
                    if all_dead_ops.contains(&(bb, op_idx))
                        || rewrite_map.contains_key(&(bb, op_idx))
                    {
                        continue;
                    }
                    let Some(res) = op.result else {
                        continue;
                    };
                    if derived.contains(&res) {
                        continue;
                    }
                    let is_pure_unpack = match &op.kind {
                        OpKind::Copy(src) | OpKind::Move(src) | OpKind::Field { base: src, .. } => {
                            derived.contains(src)
                        }
                        OpKind::BorrowView {
                            root: Root::Value(src),
                            path,
                            ..
                        } => {
                            derived.contains(src)
                                && path.iter().all(|p| {
                                    matches!(
                                        p,
                                        Proj::Downcast { .. } | Proj::Field { .. } | Proj::Deref
                                    )
                                })
                        }
                        OpKind::Deref(src) => {
                            derived.contains(src)
                                && matches!(analysis.facts[*src], ValueFact::DoubleSlotRef(_))
                        }
                        _ => false,
                    };
                    if is_pure_unpack {
                        derived.insert(res);
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        // Count remaining uses outside `merge_bb` (using post-rewrite kinds).
        let mut uses = vec![0usize; func.values.len()];
        for (bb, blk) in func.blocks.iter_enumerated() {
            if bb == merge_bb || threaded_blocks.contains(&bb) {
                continue;
            }
            for (op_idx, op) in blk.plain_ops.iter().enumerate() {
                if all_dead_ops.contains(&(bb, op_idx)) {
                    continue;
                }
                let kind = rewrite_map.get(&(bb, op_idx)).copied().unwrap_or(&op.kind);
                kind.for_each_use(|v| uses[v.0 as usize] += 1);
            }
            if let Some(inv) = blk.term.invoke_op() {
                inv.as_op().kind.for_each_use(|v| uses[v.0 as usize] += 1);
            }
            blk.term.for_each_use(|v| uses[v.0 as usize] += 1);
        }

        // Iteratively peel dead pure unpack ops and no-op drops on `derived`.
        let mut local_dead_ops: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
        loop {
            let mut peeled = false;
            for (bb, blk) in func.blocks.iter_enumerated() {
                if bb == merge_bb || threaded_blocks.contains(&bb) {
                    continue;
                }
                for (op_idx, op) in blk.plain_ops.iter().enumerate() {
                    if all_dead_ops.contains(&(bb, op_idx))
                        || local_dead_ops.contains(&(bb, op_idx))
                        || rewrite_map.contains_key(&(bb, op_idx))
                    {
                        continue;
                    }
                    let removable = match &op.kind {
                        OpKind::Drop {
                            root: Root::Value(v),
                            path,
                            glue: DropGlue::None,
                        } if path.is_empty() && derived.contains(v) => true,
                        _ => op.result.is_some_and(|res| {
                            derived.contains(&res)
                                && !merge_defs.contains(&res)
                                && uses[res.0 as usize] == 0
                        }),
                    };
                    if removable {
                        local_dead_ops.insert((bb, op_idx));
                        op.kind.for_each_use(|v| uses[v.0 as usize] -= 1);
                        peeled = true;
                    }
                }
            }
            if !peeled {
                break;
            }
        }

        // Fail closed if any value defined in `merge_bb` still has a live use outside `merge_bb`.
        if !merge_defs.iter().all(|v| uses[v.0 as usize] == 0) {
            continue;
        }

        threaded_blocks.insert(merge_bb);
        for (pred_bb, _, new_target) in &edge_rewrites {
            protected_blocks.insert(*pred_bb);
            protected_blocks.insert(new_target.block);
        }
        all_dead_ops.extend(local_dead_ops);
        option_threads.push(OptionThread {
            merge_bb,
            edge_rewrites,
            disconnected_args,
        });
    }

    (all_dead_ops, option_threads)
}

fn apply(func: &mut Func, plan: SlotRewritePlan) -> bool {
    if plan.rewrites.is_empty() && plan.option_threads.is_empty() {
        return false;
    }
    for rw in plan.rewrites {
        func.blocks[rw.block].plain_ops[rw.op_idx].kind = rw.kind;
    }
    let needs_compact = !plan.dead_ops.is_empty() || !plan.option_threads.is_empty();
    if !plan.dead_ops.is_empty() {
        let mut by_block: BTreeMap<RBlockId, Vec<usize>> = BTreeMap::new();
        for (bb, op_idx) in plan.dead_ops {
            by_block.entry(bb).or_default().push(op_idx);
        }
        for (bb, mut idxs) in by_block {
            idxs.sort_unstable();
            for op_idx in idxs.into_iter().rev() {
                func.blocks[bb].plain_ops.remove(op_idx);
            }
        }
    }
    let mut dead_seed_vals: BTreeSet<ValueId> = BTreeSet::new();
    for thread in plan.option_threads {
        dead_seed_vals.extend(thread.disconnected_args);
        let mut by_pred: BTreeMap<RBlockId, BTreeMap<usize, BlockTarget>> = BTreeMap::new();
        for (pred_bb, edge_idx, new_target) in thread.edge_rewrites {
            by_pred
                .entry(pred_bb)
                .or_default()
                .insert(edge_idx, new_target);
        }
        for (pred_bb, mut map) in by_pred {
            let mut idx = 0usize;
            func.blocks[pred_bb].term.for_each_target_mut(|target| {
                if let Some(replacement) = map.remove(&idx) {
                    *target = replacement;
                }
                idx += 1;
            });
        }
        let merge = &mut func.blocks[thread.merge_bb];
        merge.params.clear();
        merge.plain_ops.clear();
        merge.term = RTerm::Unreachable;
    }
    if !dead_seed_vals.is_empty() {
        prune_dead_option_producer_ops(func, dead_seed_vals);
    }
    if needs_compact {
        crate::opt::dce::cleanup::compact_values(func);
    }
    true
}

/// Removes pure `Aggregate`, `Copy`, `Move`, and `NativeMapAction::SlotReadRef` producer ops that
/// became completely unused after jump-threading an `OptionMerge` block.
fn prune_dead_option_producer_ops(func: &mut Func, mut candidates: BTreeSet<ValueId>) {
    let mut uses = vec![0usize; func.values.len()];
    for blk in func.blocks.iter() {
        for op in &blk.plain_ops {
            op.kind.for_each_use(|v| uses[v.0 as usize] += 1);
        }
        if let Some(inv) = blk.term.invoke_op() {
            inv.as_op().kind.for_each_use(|v| uses[v.0 as usize] += 1);
        }
        blk.term.for_each_use(|v| uses[v.0 as usize] += 1);
    }

    loop {
        let mut removed_any = false;
        for blk in func.blocks.iter_mut() {
            let mut i = blk.plain_ops.len();
            while i > 0 {
                i -= 1;
                let op = &blk.plain_ops[i];
                let Some(res) = op.result else {
                    continue;
                };
                if !candidates.contains(&res) || uses[res.0 as usize] != 0 {
                    continue;
                }
                let is_pure_producer = matches!(
                    &op.kind,
                    OpKind::Aggregate { .. } | OpKind::Copy(_) | OpKind::Move(_)
                ) || matches!(
                    &op.kind,
                    OpKind::NativeMap(m) if matches!(m.action, NativeMapAction::SlotReadRef { .. })
                );
                if is_pure_producer {
                    let removed = blk.plain_ops.remove(i);
                    removed.kind.for_each_use(|v| {
                        uses[v.0 as usize] -= 1;
                        candidates.insert(v);
                    });
                    removed_any = true;
                }
            }
        }
        if !removed_any {
            break;
        }
    }
}

fn op_is_rehash_barrier(kind: &OpKind) -> bool {
    match kind {
        OpKind::NativeMap(m) => m.action.may_rehash_or_remove(),
        OpKind::NativeRc(rc) => rc.may_unwind(),
        OpKind::NativeVec(nv) => nv.may_unwind(),
        OpKind::SoaVec(soa) => soa.may_unwind(),
        OpKind::Call { .. }
        | OpKind::Intrinsic { .. }
        | OpKind::Host { .. }
        | OpKind::Drop { .. } => true,
        _ => false,
    }
}

fn op_is_key_mem_barrier(kind: &OpKind, facts: &IndexVec<ValueId, ValueFact>) -> bool {
    if op_is_rehash_barrier(kind) {
        return true;
    }
    match kind {
        OpKind::SetField { .. } | OpKind::CellStore { .. } => true,
        OpKind::NativeRc(rc) => rc.effects().may_mutate_memory(),
        OpKind::NativeVec(nv) => nv.effects().may_mutate_memory(),
        OpKind::SoaVec(soa) => soa.effects().may_mutate_memory(),
        OpKind::StoreThrough { ptr, .. } => !matches!(facts[*ptr], ValueFact::SlotRef(_)),
        _ => false,
    }
}

fn compute_idom(
    func: &Func,
    preds: &IndexVec<RBlockId, Vec<RBlockId>>,
) -> IndexVec<RBlockId, Option<RBlockId>> {
    let n = func.blocks.len();
    let mut idom = IndexVec::from_elem(None, n);
    if n == 0 {
        return idom;
    }
    // Compute RPO from entry block 0.
    let mut visited = vec![false; n];
    let mut postorder = Vec::with_capacity(n);
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    visited[0] = true;
    let succs: Vec<Vec<usize>> = func
        .blocks
        .iter()
        .map(|b| {
            let mut v = Vec::new();
            b.term.for_each_target(|t| v.push(t.block.0 as usize));
            v
        })
        .collect();
    while let Some((u, next_i)) = stack.last_mut() {
        let cur = *u;
        if *next_i < succs[cur].len() {
            let v = succs[cur][*next_i];
            *next_i += 1;
            if v < n && !visited[v] {
                visited[v] = true;
                stack.push((v, 0));
            }
        } else {
            postorder.push(cur);
            stack.pop();
        }
    }
    postorder.reverse(); // now RPO
    let mut rpo_num = vec![usize::MAX; n];
    for (idx, &bb) in postorder.iter().enumerate() {
        rpo_num[bb] = idx;
    }

    // Cooper-Harvey-Kennedy iterative dominator tree over RPO.
    let mut dom = vec![usize::MAX; n];
    dom[0] = 0;
    let intersect = |mut b1: usize, mut b2: usize, dom: &[usize]| -> usize {
        while b1 != b2 {
            while rpo_num[b1] > rpo_num[b2] {
                b1 = dom[b1];
            }
            while rpo_num[b2] > rpo_num[b1] {
                b2 = dom[b2];
            }
        }
        b1
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &postorder[1..] {
            let mut new_idom = usize::MAX;
            for &p in &preds[RBlockId(b as u32)] {
                let p_idx = p.0 as usize;
                if dom[p_idx] != usize::MAX {
                    new_idom = if new_idom == usize::MAX {
                        p_idx
                    } else {
                        intersect(p_idx, new_idom, &dom)
                    };
                }
            }
            if new_idom != usize::MAX && dom[b] != new_idom {
                dom[b] = new_idom;
                changed = true;
            }
        }
    }
    for (idx, &d) in dom.iter().enumerate() {
        if idx != 0 && d != usize::MAX {
            idom[RBlockId(idx as u32)] = Some(RBlockId(d as u32));
        }
    }
    idom
}

fn block_dominates(
    idom: &IndexVec<RBlockId, Option<RBlockId>>,
    a: RBlockId,
    mut b: RBlockId,
) -> bool {
    if a == b {
        return true;
    }
    let mut steps = 0usize;
    while let Some(parent) = idom[b] {
        if parent == a {
            return true;
        }
        b = parent;
        steps += 1;
        if steps > idom.len() {
            return false;
        }
    }
    false
}

fn is_enum_type(table: &TypeTable, ty: mires_object::jir::semantic::TypeId) -> bool {
    matches!(
        table.get(table.peeled(ty)).map(|d| &d.kind),
        Some(mires_object::jir::types::TypeKind::Adt {
            kind: mires_object::jir::types::AdtKind::Enum { .. },
            ..
        })
    )
}

fn collect_analysis(func: &Func, table: &TypeTable) -> FoldAnalysis {
    let mut facts = IndexVec::from_elem(ValueFact::Unknown, func.values.len());
    let mut block_has_barrier = IndexVec::from_elem(false, func.blocks.len());
    let mut incoming = IndexVec::from_elem(Incoming::None, func.blocks.len());
    let mut preds: IndexVec<RBlockId, Vec<RBlockId>> =
        IndexVec::from_elem(Vec::new(), func.blocks.len());
    let mut val_def: IndexVec<ValueId, Option<(RBlockId, Option<usize>)>> =
        IndexVec::from_elem(None, func.values.len());
    if !func.blocks.is_empty() {
        incoming[RBlockId(0)] = Incoming::Entry;
    }

    for (bb, block) in func.blocks.iter_enumerated() {
        for &param in &block.params {
            val_def[param] = Some((bb, None));
        }
        for (op_idx, op) in block.plain_ops.iter().enumerate() {
            if let Some(res) = op.result {
                val_def[res] = Some((bb, Some(op_idx)));
            }
            if op_is_rehash_barrier(&op.kind) {
                block_has_barrier[bb] = true;
            }
            if let Some(res) = op.result {
                match &op.kind {
                    OpKind::NativeMap(m) => match &m.action {
                        NativeMapAction::SlotReadRef { map, slot, mutable } => {
                            facts[res] = ValueFact::SlotRef(SlotRefInfo {
                                meta: m.meta,
                                map: *map,
                                slot: *slot,
                                mutable: *mutable,
                                def_bb: bb,
                                def_idx: op_idx,
                                guard: None,
                            });
                        }
                        NativeMapAction::Probe { map, key } => {
                            facts[res] = ValueFact::Probe(ProbeInfo {
                                map: *map,
                                key: *key,
                                def_bb: bb,
                                def_idx: op_idx,
                            });
                        }
                        _ => {}
                    },
                    OpKind::Aggregate {
                        ty,
                        variant,
                        fields,
                        ..
                    } if fields.is_empty() && is_enum_type(table, *ty) => {
                        facts[res] = ValueFact::FieldlessVariant(*variant);
                    }
                    _ => {}
                }
            }
        }
        if let Some(invoke_op) = block.term.invoke_op() {
            if let Some(res) = invoke_op.as_op().result {
                val_def[res] = Some((bb, Some(block.plain_ops.len())));
            }
        }
        if matches!(block.term, RTerm::Invoke { .. }) {
            block_has_barrier[bb] = true;
        }
        block.term.for_each_target(|target| {
            incoming[target.block].record_edge(bb);
            if !preds[target.block].contains(&bb) {
                preds[target.block].push(bb);
            }
        });
    }

    let idom = compute_idom(func, &preds);
    propagate_facts(func, table, &incoming, &idom, &mut facts);
    let block_has_key_mem_barrier = compute_key_mem_barriers(func, &block_has_barrier, &facts);

    FoldAnalysis {
        facts,
        preds,
        idom,
        val_def,
        block_has_barrier,
        block_has_key_mem_barrier,
    }
}

/// Resolves `val`'s fact inside block `bb`, narrowing `OptionMerge` to `WrappedSlotRef` (carrying
/// its `OptionGuard`) strictly in blocks dominated by `guard.bb_some`.
fn fact_in_block(
    facts: &IndexVec<ValueId, ValueFact>,
    idom: &IndexVec<RBlockId, Option<RBlockId>>,
    bb: RBlockId,
    val: ValueId,
) -> ValueFact {
    match &facts[val] {
        ValueFact::OptionMerge {
            some_variant,
            info,
            guard,
        } if block_dominates(idom, guard.bb_some, bb) => {
            let mut guarded = info.clone();
            guarded.guard = Some(guard.clone());
            ValueFact::WrappedSlotRef {
                variant: *some_variant,
                info: guarded,
            }
        }
        other => other.clone(),
    }
}

/// If `merge_bb` switches on `Discriminant(param)` (tracing `Copy`/`Move` in `merge_bb`) and routes
/// `some_variant` exclusively to a single-predecessor `bb_some`, returns `Some(bb_some)`.
fn find_option_switch_some_target(
    func: &Func,
    incoming: &IndexVec<RBlockId, Incoming>,
    merge_bb: RBlockId,
    param: ValueId,
    some_variant: u32,
    other_variants: &[u32],
) -> Option<RBlockId> {
    let block = &func.blocks[merge_bb];
    let RTerm::Switch {
        mut scrut,
        cases,
        default,
        ..
    } = &block.term
    else {
        return None;
    };
    // Trace `scrut` through `Copy`/`Move` inside `merge_bb` to `Discriminant(opt)`.
    for _ in 0..8 {
        let mut stepped = false;
        for op in &block.plain_ops {
            if op.result == Some(scrut) {
                match op.kind {
                    OpKind::Copy(s) | OpKind::Move(s) => {
                        scrut = s;
                        stepped = true;
                        break;
                    }
                    OpKind::Discriminant(mut opt) => {
                        // Trace `opt` through `Copy`/`Move` inside `merge_bb` back to `param`.
                        for _ in 0..8 {
                            if opt == param {
                                // Find the unique target for `some_variant`.
                                let matched_case =
                                    cases.iter().find(|c| c.value == u128::from(some_variant));
                                let target_bb = if let Some(c) = matched_case {
                                    // Ensure no other case ALSO jumps to `c.target.block` with a
                                    // non-some variant (already guaranteed by `Incoming::One`).
                                    c.target.block
                                } else {
                                    // Only accept `default` as `bb_some` if EVERY non-`some_variant`
                                    // incoming discriminant is explicitly matched by a `cases` arm.
                                    let all_others_matched = other_variants
                                        .iter()
                                        .all(|&ov| cases.iter().any(|c| c.value == u128::from(ov)));
                                    if !all_others_matched {
                                        return None;
                                    }
                                    default.block
                                };
                                // `bb_some` must have `merge_bb` as its sole incoming edge.
                                if incoming[target_bb] == Incoming::One(merge_bb) {
                                    return Some(target_bb);
                                }
                                return None;
                            }
                            let mut opt_stepped = false;
                            for op2 in &block.plain_ops {
                                if op2.result == Some(opt) {
                                    if let OpKind::Copy(s2) | OpKind::Move(s2) = op2.kind {
                                        opt = s2;
                                        opt_stepped = true;
                                        break;
                                    }
                                }
                            }
                            if !opt_stepped {
                                return None;
                            }
                        }
                        return None;
                    }
                    _ => return None,
                }
            }
        }
        if !stepped {
            break;
        }
    }
    None
}

/// Propagates `SlotRef`, `WrappedSlotRef`, `DoubleSlotRef`, `OptionMerge`, and `Probe` facts
/// through `Copy`/`Move`, `Aggregate`, `Field`, `BorrowView`, `Deref`, single-edge block
/// parameters, and `Option::Some(slot_ref)`/`None` phi merges switched by `Discriminant`.
fn propagate_facts(
    func: &Func,
    table: &TypeTable,
    incoming: &IndexVec<RBlockId, Incoming>,
    idom: &IndexVec<RBlockId, Option<RBlockId>>,
    facts: &mut IndexVec<ValueId, ValueFact>,
) {
    // Collect all incoming `(pred_bb, args)` edges per block for `OptionMerge` detection.
    let mut incoming_edges: IndexVec<RBlockId, Vec<(RBlockId, &[ValueId])>> =
        IndexVec::from_elem(Vec::new(), func.blocks.len());
    for (bb, block) in func.blocks.iter_enumerated() {
        block.term.for_each_target(|target| {
            incoming_edges[target.block].push((bb, target.args.as_slice()));
        });
    }

    for _ in 0..MAX_CHAIN_HOPS {
        let mut changed = false;
        for (bb, block) in func.blocks.iter_enumerated() {
            for op in &block.plain_ops {
                let Some(res) = op.result else {
                    continue;
                };
                if !matches!(facts[res], ValueFact::Unknown) {
                    continue;
                }
                let next_fact = match &op.kind {
                    OpKind::Copy(src) | OpKind::Move(src) => {
                        let f = fact_in_block(facts, idom, bb, *src);
                        (!matches!(f, ValueFact::Unknown)).then_some(f)
                    }
                    OpKind::Aggregate {
                        ty,
                        variant,
                        fields,
                        ..
                    } if fields.len() == 1 && is_enum_type(table, *ty) => {
                        if let ValueFact::SlotRef(info) = fact_in_block(facts, idom, bb, fields[0])
                        {
                            Some(ValueFact::WrappedSlotRef {
                                variant: *variant,
                                info,
                            })
                        } else {
                            None
                        }
                    }
                    OpKind::Field {
                        base,
                        variant,
                        field,
                    } if *field == 0 => {
                        if let ValueFact::WrappedSlotRef { variant: wv, info } =
                            fact_in_block(facts, idom, bb, *base)
                        {
                            if variant.is_none_or(|v| v == wv) {
                                Some(ValueFact::SlotRef(info))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                    OpKind::Deref(src) => {
                        if let ValueFact::DoubleSlotRef(info) = fact_in_block(facts, idom, bb, *src)
                        {
                            Some(ValueFact::SlotRef(info))
                        } else {
                            None
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(src),
                        path,
                        mutable,
                    } => match fact_in_block(facts, idom, bb, *src) {
                        ValueFact::SlotRef(mut info) if path.as_slice() == [Proj::Deref] => {
                            info.mutable &= *mutable;
                            Some(ValueFact::SlotRef(info))
                        }
                        ValueFact::WrappedSlotRef {
                            variant: wv,
                            mut info,
                        } => match path.as_slice() {
                            [Proj::Field { field, .. }] if *field == 0 => {
                                Some(ValueFact::DoubleSlotRef(info))
                            }
                            [Proj::Downcast { variant }, Proj::Field { field, .. }]
                                if *variant == wv && *field == 0 =>
                            {
                                Some(ValueFact::DoubleSlotRef(info))
                            }
                            [Proj::Field { field, .. }, Proj::Deref] if *field == 0 => {
                                info.mutable &= *mutable;
                                Some(ValueFact::SlotRef(info))
                            }
                            [Proj::Downcast { variant }, Proj::Field { field, .. }, Proj::Deref]
                                if *variant == wv && *field == 0 =>
                            {
                                info.mutable &= *mutable;
                                Some(ValueFact::SlotRef(info))
                            }
                            _ => None,
                        },
                        _ => None,
                    },
                    _ => None,
                };
                if let Some(fact) = next_fact {
                    facts[res] = fact;
                    changed = true;
                }
            }

            // Single-edge block parameter propagation (strictly `Incoming::One`).
            block.term.for_each_target(|target| {
                if incoming[target.block].single_pred().is_some() {
                    for (&param, &arg) in func.blocks[target.block]
                        .params
                        .iter()
                        .zip(target.args.iter())
                    {
                        if matches!(facts[param], ValueFact::Unknown) {
                            let f = fact_in_block(facts, idom, bb, arg);
                            if !matches!(f, ValueFact::Unknown) {
                                facts[param] = f;
                                changed = true;
                            }
                        }
                    }
                }
            });

            // Multi-edge `Option::Some(slot_ref)` / `Option::None` merge propagation (never on
            // entry block `RBlockId(0)`).
            if bb != RBlockId(0) && incoming[bb] == Incoming::Multiple {
                let edges = &incoming_edges[bb];
                if edges.len() >= 2 {
                    for (p_idx, &param) in block.params.iter().enumerate() {
                        if !matches!(facts[param], ValueFact::Unknown) {
                            continue;
                        }
                        let mut some_candidate: Option<(u32, SlotRefInfo)> = None;
                        let mut some_preds: Vec<RBlockId> = Vec::new();
                        let mut other_variants: Vec<u32> = Vec::new();
                        let mut ok = true;
                        for &(pred_bb, args) in edges {
                            let Some(&arg) = args.get(p_idx) else {
                                ok = false;
                                break;
                            };
                            match fact_in_block(facts, idom, pred_bb, arg) {
                                ValueFact::WrappedSlotRef { variant, info } => {
                                    // Do not chain nested OptionGuards (keep proof flat & fast).
                                    if info.guard.is_some() {
                                        ok = false;
                                        break;
                                    }
                                    match &some_candidate {
                                        None => {
                                            some_candidate = Some((variant, info));
                                            if !some_preds.contains(&pred_bb) {
                                                some_preds.push(pred_bb);
                                            }
                                        }
                                        Some((prev_v, prev_info))
                                            if *prev_v == variant && *prev_info == info =>
                                        {
                                            if !some_preds.contains(&pred_bb) {
                                                some_preds.push(pred_bb);
                                            }
                                        }
                                        Some(_) => {
                                            ok = false;
                                            break;
                                        }
                                    }
                                }
                                ValueFact::FieldlessVariant(v) => {
                                    if !other_variants.contains(&v) {
                                        other_variants.push(v);
                                    }
                                }
                                _ => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if !ok {
                            continue;
                        }
                        let Some((some_variant, info)) = some_candidate else {
                            continue;
                        };
                        if other_variants.is_empty() || other_variants.contains(&some_variant) {
                            continue;
                        }
                        if let Some(bb_some) = find_option_switch_some_target(
                            func,
                            incoming,
                            bb,
                            param,
                            some_variant,
                            &other_variants,
                        ) {
                            facts[param] = ValueFact::OptionMerge {
                                some_variant,
                                info,
                                guard: OptionGuard {
                                    merge_bb: bb,
                                    bb_some,
                                    some_preds,
                                },
                            };
                            changed = true;
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
}

fn compute_key_mem_barriers(
    func: &Func,
    block_has_barrier: &IndexVec<RBlockId, bool>,
    facts: &IndexVec<ValueId, ValueFact>,
) -> IndexVec<RBlockId, bool> {
    let mut key_barriers = IndexVec::from_elem(false, func.blocks.len());
    for (bb, block) in func.blocks.iter_enumerated() {
        if block_has_barrier[bb]
            || block
                .plain_ops
                .iter()
                .any(|o| op_is_key_mem_barrier(&o.kind, facts))
        {
            key_barriers[bb] = true;
        }
    }
    key_barriers
}

impl FoldAnalysis {
    /// Returns `true` when SSA value `val` is defined at a program point strictly dominating
    /// `(use_bb, use_idx)`, guaranteeing that referencing `val` in a replacement op at
    /// `(use_bb, use_idx)` preserves SSA dominance verification.
    fn value_dominates(&self, val: ValueId, use_bb: RBlockId, use_idx: usize) -> bool {
        let Some((def_bb, def_op_idx)) = self.val_def[val] else {
            return false;
        };
        if def_bb == use_bb {
            def_op_idx.is_none_or(|idx| idx < use_idx)
        } else {
            block_dominates(&self.idom, def_bb, use_bb)
        }
    }

    fn key_values_dominate(&self, key: NativeMapKey, use_bb: RBlockId, use_idx: usize) -> bool {
        let dom = |v: ValueId| self.value_dominates(v, use_bb, use_idx);
        match key {
            NativeMapKey::Direct { val, .. }
            | NativeMapKey::StrRef { val }
            | NativeMapKey::U16SliceRef { val }
            | NativeMapKey::U8SliceRef { val } => dom(val),
            NativeMapKey::PackedPair { first, second, .. } => dom(first) && dom(second),
            NativeMapKey::OwnedString { val, preserve_orig }
            | NativeMapKey::OwnedU16Vec { val, preserve_orig }
            | NativeMapKey::OwnedU8Vec { val, preserve_orig } => {
                dom(val) && preserve_orig.is_none_or(dom)
            }
        }
    }

    /// Bounded reverse-BFS verifying that EVERY CFG path from `(use_bb, use_idx)` backwards
    /// reaches `(def_bb, def_idx)` (with `def_start = Some(idx)` meaning ops strictly after `idx`,
    /// or `None` meaning block entry of `def_bb`) without encountering any barrier or escaping to
    /// function entry `RBlockId(0)`.
    fn reverse_bfs_path_is_free(
        &self,
        func: &Func,
        (def_bb, def_after_idx): (RBlockId, Option<usize>),
        (use_bb, use_idx): (RBlockId, usize),
        block_barriers: &IndexVec<RBlockId, bool>,
        is_barrier: &impl Fn(&OpKind) -> bool,
    ) -> bool {
        if def_bb == use_bb {
            let start = match def_after_idx {
                Some(idx) => {
                    if use_idx <= idx {
                        return false;
                    }
                    idx + 1
                }
                None => 0,
            };
            return !func.blocks[def_bb].plain_ops[start..use_idx]
                .iter()
                .any(|o| is_barrier(&o.kind));
        }
        if func.blocks[use_bb].plain_ops[..use_idx]
            .iter()
            .any(|o| is_barrier(&o.kind))
        {
            return false;
        }
        if use_bb == RBlockId(0) || self.preds[use_bb].is_empty() {
            return false;
        }
        let mut visited = vec![false; func.blocks.len()];
        let mut queue: VecDeque<RBlockId> = VecDeque::new();
        let mut explored = 0usize;
        for &p in &self.preds[use_bb] {
            if !visited[p.0 as usize] {
                visited[p.0 as usize] = true;
                queue.push_back(p);
            }
        }
        while let Some(cur) = queue.pop_front() {
            explored += 1;
            if explored > MAX_BFS_BLOCKS {
                return false;
            }
            if cur == def_bb {
                let start = def_after_idx.map_or(0, |idx| idx + 1);
                if func.blocks[def_bb].plain_ops[start..]
                    .iter()
                    .any(|o| is_barrier(&o.kind))
                    || matches!(func.blocks[def_bb].term, RTerm::Invoke { .. })
                {
                    return false;
                }
                continue;
            }
            // Reached function entry without encountering `def_bb`.
            if cur == RBlockId(0) {
                return false;
            }
            if block_barriers[cur] {
                return false;
            }
            if self.preds[cur].is_empty() {
                return false;
            }
            for &p in &self.preds[cur] {
                if !visited[p.0 as usize] {
                    visited[p.0 as usize] = true;
                    queue.push_back(p);
                }
            }
        }
        true
    }

    fn slot_ref_path_is_free(
        &self,
        func: &Func,
        info: &SlotRefInfo,
        use_bb: RBlockId,
        use_idx: usize,
        block_barriers: &IndexVec<RBlockId, bool>,
        is_barrier: &impl Fn(&OpKind) -> bool,
    ) -> bool {
        match &info.guard {
            None => self.reverse_bfs_path_is_free(
                func,
                (info.def_bb, Some(info.def_idx)),
                (use_bb, use_idx),
                block_barriers,
                is_barrier,
            ),
            Some(guard) => {
                if block_barriers[guard.merge_bb] {
                    return false;
                }
                let preds_ok = guard.some_preds.iter().all(|&sp| {
                    let end = func.blocks[sp].plain_ops.len();
                    !matches!(func.blocks[sp].term, RTerm::Invoke { .. })
                        && self.reverse_bfs_path_is_free(
                            func,
                            (info.def_bb, Some(info.def_idx)),
                            (sp, end),
                            block_barriers,
                            is_barrier,
                        )
                });
                preds_ok
                    && self.reverse_bfs_path_is_free(
                        func,
                        (guard.bb_some, None),
                        (use_bb, use_idx),
                        block_barriers,
                        is_barrier,
                    )
            }
        }
    }

    fn probe_path_is_free(
        &self,
        func: &Func,
        probe: &ProbeInfo,
        guard: Option<&OptionGuard>,
        use_loc: (RBlockId, usize),
        block_barriers: &IndexVec<RBlockId, bool>,
        is_barrier: &impl Fn(&OpKind) -> bool,
    ) -> bool {
        match guard {
            None => self.reverse_bfs_path_is_free(
                func,
                (probe.def_bb, Some(probe.def_idx)),
                use_loc,
                block_barriers,
                is_barrier,
            ),
            Some(guard) => {
                if block_barriers[guard.merge_bb] {
                    return false;
                }
                let preds_ok = guard.some_preds.iter().all(|&sp| {
                    let end = func.blocks[sp].plain_ops.len();
                    !matches!(func.blocks[sp].term, RTerm::Invoke { .. })
                        && self.reverse_bfs_path_is_free(
                            func,
                            (probe.def_bb, Some(probe.def_idx)),
                            (sp, end),
                            block_barriers,
                            is_barrier,
                        )
                });
                preds_ok
                    && self.reverse_bfs_path_is_free(
                        func,
                        (guard.bb_some, None),
                        use_loc,
                        block_barriers,
                        is_barrier,
                    )
            }
        }
    }
}

fn try_fold_deref(
    func: &Func,
    table: &TypeTable,
    analysis: &FoldAnalysis,
    bb: RBlockId,
    op_idx: usize,
    ptr: ValueId,
    result: Option<ValueId>,
) -> Option<OpKind> {
    let ValueFact::SlotRef(info) = &analysis.facts[ptr] else {
        return None;
    };
    let res = result?;
    if table.needs_clone(func.values[res].ty) {
        return None;
    }
    if !analysis.value_dominates(info.map, bb, op_idx)
        || !analysis.value_dominates(info.slot, bb, op_idx)
    {
        return None;
    }
    if !analysis.slot_ref_path_is_free(
        func,
        info,
        bb,
        op_idx,
        &analysis.block_has_barrier,
        &op_is_rehash_barrier,
    ) {
        return None;
    }
    Some(OpKind::NativeMap(Box::new(NativeMapOp {
        meta: info.meta,
        action: NativeMapAction::SlotReadVal {
            map: info.map,
            slot: info.slot,
        },
    })))
}

fn try_fold_store_through(
    func: &Func,
    table: &TypeTable,
    analysis: &FoldAnalysis,
    bb: RBlockId,
    op_idx: usize,
    ptr: ValueId,
    val: ValueId,
) -> Option<OpKind> {
    let ValueFact::SlotRef(info) = &analysis.facts[ptr] else {
        return None;
    };
    if !info.mutable {
        return None;
    }
    let val_is_indirect = info
        .meta
        .val_ty()
        .and_then(|t| table.get(table.peeled(t)))
        .is_some_and(|d| d.js.is_indirect);
    let writable_in_place =
        info.meta.is_tier1() || (!val_is_indirect && !info.meta.unboxed_values());
    if writable_in_place {
        if !analysis.value_dominates(info.map, bb, op_idx)
            || !analysis.value_dominates(info.slot, bb, op_idx)
        {
            return None;
        }
        if !analysis.slot_ref_path_is_free(
            func,
            info,
            bb,
            op_idx,
            &analysis.block_has_barrier,
            &op_is_rehash_barrier,
        ) {
            return None;
        }
        return Some(OpKind::NativeMap(Box::new(NativeMapOp {
            meta: info.meta,
            action: NativeMapAction::SlotWriteVal {
                map: info.map,
                slot: info.slot,
                val,
            },
        })));
    }
    if !info.meta.is_tier1()
        && !val_is_indirect
        && info.meta.unboxed_values()
        && !info.meta.preserve_key()
    {
        return try_fold_unboxed_insert(func, analysis, info, bb, op_idx, val);
    }
    None
}

fn try_fold_unboxed_insert(
    func: &Func,
    analysis: &FoldAnalysis,
    info: &SlotRefInfo,
    bb: RBlockId,
    op_idx: usize,
    val: ValueId,
) -> Option<OpKind> {
    let ValueFact::Probe(probe) = &analysis.facts[info.slot] else {
        return None;
    };
    if probe.map != info.map {
        return None;
    }
    if !analysis.value_dominates(info.map, bb, op_idx)
        || !analysis.key_values_dominate(probe.key, bb, op_idx)
    {
        return None;
    }
    if !analysis.slot_ref_path_is_free(
        func,
        info,
        bb,
        op_idx,
        &analysis.block_has_barrier,
        &op_is_rehash_barrier,
    ) {
        return None;
    }
    let probe_ok = if probe.key.reads_memory() {
        analysis.probe_path_is_free(
            func,
            probe,
            info.guard.as_ref(),
            (bb, op_idx),
            &analysis.block_has_key_mem_barrier,
            &|kind| op_is_key_mem_barrier(kind, &analysis.facts),
        )
    } else {
        analysis.probe_path_is_free(
            func,
            probe,
            info.guard.as_ref(),
            (bb, op_idx),
            &analysis.block_has_barrier,
            &op_is_rehash_barrier,
        )
    };
    if !probe_ok {
        return None;
    }
    Some(OpKind::NativeMap(Box::new(NativeMapOp {
        meta: info.meta,
        action: NativeMapAction::Insert {
            map: info.map,
            key: probe.key,
            val,
        },
    })))
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use mires_jir_ssa::repr::{
        BlockTarget, Carrier, CarrierPolicy, FuncBuilder, NativeMapStorage, SwitchCase,
        Tier1KeyKind, Tier1Layout, Tier1ValKind, TypedArrayKind,
    };
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature, TypeId};
    use mires_object::jir::types::{
        IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, PointerForm, TypeDescriptor, TypeKind,
    };

    use super::*;

    const O: OriginId = OriginId(0);
    const U32: TypeId = TypeId(1);
    const BOOL: TypeId = TypeId(2);
    const MAP_TY: TypeId = TypeId(3);
    const MUT_REF_U32: TypeId = TypeId(4);
    const SLOT_TY: TypeId = TypeId(5);

    fn make_table() -> TypeTable {
        let mut table = TypeTable::new();
        let plain_js = |id: TypeId, int: Option<IntFacts>| JsFacts {
            shape: int.map_or(JsShape::Plain, JsShape::Int),
            ..JsFacts::plain(id)
        };
        let w32 = IntWidth::W32;
        table.insert(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: w32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: plain_js(
                U32,
                Some(IntFacts {
                    signed: false,
                    width: w32,
                }),
            ),
        });
        table.insert(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: plain_js(BOOL, None),
        });
        table.insert(TypeDescriptor {
            id: MAP_TY,
            name: None,
            kind: TypeKind::Opaque,
            layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
            js: plain_js(MAP_TY, None),
        });
        table.insert(TypeDescriptor {
            id: MUT_REF_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: U32,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(MUT_REF_U32)
            },
        });
        table.insert(TypeDescriptor {
            id: SLOT_TY,
            name: None,
            kind: TypeKind::Opaque,
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: plain_js(SLOT_TY, None),
        });
        table
    }

    fn tier1_meta() -> NativeMapMeta {
        NativeMapMeta {
            map_ty: MAP_TY,
            key_ty: U32,
            storage: NativeMapStorage::Tier1Map {
                val_ty: U32,
                layout: Tier1Layout {
                    key: Tier1KeyKind::U32,
                    val: Tier1ValKind::Typed(TypedArrayKind::U8),
                    key_is_bool: false,
                },
            },
            checks_hash_capacity: false,
        }
    }

    fn unboxed_js_map_meta() -> NativeMapMeta {
        NativeMapMeta {
            map_ty: MAP_TY,
            key_ty: U32,
            storage: NativeMapStorage::JsMap {
                val_ty: U32,
                unboxed_values: true,
                preserve_key: false,
                is_btree_str: false,
            },
            checks_hash_capacity: false,
        }
    }

    fn direct_key(val: ValueId) -> NativeMapKey {
        NativeMapKey::Direct {
            val,
            is_bool: false,
        }
    }

    fn test_item(hash: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: hash,
            },
            instantiation: 0,
        }
    }

    fn make_sig(args: Vec<TypeId>, result: TypeId) -> Signature {
        Signature {
            abi: AbiSignature {
                parameters: u16::try_from(args.len()).unwrap(),
                ..AbiSignature::default()
            },
            arguments: args,
            result,
        }
    }

    fn native_map_carriers() -> CarrierPolicy {
        CarrierPolicy::BASELINE.with(Carrier::NativeMap)
    }

    fn probe_op(meta: NativeMapMeta, map: ValueId, key: ValueId) -> OpKind {
        OpKind::NativeMap(Box::new(NativeMapOp {
            meta,
            action: NativeMapAction::Probe {
                map,
                key: direct_key(key),
            },
        }))
    }

    fn slot_ref_op(meta: NativeMapMeta, map: ValueId, slot: ValueId, mutable: bool) -> OpKind {
        OpKind::NativeMap(Box::new(NativeMapOp {
            meta,
            action: NativeMapAction::SlotReadRef { map, slot, mutable },
        }))
    }

    #[test]
    fn multi_edge_switch_to_same_target_does_not_fold_deref_or_store_through() {
        let table = make_table();
        let meta = tier1_meta();
        let sig = make_sig(vec![MAP_TY, U32, U32, U32, U32], U32);
        let mut b = FuncBuilder::new(test_item(1), sig);
        let map = b.param(MAP_TY, O);
        let k1 = b.param(U32, O);
        let k2 = b.param(U32, O);
        let new_val = b.param(U32, O);
        let scrut = b.param(U32, O);

        let bb0 = FuncBuilder::ENTRY;
        let bb1 = b.block();
        let slot1 = b.op_with_carrier(bb0, probe_op(meta, map, k1), SLOT_TY, Carrier::NativeMap, O);
        let slot2 = b.op_with_carrier(bb0, probe_op(meta, map, k2), SLOT_TY, Carrier::NativeMap, O);
        let ref1 = b.op(bb0, slot_ref_op(meta, map, slot1, true), MUT_REF_U32, O);
        let ref2 = b.op(bb0, slot_ref_op(meta, map, slot2, true), MUT_REF_U32, O);

        // Two edges from the SAME block `bb0` into `bb1` carrying different `SlotReadRef` args.
        b.terminate(
            bb0,
            RTerm::Switch {
                scrut,
                scrut_ty: U32,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget {
                        block: bb1,
                        args: vec![ref1],
                    },
                }],
                default: BlockTarget {
                    block: bb1,
                    args: vec![ref2],
                },
            },
        );

        let p = b.block_param(bb1, MUT_REF_U32, O);
        let read = b.op(bb1, OpKind::Deref(p), U32, O);
        b.effect(bb1, OpKind::StoreThrough { ptr: p, v: new_val }, O);
        b.terminate(bb1, RTerm::Return(Some(read)));

        let mut func = b.finish();
        func.verify_carriers(&table, native_map_carriers())
            .expect("pre-fold IR must verify");

        assert!(
            !fold_native_map_slot_refs(&mut func, &table),
            "multi-edge Switch to the same target must not fold Deref or StoreThrough"
        );
        assert!(matches!(func.blocks[bb1].plain_ops[0].kind, OpKind::Deref(v) if v == p));
        assert!(matches!(
            func.blocks[bb1].plain_ops[1].kind,
            OpKind::StoreThrough { ptr, v } if ptr == p && v == new_val
        ));
        func.verify_carriers(&table, native_map_carriers())
            .expect("post-fold IR must verify");
    }

    #[test]
    fn backedge_to_entry_block_does_not_treat_block_0_as_single_pred() {
        let table = make_table();
        let meta = tier1_meta();
        let sig = make_sig(vec![MUT_REF_U32, MAP_TY, U32, U32, BOOL], U32);
        let mut b = FuncBuilder::new(test_item(2), sig);
        let p = b.param(MUT_REF_U32, O);
        let map = b.param(MAP_TY, O);
        let key = b.param(U32, O);
        let new_val = b.param(U32, O);
        let cond = b.param(BOOL, O);

        let bb0 = FuncBuilder::ENTRY;
        let bb1 = b.block();
        let bb_exit = b.block();

        let read = b.op(bb0, OpKind::Deref(p), U32, O);
        b.effect(bb0, OpKind::StoreThrough { ptr: p, v: new_val }, O);
        b.terminate(bb0, RTerm::Goto(BlockTarget::bare(bb1)));

        // Single CFG backedge targeting entry block `bb0` carrying a `SlotReadRef`.
        let slot = b.op_with_carrier(
            bb1,
            probe_op(meta, map, key),
            SLOT_TY,
            Carrier::NativeMap,
            O,
        );
        let slot_ref = b.op(bb1, slot_ref_op(meta, map, slot, true), MUT_REF_U32, O);
        b.terminate(
            bb1,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget {
                        block: bb0,
                        args: vec![slot_ref, map, key, new_val, cond],
                    },
                }],
                default: BlockTarget::bare(bb_exit),
            },
        );
        b.terminate(bb_exit, RTerm::Return(Some(read)));

        let mut func = b.finish();
        func.verify_carriers(&table, native_map_carriers())
            .expect("pre-fold IR must verify");

        assert!(
            !fold_native_map_slot_refs(&mut func, &table),
            "backedge to entry block 0 must not fold entry-param Deref or StoreThrough"
        );
        assert!(matches!(func.blocks[bb0].plain_ops[0].kind, OpKind::Deref(v) if v == p));
        assert!(matches!(
            func.blocks[bb0].plain_ops[1].kind,
            OpKind::StoreThrough { ptr, v } if ptr == p && v == new_val
        ));
        func.verify_carriers(&table, native_map_carriers())
            .expect("post-fold IR must verify");
    }

    #[test]
    fn single_edge_propagates_and_folds_deref_and_slot_write_val() {
        let table = make_table();
        let meta = tier1_meta();
        let sig = make_sig(vec![MAP_TY, U32, U32], U32);
        let mut b = FuncBuilder::new(test_item(3), sig);
        let map = b.param(MAP_TY, O);
        let key = b.param(U32, O);
        let new_val = b.param(U32, O);

        let bb0 = FuncBuilder::ENTRY;
        let bb1 = b.block();
        let slot = b.op_with_carrier(
            bb0,
            probe_op(meta, map, key),
            SLOT_TY,
            Carrier::NativeMap,
            O,
        );
        let slot_ref = b.op(bb0, slot_ref_op(meta, map, slot, true), MUT_REF_U32, O);
        b.terminate(
            bb0,
            RTerm::Goto(BlockTarget {
                block: bb1,
                args: vec![slot_ref],
            }),
        );

        let p = b.block_param(bb1, MUT_REF_U32, O);
        let read = b.op(bb1, OpKind::Deref(p), U32, O);
        b.effect(bb1, OpKind::StoreThrough { ptr: p, v: new_val }, O);
        b.terminate(bb1, RTerm::Return(Some(read)));

        let mut func = b.finish();
        func.verify_carriers(&table, native_map_carriers())
            .expect("pre-fold IR must verify");

        assert!(fold_native_map_slot_refs(&mut func, &table));
        assert!(matches!(
            &func.blocks[bb1].plain_ops[0].kind,
            OpKind::NativeMap(op)
                if matches!(op.action, NativeMapAction::SlotReadVal { map: m, slot: s } if m == map && s == slot)
        ));
        assert!(matches!(
            &func.blocks[bb1].plain_ops[1].kind,
            OpKind::NativeMap(op)
                if matches!(op.action, NativeMapAction::SlotWriteVal { map: m, slot: s, val } if m == map && s == slot && val == new_val)
        ));
        func.verify_carriers(&table, native_map_carriers())
            .expect("post-fold IR must verify");
    }

    #[test]
    fn single_edge_folds_unboxed_tier2_store_through_to_insert() {
        let table = make_table();
        let meta = unboxed_js_map_meta();
        let sig = make_sig(vec![MAP_TY, U32, U32], U32);
        let mut b = FuncBuilder::new(test_item(4), sig);
        let map = b.param(MAP_TY, O);
        let key = b.param(U32, O);
        let new_val = b.param(U32, O);

        let bb0 = FuncBuilder::ENTRY;
        let bb1 = b.block();
        let slot = b.op_with_carrier(
            bb0,
            probe_op(meta, map, key),
            SLOT_TY,
            Carrier::NativeMap,
            O,
        );
        let slot_ref = b.op(bb0, slot_ref_op(meta, map, slot, true), MUT_REF_U32, O);
        b.terminate(
            bb0,
            RTerm::Goto(BlockTarget {
                block: bb1,
                args: vec![slot_ref],
            }),
        );

        let p = b.block_param(bb1, MUT_REF_U32, O);
        let read = b.op(bb1, OpKind::Deref(p), U32, O);
        b.effect(bb1, OpKind::StoreThrough { ptr: p, v: new_val }, O);
        b.terminate(bb1, RTerm::Return(Some(read)));

        let mut func = b.finish();
        func.verify_carriers(&table, native_map_carriers())
            .expect("pre-fold IR must verify");

        assert!(fold_native_map_slot_refs(&mut func, &table));
        assert!(matches!(
            &func.blocks[bb1].plain_ops[0].kind,
            OpKind::NativeMap(op)
                if matches!(op.action, NativeMapAction::SlotReadVal { map: m, slot: s } if m == map && s == slot)
        ));
        assert!(matches!(
            &func.blocks[bb1].plain_ops[1].kind,
            OpKind::NativeMap(op)
                if matches!(&op.action, NativeMapAction::Insert { map: m, key: k, val } if *m == map && k.primary_val() == key && *val == new_val)
        ));
        func.verify_carriers(&table, native_map_carriers())
            .expect("post-fold IR must verify");
    }

    #[test]
    fn run_verified_uses_decision_and_preserves_native_map_policy() {
        use mires_jir_ssa::repr::PreAbi;

        let table = make_table();
        let interns = Interns {
            types: table,
            ..Interns::default()
        };
        let meta = unboxed_js_map_meta();
        let sig = make_sig(vec![MAP_TY, U32, U32], U32);
        let mut b = FuncBuilder::new(test_item(5), sig);
        let map = b.param(MAP_TY, O);
        let key = b.param(U32, O);
        let new_val = b.param(U32, O);
        let bb0 = FuncBuilder::ENTRY;
        let slot = b.op_with_carrier(
            bb0,
            probe_op(meta, map, key),
            SLOT_TY,
            Carrier::NativeMap,
            O,
        );
        let slot_ref = b.op(bb0, slot_ref_op(meta, map, slot, true), MUT_REF_U32, O);
        let read = b.op(bb0, OpKind::Deref(slot_ref), U32, O);
        b.effect(
            bb0,
            OpKind::StoreThrough {
                ptr: slot_ref,
                v: new_val,
            },
            O,
        );
        b.terminate(bb0, RTerm::Return(Some(read)));

        let vf: VerifiedFunc<PreAbi> = b
            .finish()
            .into_verified_carriers_with_interns(&interns, native_map_carriers())
            .expect("pre-fold verified");
        let (vf, changed) = run_verified(vf, &interns).expect("first pass commits");
        assert!(changed);
        assert_eq!(vf.carrier_policy(), native_map_carriers());

        // Second pass returns `Decision::Skip(false)` and leaves `FuncMut` clean.
        let (vf2, changed2) = run_verified(vf, &interns).expect("second pass skips cleanly");
        assert!(!changed2);
        assert_eq!(vf2.carrier_policy(), native_map_carriers());
    }

    const OPT_MUT_REF_U32: TypeId = TypeId(6);
    const REF_MUT_REF_U32: TypeId = TypeId(7);

    fn make_table_with_option() -> (Interns, TypeTable) {
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::types::{
            AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, NominalAbi,
            PinnedBoundary, VariantDescriptor, WireEnumRepr,
        };

        let mut interns = Interns::default();
        let none_name = interns.intern_str("None");
        let some_name = interns.intern_str("Some");
        let mut table = make_table();
        let mut opt_desc = TypeDescriptor {
            id: OPT_MUT_REF_U32,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 6,
                },
                args: vec![MUT_REF_U32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: none_name,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: some_name,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: MUT_REF_U32,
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
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(OPT_MUT_REF_U32)
            },
        };
        opt_desc.js.peeled = OPT_MUT_REF_U32;
        table.insert(opt_desc);
        table.insert(TypeDescriptor {
            id: REF_MUT_REF_U32,
            name: None,
            kind: TypeKind::Reference {
                pointee: MUT_REF_U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(REF_MUT_REF_U32)
            },
        });
        interns.types = table.clone();
        (interns, table)
    }

    #[test]
    fn option_merge_rmw_get_mut_folds_tier1_and_unboxed_tier2() {
        use mires_object::jir::semantic::BinaryOp;

        let (_, table) = make_table_with_option();

        for (case_id, meta, use_borrow_deref, expect_insert) in [
            (10u64, tier1_meta(), false, false),
            (11u64, unboxed_js_map_meta(), false, true),
            (12u64, unboxed_js_map_meta(), true, true),
        ] {
            let sig = make_sig(vec![MAP_TY, U32, U32], U32);
            let mut b = FuncBuilder::new(test_item(case_id), sig);
            let map = b.param(MAP_TY, O);
            let key = b.param(U32, O);
            let delta = b.param(U32, O);

            let bb0 = FuncBuilder::ENTRY;
            let bb_hit = b.block();
            let bb_miss = b.block();
            let bb_merge = b.block();
            let bb_some = b.block();
            let bb_none = b.block();

            // `if let Some(v) = map.get_mut(&k) { *v += delta; }`
            let slot = b.op_with_carrier(
                bb0,
                probe_op(meta, map, key),
                SLOT_TY,
                Carrier::NativeMap,
                O,
            );
            let exists = b.op(
                bb0,
                OpKind::NativeMap(Box::new(NativeMapOp {
                    meta,
                    action: NativeMapAction::SlotIsHit { slot },
                })),
                BOOL,
                O,
            );
            b.terminate(
                bb0,
                RTerm::Switch {
                    scrut: exists,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget::bare(bb_hit),
                    }],
                    default: BlockTarget::bare(bb_miss),
                },
            );

            let slot_ref = b.op(bb_hit, slot_ref_op(meta, map, slot, true), MUT_REF_U32, O);
            let some_opt = b.op(
                bb_hit,
                OpKind::Aggregate {
                    ty: OPT_MUT_REF_U32,
                    variant: 1,
                    active_field: None,
                    fields: vec![slot_ref],
                },
                OPT_MUT_REF_U32,
                O,
            );
            b.terminate(
                bb_hit,
                RTerm::Goto(BlockTarget {
                    block: bb_merge,
                    args: vec![some_opt],
                }),
            );

            let none_opt = b.op(
                bb_miss,
                OpKind::Aggregate {
                    ty: OPT_MUT_REF_U32,
                    variant: 0,
                    active_field: None,
                    fields: vec![],
                },
                OPT_MUT_REF_U32,
                O,
            );
            b.terminate(
                bb_miss,
                RTerm::Goto(BlockTarget {
                    block: bb_merge,
                    args: vec![none_opt],
                }),
            );

            let opt_param = b.block_param(bb_merge, OPT_MUT_REF_U32, O);
            let disc = b.op(bb_merge, OpKind::Discriminant(opt_param), U32, O);
            b.terminate(
                bb_merge,
                RTerm::Switch {
                    scrut: disc,
                    scrut_ty: U32,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget::bare(bb_some),
                    }],
                    default: BlockTarget::bare(bb_none),
                },
            );

            let unpacked = if use_borrow_deref {
                let ref_to_slot_ref = b.op(
                    bb_some,
                    OpKind::BorrowView {
                        root: Root::Value(opt_param),
                        path: vec![
                            Proj::Downcast { variant: 1 },
                            Proj::Field {
                                field: 0,
                                ty: MUT_REF_U32,
                            },
                        ],
                        mutable: false,
                    },
                    REF_MUT_REF_U32,
                    O,
                );
                b.op(bb_some, OpKind::Deref(ref_to_slot_ref), MUT_REF_U32, O)
            } else {
                b.op(
                    bb_some,
                    OpKind::Field {
                        base: opt_param,
                        variant: Some(1),
                        field: 0,
                    },
                    MUT_REF_U32,
                    O,
                )
            };
            let cur = b.op(bb_some, OpKind::Deref(unpacked), U32, O);
            let next = b.op(
                bb_some,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: cur,
                    r: delta,
                    ty: U32,
                },
                U32,
                O,
            );
            b.effect(
                bb_some,
                OpKind::StoreThrough {
                    ptr: unpacked,
                    v: next,
                },
                O,
            );
            b.terminate(bb_some, RTerm::Return(Some(next)));
            b.terminate(bb_none, RTerm::Return(Some(delta)));

            let mut func = b.finish();
            func.verify_carriers(&table, native_map_carriers())
                .expect("pre-fold Option-merge RMW IR must verify");

            assert!(
                fold_native_map_slot_refs(&mut func, &table),
                "case {case_id}: Option-merge RMW get_mut must fold"
            );
            let RTerm::Return(Some(ret_next)) = func.blocks[bb_some].term else {
                panic!("case {case_id}: bb_some must still return the incremented value");
            };
            let some_ops = &func.blocks[bb_some].plain_ops;
            assert!(
                some_ops.iter().any(|o| matches!(
                    &o.kind,
                    OpKind::NativeMap(nm)
                        if matches!(nm.action, NativeMapAction::SlotReadVal { map: m, slot: s } if m == map && s == slot)
                )),
                "case {case_id}: Deref(*v) must fold to SlotReadVal"
            );
            if expect_insert {
                assert!(
                    some_ops.iter().any(|o| matches!(
                        &o.kind,
                        OpKind::NativeMap(nm)
                            if matches!(&nm.action, NativeMapAction::Insert { map: m, key: k, val } if *m == map && k.primary_val() == key && *val == ret_next)
                    )),
                    "case {case_id}: unboxed Tier-2 StoreThrough(*v = next) must fold to Insert"
                );
            } else {
                assert!(
                    some_ops.iter().any(|o| matches!(
                        &o.kind,
                        OpKind::NativeMap(nm)
                            if matches!(nm.action, NativeMapAction::SlotWriteVal { map: m, slot: s, val } if m == map && s == slot && val == ret_next)
                    )),
                    "case {case_id}: Tier-1 StoreThrough(*v = next) must fold to SlotWriteVal"
                );
            }
            func.verify_carriers(&table, native_map_carriers())
                .expect("post-fold Option-merge RMW IR must verify");
            assert!(
                !has_slot_read_ref(&func),
                "case {case_id}: jump-threading bb_merge must eliminate dead SlotReadRef completely"
            );
        }
    }

    #[test]
    fn option_merge_copied_get_threads_merge_and_eliminates_slot_read_ref() {
        let (_, table) = make_table_with_option();
        let meta = unboxed_js_map_meta();
        let sig = make_sig(vec![MAP_TY, U32, U32], U32);
        let mut b = FuncBuilder::new(test_item(30), sig);
        let map = b.param(MAP_TY, O);
        let key = b.param(U32, O);
        let fallback = b.param(U32, O);

        let bb0 = FuncBuilder::ENTRY;
        let bb_hit = b.block();
        let bb_miss = b.block();
        let bb_merge = b.block();
        let bb_some = b.block();
        let bb_none = b.block();

        let slot = b.op_with_carrier(
            bb0,
            probe_op(meta, map, key),
            SLOT_TY,
            Carrier::NativeMap,
            O,
        );
        let exists = b.op(
            bb0,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta,
                action: NativeMapAction::SlotIsHit { slot },
            })),
            BOOL,
            O,
        );
        b.terminate(
            bb0,
            RTerm::Switch {
                scrut: exists,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(bb_hit),
                }],
                default: BlockTarget::bare(bb_miss),
            },
        );

        let slot_ref = b.op(bb_hit, slot_ref_op(meta, map, slot, false), MUT_REF_U32, O);
        let some_opt = b.op(
            bb_hit,
            OpKind::Aggregate {
                ty: OPT_MUT_REF_U32,
                variant: 1,
                active_field: None,
                fields: vec![slot_ref],
            },
            OPT_MUT_REF_U32,
            O,
        );
        b.terminate(
            bb_hit,
            RTerm::Goto(BlockTarget {
                block: bb_merge,
                args: vec![some_opt],
            }),
        );

        let none_opt = b.op(
            bb_miss,
            OpKind::Aggregate {
                ty: OPT_MUT_REF_U32,
                variant: 0,
                active_field: None,
                fields: vec![],
            },
            OPT_MUT_REF_U32,
            O,
        );
        b.terminate(
            bb_miss,
            RTerm::Goto(BlockTarget {
                block: bb_merge,
                args: vec![none_opt],
            }),
        );

        let opt_param = b.block_param(bb_merge, OPT_MUT_REF_U32, O);
        let disc = b.op(bb_merge, OpKind::Discriminant(opt_param), U32, O);
        b.terminate(
            bb_merge,
            RTerm::Switch {
                scrut: disc,
                scrut_ty: U32,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(bb_some),
                }],
                default: BlockTarget::bare(bb_none),
            },
        );

        let unpacked = b.op(
            bb_some,
            OpKind::Field {
                base: opt_param,
                variant: Some(1),
                field: 0,
            },
            MUT_REF_U32,
            O,
        );
        let val = b.op(bb_some, OpKind::Deref(unpacked), U32, O);
        b.effect(
            bb_some,
            OpKind::Drop {
                root: Root::Value(opt_param),
                path: vec![],
                glue: DropGlue::None,
            },
            O,
        );
        b.terminate(bb_some, RTerm::Return(Some(val)));
        b.terminate(bb_none, RTerm::Return(Some(fallback)));

        let mut func = b.finish();
        func.verify_carriers(&table, native_map_carriers())
            .expect("pre-fold copied get IR must verify");

        assert!(fold_native_map_slot_refs(&mut func, &table));
        assert!(
            !has_slot_read_ref(&func),
            "copied get must eliminate SlotReadRef completely"
        );
        assert!(matches!(
            func.blocks[bb_hit].term,
            RTerm::Goto(BlockTarget { block, .. }) if block == bb_some
        ));
        assert!(matches!(
            func.blocks[bb_miss].term,
            RTerm::Goto(BlockTarget { block, .. }) if block == bb_none
        ));
        assert!(func.blocks[bb_some].plain_ops.iter().any(|o| matches!(
            &o.kind,
            OpKind::NativeMap(nm)
                if matches!(nm.action, NativeMapAction::SlotReadVal { map: m, slot: s } if m == map && s == slot)
        )));
        func.verify_carriers(&table, native_map_carriers())
            .expect("post-fold copied get IR must verify");
    }

    #[test]
    fn option_merge_is_some_without_deref_threads_and_escapes_fail_closed() {
        let (_, table) = make_table_with_option();
        let meta = unboxed_js_map_meta();

        let run_case = |escape_opt: bool, merge_side_effect: bool| -> (bool, bool) {
            let ret_ty = if escape_opt { OPT_MUT_REF_U32 } else { U32 };
            let sig = make_sig(vec![MAP_TY, U32], ret_ty);
            let mut b = FuncBuilder::new(
                test_item(if escape_opt {
                    31
                } else if merge_side_effect {
                    32
                } else {
                    33
                }),
                sig,
            );
            let map = b.param(MAP_TY, O);
            let key = b.param(U32, O);

            let bb0 = FuncBuilder::ENTRY;
            let bb_hit = b.block();
            let bb_miss = b.block();
            let bb_merge = b.block();
            let bb_some = b.block();
            let bb_none = b.block();

            let slot = b.op_with_carrier(
                bb0,
                probe_op(meta, map, key),
                SLOT_TY,
                Carrier::NativeMap,
                O,
            );
            let exists = b.op(
                bb0,
                OpKind::NativeMap(Box::new(NativeMapOp {
                    meta,
                    action: NativeMapAction::SlotIsHit { slot },
                })),
                BOOL,
                O,
            );
            b.terminate(
                bb0,
                RTerm::Switch {
                    scrut: exists,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget::bare(bb_hit),
                    }],
                    default: BlockTarget::bare(bb_miss),
                },
            );

            let slot_ref = b.op(bb_hit, slot_ref_op(meta, map, slot, false), MUT_REF_U32, O);
            let some_opt = b.op(
                bb_hit,
                OpKind::Aggregate {
                    ty: OPT_MUT_REF_U32,
                    variant: 1,
                    active_field: None,
                    fields: vec![slot_ref],
                },
                OPT_MUT_REF_U32,
                O,
            );
            b.terminate(
                bb_hit,
                RTerm::Goto(BlockTarget {
                    block: bb_merge,
                    args: vec![some_opt],
                }),
            );

            let none_opt = b.op(
                bb_miss,
                OpKind::Aggregate {
                    ty: OPT_MUT_REF_U32,
                    variant: 0,
                    active_field: None,
                    fields: vec![],
                },
                OPT_MUT_REF_U32,
                O,
            );
            b.terminate(
                bb_miss,
                RTerm::Goto(BlockTarget {
                    block: bb_merge,
                    args: vec![none_opt],
                }),
            );

            let opt_param = b.block_param(bb_merge, OPT_MUT_REF_U32, O);
            if merge_side_effect {
                b.effect(
                    bb_merge,
                    OpKind::NativeMap(Box::new(NativeMapOp {
                        meta,
                        action: NativeMapAction::Clear { map },
                    })),
                    O,
                );
            }
            let disc = b.op(bb_merge, OpKind::Discriminant(opt_param), U32, O);
            b.terminate(
                bb_merge,
                RTerm::Switch {
                    scrut: disc,
                    scrut_ty: U32,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget::bare(bb_some),
                    }],
                    default: BlockTarget::bare(bb_none),
                },
            );

            if escape_opt {
                b.terminate(bb_some, RTerm::Return(Some(opt_param)));
                b.terminate(bb_none, RTerm::Return(Some(opt_param)));
            } else {
                b.terminate(bb_some, RTerm::Return(Some(key)));
                b.terminate(bb_none, RTerm::Return(Some(key)));
            }

            let mut func = b.finish();
            func.verify_carriers(&table, native_map_carriers())
                .expect("pre-fold IR must verify");
            let changed = fold_native_map_slot_refs(&mut func, &table);
            func.verify_carriers(&table, native_map_carriers())
                .expect("post-fold IR must verify");
            (changed, has_slot_read_ref(&func))
        };

        assert_eq!(
            run_case(false, false),
            (true, false),
            "pure is_some OptionMerge must jump-thread and eliminate SlotReadRef"
        );
        assert_eq!(
            run_case(true, false),
            (false, true),
            "escaping Option<&T> must fail closed"
        );
        assert_eq!(
            run_case(false, true),
            (false, true),
            "side effect in merge_bb must fail closed"
        );
    }

    #[test]
    fn option_merge_inner_diamond_folds_and_rehash_barrier_fails_closed() {
        use mires_object::jir::semantic::BinaryOp;

        let (_, table) = make_table_with_option();
        let meta = unboxed_js_map_meta();

        let build_and_fold = |with_barrier: bool| -> bool {
            let sig = make_sig(vec![MAP_TY, U32, U32, BOOL], U32);
            let mut b = FuncBuilder::new(test_item(if with_barrier { 21 } else { 20 }), sig);
            let map = b.param(MAP_TY, O);
            let key = b.param(U32, O);
            let delta = b.param(U32, O);
            let cond = b.param(BOOL, O);

            let bb0 = FuncBuilder::ENTRY;
            let bb_hit = b.block();
            let bb_miss = b.block();
            let bb_merge = b.block();
            let bb_some = b.block();
            let bb_then = b.block();
            let bb_else = b.block();
            let bb_join = b.block();
            let bb_none = b.block();

            let slot = b.op_with_carrier(
                bb0,
                probe_op(meta, map, key),
                SLOT_TY,
                Carrier::NativeMap,
                O,
            );
            let exists = b.op(
                bb0,
                OpKind::NativeMap(Box::new(NativeMapOp {
                    meta,
                    action: NativeMapAction::SlotIsHit { slot },
                })),
                BOOL,
                O,
            );
            b.terminate(
                bb0,
                RTerm::Switch {
                    scrut: exists,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget::bare(bb_hit),
                    }],
                    default: BlockTarget::bare(bb_miss),
                },
            );

            let slot_ref = b.op(bb_hit, slot_ref_op(meta, map, slot, true), MUT_REF_U32, O);
            let some_opt = b.op(
                bb_hit,
                OpKind::Aggregate {
                    ty: OPT_MUT_REF_U32,
                    variant: 1,
                    active_field: None,
                    fields: vec![slot_ref],
                },
                OPT_MUT_REF_U32,
                O,
            );
            b.terminate(
                bb_hit,
                RTerm::Goto(BlockTarget {
                    block: bb_merge,
                    args: vec![some_opt],
                }),
            );

            let none_opt = b.op(
                bb_miss,
                OpKind::Aggregate {
                    ty: OPT_MUT_REF_U32,
                    variant: 0,
                    active_field: None,
                    fields: vec![],
                },
                OPT_MUT_REF_U32,
                O,
            );
            b.terminate(
                bb_miss,
                RTerm::Goto(BlockTarget {
                    block: bb_merge,
                    args: vec![none_opt],
                }),
            );

            let opt_param = b.block_param(bb_merge, OPT_MUT_REF_U32, O);
            let disc = b.op(bb_merge, OpKind::Discriminant(opt_param), U32, O);
            b.terminate(
                bb_merge,
                RTerm::Switch {
                    scrut: disc,
                    scrut_ty: U32,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget::bare(bb_some),
                    }],
                    default: BlockTarget::bare(bb_none),
                },
            );

            let v_ref = b.op(
                bb_some,
                OpKind::Field {
                    base: opt_param,
                    variant: Some(1),
                    field: 0,
                },
                MUT_REF_U32,
                O,
            );
            b.terminate(
                bb_some,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget::bare(bb_then),
                    }],
                    default: BlockTarget::bare(bb_else),
                },
            );

            if with_barrier {
                b.effect(
                    bb_then,
                    OpKind::NativeMap(Box::new(NativeMapOp {
                        meta,
                        action: NativeMapAction::Clear { map },
                    })),
                    O,
                );
            }
            b.terminate(
                bb_then,
                RTerm::Goto(BlockTarget {
                    block: bb_join,
                    args: vec![delta],
                }),
            );
            b.terminate(
                bb_else,
                RTerm::Goto(BlockTarget {
                    block: bb_join,
                    args: vec![key],
                }),
            );

            let addend = b.block_param(bb_join, U32, O);
            let cur = b.op(bb_join, OpKind::Deref(v_ref), U32, O);
            let next = b.op(
                bb_join,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: cur,
                    r: addend,
                    ty: U32,
                },
                U32,
                O,
            );
            b.effect(
                bb_join,
                OpKind::StoreThrough {
                    ptr: v_ref,
                    v: next,
                },
                O,
            );
            b.terminate(bb_join, RTerm::Return(Some(next)));
            b.terminate(bb_none, RTerm::Return(Some(delta)));

            let mut func = b.finish();
            func.verify_carriers(&table, native_map_carriers())
                .expect("pre-fold diamond IR must verify");
            let folded = fold_native_map_slot_refs(&mut func, &table);
            func.verify_carriers(&table, native_map_carriers())
                .expect("post-fold diamond IR must verify");
            folded
        };

        assert!(
            build_and_fold(false),
            "barrier-free inner diamond after Option-merge must fold"
        );
        assert!(
            !build_and_fold(true),
            "rehash barrier on one arm of inner diamond must fail closed"
        );
    }
}
