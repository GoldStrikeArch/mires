//! Partial escape analysis: the `sroa` pass on the JIR lane.
//!
//! An *object node* is one aggregate value the SSA builder made: the result of an `Aggregate`, of
//! a `Const` aggregate tree, of a `Copy` (a fresh node over the same field values) or a `Move` (the
//! same node), and every block parameter of a scalarizable type ([`super::candidates`]). A node
//! either **escapes** — some use needs a real JavaScript object — or it does not, and then it is
//! replaced by its fields and never built at all.
//!
//! # Whole-object escape, with one exception at merges
//!
//! The decision is per object, not per program point: one monotone fixpoint over "escapes", then
//! one rewrite. An escaping object is left exactly as the builder made it, and the output is
//! plain JIR-R — a scalarized aggregate simply disappears. The one exception (D11a) is the
//! merge: a virtual node passed as a block argument into a parameter that is real — escaped for
//! its own reasons, of another shape or variant, or not a node at all — no longer escapes with
//! it. The edge *materializes* the node instead: an `Aggregate` over its current field values,
//! built in the predecessor, a by-value snapshot exactly like the scalar edge arguments a
//! virtual merge already passes. General late materialization and re-virtualization stay a later
//! phase's.
//!
//! Everything the analysis does not recognise escapes. Correctness never depends on the escape
//! set: escaping is the baseline, so a rule that is too coarse costs size and nothing else.
//!
//! # What is tracked
//!
//! A node's field may hold *another* node — `Some((a, b))` is an `Option` node over a tuple node —
//! and then reading that field is an alias rather than a value. Nesting is deliberately shallow:
//! the nested node escapes as soon as its slot is written, borrowed, or crosses a block parameter,
//! so a slot that holds a node holds the same one everywhere.
//!
//! Beside the nodes themselves, a *tracked view* is a `BorrowView` rooted at a node with an empty
//! path (a reference to the whole object) or a one-`Field` path (a reference to one field, behind
//! the node's `Downcast` when it is an enum), and a
//! `BorrowView` through such a view (`[Deref, Field]`, which is how `(*r).f = v` is spelled).
//! `Deref` of a view reads what it names, `StoreThrough` writes it, and `Copy`/`Move` alias it. A
//! `RawView` root is never tracked, and a view used as a block argument escapes its node.
//!
//! # The rewrite
//!
//! Blocks are walked in reverse postorder with a per-block state mapping each live node to its
//! field values. A merge takes the field value all predecessors agree on, or a new block parameter;
//! a loop header optimistically takes a parameter per field of every live node, and `opt::dce`'s
//! trivial-parameter removal deletes the invariant ones. The result is built with a `FuncBuilder`
//! rather than edited in place, and the pipeline verifies it afterwards.

use std::collections::{BTreeMap, BTreeSet};

use crate::jir::origin::OriginId;
use crate::jir::repr::{
    BlockTarget, Carrier, CellId, Func, FuncBuilder, InvokeOp, Op, OpKind, Proj, RBlockId, RTerm,
    Root, SwitchCase, ValueId,
};
use crate::jir::semantic::{BinaryOp, CastKind, ConstTree, DropGlue, TypeId};
use crate::jir::types::{AdtKind, EnumRepr, IntWidth, TypeKind, TypeTable};

use super::candidates;
use super::cfg::{mask, Cfg, CfgReach};
use super::copy_elide::RefTypeCache;

/// What the pass saw in one function.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PeaStats {
    /// Candidate object nodes found.
    pub objects: u32,
    /// Nodes that were replaced by their fields.
    pub scalarized: u32,
    /// Nodes the escape fixpoint proved escaping, which stay exactly as they were.
    pub escaped: u32,
    /// Block parameters the rewrite introduced for per-field merges.
    pub params_added: u32,
    /// Whether an auxiliary rewrite (copy elision, slice-view forwarding, or pure-op sinking)
    /// modified the function even when zero object nodes were scalarized.
    pub aux_changed: bool,
}

impl PeaStats {
    /// Whether any part of the partial-escape pass modified the function.
    #[inline]
    pub const fn changed(&self) -> bool {
        self.scalarized > 0 || self.aux_changed
    }
}

mod copy_elide;
mod slice_sink;

/// Scalarizes every non-escaping aggregate of `func`, in place.
pub fn run(func: &mut Func, table: &TypeTable) -> PeaStats {
    let mut ref_cache = RefTypeCache::default();
    let cfg = Cfg::of(func);
    let mut reach_cache: Option<CfgReach<'_>> = None;
    let mut aux_changed = slice_sink::forward_slice_views(func, table, &cfg, false);
    aux_changed |= copy_elide::elide_non_scalarizable_copies(
        func,
        table,
        &cfg,
        &mut reach_cache,
        &mut ref_cache,
    );

    let analysis = Analysis::of(func, table, &cfg);
    let objects = analysis.nodes.len() as u32;
    let escaped = analysis.escaped.len() as u32;
    let mut stats = PeaStats {
        objects,
        scalarized: objects - escaped,
        escaped,
        params_added: 0,
        aux_changed: false,
    };
    let mut rebuilt_cfg: Option<Cfg> = None;
    if stats.scalarized > 0 {
        match rewrite(func, table, &analysis, &cfg) {
            Some((built, params_added)) => {
                *func = built;
                stats.params_added = params_added;
                unbox_cells(func, table);
                reach_cache = None;
                rebuilt_cfg = Some(Cfg::of(func));
            }
            // The rewrite found the function in a shape it does not model. Doing nothing is always
            // correct here, so the function is left exactly as the builder made it.
            None => {
                stats.scalarized = 0;
                stats.escaped = objects;
            }
        }
    }
    let final_cfg = match &rebuilt_cfg {
        Some(new_cfg) => {
            let mut new_reach: Option<CfgReach<'_>> = None;
            aux_changed |= copy_elide::elide_cross_block_copies(
                func,
                table,
                new_cfg,
                &mut new_reach,
                &mut ref_cache,
            );
            new_cfg
        }
        None => {
            aux_changed |= copy_elide::elide_cross_block_copies(
                func,
                table,
                &cfg,
                &mut reach_cache,
                &mut ref_cache,
            );
            &cfg
        }
    };
    aux_changed |= slice_sink::forward_slice_views(func, table, final_cfg, true);
    aux_changed |= slice_sink::sink_pure_ops(func, table, final_cfg);
    stats.aux_changed = aux_changed;
    debug_assert_eq!(stats.scalarized + stats.escaped, stats.objects);
    stats
}

type CellProjStep = (Option<u32>, u32, TypeId);

/// Extends a cell projection chain (`(downcast_variant, field_index, field_ty)`) with pure
/// `Downcast`/`Field` steps over direct, non-cloned values.
fn extend_cell_proj(
    table: &TypeTable,
    start_ty: TypeId,
    start_steps: &[CellProjStep],
    proj: &[Proj],
) -> Option<(Vec<CellProjStep>, TypeId)> {
    let mut steps = start_steps.to_vec();
    let mut cur_ty = start_ty;
    let mut pending_variant: Option<u32> = None;
    for step in proj {
        match *step {
            Proj::Downcast { variant } => {
                if pending_variant.is_some() {
                    return None;
                }
                let peeled = table.peeled(cur_ty);
                if !matches!(
                    table.get(peeled).map(|d| &d.kind),
                    Some(TypeKind::Adt {
                        kind: AdtKind::Enum { .. },
                        ..
                    })
                ) {
                    return None;
                }
                pending_variant = Some(variant);
            }
            Proj::Field { field, ty } => {
                let peeled = table.peeled(cur_ty);
                match table.get(peeled).map(|d| &d.kind) {
                    Some(TypeKind::Adt {
                        kind: AdtKind::Struct { .. } | AdtKind::Enum { .. },
                        ..
                    })
                    | Some(TypeKind::Tuple(_)) => {}
                    _ => return None,
                }
                let desc = table.field(cur_ty, pending_variant, field)?;
                if desc.ty != ty || table.is_indirect(ty) || table.needs_clone(ty) {
                    return None;
                }
                steps.push((pending_variant.take(), field, ty));
                cur_ty = ty;
            }
            _ => return None,
        }
    }
    if pending_variant.is_some() {
        return None;
    }
    Some((steps, cur_ty))
}

fn record_cell_alias(
    func: &Func,
    table: &TypeTable,
    res: Option<ValueId>,
    target: (Vec<CellProjStep>, TypeId),
    aliases: &mut BTreeMap<ValueId, (Vec<CellProjStep>, TypeId)>,
    queue: &mut Vec<ValueId>,
) -> bool {
    let Some(res) = res else {
        return true;
    };
    let res_def = func.values[res];
    if res_def.carrier != Carrier::Baseline || table.pointee(res_def.ty) != Some(target.1) {
        return false;
    }
    if let std::collections::btree_map::Entry::Vacant(slot) = aliases.entry(res) {
        slot.insert(target);
        queue.push(res);
    }
    true
}

struct NonEmptyProj {
    first: CellProjStep,
    rest: Vec<CellProjStep>,
}

enum CellRewrite {
    Load(CellId),
    ProjectedLoad {
        cell: CellId,
        cell_ty: TypeId,
        steps: NonEmptyProj,
    },
    Store {
        cell: CellId,
        v: ValueId,
    },
}

/// Promotes `BorrowView { root: Root::Cell(c), path }` (empty path or pure `Downcast`/`Field`
/// projections) whose only uses (including `Copy`/`Move` aliases and `[Proj::Deref, ...]`
/// reborrows/projections) are `Deref`/`StoreThrough` into direct `CellLoad(c)` (+ `Field` chain)
/// or `CellStore { cell: c, v }` ops for direct, non-cloned cell types (including `NullNiche`
/// enums such as `Option<Ordering>`).
///
/// Dead `BorrowView` / alias ops are left unused for `dce` to sweep so `Func::verify` stays valid.
pub(crate) fn promote_cell_borrows(func: &mut Func, table: &TypeTable) -> bool {
    let mut term_uses: BTreeSet<ValueId> = BTreeSet::new();
    let mut value_uses: BTreeMap<ValueId, Vec<(RBlockId, usize)>> = BTreeMap::new();
    for (block_id, block) in func.blocks.iter_enumerated() {
        block.term.for_each_use(|v| {
            term_uses.insert(v);
        });
        for (op_idx, op) in block.all_ops().enumerate() {
            op.kind.for_each_use(|v| {
                let list = value_uses.entry(v).or_default();
                if list.last().copied() != Some((block_id, op_idx)) {
                    list.push((block_id, op_idx));
                }
            });
        }
    }

    let mut rewrites: BTreeMap<(RBlockId, usize), CellRewrite> = BTreeMap::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            let OpKind::BorrowView {
                root: Root::Cell(cell),
                path,
                ..
            } = &op.kind
            else {
                continue;
            };
            let Some(root_val) = op.result else {
                continue;
            };
            let Some(cell_def) = func.cells.get(*cell) else {
                continue;
            };
            let cell_ty = cell_def.ty;
            if table.is_indirect(cell_ty) || table.needs_clone(cell_ty) {
                continue;
            }
            let Some((root_steps, root_ty)) = (if path.is_empty() {
                Some((Vec::new(), cell_ty))
            } else {
                extend_cell_proj(table, cell_ty, &[], path)
            }) else {
                continue;
            };
            let root_def = func.values[root_val];
            if root_def.carrier != Carrier::Baseline || table.pointee(root_def.ty) != Some(root_ty)
            {
                continue;
            }

            let mut aliases: BTreeMap<ValueId, (Vec<CellProjStep>, TypeId)> = BTreeMap::new();
            let mut queue: Vec<ValueId> = Vec::new();
            aliases.insert(root_val, (root_steps, root_ty));
            queue.push(root_val);
            let mut derefs: Vec<(RBlockId, usize, Vec<CellProjStep>)> = Vec::new();
            let mut stores: Vec<(RBlockId, usize, ValueId)> = Vec::new();
            let mut ok = true;

            while let Some(ptr) = queue.pop() {
                if term_uses.contains(&ptr) {
                    ok = false;
                    break;
                }
                let Some((ptr_steps, ptr_ty)) = aliases.get(&ptr).cloned() else {
                    continue;
                };
                let Some(uses) = value_uses.get(&ptr) else {
                    continue;
                };
                for &(b_id, o_idx) in uses {
                    let Some(use_op) = func.blocks[b_id].op(o_idx) else {
                        ok = false;
                        break;
                    };
                    match &use_op.kind {
                        OpKind::Copy(src)
                        | OpKind::Move(src)
                        | OpKind::Cast {
                            kind: CastKind::PtrToPtr | CastKind::Subtype,
                            v: src,
                            ..
                        } if *src == ptr => {
                            if !record_cell_alias(
                                func,
                                table,
                                use_op.result,
                                (ptr_steps.clone(), ptr_ty),
                                &mut aliases,
                                &mut queue,
                            ) {
                                ok = false;
                                break;
                            }
                        }
                        OpKind::BorrowView {
                            root: Root::Value(src),
                            path,
                            ..
                        } if *src == ptr => {
                            let [Proj::Deref, rest @ ..] = path.as_slice() else {
                                ok = false;
                                break;
                            };
                            let Some(next) = (if rest.is_empty() {
                                Some((ptr_steps.clone(), ptr_ty))
                            } else {
                                extend_cell_proj(table, ptr_ty, &ptr_steps, rest)
                            }) else {
                                ok = false;
                                break;
                            };
                            if !record_cell_alias(
                                func,
                                table,
                                use_op.result,
                                next,
                                &mut aliases,
                                &mut queue,
                            ) {
                                ok = false;
                                break;
                            }
                        }
                        OpKind::Deref(p) if *p == ptr => {
                            if let Some(res) = use_op.result {
                                let res_def = func.values[res];
                                if res_def.ty != ptr_ty || res_def.carrier != Carrier::Baseline {
                                    ok = false;
                                    break;
                                }
                            } else if !ptr_steps.is_empty() {
                                ok = false;
                                break;
                            }
                            derefs.push((b_id, o_idx, ptr_steps.clone()));
                        }
                        OpKind::StoreThrough { ptr: p, v }
                            if *p == ptr && *v != ptr && ptr_steps.is_empty() =>
                        {
                            let val_def = func.values[*v];
                            if val_def.ty != cell_ty || val_def.carrier != Carrier::Baseline {
                                ok = false;
                                break;
                            }
                            stores.push((b_id, o_idx, *v));
                        }
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok {
                    break;
                }
            }

            if !ok || (derefs.is_empty() && stores.is_empty()) {
                continue;
            }
            for (b_id, o_idx, steps) in derefs {
                let mut iter = steps.into_iter();
                let rw = match iter.next() {
                    None => CellRewrite::Load(*cell),
                    Some(first) => CellRewrite::ProjectedLoad {
                        cell: *cell,
                        cell_ty,
                        steps: NonEmptyProj {
                            first,
                            rest: iter.collect(),
                        },
                    },
                };
                rewrites.insert((b_id, o_idx), rw);
            }
            for (b_id, o_idx, v) in stores {
                rewrites.insert((b_id, o_idx), CellRewrite::Store { cell: *cell, v });
            }
        }
    }

    if rewrites.is_empty() {
        return false;
    }
    let mut by_block: BTreeMap<RBlockId, BTreeMap<usize, CellRewrite>> = BTreeMap::new();
    for ((b_id, o_idx), rw) in rewrites {
        by_block.entry(b_id).or_default().insert(o_idx, rw);
    }
    for (b_id, block_rws) in by_block {
        let old_ops = std::mem::take(&mut func.blocks[b_id].plain_ops);
        let mut new_ops = Vec::with_capacity(old_ops.len() + block_rws.len() * 2);
        for (o_idx, mut op) in old_ops.into_iter().enumerate() {
            match block_rws.get(&o_idx) {
                None => new_ops.push(op),
                Some(CellRewrite::Load(cell)) => {
                    op.kind = OpKind::CellLoad(*cell);
                    new_ops.push(op);
                }
                Some(CellRewrite::Store { cell, v }) => {
                    op.kind = OpKind::CellStore { cell: *cell, v: *v };
                    new_ops.push(op);
                }
                Some(CellRewrite::ProjectedLoad {
                    cell,
                    cell_ty,
                    steps,
                }) => {
                    let origin = op.origin;
                    let load_id = func.push_value(*cell_ty, Carrier::Baseline, origin);
                    new_ops.push(Op {
                        result: Some(load_id),
                        origin,
                        kind: OpKind::CellLoad(*cell),
                    });
                    let mut cur = load_id;
                    let (last_variant, last_field) = match steps.rest.split_last() {
                        None => (steps.first.0, steps.first.1),
                        Some((&(last_variant, last_field, _), middle)) => {
                            for &(variant, field, step_ty) in
                                std::iter::once(&steps.first).chain(middle.iter())
                            {
                                let mid = func.push_value(step_ty, Carrier::Baseline, origin);
                                new_ops.push(Op {
                                    result: Some(mid),
                                    origin,
                                    kind: OpKind::Field {
                                        base: cur,
                                        variant,
                                        field,
                                    },
                                });
                                cur = mid;
                            }
                            (last_variant, last_field)
                        }
                    };
                    op.kind = OpKind::Field {
                        base: cur,
                        variant: last_variant,
                        field: last_field,
                    };
                    new_ops.push(op);
                }
            }
        }
        func.blocks[b_id].plain_ops = new_ops;
    }
    guard_mutated_param_cells(func, table);
    true
}

/// Computes the set of strictly acyclic diverging cold blocks (panic/throw/unreachable regions):
/// every path starting at a marked block terminates in finitely many steps at `RTerm::Unreachable`
/// or `RTerm::Throw(_)` without ever reaching `RTerm::Return(_)` or any loop cycle.
fn cold_diverging_blocks(func: &Func) -> Vec<bool> {
    let n = func.blocks.len();
    let mut cold = vec![false; n];
    if n <= 1 {
        return cold;
    }
    for (id, block) in func.blocks.iter_enumerated() {
        if id != FuncBuilder::ENTRY && matches!(block.term, RTerm::Unreachable | RTerm::Throw(_)) {
            cold[id.0 as usize] = true;
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for (id, block) in func.blocks.iter_enumerated() {
            if id == FuncBuilder::ENTRY || cold[id.0 as usize] {
                continue;
            }
            let mut has_succ = false;
            let mut all_cold = true;
            block.term.for_each_succ(|succ| {
                has_succ = true;
                if !cold[succ.0 as usize] {
                    all_cold = false;
                }
            });
            if has_succ && all_cold {
                cold[id.0 as usize] = true;
                changed = true;
            }
        }
    }
    cold
}

/// Returns true if any block in `targets` can reach another distinct block in `targets`.
fn targets_can_reach_each_other(func: &Func, targets: &BTreeMap<RBlockId, usize>) -> bool {
    if targets.len() <= 1 {
        return false;
    }
    let mut visited = vec![false; func.blocks.len()];
    let mut stack = Vec::new();
    for &start in targets.keys() {
        visited.fill(false);
        stack.clear();
        func.blocks[start].term.for_each_succ(|succ| {
            if !visited[succ.0 as usize] {
                visited[succ.0 as usize] = true;
                stack.push(succ);
            }
        });
        while let Some(bb) = stack.pop() {
            if targets.contains_key(&bb) {
                return true;
            }
            func.blocks[bb].term.for_each_succ(|succ| {
                if !visited[succ.0 as usize] {
                    visited[succ.0 as usize] = true;
                    stack.push(succ);
                }
            });
        }
    }
    false
}

/// Splits boxed cells that are accessed on hot paths but ONLY immutably borrowed inside acyclic
/// cold diverging (panic/throw/unreachable) blocks.
///
/// For each cold borrow block, materializes a fresh boxed snapshot cell (`cold_cell`) right before
/// the first borrow of the hot cell and rewrites all `BorrowView`/`RawView` roots in that cold
/// block to `cold_cell`. The hot cell then has zero `Root::Cell` borrows left and is immediately
/// unboxed by [`unbox_cells`], while the cold snapshot box is sunk into the cold panic block.
fn sink_cold_cell_borrows(func: &mut Func, table: &TypeTable) -> bool {
    let cold = cold_diverging_blocks(func);
    if !cold.iter().any(|&is_cold| is_cold) {
        return false;
    }

    let num_cells = func.cells.len();
    let mut has_hot_access = vec![false; num_cells];
    let mut disqualified = vec![false; num_cells];
    let mut cold_borrows: Vec<BTreeMap<RBlockId, usize>> = vec![BTreeMap::new(); num_cells];

    for (id, cell) in func.cells.iter_enumerated() {
        if !cell.boxed || table.is_indirect(cell.ty) || table.needs_clone(cell.ty) {
            disqualified[id.0 as usize] = true;
        }
    }

    for (bb_id, block) in func.blocks.iter_enumerated() {
        let is_cold = cold[bb_id.0 as usize];
        let plain_len = block.plain_ops.len();
        for (op_idx, op) in block.all_ops().enumerate() {
            match &op.kind {
                OpKind::CellLoad(cell) => {
                    if !is_cold {
                        has_hot_access[cell.0 as usize] = true;
                    }
                }
                OpKind::CellStore { cell, .. } => {
                    if is_cold {
                        disqualified[cell.0 as usize] = true;
                    } else {
                        has_hot_access[cell.0 as usize] = true;
                    }
                }
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    mutable,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    mutable,
                    ..
                } => {
                    let ci = cell.0 as usize;
                    if !is_cold || *mutable || op_idx >= plain_len {
                        disqualified[ci] = true;
                    } else {
                        cold_borrows[ci].entry(bb_id).or_insert(op_idx);
                    }
                }
                OpKind::Drop {
                    root: Root::Cell(cell),
                    glue,
                    ..
                } if !matches!(glue, DropGlue::None) => {
                    disqualified[cell.0 as usize] = true;
                }
                _ => {}
            }
        }
    }

    // Group eligible `(first_borrow_idx, hot_cell, cold_cell)` splices per cold block.
    let mut per_block_remap: BTreeMap<RBlockId, BTreeMap<CellId, CellId>> = BTreeMap::new();
    let mut per_block_splices: BTreeMap<RBlockId, Vec<(usize, CellId, CellId)>> = BTreeMap::new();
    let mut sunk_any = false;

    for ci in 0..num_cells {
        if disqualified[ci] || !has_hot_access[ci] || cold_borrows[ci].is_empty() {
            continue;
        }
        if targets_can_reach_each_other(func, &cold_borrows[ci]) {
            continue;
        }
        let hot_cell = CellId(ci as u32);
        let cell_def = func.cells[hot_cell];
        for (&bb_id, &first_idx) in &cold_borrows[ci] {
            let cold_cell = func.cells.push(crate::jir::repr::CellDef {
                ty: cell_def.ty,
                boxed: true,
                origin: cell_def.origin,
            });
            per_block_remap
                .entry(bb_id)
                .or_default()
                .insert(hot_cell, cold_cell);
            per_block_splices
                .entry(bb_id)
                .or_default()
                .push((first_idx, hot_cell, cold_cell));
            sunk_any = true;
        }
    }

    if !sunk_any {
        return false;
    }

    for (bb_id, remap) in per_block_remap {
        for op in &mut func.blocks[bb_id].plain_ops {
            match &mut op.kind {
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    ..
                } => {
                    if let Some(&cold_cell) = remap.get(cell) {
                        *cell = cold_cell;
                    }
                }
                _ => {}
            }
        }
        if let Some(mut splices) = per_block_splices.remove(&bb_id) {
            // Splice back-to-front so earlier `first_idx` offsets stay exact.
            splices.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
            for (first_idx, hot_cell, cold_cell) in splices {
                let origin = func.blocks[bb_id].plain_ops[first_idx].origin;
                let ty = func.cells[hot_cell].ty;
                let loaded = func.push_value(ty, Carrier::Baseline, origin);
                func.blocks[bb_id].plain_ops.splice(
                    first_idx..first_idx,
                    [
                        Op {
                            result: Some(loaded),
                            origin,
                            kind: OpKind::CellLoad(hot_cell),
                        },
                        Op {
                            result: None,
                            origin,
                            kind: OpKind::CellAlloc(cold_cell),
                        },
                        Op {
                            result: None,
                            origin,
                            kind: OpKind::CellStore {
                                cell: cold_cell,
                                v: loaded,
                            },
                        },
                    ],
                );
            }
        }
    }

    true
}

/// Demotes `CellDef { boxed: true }` to `boxed: false` when zero ops in `func` mention
/// `Root::Cell(c)` (no `BorrowView`, `RawView`, or `Drop` references the cell), first splitting
/// any cells that are only immutably borrowed inside acyclic cold diverging (panic) blocks.
pub(crate) fn unbox_cells(func: &mut Func, table: &TypeTable) -> bool {
    let sunk = sink_cold_cell_borrows(func, table);
    let mut cell_rooted = BTreeSet::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    ..
                } => {
                    cell_rooted.insert(*cell);
                }
                OpKind::Drop {
                    root: Root::Cell(cell),
                    glue,
                    ..
                } if !matches!(glue, DropGlue::None) => {
                    cell_rooted.insert(*cell);
                }
                _ => {}
            }
        }
    }
    let mut changed = false;
    for (id, cell) in func.cells.iter_enumerated_mut() {
        if cell.boxed
            && !table.is_indirect(cell.ty)
            && !table.needs_clone(cell.ty)
            && !cell_rooted.contains(&id)
        {
            cell.boxed = false;
            changed = true;
        }
    }
    if changed {
        guard_mutated_param_cells(func, table);
    }
    sunk || changed
}

fn count_value_uses(func: &Func, target: ValueId) -> usize {
    let mut count = 0usize;
    for block in &func.blocks {
        block.for_each_use(|v| {
            if v == target {
                count += 1;
            }
        });
    }
    count
}

/// Prevents `fuse.rs` / `emit.rs` from treating a mutated cell as a read-only `param_cells`
/// alias, because `emit.rs` drops `CellStore` writes on unboxed `param_cells`.
fn guard_mutated_param_cells(func: &mut Func, table: &TypeTable) {
    if func.blocks.is_empty() {
        return;
    }
    let mut store_counts = vec![0usize; func.cells.len()];
    for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::CellStore { cell, .. } = op.kind {
                if let Some(slot) = store_counts.get_mut(cell.0 as usize) {
                    *slot += 1;
                }
            }
        }
    }

    let mut insertions: Vec<(usize, CellId, ValueId, bool)> = Vec::new();
    let mut touched = BTreeSet::new();
    for (op_idx, op) in func.blocks[FuncBuilder::ENTRY].all_ops().enumerate() {
        match &op.kind {
            OpKind::CellAlloc(_) => {}
            OpKind::CellStore { cell, v } if touched.insert(*cell) => {
                let count = store_counts.get(cell.0 as usize).copied().unwrap_or(0);
                let cell_ty = func.cells[*cell].ty;
                if count > 1 && func.params().contains(v) {
                    if !table.needs_clone(cell_ty) {
                        insertions.push((op_idx, *cell, *v, false));
                    } else if !func.cells[*cell].boxed && count_value_uses(func, *v) == 1 {
                        insertions.push((op_idx, *cell, *v, true));
                    }
                }
            }
            other => match other {
                OpKind::CellLoad(cell) | OpKind::CellStore { cell, .. } => {
                    touched.insert(*cell);
                }
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    ..
                }
                | OpKind::Drop {
                    root: Root::Cell(cell),
                    ..
                } => {
                    touched.insert(*cell);
                }
                _ => {}
            },
        }
    }

    // Apply back-to-front so earlier indices stay valid.
    for (op_idx, _cell, param, needs_move) in insertions.into_iter().rev() {
        let param_def = func.values[param];
        let copy_id = func.push_value(param_def.ty, param_def.carrier, param_def.origin);
        let origin = func.blocks[FuncBuilder::ENTRY].plain_ops[op_idx].origin;
        if let OpKind::CellStore { v, .. } =
            &mut func.blocks[FuncBuilder::ENTRY].plain_ops[op_idx].kind
        {
            *v = copy_id;
        }
        let kind = if needs_move {
            OpKind::Move(param)
        } else {
            OpKind::Copy(param)
        };
        func.blocks[FuncBuilder::ENTRY].plain_ops.insert(
            op_idx,
            Op {
                result: Some(copy_id),
                origin,
                kind,
            },
        );
    }
}

/// A node index into `Analysis::nodes`.
type NodeId = usize;

/// What a tracked view names: either a whole node or one field/slot of it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ViewTarget {
    Whole(NodeId),
    Field { node: NodeId, field: u32 },
}

impl ViewTarget {
    const fn node(self) -> NodeId {
        match self {
            Self::Whole(node) | Self::Field { node, .. } => node,
        }
    }
}

/// The semantic type and physical carrier required by a value or virtual field.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Shape {
    ty: TypeId,
    carrier: Carrier,
}

impl Shape {
    fn baseline(ty: TypeId) -> Self {
        Self {
            ty,
            carrier: Carrier::Baseline,
        }
    }

    fn of(func: &Func, value: ValueId) -> Self {
        let def = func.values[value];
        Self {
            ty: def.ty,
            carrier: def.carrier,
        }
    }
}

/// One variant's virtual slot layout within a scalarized multi-variant enum node.
#[derive(Clone, Debug, Eq, PartialEq)]
struct EnumVariantSlots {
    logical_discr: i128,
    slot_offset: usize,
    fields: Vec<TypeId>,
}

/// Slot layout for a multi-variant `EnumRepr::Tag { fieldless: false }` enum node:
/// slot `0` holds the virtual `tag` (`discr_ty`), followed by each variant's payload slots.
#[derive(Clone, Debug, Eq, PartialEq)]
struct EnumInfo {
    discr_ty: TypeId,
    discr_bytes: u8,
    variants: Vec<EnumVariantSlots>,
    slots: Vec<Shape>,
}

/// Virtual slot layout of a tracked object node.
#[derive(Clone, Debug, Eq, PartialEq)]
enum NodeLayout {
    Single { variant: u32, fields: Vec<Shape> },
    MultiEnum(EnumInfo),
}

/// Provenance of a tracked object node (mutually exclusive: direct aggregate/param, copy of a
/// value, or snapshot deref of a whole-object view).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum NodeOrigin {
    Direct,
    CopyOf(ValueId),
    DerefEnum(NodeId),
}

/// One object node: the shape it would have if it never escaped.
#[derive(Clone, Debug)]
struct Node {
    shape: Shape,
    layout: NodeLayout,
    /// The value the node came into existence as.
    def: ValueId,
    /// The block that value is defined in.
    block: RBlockId,
    /// How this node was constructed relative to another value or node.
    origin: NodeOrigin,
}

impl Node {
    fn slots(&self) -> &[Shape] {
        match &self.layout {
            NodeLayout::Single { fields, .. } => fields,
            NodeLayout::MultiEnum(info) => &info.slots,
        }
    }

    fn enum_info(&self) -> Option<&EnumInfo> {
        match &self.layout {
            NodeLayout::Single { .. } => None,
            NodeLayout::MultiEnum(info) => Some(info),
        }
    }

    fn single_variant(&self) -> Option<u32> {
        match &self.layout {
            NodeLayout::Single { variant, .. } => Some(*variant),
            NodeLayout::MultiEnum(_) => None,
        }
    }

    /// The `variant` a `Field`/`SetField` on a single-variant node has to name, as an op spells it.
    fn downcast(&self) -> Option<u32> {
        self.single_variant().filter(|&v| v != 0)
    }

    fn slot_of(&self, variant: Option<u32>, field: u32) -> Option<usize> {
        match &self.layout {
            NodeLayout::MultiEnum(info) => {
                let v = variant.unwrap_or(0) as usize;
                let vinfo = info.variants.get(v)?;
                (field as usize)
                    .checked_add(vinfo.slot_offset)
                    .filter(|_| (field as usize) < vinfo.fields.len())
            }
            NodeLayout::Single {
                variant: own,
                fields,
            } => (variant.unwrap_or(*own) == *own && (field as usize) < fields.len())
                .then_some(field as usize),
        }
    }

    fn variant_arity(&self, variant: Option<u32>) -> usize {
        match &self.layout {
            NodeLayout::MultiEnum(info) => info
                .variants
                .get(variant.unwrap_or(0) as usize)
                .map_or(0, |v| v.fields.len()),
            NodeLayout::Single { fields, .. } => fields.len(),
        }
    }
}

fn fits_int(value: i128, signed: bool, bits: u32) -> bool {
    if bits == 0 {
        return false;
    }
    if signed {
        bits >= 128 || {
            let bound = 1i128 << (bits - 1);
            value >= -bound && value < bound
        }
    } else {
        value >= 0 && (bits >= 128 || (value as u128) < (1u128 << bits))
    }
}

fn default_const_tree(table: &TypeTable, ty: TypeId) -> Option<ConstTree> {
    let descriptor = table.get(ty)?;
    if descriptor.layout.is_zst() {
        return Some(ConstTree::Unit);
    }
    if let Some(inner) = descriptor.js.transparent {
        return default_const_tree(table, inner.ty);
    }
    match &descriptor.kind {
        TypeKind::Pattern(base) => default_const_tree(table, *base),
        TypeKind::Bool => Some(ConstTree::Scalar { bits: 0, bytes: 1 }),
        TypeKind::Char => Some(ConstTree::Scalar { bits: 0, bytes: 4 }),
        TypeKind::Integer { width, .. } => Some(ConstTree::Scalar {
            bits: 0,
            bytes: width.bytes(),
        }),
        TypeKind::Float(width) => Some(ConstTree::Scalar {
            bits: 0,
            bytes: width.bytes(),
        }),
        TypeKind::RawPointer { pointee, .. }
            if table.get(*pointee).is_some_and(|d| d.layout.is_sized()) =>
        {
            Some(ConstTree::Address(0))
        }
        TypeKind::Tuple(elems) => elems
            .iter()
            .map(|elem| default_const_tree(table, *elem))
            .collect::<Option<Vec<_>>>()
            .map(ConstTree::Aggregate),
        TypeKind::Array { element, length } if *length <= 16 => {
            let elem = default_const_tree(table, *element)?;
            Some(ConstTree::Aggregate(vec![elem; *length as usize]))
        }
        TypeKind::Adt {
            kind: AdtKind::Struct { fields, .. },
            ..
        } => fields
            .iter()
            .map(|field| default_const_tree(table, field.ty))
            .collect::<Option<Vec<_>>>()
            .map(ConstTree::Aggregate),
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } if matches!(
            table.enum_repr(ty),
            Some(
                EnumRepr::Number { .. }
                    | EnumRepr::Tag { fieldless: true }
                    | EnumRepr::IntTag { fieldless: true }
            )
        ) && !variants.is_empty() =>
        {
            let fields = variants
                .first()?
                .fields
                .iter()
                .map(|field| default_const_tree(table, field.ty))
                .collect::<Option<Vec<_>>>()?;
            Some(ConstTree::Variant { variant: 0, fields })
        }
        TypeKind::Adt {
            kind: AdtKind::Enum { variants, .. },
            ..
        } if matches!(
            table.enum_repr(ty),
            Some(EnumRepr::NullNiche { .. } | EnumRepr::SentinelNiche { .. })
        ) =>
        {
            let Some(
                EnumRepr::NullNiche { none_variant, .. }
                | EnumRepr::SentinelNiche { none_variant, .. },
            ) = table.enum_repr(ty)
            else {
                unreachable!()
            };
            let fields = variants
                .get(none_variant as usize)?
                .fields
                .iter()
                .map(|field| default_const_tree(table, field.ty))
                .collect::<Option<Vec<_>>>()?;
            Some(ConstTree::Variant {
                variant: none_variant,
                fields,
            })
        }
        _ => None,
    }
}

fn enum_discr_type(
    func: &Func,
    table: &TypeTable,
    enum_ty: TypeId,
    shape: &candidates::EnumShape,
) -> Option<(TypeId, u8)> {
    let fits_all = |ty: TypeId| -> Option<u8> {
        let (signed, bits) = table.int_info(ty)?;
        let bytes = u8::try_from((bits / 8).max(1)).ok()?;
        shape
            .variants
            .iter()
            .all(|v| fits_int(v.logical_discr, signed, bits))
            .then_some(bytes)
    };
    for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::Discriminant(v) = op.kind {
                if func.values.get(v).is_some_and(|d| d.ty == enum_ty) {
                    if let Some(res) = op.result {
                        let res_ty = func.values[res].ty;
                        if let Some(bytes) = fits_all(res_ty) {
                            return Some((res_ty, bytes));
                        }
                    }
                }
            }
        }
    }
    if let Some((ty, bytes)) = table
        .descriptors()
        .iter()
        .filter(|d| {
            matches!(
                d.kind,
                TypeKind::Integer {
                    signed: true,
                    width: IntWidth::W32,
                }
            )
        })
        .find_map(|d| fits_all(d.id).map(|bytes| (d.id, bytes)))
    {
        return Some((ty, bytes));
    }
    table
        .descriptors()
        .iter()
        .find_map(|d| fits_all(d.id).map(|bytes| (d.id, bytes)))
}

fn build_enum_info(func: &Func, table: &TypeTable, ty: TypeId) -> Option<EnumInfo> {
    let shape = candidates::enum_shape(table, ty)?;
    for variant in &shape.variants {
        for &field_ty in &variant.fields {
            default_const_tree(table, field_ty)?;
        }
    }
    let (discr_ty, discr_bytes) = enum_discr_type(func, table, ty, &shape)?;
    let mut offset = 1usize;
    let mut variants = Vec::with_capacity(shape.variants.len());
    let mut slots =
        Vec::with_capacity(1 + shape.variants.iter().map(|v| v.fields.len()).sum::<usize>());
    slots.push(Shape::baseline(discr_ty));
    for variant in shape.variants {
        let len = variant.fields.len();
        slots.extend(variant.fields.iter().copied().map(Shape::baseline));
        variants.push(EnumVariantSlots {
            logical_discr: variant.logical_discr,
            slot_offset: offset,
            fields: variant.fields,
        });
        offset += len;
    }
    Some(EnumInfo {
        discr_ty,
        discr_bytes,
        variants,
        slots,
    })
}

/// The escape fixpoint's result.
struct Analysis {
    nodes: Vec<Node>,
    /// Every value that is an alias of a node.
    node_of: BTreeMap<ValueId, NodeId>,
    /// Every value that is a tracked view.
    view_of: BTreeMap<ValueId, ViewTarget>,
    /// The node a node's field holds, for the fields that hold one.
    nested: BTreeMap<(NodeId, u32), NodeId>,
    /// `(child, parent)` links where a `BorrowView` rooted at `parent` stepped through `nested`
    /// into `child`; `child` and `parent` must agree on escape.
    view_parent_links: Vec<(NodeId, NodeId)>,
    /// Nodes mutated via `SetField`/`SetDiscriminant` or `StoreThrough` through a tracked view.
    mutated_nodes: BTreeSet<NodeId>,
    escaped: BTreeSet<NodeId>,
}

/// Escape seeds, implications, and unpinned-slot constraints accumulated by [`Analysis::decide`].
#[derive(Default)]
struct EscapeConstraints {
    escaped: BTreeSet<NodeId>,
    worklist: Vec<NodeId>,
    implications: Vec<(NodeId, NodeId)>,
    /// Slots whose contents the analysis cannot pin to one node: a `Field` read of one is a
    /// value, so a node that lives there has to be a real object.
    unpinned: BTreeSet<(NodeId, u32)>,
    deferred_unpinned: Vec<(NodeId, NodeId)>,
}

impl EscapeConstraints {
    fn seed_node(&mut self, node: NodeId) {
        if self.escaped.insert(node) {
            self.worklist.push(node);
        }
    }

    fn unpin_all(&mut self, node: NodeId, arity: usize) {
        self.unpinned
            .extend((0..arity as u32).map(|field| (node, field)));
    }

    fn build_edges(&self) -> BTreeMap<NodeId, Vec<NodeId>> {
        let mut edges: BTreeMap<NodeId, Vec<NodeId>> = BTreeMap::new();
        for &(from, to) in &self.implications {
            edges.entry(from).or_default().push(to);
        }
        edges
    }

    fn close_worklist(&mut self, edges: &BTreeMap<NodeId, Vec<NodeId>>) {
        while let Some(node) = self.worklist.pop() {
            for next in edges.get(&node).into_iter().flatten() {
                if self.escaped.insert(*next) {
                    self.worklist.push(*next);
                }
            }
        }
    }
}

impl Analysis {
    fn of(func: &Func, table: &TypeTable, cfg: &Cfg) -> Self {
        let mut analysis = Self {
            nodes: Vec::new(),
            node_of: BTreeMap::new(),
            view_of: BTreeMap::new(),
            nested: BTreeMap::new(),
            view_parent_links: Vec::new(),
            mutated_nodes: BTreeSet::new(),
            escaped: BTreeSet::new(),
        };
        let incoming = cfg.reachable_incoming_args(func);
        analysis.discover(func, table, &incoming);
        analysis.decide(func, table, &incoming, cfg);
        analysis
    }

    /// Whether `node` is an immutable baseline single-variant aggregate of plain non-cloning
    /// fields (`Copy` scalar struct/tuple like `{ hi: u32, lo: u32 }`) that can be materialized
    /// lazily at an escaping `OpKind::Aggregate` or `RTerm::Return` without escaping its defining
    /// loop. Read-only `BorrowView`s are allowed because they stay virtual and never mutate `node`.
    fn can_late_materialize(&self, node: NodeId, table: &TypeTable) -> bool {
        if self.mutated_nodes.contains(&node) {
            return false;
        }
        let info = &self.nodes[node];
        let NodeLayout::Single { variant, fields } = &info.layout else {
            return false;
        };
        info.shape.carrier == Carrier::Baseline
            && !fields.is_empty()
            && fields
                .iter()
                .all(|f| f.carrier == Carrier::Baseline && !table.needs_clone(f.ty))
            && candidates::field_reads_resolve(table, info.shape.ty, *variant, fields.len())
    }

    /// The node `v` is an alias of, if the fixpoint kept it virtual.
    fn live_node(&self, v: ValueId) -> Option<NodeId> {
        self.node_of
            .get(&v)
            .copied()
            .filter(|node| !self.escaped.contains(node))
    }

    /// The view `v` is, if its node stayed virtual.
    fn live_view(&self, v: ValueId) -> Option<ViewTarget> {
        self.view_of
            .get(&v)
            .copied()
            .filter(|view| !self.escaped.contains(&view.node()))
    }

    fn arity(&self, node: NodeId) -> usize {
        self.nodes[node].slots().len()
    }

    /// Assigns nodes and views to values, to a fixpoint. Monotone and independent of escapes: a
    /// `Copy`, a `Move`, a `Deref` or a nested `BorrowView` is classified once its operand is.
    fn discover(&mut self, func: &Func, table: &TypeTable, incoming: &[Vec<&[ValueId]>]) {
        // A block parameter is a node by its type alone — but only where it really is bound from
        // an incoming edge. The entry parameters come from the caller, and an unreachable block's
        // come from nowhere.
        // The variant each aggregate-building definition fixes, for the parameter rule below.
        let mut built_variant: BTreeMap<ValueId, u32> = BTreeMap::new();
        for block in &func.blocks {
            for op in block.all_ops() {
                let Some(result) = op.result else {
                    continue;
                };
                match &op.kind {
                    OpKind::Aggregate {
                        variant,
                        active_field: None,
                        ..
                    } => {
                        built_variant.insert(result, *variant);
                    }
                    OpKind::Const(ConstTree::Aggregate(_)) => {
                        built_variant.insert(result, 0);
                    }
                    OpKind::Const(ConstTree::Variant { variant, .. }) => {
                        built_variant.insert(result, *variant);
                    }
                    _ => {}
                }
            }
        }
        for (block_id, block) in func.blocks.iter_enumerated() {
            if block_id.0 == 0 || incoming[block_id.0 as usize].is_empty() {
                continue;
            }
            for (position, param) in block.params.iter().enumerate() {
                // D10a: a value carrying a committed non-baseline representation is a
                // pre-escaped root — never a node.
                if func.values[*param].carrier != Carrier::Baseline {
                    continue;
                }
                let ty = func.values[*param].ty;
                if let Some(shape) = candidates::scalar_shape(table, ty) {
                    self.add_node(*param, block_id, ty, 0, shape.fields, NodeOrigin::Direct);
                    continue;
                }
                if let Some(info) = build_enum_info(func, table, ty) {
                    self.add_enum_node(*param, block_id, ty, info, NodeOrigin::Direct);
                    continue;
                }
                // A multi-variant enum parameter, which `shape` refuses for its unknown variant,
                // is still a candidate when every incoming edge passes the same statically built
                // variant — the shape discriminant jump-threading leaves at each arm.
                let mut agreed: Option<u32> = None;
                let mut all_known = true;
                for args in &incoming[block_id.0 as usize] {
                    let Some(arg) = args.get(position) else {
                        all_known = false;
                        break;
                    };
                    if arg == param {
                        continue;
                    }
                    match (agreed, built_variant.get(arg)) {
                        (None, Some(&variant)) => agreed = Some(variant),
                        (Some(seen), Some(&variant)) if seen == variant => {}
                        _ => {
                            all_known = false;
                            break;
                        }
                    }
                }
                let (true, Some(variant)) = (all_known, agreed) else {
                    continue;
                };
                if let Some(fields) = candidates::variant_shape(table, ty, variant) {
                    self.add_node(*param, block_id, ty, variant, fields, NodeOrigin::Direct);
                }
            }
        }
        loop {
            let mut outer_changed = false;
            // Phase 1: discover non-BorrowView nodes and populate `self.nested` to a fixpoint so
            // depth-2 `BorrowView` classification always sees complete nested parent->child edges.
            loop {
                let mut changed = false;
                for block in &func.blocks {
                    for op in &block.plain_ops {
                        let (Some(result), OpKind::Aggregate { fields, .. }) =
                            (op.result, &op.kind)
                        else {
                            continue;
                        };
                        let Some(&parent) = self.node_of.get(&result) else {
                            continue;
                        };
                        if self.nodes[parent].enum_info().is_some() {
                            continue;
                        }
                        for (index, field) in fields.iter().enumerate() {
                            if let Some(&child) = self.node_of.get(field) {
                                changed |=
                                    self.nested.insert((parent, index as u32), child).is_none();
                            }
                        }
                    }
                }
                for (block_id, block) in func.blocks.iter_enumerated() {
                    for op in &block.plain_ops {
                        if matches!(op.kind, OpKind::BorrowView { .. } | OpKind::Cast { .. }) {
                            continue;
                        }
                        let Some(result) = op.result else {
                            continue;
                        };
                        if self.node_of.contains_key(&result) || self.view_of.contains_key(&result)
                        {
                            continue;
                        }
                        changed |= self.discover_op(result, block_id, &op.kind, func, table);
                    }
                }
                if !changed {
                    break;
                }
                outer_changed = true;
            }
            // Phase 2: discover `BorrowView` and pointer `Cast` views now that `self.nested` is
            // settled for all currently discovered nodes.
            for (block_id, block) in func.blocks.iter_enumerated() {
                for op in &block.plain_ops {
                    if !matches!(op.kind, OpKind::BorrowView { .. } | OpKind::Cast { .. }) {
                        continue;
                    }
                    let Some(result) = op.result else {
                        continue;
                    };
                    if self.node_of.contains_key(&result) || self.view_of.contains_key(&result) {
                        continue;
                    }
                    outer_changed |= self.discover_op(result, block_id, &op.kind, func, table);
                }
            }
            if !outer_changed {
                return;
            }
        }
    }

    /// One definition site. Returns whether it classified the result.
    fn discover_op(
        &mut self,
        result: ValueId,
        block: RBlockId,
        kind: &OpKind,
        func: &Func,
        table: &TypeTable,
    ) -> bool {
        // D10a: a committed non-baseline value is a pre-escaped root, never a node or a view.
        if func.values[result].carrier != Carrier::Baseline {
            return false;
        }
        let ty = func.values[result].ty;
        match kind {
            OpKind::Aggregate {
                ty: aggregate_ty,
                variant,
                active_field: None,
                fields,
            } => {
                if let Some(info) = build_enum_info(func, table, *aggregate_ty) {
                    let Some(vinfo) = info.variants.get(*variant as usize) else {
                        return false;
                    };
                    if vinfo.fields.len() != fields.len()
                        || !vinfo.fields.iter().zip(fields).all(|(declared, field)| {
                            Shape::of(func, *field) == Shape::baseline(*declared)
                        })
                    {
                        return false;
                    }
                    self.add_enum_node(result, block, *aggregate_ty, info, NodeOrigin::Direct);
                    return true;
                }
                let Some(shape) = candidates::variant_shape(table, *aggregate_ty, *variant) else {
                    return false;
                };
                if shape.len() != fields.len()
                    || !shape.iter().zip(fields).all(|(declared, field)| {
                        Shape::of(func, *field) == Shape::baseline(*declared)
                    })
                {
                    return false;
                }
                self.add_node(
                    result,
                    block,
                    *aggregate_ty,
                    *variant,
                    shape,
                    NodeOrigin::Direct,
                );
                true
            }
            OpKind::Const(tree) => {
                if table.transparent_field(ty).is_some() {
                    return false;
                }
                let (variant, arity) = match tree {
                    ConstTree::Aggregate(trees) => (0, trees.len()),
                    ConstTree::Variant { variant, fields } => (*variant, fields.len()),
                    _ => return false,
                };
                if matches!(tree, ConstTree::Variant { .. }) {
                    if let Some(info) = build_enum_info(func, table, ty) {
                        let Some(vinfo) = info.variants.get(variant as usize) else {
                            return false;
                        };
                        if vinfo.fields.len() != arity {
                            return false;
                        }
                        self.add_enum_node(result, block, ty, info, NodeOrigin::Direct);
                        return true;
                    }
                }
                let Some(shape) = candidates::variant_shape(table, ty, variant) else {
                    return false;
                };
                if shape.len() != arity {
                    return false;
                }
                self.add_node(result, block, ty, variant, shape, NodeOrigin::Direct);
                true
            }
            // A copy is a *fresh* node over the same field values: mutating it must not touch the
            // original. A move renames, so it stays the same node.
            OpKind::Copy(v) if Shape::of(func, *v) == Shape::of(func, result) => {
                self.discover_copy(result, block, *v, ty, func, table)
            }
            OpKind::Move(v) if Shape::of(func, *v) == Shape::of(func, result) => {
                match (self.node_of.get(v).copied(), self.view_of.get(v).copied()) {
                    (Some(node), _) => {
                        self.node_of.insert(result, node);
                        true
                    }
                    (None, Some(view)) => {
                        self.view_of.insert(result, view);
                        true
                    }
                    (None, None) => false,
                }
            }
            // A field that holds another node reads as that node, not as a value.
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                let Some(&parent) = self.node_of.get(base) else {
                    return false;
                };
                let NodeLayout::Single {
                    variant: parent_variant,
                    ..
                } = self.nodes[parent].layout
                else {
                    return false;
                };
                if variant.unwrap_or(parent_variant) != parent_variant {
                    return false;
                }
                match self.nested.get(&(parent, *field)) {
                    Some(&child) if self.nodes[child].shape == Shape::of(func, result) => {
                        self.node_of.insert(result, child);
                        true
                    }
                    _ => false,
                }
            }
            // Reading through a view of the whole object is the object itself (or a snapshot
            // node for a multi-variant enum or non-cloning Copy aggregate so later whole-object
            // `StoreThrough` writes do not alias the dereferenced snapshot).
            OpKind::Deref(pointer) => match self.view_of.get(pointer).copied() {
                Some(ViewTarget::Whole(node))
                    if self.nodes[node].shape == Shape::of(func, result) =>
                {
                    match self.nodes[node].layout.clone() {
                        NodeLayout::MultiEnum(info) => {
                            self.add_enum_node(
                                result,
                                block,
                                ty,
                                info,
                                NodeOrigin::DerefEnum(node),
                            );
                        }
                        NodeLayout::Single { variant, fields }
                            if !fields.iter().any(|f| table.needs_clone(f.ty))
                                && func.blocks.iter().any(|blk| {
                                    blk.plain_ops.iter().any(|op| {
                                        matches!(op.kind, OpKind::StoreThrough { v, .. } if func.values[v].ty == ty)
                                    })
                                }) =>
                        {
                            self.add_node(
                                result,
                                block,
                                self.nodes[node].shape.ty,
                                variant,
                                fields.iter().map(|f| f.ty).collect(),
                                NodeOrigin::DerefEnum(node),
                            );
                        }
                        NodeLayout::Single { .. } => {
                            self.node_of.insert(result, node);
                        }
                    }
                    true
                }
                _ => false,
            },
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Subtype,
                v,
                from,
                to,
            } => {
                if let Some(&view) = self.view_of.get(v) {
                    if table.pointee(*from).is_some() && table.pointee(*from) == table.pointee(*to)
                    {
                        self.view_of.insert(result, view);
                        return true;
                    }
                }
                false
            }
            OpKind::BorrowView {
                root: Root::Value(root),
                path,
                ..
            } => {
                let (view, parent_link) = if let Some(&node) = self.node_of.get(root) {
                    match self.resolve_view_path(node, path) {
                        Some(found) => found,
                        None => return false,
                    }
                } else if let Some(&target) = self.view_of.get(root) {
                    match (target, path.split_first()) {
                        // Through a view of the whole object, the path names the field (depth 1 or 2).
                        (ViewTarget::Whole(node), Some((Proj::Deref, rest))) => {
                            match self.resolve_view_path(node, rest) {
                                Some(found) => found,
                                None => return false,
                            }
                        }
                        // A reborrow of a view of one field names the same field.
                        (ViewTarget::Field { .. }, Some((Proj::Deref, []))) => (target, None),
                        _ => return false,
                    }
                } else {
                    return false;
                };
                if let ViewTarget::Field { node, field } = view {
                    if field as usize >= self.arity(node) {
                        return false;
                    }
                }
                if let Some(parent) = parent_link {
                    self.view_parent_links.push((view.node(), parent));
                }
                self.view_of.insert(result, view);
                true
            }
            _ => false,
        }
    }

    fn discover_copy(
        &mut self,
        result: ValueId,
        block: RBlockId,
        src: ValueId,
        ty: TypeId,
        func: &Func,
        table: &TypeTable,
    ) -> bool {
        match (
            self.node_of.get(&src).copied(),
            self.view_of.get(&src).copied(),
        ) {
            (Some(node), _) => {
                let source = self.nodes[node].clone();
                match source.layout {
                    NodeLayout::MultiEnum(info) => {
                        self.add_enum_node(
                            result,
                            block,
                            source.shape.ty,
                            info,
                            NodeOrigin::CopyOf(src),
                        );
                    }
                    NodeLayout::Single { variant, fields } => {
                        self.add_node(
                            result,
                            block,
                            source.shape.ty,
                            variant,
                            fields.iter().map(|field| field.ty).collect(),
                            NodeOrigin::CopyOf(src),
                        );
                    }
                }
                true
            }
            (None, Some(view)) => {
                self.view_of.insert(result, view);
                true
            }
            (None, None) => {
                // A call result is necessarily a real value, but a local copy of its
                // single-variant product can still be virtual. Read and copy its fields
                // once at the copy site; later field mutation then changes only the virtual
                // copy. This is the common `let mut chunks = slice.chunks_exact(n)` shape.
                let from_call = func
                    .blocks
                    .iter()
                    .flat_map(|block| block.all_ops())
                    .any(|op| op.result == Some(src) && matches!(op.kind, OpKind::Call { .. }));
                let Some(fields) = from_call
                    .then(|| candidates::scalar_shape(table, ty).map(|s| s.fields))
                    .flatten()
                    .filter(|fields| candidates::field_reads_resolve(table, ty, 0, fields.len()))
                else {
                    return false;
                };
                self.add_node(result, block, ty, 0, fields, NodeOrigin::CopyOf(src));
                true
            }
        }
    }

    /// Resolves a `BorrowView` projection path rooted at `start_node`, supporting depth-0 (`[]`),
    /// depth-1 (`[Field]` / `[Downcast, Field]`), and depth-2 paths stepping through a single
    /// `self.nested` edge into a child node.
    fn resolve_view_path(
        &self,
        start_node: NodeId,
        path: &[Proj],
    ) -> Option<(ViewTarget, Option<NodeId>)> {
        if let Some(target) = tracked_view(start_node, path, &self.nodes[start_node]) {
            if let ViewTarget::Field { field: f, .. } = target {
                if self.nodes[start_node].enum_info().is_none() {
                    if let Some(&child) = self.nested.get(&(start_node, f)) {
                        return Some((ViewTarget::Whole(child), Some(start_node)));
                    }
                }
            }
            return Some((target, None));
        }
        let NodeLayout::Single { variant, .. } = self.nodes[start_node].layout else {
            return None;
        };
        let (first_field, rest) = match path {
            [Proj::Field { field, .. }, rest @ ..] if variant == 0 && !rest.is_empty() => {
                (*field, rest)
            }
            [Proj::Downcast { variant: k }, Proj::Field { field, .. }, rest @ ..]
                if *k == variant && !rest.is_empty() =>
            {
                (*field, rest)
            }
            _ => return None,
        };
        let &child = self.nested.get(&(start_node, first_field))?;
        let child_view = tracked_view(child, rest, &self.nodes[child])?;
        Some((child_view, Some(start_node)))
    }

    fn add_node(
        &mut self,
        value: ValueId,
        block: RBlockId,
        ty: TypeId,
        variant: u32,
        fields: Vec<TypeId>,
        origin: NodeOrigin,
    ) {
        let id = self.nodes.len();
        self.nodes.push(Node {
            shape: Shape::baseline(ty),
            layout: NodeLayout::Single {
                variant,
                fields: fields.into_iter().map(Shape::baseline).collect(),
            },
            def: value,
            block,
            origin,
        });
        self.node_of.insert(value, id);
    }

    fn add_enum_node(
        &mut self,
        value: ValueId,
        block: RBlockId,
        ty: TypeId,
        info: EnumInfo,
        origin: NodeOrigin,
    ) {
        let id = self.nodes.len();
        self.nodes.push(Node {
            shape: Shape::baseline(ty),
            layout: NodeLayout::MultiEnum(info),
            def: value,
            block,
            origin,
        });
        self.node_of.insert(value, id);
    }

    /// Walks every use, seeds the nodes that need a real object, and closes the implications over
    /// block parameters and copies.
    fn decide(&mut self, func: &Func, table: &TypeTable, incoming: &[Vec<&[ValueId]>], cfg: &Cfg) {
        self.collect_mutated_nodes(func);
        let mut constraints = EscapeConstraints::default();
        self.seed_op_and_term_escapes(func, table, cfg, &mut constraints);
        self.unpin_merges_and_loops(func, table, cfg, &mut constraints);
        self.add_param_and_copy_implications(func, table, incoming, &mut constraints);
        let edges = constraints.build_edges();
        constraints.close_worklist(&edges);
        self.refine_late_materializable_parents(func, &edges, &mut constraints);
        self.escaped = constraints.escaped;
    }

    fn collect_mutated_nodes(&mut self, func: &Func) {
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                        if let Some(&node) = self.node_of.get(base) {
                            self.mutated_nodes.insert(node);
                        }
                    }
                    OpKind::StoreThrough { ptr, .. } => {
                        if let Some(view) = self.view_of.get(ptr) {
                            self.mutated_nodes.insert(view.node());
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    /// Whether `child` is exclusively owned by `parent`'s defining `Aggregate` (with optional
    /// `Move` chain) and has no direct reads/borrows outside `parent`. Required before allowing
    /// in-place mutations on `child` through a depth-2 `BorrowView` rooted at `parent` so value
    /// semantics (`rcgjs-interp`) and JS object semantics agree.
    fn child_exclusively_owned_by_parent(
        &self,
        func: &Func,
        child: NodeId,
        parent: NodeId,
    ) -> bool {
        let mut nest_count = 0usize;
        for (&(p, _), &c) in &self.nested {
            if c == child {
                if p != parent {
                    return false;
                }
                nest_count += 1;
            }
        }
        if nest_count != 1 {
            return false;
        }
        let parent_def = self.nodes[parent].def;
        for block in &func.blocks {
            let mut bad = false;
            block.term.for_each_use(|v| {
                if self.node_of.get(&v) == Some(&child) {
                    bad = true;
                }
            });
            if bad {
                return false;
            }
            for op in block.all_ops() {
                let mut uses_child = 0usize;
                op.kind.for_each_use(|v| {
                    if self.node_of.get(&v) == Some(&child) {
                        uses_child += 1;
                    }
                });
                if uses_child == 0 {
                    continue;
                }
                let allowed = match &op.kind {
                    OpKind::Move(_) if uses_child == 1 => {
                        op.result.and_then(|r| self.node_of.get(&r)) == Some(&child)
                    }
                    OpKind::Aggregate { .. } if uses_child == 1 => op.result == Some(parent_def),
                    _ => false,
                };
                if !allowed {
                    return false;
                }
            }
        }
        true
    }

    fn can_store_whole_value(
        &self,
        target_node: NodeId,
        v: ValueId,
        func: &Func,
        table: &TypeTable,
    ) -> bool {
        if self.node_of.contains_key(&v) || self.view_of.contains_key(&v) {
            return false;
        }
        let target = &self.nodes[target_node];
        let NodeLayout::Single { variant, fields } = &target.layout else {
            return false;
        };
        target.shape == Shape::of(func, v)
            && table.variant_count(target.shape.ty) <= 1
            && !fields.iter().any(|f| table.needs_clone(f.ty))
            && candidates::field_reads_resolve(table, target.shape.ty, *variant, fields.len())
    }

    fn seed_op_and_term_escapes(
        &self,
        func: &Func,
        table: &TypeTable,
        cfg: &Cfg,
        constraints: &mut EscapeConstraints,
    ) {
        for &view in self.view_of.values() {
            if let ViewTarget::Field { node, field } = view {
                constraints.unpinned.insert((node, field));
            }
        }
        for &(child, parent) in &self.view_parent_links {
            constraints.implications.push((child, parent));
            constraints.implications.push((parent, child));
            if self.mutated_nodes.contains(&child)
                && !self.child_exclusively_owned_by_parent(func, child, parent)
            {
                constraints.seed_node(child);
                constraints.seed_node(parent);
            }
        }
        for node in &self.nodes {
            if let NodeOrigin::DerefEnum(src) = node.origin {
                constraints.unpin_all(src, self.arity(src));
            }
        }
        if func.has_invoke() {
            let all: BTreeSet<NodeId> = (0..self.nodes.len()).collect();
            let bwd_live = backward_node_liveness(func, self, cfg, &all);
            for &id in &cfg.doms.rpo {
                if let RTerm::Invoke { unwind, .. } = &func.blocks[id].term {
                    for &arg in &unwind.args {
                        self.seed(constraints, arg);
                    }
                    if let Some(live_at_unwind) = bwd_live.get(unwind.block.0 as usize) {
                        for &node in live_at_unwind {
                            constraints.seed_node(node);
                        }
                    }
                }
            }
        }
        for block in &func.blocks {
            for op in block.all_ops() {
                if let OpKind::SetField {
                    base,
                    variant,
                    field,
                    ..
                } = &op.kind
                {
                    if let Some(&node) = self.node_of.get(base) {
                        if let Some(slot) = self.nodes[node].slot_of(*variant, *field) {
                            constraints.unpinned.insert((node, slot as u32));
                        }
                    }
                }
                if let OpKind::StoreThrough { ptr, v } = &op.kind {
                    if let Some(&ViewTarget::Whole(target_node)) = self.view_of.get(ptr) {
                        if let Some(&src_node) = self.node_of.get(v) {
                            if self.same_shape(target_node, src_node) {
                                if self.nodes[src_node]
                                    .slots()
                                    .iter()
                                    .any(|field| table.needs_clone(field.ty))
                                {
                                    constraints.seed_node(target_node);
                                    constraints.seed_node(src_node);
                                } else {
                                    constraints.unpin_all(target_node, self.arity(target_node));
                                    constraints.unpin_all(src_node, self.arity(src_node));
                                    constraints.implications.push((target_node, src_node));
                                    constraints.implications.push((src_node, target_node));
                                }
                            }
                        } else if self.can_store_whole_value(target_node, *v, func, table) {
                            constraints.unpin_all(target_node, self.arity(target_node));
                        }
                    }
                }
                let mut allowed = self.allowed_uses(op, func, table);
                if let OpKind::Aggregate { fields, .. } = &op.kind {
                    if op.result.and_then(|r| self.node_of.get(&r)).is_none() {
                        for v in fields {
                            if let Some(&child) = self.node_of.get(v) {
                                if self.can_late_materialize(child, table) {
                                    constraints.unpin_all(child, self.arity(child));
                                }
                            }
                        }
                    }
                }
                op.kind.for_each_use(|used| {
                    match allowed.iter().position(|value| *value == used) {
                        Some(position) => {
                            allowed.remove(position);
                        }
                        None => {
                            self.seed(constraints, used);
                        }
                    }
                });
            }
            // Block arguments are fine for a node (the parameter links them below) and never for
            // a view; everything else a terminator reads needs a real object.
            for (_, args) in block.term.edges() {
                for arg in args {
                    if let Some(view) = self.view_of.get(arg) {
                        constraints.seed_node(view.node());
                    }
                }
            }
            match &block.term {
                RTerm::Switch { scrut, .. } => self.seed(constraints, *scrut),
                RTerm::Return(Some(v)) => {
                    if let Some(&node) = self.node_of.get(v) {
                        if self.can_late_materialize(node, table) {
                            constraints.unpin_all(node, self.arity(node));
                        } else {
                            self.seed(constraints, *v);
                        }
                    } else {
                        self.seed(constraints, *v);
                    }
                }
                RTerm::Throw(Some(v)) => self.seed(constraints, *v),
                _ => {}
            }
        }
    }

    fn unpin_merges_and_loops(
        &self,
        func: &Func,
        table: &TypeTable,
        cfg: &Cfg,
        constraints: &mut EscapeConstraints,
    ) {
        let doms = &cfg.doms;
        // Nesting is not followed through a merge (D4 rule 4): a block parameter's fields are
        // values, so a node that would sit in one becomes a real object instead.
        for block in &func.blocks {
            for param in &block.params {
                if let Some(&node) = self.node_of.get(param) {
                    constraints.unpin_all(node, self.arity(node));
                }
            }
            for (_, args) in block.term.edges() {
                for arg in args {
                    if let Some(&node) = self.node_of.get(arg) {
                        constraints.unpin_all(node, self.arity(node));
                    }
                }
            }
        }

        // A merge cannot carry a nested node, and a loop header merges everything live at it, so
        // a node whose block dominates a header — and so is live there — unpins its fields.
        let headers: BTreeSet<RBlockId> = func
            .blocks
            .iter_enumerated()
            .flat_map(|(block_id, block)| {
                block
                    .term
                    .successors()
                    .into_iter()
                    .filter(move |target| doms.dominates(*target, block_id))
            })
            .collect();
        for (index, node) in self.nodes.iter().enumerate() {
            if self.mutated_nodes.contains(&index)
                && headers
                    .iter()
                    .any(|header| node.block != *header && doms.dominates(node.block, *header))
            {
                constraints.unpin_all(index, node.slots().len());
            }
        }

        // A node in another node's field lives exactly as long as the object holding it — unless
        // `child` is an immutable scalar `Copy` struct (`can_late_materialize`) that can be
        // materialized right at an escaping outer `OpKind::Aggregate` (e.g. `[Word; 8]` after
        // SHA-512's 80-round loop) without propagating escape back into the loop.
        // Note: if `parent` itself ends up escaping (e.g. `c6 = [p, E, ...]` dominating a later
        // loop), `unpinned` on `parent` is irrelevant because `ops()` materializes `child`
        // directly into `parent`'s `Aggregate`. We only seed `child` for `unpinned` after the
        // initial fixpoint if `parent` stayed virtual.
        for (&(parent, field), &child) in &self.nested {
            if self.can_late_materialize(child, table) {
                if constraints.unpinned.contains(&(parent, field)) {
                    constraints.deferred_unpinned.push((parent, child));
                }
            } else {
                constraints.implications.push((parent, child));
                if constraints.unpinned.contains(&(parent, field)) {
                    constraints.seed_node(child);
                }
            }
        }
    }

    fn add_param_and_copy_implications(
        &self,
        func: &Func,
        table: &TypeTable,
        incoming: &[Vec<&[ValueId]>],
        constraints: &mut EscapeConstraints,
    ) {
        // A parameter follows its incoming arguments into escape, never the reverse: an escaped
        // argument has no field state for an edge to pass on, but a virtual argument reaching a
        // parameter that is real — escaped for reasons of its own, of another shape, or not a
        // node at all — is *materialized on that edge* by the rewrite instead of escaping
        // everywhere (D11a). A parameter whose incoming values disagree in shape can only be a
        // real object, so it is seeded; its virtual arguments stay virtual.
        for (block_id, block) in func.blocks.iter_enumerated() {
            for (position, param) in block.params.iter().enumerate() {
                let param_node = self.node_of.get(param).copied();
                for args in &incoming[block_id.0 as usize] {
                    let arg_node = args
                        .get(position)
                        .and_then(|arg| self.node_of.get(arg).copied());
                    match (param_node, arg_node) {
                        (Some(p), Some(a)) if self.same_shape(p, a) => {
                            constraints.implications.push((a, p));
                            if self.nodes[a].enum_info().is_some() {
                                constraints.implications.push((p, a));
                            }
                        }
                        (Some(p), _) => {
                            constraints.seed_node(p);
                        }
                        (None, Some(a)) if self.nodes[a].enum_info().is_some() => {
                            constraints.seed_node(a);
                        }
                        (None, _) => {}
                    }
                }
            }
        }

        // A copy of an object that escaped reads its fields back out, which needs `Field` to name
        // them; a copy that escapes itself needs the original to still exist.
        for (id, node) in self.nodes.iter().enumerate() {
            match node.origin {
                NodeOrigin::Direct => {}
                NodeOrigin::DerefEnum(src) => {
                    if node.slots().iter().any(|field| table.needs_clone(field.ty)) {
                        constraints.seed_node(id);
                        constraints.seed_node(src);
                    } else {
                        constraints.implications.push((id, src));
                        constraints.implications.push((src, id));
                    }
                }
                NodeOrigin::CopyOf(source) => {
                    // Sharing the field values is a duplicate only when no field is an object of its own.
                    if node.slots().iter().any(|field| table.needs_clone(field.ty))
                        && self.node_of.contains_key(&source)
                    {
                        constraints.seed_node(id);
                        if let Some(&from) = self.node_of.get(&source) {
                            constraints.seed_node(from);
                        }
                        continue;
                    }
                    let Some(&from) = self.node_of.get(&source) else {
                        continue;
                    };
                    constraints.implications.push((id, from));
                    // A copy fixes its variant at the copy site. An object the copy reads its fields back
                    // out of can be *given another variant* behind its back — `*r = None`, a `&mut` call,
                    // `mem::replace` — and the copy would then read the old variant's fields off the new
                    // object. Only a shape with one variant is safe to copy out of a real object.
                    let can_read_from_real = match &node.layout {
                        NodeLayout::Single { variant, fields } => {
                            candidates::field_reads_resolve(
                                table,
                                node.shape.ty,
                                *variant,
                                fields.len(),
                            ) && table.variant_count(node.shape.ty) <= 1
                        }
                        NodeLayout::MultiEnum(_) => false,
                    };
                    if !can_read_from_real {
                        constraints.implications.push((from, id));
                    }
                }
            }
        }
    }

    fn refine_late_materializable_parents(
        &self,
        func: &Func,
        edges: &BTreeMap<NodeId, Vec<NodeId>>,
        constraints: &mut EscapeConstraints,
    ) {
        // If a virtual `parent` holding late-materializable children is itself a pure packaging
        // `Aggregate` passed into an escaped/real block parameter (e.g. `[a, b, c, d, e, f, g, h]`
        // handed to `IntoIter` right after SHA-512's 80-round loop), it is going to be
        // materialized on that edge anyway. Escaping `parent` directly keeps all its
        // `can_late_materialize` children virtual (materialized once at `parent`'s `Aggregate` in
        // `ops()`) instead of escaping them back into their defining loop.
        if !constraints.deferred_unpinned.is_empty() {
            let mut candidate_parents: BTreeSet<NodeId> = constraints
                .deferred_unpinned
                .iter()
                .map(|&(parent, _)| parent)
                .filter(|parent| !constraints.escaped.contains(parent))
                .collect();
            if !candidate_parents.is_empty() {
                let mut aggregate_defined: BTreeSet<NodeId> = BTreeSet::new();
                let mut has_virtual_access: BTreeSet<NodeId> = BTreeSet::new();
                for block in &func.blocks {
                    for op in block.all_ops() {
                        if let (Some(res), OpKind::Aggregate { .. }) = (op.result, &op.kind) {
                            if let Some(&node) = self.node_of.get(&res) {
                                if candidate_parents.contains(&node) {
                                    aggregate_defined.insert(node);
                                }
                            }
                        }
                        match &op.kind {
                            OpKind::Field { base, .. }
                            | OpKind::SetField { base, .. }
                            | OpKind::Discriminant(base)
                            | OpKind::SetDiscriminant { base, .. }
                            | OpKind::Copy(base) => {
                                if let Some(&node) = self.node_of.get(base) {
                                    has_virtual_access.insert(node);
                                }
                            }
                            OpKind::BorrowView {
                                root: Root::Value(base),
                                ..
                            } => {
                                if let Some(&node) = self.node_of.get(base) {
                                    has_virtual_access.insert(node);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                let mut edge_materialized: BTreeSet<NodeId> = BTreeSet::new();
                for block in &func.blocks {
                    for (target, args) in block.term.edges() {
                        let target_params = &func.blocks[target].params;
                        for (pos, arg) in args.iter().enumerate() {
                            let Some(&arg_node) = self.node_of.get(arg) else {
                                continue;
                            };
                            if !candidate_parents.contains(&arg_node) {
                                continue;
                            }
                            let param_virtual_same = target_params
                                .get(pos)
                                .and_then(|p| self.node_of.get(p).copied())
                                .is_some_and(|p| {
                                    !constraints.escaped.contains(&p)
                                        && self.same_shape(arg_node, p)
                                });
                            if !param_virtual_same {
                                edge_materialized.insert(arg_node);
                            }
                        }
                    }
                }
                candidate_parents.retain(|node| {
                    aggregate_defined.contains(node)
                        && edge_materialized.contains(node)
                        && !has_virtual_access.contains(node)
                });
                for parent in candidate_parents {
                    constraints.seed_node(parent);
                }
                constraints.close_worklist(edges);
            }
        }
        // Any late-materializable child nested inside an unpinned field of a *virtual* parent must
        // still escape so the parent's merge/loop-header state carries a plain value rather than
        // `FieldVal::Node`. Escaped parents materialize the child directly in `ops()`.
        let deferred = std::mem::take(&mut constraints.deferred_unpinned);
        for (parent, child) in deferred {
            if !constraints.escaped.contains(&parent) {
                constraints.seed_node(child);
            }
        }
        constraints.close_worklist(edges);
    }

    /// Marks whatever `v` names — a node or a view's node — as needing a real object.
    fn seed(&self, constraints: &mut EscapeConstraints, v: ValueId) {
        if let Some(&node) = self.node_of.get(&v) {
            constraints.seed_node(node);
        }
        if let Some(view) = self.view_of.get(&v) {
            constraints.seed_node(view.node());
        }
    }

    fn same_shape(&self, a: NodeId, b: NodeId) -> bool {
        let (a, b) = (&self.nodes[a], &self.nodes[b]);
        a.shape == b.shape && a.layout == b.layout
    }

    /// The operands of `kind` a node or a view may sit in without escaping.
    ///
    /// Anything not listed here escapes, which is the point: a use this pass has never heard of
    /// falls through to the default arm and the object stays an object.
    fn allowed_uses(&self, op: &Op, func: &Func, table: &TypeTable) -> Vec<ValueId> {
        let shape_of = |v| Shape::of(func, v);
        // A virtual field has one physical shape. Unsupported reads or writes leave the object
        // materialized; they cannot relabel its saved field values or introduce an implicit
        // conversion when a merge or copy reconstructs it.
        let field_ok = |base: &ValueId, variant: &Option<u32>, field: u32, shape: Shape| -> bool {
            let Some(&id) = self.node_of.get(base) else {
                return false;
            };
            let node = &self.nodes[id];
            let Some(slot) = node.slot_of(*variant, field) else {
                return false;
            };
            let v = match &node.layout {
                NodeLayout::MultiEnum(_) => variant.unwrap_or(0),
                NodeLayout::Single { variant: own, .. } => *own,
            };
            node.slots().get(slot) == Some(&shape)
                && candidates::field_reads_resolve(
                    table,
                    node.shape.ty,
                    v,
                    node.variant_arity(*variant),
                )
        };
        let single = |value: ValueId, ok: bool| if ok { vec![value] } else { Vec::new() };
        match &op.kind {
            OpKind::Copy(v) | OpKind::Move(v) => single(
                *v,
                op.result
                    .is_some_and(|result| shape_of(result) == shape_of(*v)),
            ),
            OpKind::Discriminant(v) => single(
                *v,
                self.node_of.get(v).is_some_and(|&id| {
                    op.result.is_some_and(|result| {
                        let shape = shape_of(result);
                        shape.carrier == Carrier::Baseline
                            && (self.nodes[id].enum_info().is_none()
                                || table.int_info(shape.ty).is_some())
                    })
                }),
            ),
            OpKind::SetDiscriminant { base, variant } => single(
                *base,
                op.result.is_none()
                    && self.node_of.get(base).is_some_and(|&id| {
                        self.nodes[id]
                            .enum_info()
                            .is_some_and(|info| (*variant as usize) < info.variants.len())
                    }),
            ),
            OpKind::Field {
                base,
                variant,
                field,
            } => single(
                *base,
                op.result
                    .is_some_and(|result| field_ok(base, variant, *field, shape_of(result))),
            ),
            OpKind::SetField {
                base,
                variant,
                field,
                v,
            } => single(*base, field_ok(base, variant, *field, shape_of(*v))),
            // A view was recorded during discovery exactly when its shape is one this pass
            // follows, so a recorded result is the whole condition.
            OpKind::BorrowView {
                root: Root::Value(root),
                ..
            } => single(
                *root,
                op.result
                    .is_some_and(|result| self.view_of.contains_key(&result)),
            ),
            OpKind::Deref(pointer) => single(
                *pointer,
                match (self.view_of.get(pointer).copied(), op.result) {
                    // Through a whole-object view the result is the object itself.
                    (Some(ViewTarget::Whole(node)), Some(result)) => {
                        self.nodes[node].shape == shape_of(result)
                    }
                    (Some(ViewTarget::Field { node, field }), Some(result)) => {
                        self.nodes[node].slots().get(field as usize) == Some(&shape_of(result))
                    }
                    _ => false,
                },
            ),
            OpKind::StoreThrough { ptr, v } => match self.view_of.get(ptr).copied() {
                Some(ViewTarget::Field { node, field }) => {
                    let field_shape = self.nodes[node].slots().get(field as usize);
                    let ok = field_shape == Some(&shape_of(*v))
                        && field_shape.is_some_and(|s| !table.is_indirect(s.ty));
                    single(*ptr, ok)
                }
                Some(ViewTarget::Whole(target_node)) => {
                    if let Some(&src_node) = self.node_of.get(v) {
                        if self.same_shape(target_node, src_node)
                            && !self.nodes[src_node]
                                .slots()
                                .iter()
                                .any(|field| table.needs_clone(field.ty))
                        {
                            vec![*ptr, *v]
                        } else {
                            Vec::new()
                        }
                    } else if self.can_store_whole_value(target_node, *v, func, table) {
                        vec![*ptr]
                    } else {
                        Vec::new()
                    }
                }
                None => Vec::new(),
            },
            // A node in another node's field: the outer object holding it is what decides.
            // If the outer `Aggregate` is not a tracked node (e.g. a `[Word; 8]` array built
            // after an 80-round loop), an immutable scalar `Copy` struct can be materialized
            // right at this aggregate site without escaping its defining loop.
            OpKind::Aggregate { fields, .. } => {
                match op.result.and_then(|r| self.node_of.get(&r)) {
                    Some(&parent) => fields
                        .iter()
                        .enumerate()
                        .filter(|(index, v)| {
                            // `None == None` would let a *view* sit here unnoticed, and the
                            // rewrite has no value to put in its place.
                            matches!(
                                self.nested.get(&(parent, *index as u32)),
                                Some(child) if self.node_of.get(v) == Some(child)
                            )
                        })
                        .map(|(_, v)| *v)
                        .collect(),
                    None => fields
                        .iter()
                        .copied()
                        .filter(|v| {
                            self.node_of
                                .get(v)
                                .is_some_and(|&child| self.can_late_materialize(child, table))
                        })
                        .collect(),
                }
            }
            OpKind::Cast {
                kind: CastKind::PtrToPtr | CastKind::Subtype,
                v,
                ..
            } => single(
                *v,
                op.result
                    .is_some_and(|result| self.view_of.contains_key(&result)),
            ),
            // `[u8; N]` to `uN`: the bytes are consumed one at a time, so the array never exists.
            OpKind::Cast {
                kind: CastKind::Transmute,
                v,
                to,
                ..
            } => single(
                *v,
                self.node_of.get(v).is_some_and(|node| {
                    op.result
                        .is_some_and(|result| shape_of(result) == Shape::baseline(*to))
                        && candidates::byte_array_transmute(table, self.nodes[*node].shape.ty, *to)
                            .is_some()
                }),
            ),
            _ => Vec::new(),
        }
    }
}

/// The target a tracked view's path names: `[]` is the whole object, `[Field]` is one field
/// (behind the node's `Downcast` when it has one), and anything else is not tracked.
fn tracked_view(node_id: NodeId, path: &[Proj], node: &Node) -> Option<ViewTarget> {
    match path {
        [] => Some(ViewTarget::Whole(node_id)),
        [Proj::Field { field, .. }] => match &node.layout {
            NodeLayout::MultiEnum(_) => node.slot_of(None, *field).map(|slot| ViewTarget::Field {
                node: node_id,
                field: slot as u32,
            }),
            NodeLayout::Single { variant: 0, .. } => Some(ViewTarget::Field {
                node: node_id,
                field: *field,
            }),
            NodeLayout::Single { .. } => None,
        },
        [Proj::Downcast { variant: k }, Proj::Field { field, .. }] => match &node.layout {
            NodeLayout::MultiEnum(_) => {
                node.slot_of(Some(*k), *field)
                    .map(|slot| ViewTarget::Field {
                        node: node_id,
                        field: slot as u32,
                    })
            }
            NodeLayout::Single { variant, .. } if *k == *variant => Some(ViewTarget::Field {
                node: node_id,
                field: *field,
            }),
            NodeLayout::Single { .. } => None,
        },
        _ => None,
    }
}

// ---------------------------------------------------------------------------------------------
// The rewrite
// ---------------------------------------------------------------------------------------------

/// The whole rewrite. `None` means the function was in a shape the rewrite does not model, and the
/// caller keeps the original.
fn rewrite(func: &Func, table: &TypeTable, analysis: &Analysis, cfg: &Cfg) -> Option<(Func, u32)> {
    let mut rewriter = Rewriter {
        old: func,
        table,
        analysis,
        cfg,
        builder: FuncBuilder::new(func.item, func.sig.clone()),
        map: BTreeMap::new(),
        carriers: BTreeMap::new(),
        exit: vec![BTreeMap::new(); func.blocks.len()],
        merged: vec![Vec::new(); func.blocks.len()],
        live_in: live_nodes(func, analysis, cfg),
        constants: BTreeMap::new(),
        materialized: BTreeMap::new(),
        invoke_ops: BTreeMap::new(),
        params_added: 0,
    };
    rewriter.run()?;
    let mut built = rewriter.builder.finish();
    for (value, carrier) in rewriter.carriers {
        built.values[value].carrier = carrier;
    }
    // Eliminating a projection may alias an existing field, but cannot relabel it. Newly
    // generated fields already have their reconstruction shape, independently of their readers.
    for (old, new) in rewriter.map {
        if Shape::of(func, old) != Shape::of(&built, new) {
            return None;
        }
    }
    built
        .verify_carriers(table, super::observed_carriers(func))
        .ok()?;
    Some((built, rewriter.params_added))
}

/// Backward node liveness over `active` nodes: `live_in[b]` contains every `node ∈ active`
/// defined outside `b` that is used (directly, via a tracked view, or via a nested parent) in `b`
/// or in a block reachable from `b`.
fn backward_node_liveness(
    func: &Func,
    analysis: &Analysis,
    cfg: &Cfg,
    active: &BTreeSet<NodeId>,
) -> Vec<BTreeSet<NodeId>> {
    let blocks = func.blocks.len();
    let mut nested_children: BTreeMap<NodeId, Vec<NodeId>> = BTreeMap::new();
    for (&(parent, _), &child) in &analysis.nested {
        if active.contains(&child) {
            nested_children.entry(parent).or_default().push(child);
        }
    }
    let mut used: Vec<BTreeSet<NodeId>> = vec![BTreeSet::new(); blocks];
    let mut defined: Vec<BTreeSet<NodeId>> = vec![BTreeSet::new(); blocks];
    for &node in active {
        let bi = analysis.nodes[node].block.0 as usize;
        if bi < blocks {
            defined[bi].insert(node);
        }
    }
    for &id in &cfg.doms.rpo {
        let bi = id.0 as usize;
        let block = &func.blocks[id];
        let mut record = |v: ValueId| {
            if let Some(&n) = analysis.node_of.get(&v) {
                if active.contains(&n) {
                    used[bi].insert(n);
                }
            }
            if let Some(view) = analysis.view_of.get(&v) {
                let n = view.node();
                if active.contains(&n) {
                    used[bi].insert(n);
                }
            }
        };
        for op in block.all_ops() {
            op.kind.for_each_use(&mut record);
        }
        block.term.for_each_use(record);
        // Close `used[bi]` under nested children so any parent use keeps its nested children live.
        let mut work: Vec<NodeId> = used[bi].iter().copied().collect();
        while let Some(parent) = work.pop() {
            if let Some(children) = nested_children.get(&parent) {
                for &child in children {
                    if used[bi].insert(child) {
                        work.push(child);
                    }
                }
            }
        }
    }
    let mut live_in: Vec<BTreeSet<NodeId>> = vec![BTreeSet::new(); blocks];
    loop {
        let mut changed = false;
        for &id in cfg.doms.rpo.iter().rev() {
            let bi = id.0 as usize;
            let mut next = used[bi].clone();
            for &succ in &cfg.doms.succs[id] {
                next.extend(live_in[succ.0 as usize].iter().copied());
            }
            for &def in &defined[bi] {
                next.remove(&def);
            }
            if next != live_in[bi] {
                live_in[bi] = next;
                changed = true;
            }
        }
        if !changed {
            return live_in;
        }
    }
}

/// The live-node dataflow: which virtual nodes have field values on entry to each block.
///
/// Intersects forward dominance ("created in a block that dominates this one") with backward
/// liveness ("reachable from this block to an actual use"), so dead virtual nodes never acquire
/// superfluous merge/unwind block parameters.
fn live_nodes(func: &Func, analysis: &Analysis, cfg: &Cfg) -> Vec<BTreeSet<NodeId>> {
    let blocks = func.blocks.len();
    let all: BTreeSet<NodeId> = (0..analysis.nodes.len())
        .filter(|node| !analysis.escaped.contains(node))
        .collect();
    let mut created: Vec<BTreeSet<NodeId>> = vec![BTreeSet::new(); blocks];
    for node in &all {
        created[analysis.nodes[*node].block.0 as usize].insert(*node);
    }
    let mut live_in: Vec<BTreeSet<NodeId>> = vec![all.clone(); blocks];
    live_in[0] = BTreeSet::new();
    loop {
        let mut changed = false;
        for &id in &cfg.doms.rpo {
            let index = id.0 as usize;
            if index == 0 {
                continue;
            }
            let mut next: Option<BTreeSet<NodeId>> = None;
            for pred in cfg.reachable_preds(id) {
                let pred_idx = pred.0 as usize;
                let out: BTreeSet<NodeId> = live_in[pred_idx]
                    .union(&created[pred_idx])
                    .copied()
                    .collect();
                next = Some(match next {
                    None => out,
                    Some(current) => current.intersection(&out).copied().collect(),
                });
            }
            let next = next.unwrap_or_default();
            if next != live_in[index] {
                live_in[index] = next;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let bwd = backward_node_liveness(func, analysis, cfg, &all);
    for (dom_set, bwd_set) in live_in.iter_mut().zip(&bwd) {
        dom_set.retain(|node| bwd_set.contains(node));
    }
    live_in
}

struct Rewriter<'a> {
    old: &'a Func,
    table: &'a TypeTable,
    analysis: &'a Analysis,
    cfg: &'a Cfg,
    builder: FuncBuilder,
    /// Old value to new value, for every value that survives.
    map: BTreeMap<ValueId, ValueId>,
    /// Explicit carriers of retained values and generated field parameters. Other generated
    /// scalar operations use the builder's baseline carrier.
    carriers: BTreeMap<ValueId, Carrier>,
    /// Per block, the field values of every live node on exit.
    exit: Vec<State>,
    /// Per block, the merged nodes it takes parameters for and which of their fields are passed on
    /// every incoming edge.
    merged: Vec<Vec<(NodeId, Vec<bool>)>>,
    live_in: Vec<BTreeSet<NodeId>>,
    /// The bit pattern of every scalar constant the rewrite has a *new* value for, which is what
    /// lets a `[u8; N]` of literals become one literal rather than a chain of shifts.
    constants: BTreeMap<ValueId, u128>,
    /// Per predecessor block, the real object built for a virtual node one of its edges passes
    /// into a real parameter — one `Aggregate` per block however many edges share it.
    materialized: BTreeMap<(RBlockId, NodeId), ValueId>,
    /// Remapped protected ops for `RTerm::Invoke` blocks, prepared during the RPO op walk so
    /// their result values are mapped before `normal` successors run.
    invoke_ops: BTreeMap<RBlockId, InvokeOp>,
    params_added: u32,
}

/// One field of a live node: an ordinary value, or another node this one holds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FieldVal {
    Value(ValueId),
    Node(NodeId),
}

impl FieldVal {
    /// The value this field is, when it is one. A nested node is not a value at all, so anything
    /// that needs one — a block argument, a `Deref` result — fails the rewrite instead.
    fn value(self) -> Option<ValueId> {
        match self {
            FieldVal::Value(value) => Some(value),
            FieldVal::Node(_) => None,
        }
    }
}

/// A live node's field values in one block's state.
type State = BTreeMap<NodeId, Vec<FieldVal>>;

impl Rewriter<'_> {
    fn run(&mut self) -> Option<()> {
        for _ in 1..self.old.blocks.len() {
            self.builder.block();
        }
        for cell in &self.old.cells {
            self.builder.cell(cell.ty, cell.boxed, cell.origin);
        }
        for param in self.old.blocks[FuncBuilder::ENTRY].params.clone() {
            let def = self.old.values[param];
            let new = self.builder.param(def.ty, def.origin);
            self.retain(param, new);
        }
        let rpo = self.cfg.doms.rpo.clone();
        for id in &rpo {
            let mut state = self.enter(*id)?;
            self.ops(*id, &mut state)?;
            self.exit[id.0 as usize] = state;
        }
        // Terminators last: an edge needs the target's parameter layout, which is decided when
        // the target is walked, and a back edge's target is walked first.
        for id in &rpo {
            let term = self.term(*id)?;
            self.builder.terminate(*id, term);
        }
        Some(())
    }

    /// The block's parameters, and the field values every live node enters it with.
    fn enter(&mut self, id: RBlockId) -> Option<State> {
        let mut state = State::new();
        if id.0 == 0 {
            return Some(state);
        }
        let (processed, header) = self.incoming_blocks(id);
        for param in self.old.blocks[id].params.clone() {
            let def = self.old.values[param];
            match self.analysis.live_node(param) {
                Some(node) => {
                    let values = self.fresh_params(id, node, def.origin);
                    state.insert(node, values);
                }
                None => {
                    let new = self.builder.block_param(id, def.ty, def.origin);
                    self.retain(param, new);
                }
            }
        }
        if processed.is_empty() {
            return Some(state);
        }
        for node in self.live_in[id.0 as usize].clone() {
            let arity = self.analysis.arity(node);
            let origin = self.old.values[self.analysis.nodes[node].def].origin;
            let mut flags = Vec::with_capacity(arity);
            let mut values = Vec::with_capacity(arity);
            for field in 0..arity {
                let mut incoming = Vec::with_capacity(processed.len());
                for pred in &processed {
                    incoming.push(*self.exit[pred.0 as usize].get(&node)?.get(field)?);
                }
                let first = *incoming.first()?;
                if (!header || !self.analysis.mutated_nodes.contains(&node))
                    && incoming.iter().all(|value| *value == first)
                {
                    flags.push(false);
                    values.push(first);
                } else {
                    // A parameter carries a value; a nested node cannot be one, so a slot holding
                    // one that reaches a merge is a shape the rewrite does not model.
                    incoming
                        .iter()
                        .map(|value| value.value())
                        .collect::<Option<Vec<_>>>()?;
                    let shape = self.analysis.nodes[node].slots()[field];
                    flags.push(true);
                    values.push(FieldVal::Value(self.field_param(id, shape, origin)));
                    self.params_added += 1;
                }
            }
            self.merged[id.0 as usize].push((node, flags));
            state.insert(node, values);
        }
        Some(state)
    }

    /// The reachable predecessors of `id` already walked, and whether any is a back edge — which
    /// makes `id` a loop header, whose every live field takes a parameter.
    fn incoming_blocks(&self, id: RBlockId) -> (Vec<RBlockId>, bool) {
        let order = |block: RBlockId| self.cfg.doms.order[block];
        let mut processed = Vec::new();
        let mut header = false;
        for pred in self.cfg.reachable_preds(id) {
            if order(pred) < order(id) {
                processed.push(pred);
            } else {
                header = true;
            }
        }
        (processed, header)
    }

    /// One block parameter per field of `node`.
    fn fresh_params(&mut self, id: RBlockId, node: NodeId, origin: OriginId) -> Vec<FieldVal> {
        let fields = self.analysis.nodes[node].slots().to_vec();
        self.params_added += fields.len() as u32;
        fields
            .into_iter()
            .map(|shape| FieldVal::Value(self.field_param(id, shape, origin)))
            .collect()
    }

    fn field_param(&mut self, id: RBlockId, shape: Shape, origin: OriginId) -> ValueId {
        let value = self.builder.block_param(id, shape.ty, origin);
        self.carriers.insert(value, shape.carrier);
        value
    }

    /// A freshly emitted retained definition keeps its selected carrier. Projection aliases
    /// bypass this method because their field's carrier is already fixed.
    fn retain(&mut self, old: ValueId, new: ValueId) {
        self.carriers.insert(new, self.old.values[old].carrier);
        self.map.insert(old, new);
    }

    fn shape(&self, value: ValueId) -> Shape {
        let mut shape = Shape::of(self.builder.func(), value);
        if let Some(carrier) = self.carriers.get(&value) {
            shape.carrier = *carrier;
        }
        shape
    }

    /// Current initialized fields in the exact shape their merge or materializer expects.
    fn field_values(&self, node: NodeId, state: &State) -> Option<Vec<ValueId>> {
        let values = state.get(&node)?;
        let fields = self.analysis.nodes[node].slots();
        if values.len() != fields.len() {
            return None;
        }
        values
            .iter()
            .zip(fields)
            .map(|(value, shape)| {
                let value = value.value()?;
                (self.shape(value) == *shape).then_some(value)
            })
            .collect()
    }

    fn value(&self, old: ValueId) -> Option<ValueId> {
        self.map.get(&old).copied()
    }

    /// [`Rewriter::value`] over an optional operand: `None` stays `None`, and a value that did not
    /// survive fails the rewrite.
    fn optional(&self, old: Option<ValueId>) -> Option<Option<ValueId>> {
        match old {
            Some(old) => Some(Some(self.value(old)?)),
            None => Some(None),
        }
    }

    /// Walks a block's operations, updating the state and emitting what survives.
    fn ops(&mut self, id: RBlockId, state: &mut State) -> Option<()> {
        for position in 0..self.old.blocks[id].plain_ops.len() {
            let op = self.old.blocks[id].plain_ops[position].clone();
            if let Some(result) = op.result {
                // A definition of a virtual node: the object is never built.
                if let Some(node) = self.analysis.live_node(result) {
                    if self.define(id, node, result, &op.kind, state)? {
                        continue;
                    }
                }
                // A view of a node that stayed virtual is not a value at all. A view of one that
                // escaped is an ordinary reference to an ordinary object, and is emitted as it
                // stands — dropping it would leave its uses with nothing to read.
                if self.analysis.live_view(result).is_some() {
                    continue;
                }
            }
            if self.consume(id, &op, state)? {
                continue;
            }
            let mut kind = op.kind.clone();
            if let OpKind::Aggregate { fields, .. } = &mut kind {
                for field in fields.iter_mut() {
                    if let Some(new) = self.map.get(field).copied() {
                        *field = new;
                    } else {
                        let child = self.analysis.live_node(*field)?;
                        *field = self.materialize_at(id, child, state)?;
                    }
                }
            } else {
                self.remap(&mut kind)?;
            }
            match op.result {
                Some(result) => {
                    let ty = self.old.values[result].ty;
                    let bits = match kind {
                        OpKind::Const(ConstTree::Scalar { bits, .. }) => Some(bits),
                        _ => None,
                    };
                    let new = self.builder.op(id, kind, ty, op.origin);
                    if let Some(bits) = bits {
                        self.constants.insert(new, bits);
                    }
                    self.retain(result, new);
                }
                None => self.builder.effect(id, kind, op.origin),
            }
        }
        if let RTerm::Invoke { op, .. } = &self.old.blocks[id].term {
            let mut kind = op.kind.clone();
            self.remap(&mut kind)?;
            let new_result = match op.result {
                Some(old_res) => {
                    let ty = self.old.values[old_res].ty;
                    let new_res = self.builder.value(ty, op.origin);
                    self.retain(old_res, new_res);
                    Some(new_res)
                }
                None => None,
            };
            let invoke_op = InvokeOp::try_from_op(Op {
                result: new_result,
                origin: op.origin,
                kind,
            })
            .ok()?;
            self.invoke_ops.insert(id, invoke_op);
        }
        Some(())
    }

    fn emit_const(
        &mut self,
        id: RBlockId,
        tree: ConstTree,
        ty: TypeId,
        origin: OriginId,
    ) -> ValueId {
        let bits = match tree {
            ConstTree::Scalar { bits, .. } => Some(bits),
            _ => None,
        };
        let value = self.builder.op(id, OpKind::Const(tree), ty, origin);
        if let Some(bits) = bits {
            self.constants.insert(value, bits);
        }
        value
    }

    fn define_enum_slots(
        &mut self,
        id: RBlockId,
        info: &EnumInfo,
        active_variant: u32,
        active_values: Vec<ValueId>,
        origin: OriginId,
    ) -> Option<Vec<FieldVal>> {
        let active = active_variant as usize;
        let vinfo = info.variants.get(active)?;
        if active_values.len() != vinfo.fields.len() {
            return None;
        }
        let mut out =
            Vec::with_capacity(1 + info.variants.iter().map(|v| v.fields.len()).sum::<usize>());
        let tag_tree = ConstTree::Scalar {
            bits: mask(vinfo.logical_discr as u128, info.discr_bytes),
            bytes: info.discr_bytes,
        };
        out.push(FieldVal::Value(self.emit_const(
            id,
            tag_tree,
            info.discr_ty,
            origin,
        )));
        for (idx, variant) in info.variants.iter().enumerate() {
            if idx == active {
                out.extend(active_values.iter().copied().map(FieldVal::Value));
            } else {
                for &field_ty in &variant.fields {
                    let default_tree = default_const_tree(self.table, field_ty)?;
                    let val = self.emit_const(id, default_tree, field_ty, origin);
                    out.push(FieldVal::Value(val));
                }
            }
        }
        Some(out)
    }

    /// A node's creation site. Returns whether the op was consumed.
    fn define(
        &mut self,
        id: RBlockId,
        node: NodeId,
        result: ValueId,
        kind: &OpKind,
        state: &mut State,
    ) -> Option<bool> {
        let origin = self.old.values[result].origin;
        let fields = self.analysis.nodes[node].slots().to_vec();
        let enum_info = self.analysis.nodes[node].enum_info().cloned();
        let deref_from = match self.analysis.nodes[node].origin {
            NodeOrigin::DerefEnum(src) => Some(src),
            NodeOrigin::Direct | NodeOrigin::CopyOf(_) => None,
        };
        let values: Vec<FieldVal> = match kind {
            OpKind::Aggregate {
                variant, fields, ..
            } => {
                if let Some(info) = enum_info.as_ref() {
                    let mapped = fields
                        .iter()
                        .map(|f| self.value(*f))
                        .collect::<Option<Vec<_>>>()?;
                    self.define_enum_slots(id, info, *variant, mapped, origin)?
                } else {
                    fields
                        .iter()
                        .enumerate()
                        .map(|(index, field)| {
                            // A field the analysis pinned to a node is that node, already in the state.
                            match self.analysis.nested.get(&(node, index as u32)) {
                                Some(&child) if self.analysis.live_node(*field) == Some(child) => {
                                    Some(FieldVal::Node(child))
                                }
                                _ => self.value(*field).map(FieldVal::Value),
                            }
                        })
                        .collect::<Option<_>>()?
                }
            }
            OpKind::Const(tree) => {
                let (variant, trees) = match tree {
                    ConstTree::Aggregate(trees) => (0, trees.clone()),
                    ConstTree::Variant { variant, fields } => (*variant, fields.clone()),
                    _ => return Some(false),
                };
                if let Some(info) = enum_info.as_ref() {
                    let vinfo = info.variants.get(variant as usize)?;
                    if trees.len() != vinfo.fields.len() {
                        return None;
                    }
                    let active_values: Vec<ValueId> = trees
                        .into_iter()
                        .zip(&vinfo.fields)
                        .map(|(t, &ty)| self.emit_const(id, t, ty, origin))
                        .collect();
                    self.define_enum_slots(id, info, variant, active_values, origin)?
                } else {
                    trees
                        .into_iter()
                        .zip(&fields)
                        .map(|(tree, shape)| {
                            FieldVal::Value(self.emit_const(id, tree, shape.ty, origin))
                        })
                        .collect()
                }
            }
            // A copy of a node that is still virtual shares its field values; a copy of one that
            // escaped reads them back out of the real object.
            OpKind::Copy(source) => match self.analysis.live_node(*source) {
                Some(from) => state.get(&from)?.clone(),
                None => {
                    if enum_info.is_some() {
                        return None;
                    }
                    let base = self.value(*source)?;
                    let downcast = self.analysis.nodes[node].downcast();
                    fields
                        .iter()
                        .enumerate()
                        .map(|(field, shape)| {
                            let read = self.builder.op(
                                id,
                                OpKind::Field {
                                    base,
                                    variant: downcast,
                                    field: field as u32,
                                },
                                shape.ty,
                                origin,
                            );
                            // The aggregate `Copy` cloned this field even when its JavaScript
                            // representation has identity (fat pointers and nested products).
                            let copied = self.builder.op(id, OpKind::Copy(read), shape.ty, origin);
                            FieldVal::Value(copied)
                        })
                        .collect()
                }
            },
            OpKind::Deref(_) if deref_from.is_some() => state.get(&deref_from?)?.clone(),
            // A move renames, a deref of a whole-object view reads it, and a `Field` naming a
            // nested node names the node: either way it is already in the state under this id.
            OpKind::Move(_) | OpKind::Deref(_) => return Some(true),
            OpKind::Field { base, field, .. } => {
                let base = self.analysis.live_node(*base)?;
                let slot = *state.get(&base)?.get(*field as usize)?;
                return (slot == FieldVal::Node(node)).then_some(true);
            }
            _ => return Some(false),
        };
        if values.len() != fields.len() {
            return None;
        }
        for (value, shape) in values.iter().zip(&fields) {
            let actual = match value {
                FieldVal::Value(value) => self.shape(*value),
                FieldVal::Node(node) => self.analysis.nodes[*node].shape,
            };
            if actual != *shape {
                return None;
            }
        }
        state.insert(node, values);
        Some(true)
    }

    /// An op that reads or writes a virtual node. Returns whether it was consumed.
    fn consume(&mut self, id: RBlockId, op: &Op, state: &mut State) -> Option<bool> {
        match &op.kind {
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                let Some(node) = self.analysis.live_node(*base) else {
                    return Some(false);
                };
                let slot = self.analysis.nodes[node].slot_of(*variant, *field)?;
                let value = state.get(&node)?.get(slot)?.value()?;
                self.map.insert(op.result?, value);
            }
            OpKind::SetField {
                base,
                variant,
                field,
                v,
            } => {
                let Some(node) = self.analysis.live_node(*base) else {
                    return Some(false);
                };
                let slot = self.analysis.nodes[node].slot_of(*variant, *field)?;
                let value = FieldVal::Value(self.value(*v)?);
                *state.get_mut(&node)?.get_mut(slot)? = value;
            }
            OpKind::Deref(pointer) => {
                let Some(ViewTarget::Field { node, field }) = self.analysis.live_view(*pointer)
                else {
                    return Some(false);
                };
                let value = state.get(&node)?.get(field as usize)?.value()?;
                self.map.insert(op.result?, value);
            }
            OpKind::StoreThrough { ptr, v } => match self.analysis.live_view(*ptr) {
                Some(ViewTarget::Field { node, field }) => {
                    let value = FieldVal::Value(self.value(*v)?);
                    *state.get_mut(&node)?.get_mut(field as usize)? = value;
                }
                Some(ViewTarget::Whole(target_node)) => {
                    if let Some(src_node) = self.analysis.live_node(*v) {
                        if !self.analysis.same_shape(target_node, src_node) {
                            return Some(false);
                        }
                        let new_slots = state.get(&src_node)?.clone();
                        *state.get_mut(&target_node)? = new_slots;
                    } else if self.analysis.nodes[target_node].enum_info().is_none() {
                        let base = self.value(*v)?;
                        let downcast = self.analysis.nodes[target_node].downcast();
                        let fields = self.analysis.nodes[target_node].slots().to_vec();
                        let new_slots: Vec<FieldVal> = fields
                            .iter()
                            .enumerate()
                            .map(|(field, shape)| {
                                let read = self.builder.op(
                                    id,
                                    OpKind::Field {
                                        base,
                                        variant: downcast,
                                        field: field as u32,
                                    },
                                    shape.ty,
                                    op.origin,
                                );
                                FieldVal::Value(read)
                            })
                            .collect();
                        *state.get_mut(&target_node)? = new_slots;
                    } else {
                        return Some(false);
                    }
                }
                None => return Some(false),
            },
            OpKind::Discriminant(base) => {
                let Some(node) = self.analysis.live_node(*base) else {
                    return Some(false);
                };
                let result = op.result?;
                let ty = self.old.values[result].ty;
                match self.analysis.nodes[node].layout.clone() {
                    NodeLayout::MultiEnum(info) => {
                        let tag = state.get(&node)?.first()?.value()?;
                        let out = if ty == info.discr_ty {
                            tag
                        } else {
                            self.table.int_info(ty)?;
                            self.builder.op(
                                id,
                                OpKind::Cast {
                                    kind: CastKind::IntToInt,
                                    v: tag,
                                    from: info.discr_ty,
                                    to: ty,
                                },
                                ty,
                                op.origin,
                            )
                        };
                        self.map.insert(result, out);
                    }
                    NodeLayout::Single { variant, .. } => {
                        let (_, bits) = self.table.int_info(ty)?;
                        let node_ty = self.analysis.nodes[node].shape.ty;
                        let discriminant = self.table.logical_discriminant(node_ty, variant)?;
                        let bytes = (bits / 8) as u8;
                        let kind = OpKind::Const(ConstTree::Scalar {
                            bits: mask(discriminant as u128, bytes),
                            bytes,
                        });
                        let new = self.builder.op(id, kind, ty, op.origin);
                        self.map.insert(result, new);
                    }
                }
            }
            OpKind::SetDiscriminant { base, variant } => {
                let Some(node) = self.analysis.live_node(*base) else {
                    return Some(false);
                };
                let Some(info) = self.analysis.nodes[node].enum_info().cloned() else {
                    return Some(false);
                };
                let discr = info.variants.get(*variant as usize)?.logical_discr;
                let tag_tree = ConstTree::Scalar {
                    bits: mask(discr as u128, info.discr_bytes),
                    bytes: info.discr_bytes,
                };
                let new_tag = self.emit_const(id, tag_tree, info.discr_ty, op.origin);
                *state.get_mut(&node)?.get_mut(0)? = FieldVal::Value(new_tag);
            }
            OpKind::Cast {
                kind: CastKind::Transmute,
                v,
                to,
                ..
            } => {
                let Some(node) = self.analysis.live_node(*v) else {
                    return Some(false);
                };
                let ty = self.analysis.nodes[node].shape.ty;
                let Some((element, bits)) = candidates::byte_array_transmute(self.table, ty, *to)
                else {
                    return Some(false);
                };
                let bytes: Vec<ValueId> = state
                    .get(&node)?
                    .iter()
                    .map(|field| field.value())
                    .collect::<Option<_>>()?;
                let result = op.result?;
                let value = self.bytes_to_int(id, &bytes, (element, *to, bits), op.origin)?;
                self.map.insert(result, value);
            }
            _ => return Some(false),
        }
        Some(true)
    }

    /// `bytes[0] | bytes[1] << 8 | ..`, the chain `js/unsize.rs::bytes_to_int` prints for a real
    /// array, over the values that array would have held.
    fn bytes_to_int(
        &mut self,
        id: RBlockId,
        bytes: &[ValueId],
        types: (TypeId, TypeId, u32),
        origin: OriginId,
    ) -> Option<ValueId> {
        let (element, to, bits) = types;
        let width = (bits / 8) as usize;
        // Every byte a literal: the whole chain is one literal, which is what v1's `sroa` did for
        // `u32::from_le_bytes([..])` over a constant array.
        let literals: Option<Vec<u128>> = bytes
            .get(..width)?
            .iter()
            .map(|byte| self.constants.get(byte).copied())
            .collect();
        if let Some(literals) = literals {
            let folded = literals
                .iter()
                .enumerate()
                .fold(0u128, |acc, (index, byte)| {
                    acc | (mask(*byte, 1) << (index * 8))
                });
            let kind = OpKind::Const(ConstTree::Scalar {
                bits: folded,
                bytes: width as u8,
            });
            let value = self.builder.op(id, kind, to, origin);
            self.constants.insert(value, folded);
            return Some(value);
        }
        let widen = |rewriter: &mut Self, byte: ValueId| {
            rewriter.builder.op(
                id,
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v: byte,
                    from: element,
                    to,
                },
                to,
                origin,
            )
        };
        // `bytes` already holds *new* value ids: the state is built as the rewrite goes.
        let first = *bytes.first()?;
        let mut combined = widen(self, first);
        for index in 1..(bits / 8) as usize {
            let byte = *bytes.get(index)?;
            let wide = widen(self, byte);
            // The shift amount is spelled at the shifted type, so a `BigInt` target gets a
            // `BigInt` literal without this pass having to find a `u32` in the table.
            let amount = self.builder.op(
                id,
                OpKind::Const(ConstTree::Scalar {
                    bits: (index * 8) as u128,
                    bytes: (bits / 8) as u8,
                }),
                to,
                origin,
            );
            let shifted = self.builder.op(
                id,
                OpKind::Binary {
                    op: BinaryOp::Shl,
                    l: wide,
                    r: amount,
                    ty: to,
                },
                to,
                origin,
            );
            combined = self.builder.op(
                id,
                OpKind::Binary {
                    op: BinaryOp::BitOr,
                    l: combined,
                    r: shifted,
                    ty: to,
                },
                to,
                origin,
            );
        }
        Some(combined)
    }

    fn term(&mut self, id: RBlockId) -> Option<RTerm> {
        Some(match self.old.blocks[id].term.clone() {
            RTerm::Goto(target) => {
                let args = self.edge(id, target.block, &target.args)?;
                RTerm::Goto(BlockTarget::new(target.block, args))
            }
            RTerm::Switch {
                scrut,
                scrut_ty,
                cases,
                default,
            } => RTerm::Switch {
                scrut: self.value(scrut)?,
                scrut_ty,
                cases: cases
                    .iter()
                    .map(|case| {
                        let args = self.edge(id, case.target.block, &case.target.args)?;
                        Some(SwitchCase::new(
                            case.value,
                            BlockTarget::new(case.target.block, args),
                        ))
                    })
                    .collect::<Option<_>>()?,
                default: BlockTarget::new(
                    default.block,
                    self.edge(id, default.block, &default.args)?,
                ),
            },
            RTerm::Invoke { normal, unwind, .. } => {
                let op = self.invoke_ops.remove(&id)?;
                let normal_args = self.edge(id, normal.block, &normal.args)?;
                let unwind_args = self.edge(id, unwind.block, &unwind.args)?;
                RTerm::Invoke {
                    op: Box::new(op),
                    normal: BlockTarget::new(normal.block, normal_args),
                    unwind: BlockTarget::new(unwind.block, unwind_args),
                }
            }
            RTerm::Return(v) => RTerm::Return(match v {
                Some(old) => Some(if let Some(new) = self.value(old) {
                    new
                } else {
                    let node = self.analysis.live_node(old)?;
                    self.materialize(id, node)?
                }),
                None => None,
            }),
            RTerm::Throw(v) => RTerm::Throw(self.optional(v)?),
            RTerm::Unreachable => RTerm::Unreachable,
        })
    }

    /// The arguments one edge passes: the surviving originals, then the merged nodes' fields.
    ///
    /// A virtual node passed into a parameter that is *not* virtual — escaped for its own
    /// reasons, of another shape, or no node at all — is materialized here rather than escaping
    /// everywhere: the edge gets a real object built from the node's exit-state fields.
    fn edge(&mut self, from: RBlockId, to: RBlockId, args: &[ValueId]) -> Option<Vec<ValueId>> {
        let mut out = Vec::with_capacity(args.len());
        for (position, param) in self.old.blocks[to].params.iter().enumerate() {
            let arg = *args.get(position)?;
            match self.analysis.live_node(*param) {
                Some(target) => {
                    let node = self.analysis.live_node(arg)?;
                    if !self.analysis.same_shape(node, target) {
                        return None;
                    }
                    out.extend(self.field_values(node, &self.exit[from.0 as usize])?);
                }
                None => match self.analysis.live_node(arg) {
                    Some(node) => {
                        if self.analysis.nodes[node].shape != Shape::of(self.old, *param) {
                            return None;
                        }
                        out.push(self.materialize(from, node)?);
                    }
                    None => out.push(self.value(arg)?),
                },
            }
        }
        for (node, flags) in self.merged[to.0 as usize].clone() {
            let values = self.exit[from.0 as usize].get(&node)?;
            for (field, passed) in flags.iter().enumerate() {
                if *passed {
                    let value = values.get(field)?.value()?;
                    if self.shape(value) != self.analysis.nodes[node].slots()[field] {
                        return None;
                    }
                    out.push(value);
                }
            }
        }
        Some(out)
    }

    /// The real object for a virtual node an edge passes into a real parameter: an `Aggregate`
    /// over the node's exit-state field values, built once per predecessor block.
    ///
    /// The node itself stays virtual. This is a by-value snapshot at the edge — exactly what the
    /// per-field parameters of a virtual merge already pass — boxed because the consumer needs a
    /// real object. Its fields are always plain values: a node used as a block argument has its
    /// slots unpinned during the analysis, so a nested node never sits in one (the `?` on
    /// `value()` is the backstop, and fails the rewrite rather than guessing).
    fn materialize(&mut self, from: RBlockId, node: NodeId) -> Option<ValueId> {
        if let Some(&value) = self.materialized.get(&(from, node)) {
            return Some(value);
        }
        let fields = self.field_values(node, &self.exit[from.0 as usize])?;
        let info = &self.analysis.nodes[node];
        // Aggregate construction implements the baseline layout. A different outer carrier
        // needs its own constructor or a proven explicit adapter before it can be virtualized.
        if info.shape.carrier != Carrier::Baseline {
            return None;
        }
        let (variant, fields) = match &info.layout {
            NodeLayout::MultiEnum(ei) => {
                let tag_val = *fields.first()?;
                let tag_bits = self.constants.get(&tag_val).copied()?;
                let mut found = None;
                for (v_idx, vinfo) in ei.variants.iter().enumerate() {
                    if mask(vinfo.logical_discr as u128, ei.discr_bytes) == tag_bits {
                        if found.is_some() {
                            return None;
                        }
                        found = Some((
                            v_idx as u32,
                            fields[vinfo.slot_offset..vinfo.slot_offset + vinfo.fields.len()]
                                .to_vec(),
                        ));
                    }
                }
                found?
            }
            NodeLayout::Single { variant, .. } => (*variant, fields),
        };
        let kind = OpKind::Aggregate {
            ty: info.shape.ty,
            variant,
            active_field: None,
            fields,
        };
        let def = self.old.values[info.def];
        let value = self.builder.op(from, kind, def.ty, def.origin);
        self.materialized.insert((from, node), value);
        Some(value)
    }

    /// Materializes a virtual single-variant baseline node from the current mid-block `state`
    /// right before an escaping `OpKind::Aggregate`.
    fn materialize_at(&mut self, block: RBlockId, node: NodeId, state: &State) -> Option<ValueId> {
        let fields = self.field_values(node, state)?;
        let info = &self.analysis.nodes[node];
        let NodeLayout::Single { variant, .. } = info.layout else {
            return None;
        };
        if info.shape.carrier != Carrier::Baseline {
            return None;
        }
        let kind = OpKind::Aggregate {
            ty: info.shape.ty,
            variant,
            active_field: None,
            fields,
        };
        let def = self.old.values[info.def];
        Some(self.builder.op(block, kind, def.ty, def.origin))
    }

    /// Rewrites every value an op reads to its new id.
    fn remap(&self, kind: &mut OpKind) -> Option<()> {
        let mut all_mapped = true;
        kind.for_each_use(|v| {
            if !self.map.contains_key(&v) {
                all_mapped = false;
            }
        });
        if !all_mapped {
            return None;
        }
        kind.visit_values_mut(|v| {
            if let Some(&new) = self.map.get(v) {
                *v = new;
            }
        });
        Some(())
    }
}

#[cfg(test)]
mod tests;
