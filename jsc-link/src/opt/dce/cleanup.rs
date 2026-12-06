//! Dead op/cell sweeping, trivial and dead block-parameter elimination, and value compaction.

use std::collections::{BTreeMap, BTreeSet};

use rcgjs_object::index_vec::IndexVec;

use crate::jir::repr::{
    Carrier, CellId, Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId,
};
use crate::jir::semantic::{CallSemantic, ConstTree, DropGlue, TypeId};
use crate::jir::TypeTable;
use crate::lower::fuse::{op_purity, Purity};

use super::super::cfg::Cfg;
use super::substitute;

/// Deletes ops whose result nothing reads and whose own work is `Const` or `Read`.
///
/// Iterated to a fixpoint here rather than left to the outer rounds, so that a chain of dead
/// definitions longer than [`super::ROUNDS`] goes in one call. `pure_call` is the D7 extension: a
/// `Call` with an unused result is `Effect` to [`op_purity`], but an oracle backed by the
/// effects summaries can vouch that a particular callee neither writes nor observes, and then
/// the dead call goes too.
pub(super) fn remove_dead_ops(
    func: &mut Func,
    pure_call: Option<&dyn Fn(&RCallee) -> bool>,
) -> bool {
    let mut changed = false;
    loop {
        let mut used: IndexVec<ValueId, bool> = IndexVec::from_elem(false, func.values.len());
        let mut used_cells: IndexVec<CellId, bool> = IndexVec::from_elem(false, func.cells.len());
        let mut observed_cells: IndexVec<CellId, bool> =
            IndexVec::from_elem(false, func.cells.len());
        let mark = |v: ValueId, used: &mut IndexVec<ValueId, bool>| {
            if let Some(slot) = used.get_mut(v) {
                *slot = true;
            }
        };
        let mark_cell = |c: CellId, cells: &mut IndexVec<CellId, bool>| {
            if let Some(slot) = cells.get_mut(c) {
                *slot = true;
            }
        };
        for block in &func.blocks {
            // The embedded Invoke op and its terminator form one exception boundary, even when a
            // purity oracle says the call has no ordinary effects and its result is otherwise dead.
            if let Some(result) = block.invoke_op().and_then(|op| op.result) {
                mark(result, &mut used);
            }
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::CellLoad(cell) => {
                        mark_cell(*cell, &mut used_cells);
                        mark_cell(*cell, &mut observed_cells);
                    }
                    OpKind::CellStore { cell, .. } => {
                        mark_cell(*cell, &mut used_cells);
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(cell),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(cell),
                        ..
                    } => {
                        mark_cell(*cell, &mut used_cells);
                        mark_cell(*cell, &mut observed_cells);
                    }
                    OpKind::Drop {
                        root: Root::Cell(cell),
                        glue,
                        ..
                    } => {
                        mark_cell(*cell, &mut used_cells);
                        if !matches!(glue, DropGlue::None) {
                            mark_cell(*cell, &mut observed_cells);
                        }
                    }
                    _ => {}
                }
                op.kind.for_each_use(|v| mark(v, &mut used));
            }
            block.term.for_each_use(|v| mark(v, &mut used));
        }
        let mut round = false;
        for block in &mut func.blocks {
            let before = block.plain_ops.len();
            block.plain_ops.retain(|op| match op.result {
                Some(result) if !used[result] => match &op.kind {
                    // Only a plain call is the oracle's to vouch for. A call the lowering
                    // intercepts — a host payload, a `rcgjs.tc.*`/`rcgjs.host.*` marker, raw
                    // JavaScript — is summarized by its Rust body, which is NOT what runs: the
                    // DOM lowering replaces it with template/effect emission whose deletion is
                    // observable (the trace regression this guard pins). The inliner's
                    // `collect_sites` spells the same refusal.
                    OpKind::Call {
                        callee,
                        semantic:
                            CallSemantic::Ordinary
                            | CallSemantic::Standard(_)
                            | CallSemantic::GlobalAllocator,
                        ..
                    } => !pure_call.is_some_and(|oracle| oracle(callee)),
                    OpKind::Call { .. } => true,
                    kind => op_purity(kind) == Purity::Effect,
                },
                None => match &op.kind {
                    OpKind::CellAlloc(cell) => used_cells.get(*cell).copied().unwrap_or(true),
                    OpKind::CellStore { cell, .. } => {
                        observed_cells.get(*cell).copied().unwrap_or(true)
                    }
                    OpKind::Call {
                        callee: RCallee::Nop,
                        semantic:
                            CallSemantic::Ordinary
                            | CallSemantic::Standard(_)
                            | CallSemantic::GlobalAllocator,
                        ..
                    } => false,
                    _ => true,
                },
                _ => true,
            });
            round |= block.plain_ops.len() != before;
        }
        changed |= round;
        if !round {
            return changed;
        }
    }
}

/// What a trivial parameter is replaced by.
enum Replacement {
    /// Every edge passes this one value.
    Value(ValueId),
    /// Every edge passes some `Const` op with this same tree at this same type; a fresh `Const`
    /// at the block's head stands in for all of them, since none of the originals need dominate
    /// the block.
    Constant(ConstTree, TypeId),
}

/// Replaces a block parameter whose incoming edges all pass one value by that value.
///
/// The entry block is never touched: its parameters are the function's, and `Func::verify` holds
/// them equal to `sig.abi.parameters`. A parameter that is passed itself on a back edge and one
/// value everywhere else is trivial — that is the loop-invariant case rule 5 exists for. Edges
/// that pass equal constant *values* through different `Const` ops (same tree, same type) are
/// one value too: the merge folds to a fresh constant at the block's head.
pub(super) fn remove_trivial_params(
    func: &mut Func,
    table: &TypeTable,
    constant_merge: bool,
) -> bool {
    let (dead_params, candidates) = {
        // Incoming edge arguments per block, in (predecessor, edge) order. Only the values matter.
        let incoming: IndexVec<RBlockId, Vec<&[ValueId]>> =
            IndexVec::from(Cfg::incoming_args(func));

        // How many places name each value, and whether a value is a parameter or a constant. Both
        // decide whether the replacement below is worth making; see `stays_named`. `constants` is
        // what lets two different `Const` ops count as one incoming value — restricted to direct,
        // non-cloned (or ZST) constants so mutable indirect aggregates are never rematerialized.
        let n_values = func.values.len();
        let mut uses: IndexVec<ValueId, usize> = IndexVec::from_elem(0, n_values);
        let mut leaf: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_values);
        let mut is_view: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_values);
        let mut moved: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_values);
        let mut mutated: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_values);
        let mut constants: BTreeMap<ValueId, &ConstTree> = BTreeMap::new();
        for block in &func.blocks {
            for &param in &block.params {
                leaf[param] = true;
            }
            for op in block.all_ops() {
                if let Some(m) = op.kind.moved() {
                    moved[m] = true;
                }
                match &op.kind {
                    OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. } => {
                        mutated[*base] = true;
                    }
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(v),
                        path,
                        ..
                    } if !matches!(path.first(), Some(Proj::Deref)) => {
                        mutated[*v] = true;
                    }
                    OpKind::Drop {
                        root: Root::Value(v),
                        glue,
                        ..
                    } if !matches!(glue, DropGlue::None) => {
                        mutated[*v] = true;
                    }
                    _ => {}
                }
                if let Some(result) = op.result {
                    match &op.kind {
                        OpKind::Const(tree) => {
                            leaf[result] = true;
                            let ty = func.values[result].ty;
                            if table.is_zst(ty)
                                || (!table.is_indirect(ty) && !table.needs_clone(ty))
                            {
                                constants.insert(result, tree);
                            }
                        }
                        OpKind::BorrowView { .. } | OpKind::RawView { .. } => {
                            is_view[result] = true;
                        }
                        _ => {}
                    }
                }
                op.kind.for_each_use(|v| uses[v] += 1);
            }
            block.term.for_each_use(|v| uses[v] += 1);
        }

        // Backward liveness over non-entry block parameters: any parameter with no use in an op or
        // non-edge terminator (Return/Throw/Switch.scrut) — including a mutually recursive cycle of
        // dead loop parameters — needs no replacement at all. Dropping all dead parameters together
        // frees the value chains that fed them for `remove_dead_ops`.
        let mut param_of: IndexVec<ValueId, Option<(RBlockId, usize)>> =
            IndexVec::from_elem(None, n_values);
        for (block_id, block) in func.blocks.iter_enumerated().skip(1) {
            for (pos, &param) in block.params.iter().enumerate() {
                param_of[param] = Some((block_id, pos));
            }
        }
        let mut live_param: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_values);
        let mut work: Vec<ValueId> = Vec::new();
        let mark_live =
            |v: ValueId, live_param: &mut IndexVec<ValueId, bool>, work: &mut Vec<ValueId>| {
                if param_of.get(v).copied().flatten().is_some() && !live_param[v] {
                    live_param[v] = true;
                    work.push(v);
                }
            };
        for block in &func.blocks {
            for op in block.all_ops() {
                op.kind
                    .for_each_use(|v| mark_live(v, &mut live_param, &mut work));
            }
            match &block.term {
                RTerm::Switch { scrut, .. } => mark_live(*scrut, &mut live_param, &mut work),
                RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) => {
                    mark_live(*v, &mut live_param, &mut work);
                }
                _ => {}
            }
        }
        while let Some(v) = work.pop() {
            let Some((block_id, pos)) = param_of[v] else {
                continue;
            };
            for args in &incoming[block_id] {
                if let Some(&arg) = args.get(pos) {
                    mark_live(arg, &mut live_param, &mut work);
                }
            }
        }
        let dead_params: BTreeSet<(RBlockId, usize)> = func
            .blocks
            .iter_enumerated()
            .skip(1)
            .flat_map(|(block_id, block)| {
                let live_ref = &live_param;
                block
                    .params
                    .iter()
                    .enumerate()
                    .filter(move |(_, &param)| !live_ref[param])
                    .map(move |(position, _)| (block_id, position))
            })
            .collect();

        // Every parameter that could go, and what would replace it.
        let mut candidates: Vec<(RBlockId, usize, ValueId, Replacement)> = Vec::new();
        for (block_id, block) in func.blocks.iter_enumerated().skip(1) {
            if incoming[block_id].is_empty() {
                continue;
            }
            for (position, &param) in block.params.iter().enumerate() {
                if dead_params.contains(&(block_id, position)) {
                    continue;
                }
                // The incoming values other than the parameter itself, one per edge.
                let mut passed = Vec::with_capacity(incoming[block_id].len());
                let mut complete = true;
                let mut has_self_edge = false;
                for args in &incoming[block_id] {
                    match args.get(position) {
                        None => {
                            complete = false;
                            break;
                        }
                        Some(&arg) if arg == param => {
                            has_self_edge = true;
                        }
                        Some(&arg) => passed.push(arg),
                    }
                }
                let (true, Some(&first)) = (complete, passed.first()) else {
                    continue;
                };
                if passed.iter().all(|&arg| arg == first) {
                    if !moved[first]
                        && !moved[param]
                        && (stays_named(&uses, &leaf, first, passed.len())
                            || (passed.len() == 1 && uses[first] == 1 && is_view[first]))
                    {
                        candidates.push((block_id, position, param, Replacement::Value(first)));
                    }
                } else if let (true, Some(&tree)) = (constant_merge, constants.get(&first)) {
                    let ty = func.values[first].ty;
                    let allocates_identity = matches!(
                        tree,
                        ConstTree::Reference(_) | ConstTree::Slice(_) | ConstTree::Dyn { .. }
                    );
                    let equal_constants = !mutated[param]
                        && !(has_self_edge && allocates_identity)
                        && passed.iter().all(|&arg| {
                            func.values[arg].ty == ty
                                && !mutated[arg]
                                && constants.get(&arg).is_some_and(|other| *other == tree)
                        });
                    if equal_constants
                        && func.values[param].ty == ty
                        && func.values[param].carrier == Carrier::Baseline
                    {
                        candidates.push((
                            block_id,
                            position,
                            param,
                            Replacement::Constant(tree.clone(), ty),
                        ));
                    }
                }
            }
        }
        (dead_params, candidates)
    };

    // A parameter replaced by another parameter that is itself going would end up standing for
    // whatever THAT one stands for, which is how the guard above gets bypassed — and a cycle of
    // two such parameters would leave both undefined. Neither is worth chasing: the round loop
    // above runs this pass again, and the chain resolves one link per round.
    let going: BTreeSet<ValueId> = candidates.iter().map(|(_, _, param, _)| *param).collect();
    let mut dropped: IndexVec<RBlockId, Vec<usize>> =
        IndexVec::from_elem(Vec::new(), func.blocks.len());
    for &(block, position) in &dead_params {
        dropped[block].push(position);
    }
    let mut inserted: IndexVec<RBlockId, Vec<Op>> =
        IndexVec::from_elem(Vec::new(), func.blocks.len());
    let mut substitution: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    for (block_id, position, param, replacement) in candidates {
        let value = match replacement {
            Replacement::Value(value) => {
                if going.contains(&value) {
                    continue;
                }
                value
            }
            Replacement::Constant(tree, ty) => {
                let def = func.values[param];
                let fresh = func.push_value(ty, def.carrier, def.origin);
                inserted[block_id].push(Op {
                    result: Some(fresh),
                    origin: def.origin,
                    kind: OpKind::Const(tree),
                });
                fresh
            }
        };
        dropped[block_id].push(position);
        substitution.insert(param, value);
    }
    if substitution.is_empty() && dead_params.is_empty() {
        return false;
    }

    for positions in &mut dropped {
        positions.sort_unstable();
        positions.dedup();
    }
    for (block_id, block) in func.blocks.iter_enumerated_mut() {
        for &position in dropped[block_id].iter().rev() {
            block.params.remove(position);
        }
        for (offset, op) in std::mem::take(&mut inserted[block_id])
            .into_iter()
            .enumerate()
        {
            block.plain_ops.insert(offset, op);
        }
        block.term.edges_mut(|target, args| {
            for &position in dropped[*target].iter().rev() {
                if position < args.len() {
                    args.remove(position);
                }
            }
        });
    }
    substitute(func, &substitution);
    true
}

/// Whether replacing a trivial parameter by `value` leaves `value` spelled as a name.
///
/// A block parameter is always a name, so removing one and putting an *expression* where it stood
/// hands that expression to `fuse`, which inlines a single-use value into its reader — and a reader
/// may spell its operand more than once (`js/value.rs` rebuilds an enum out of three reads of the
/// same operand). Nest that a few deep and one parameter's removal multiplies the printed text: on
/// `core-tests/39_native_vec_drop` it took `RawVec::grow_amortized` from 4.2 KB to 10.9 KB.
///
/// So the replacement is made only when it cannot start that: `value` is itself a parameter or a
/// constant (a name or a literal either way), or it has a use besides the edge arguments this
/// removes, which leaves it with two and `fuse` names anything used twice.
fn stays_named(
    uses: &IndexVec<ValueId, usize>,
    leaf: &IndexVec<ValueId, bool>,
    value: ValueId,
    edges: usize,
) -> bool {
    leaf.get(value).copied().unwrap_or(false) || uses.get(value).copied().unwrap_or(0) > edges
}

/// Whether `func.values` contains any entry with no defining block parameter or op.
pub(super) fn has_orphaned_values(func: &Func) -> bool {
    let mut defined: IndexVec<ValueId, bool> = IndexVec::from_elem(false, func.values.len());
    for block in &func.blocks {
        for &param in &block.params {
            if let Some(slot) = defined.get_mut(param) {
                *slot = true;
            }
        }
        for op in block.all_ops() {
            if let Some(result) = op.result {
                if let Some(slot) = defined.get_mut(result) {
                    *slot = true;
                }
            }
        }
    }
    defined.iter().any(|&is_defined| !is_defined)
}

/// Drops the value-table entries of every definition the rounds above deleted.
///
/// Deleting an op, a block or a block parameter leaves its `ValueDef` behind with nothing defining
/// it, and `Func::verify` rejects that ("value vN is never defined"). Every one of them is
/// unreferenced by construction: a deleted op's result was unused, a removed parameter's uses were
/// substituted first, and only unreachable blocks can name a value an unreachable block defined.
pub(crate) fn compact_values(func: &mut Func) {
    let mut dead: BTreeSet<ValueId> = (0..func.values.len() as u32).map(ValueId).collect();
    for block in &func.blocks {
        for param in &block.params {
            dead.remove(param);
        }
        for op in block.all_ops() {
            if let Some(result) = op.result {
                dead.remove(&result);
            }
        }
    }
    crate::lower::ssa::compact_values(func, &dead);
}
