//! Dead op/cell sweeping, trivial and dead block-parameter elimination, and value compaction.

use rcgjs_object::index_vec::IndexVec;

use crate::jir::repr::{
    Carrier, CellId, Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId,
};
use crate::jir::semantic::{CallSemantic, ConstTree, DropGlue, TypeId};
use crate::jir::TypeTable;
use crate::lower::fuse::{op_purity, Purity};

use super::super::cfg::Cfg;
use super::substitute;

fn is_deletable_value_op(kind: &OpKind, pure_call: Option<&dyn Fn(&RCallee) -> bool>) -> bool {
    match kind {
        // Only a plain call is the oracle's to vouch for. A call the lowering intercepts — a host
        // payload, a `rcgjs.tc.*`/`rcgjs.host.*` marker, raw JavaScript — is summarized by its
        // Rust body, which is NOT what runs: the DOM lowering replaces it with template/effect
        // emission whose deletion is observable (the trace regression this guard pins). The
        // inliner's `collect_sites` spells the same refusal.
        OpKind::Call {
            callee,
            semantic:
                CallSemantic::Ordinary | CallSemantic::Standard(_) | CallSemantic::GlobalAllocator,
            ..
        } => pure_call.is_some_and(|oracle| oracle(callee)),
        OpKind::Call { .. } => false,
        kind => op_purity(kind) != Purity::Effect,
    }
}

fn is_dead_nop_call(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::Call {
            callee: RCallee::Nop,
            semantic: CallSemantic::Ordinary
                | CallSemantic::Standard(_)
                | CallSemantic::GlobalAllocator,
            ..
        }
    )
}

fn record_cell_counts(
    kind: &OpKind,
    cell_used: &mut IndexVec<CellId, u32>,
    cell_observed: &mut IndexVec<CellId, u32>,
) {
    match kind {
        OpKind::CellLoad(cell)
        | OpKind::BorrowView {
            root: Root::Cell(cell),
            ..
        }
        | OpKind::RawView {
            root: Root::Cell(cell),
            ..
        } => {
            if let Some(slot) = cell_used.get_mut(*cell) {
                *slot += 1;
            }
            if let Some(slot) = cell_observed.get_mut(*cell) {
                *slot += 1;
            }
        }
        OpKind::CellStore { cell, .. } => {
            if let Some(slot) = cell_used.get_mut(*cell) {
                *slot += 1;
            }
        }
        OpKind::Drop {
            root: Root::Cell(cell),
            glue,
            ..
        } => {
            if let Some(slot) = cell_used.get_mut(*cell) {
                *slot += 1;
            }
            if !matches!(glue, DropGlue::None) {
                if let Some(slot) = cell_observed.get_mut(*cell) {
                    *slot += 1;
                }
            }
        }
        _ => {}
    }
}

struct DeadWorklist {
    block_offsets: IndexVec<RBlockId, usize>,
    dead_mask: Vec<bool>,
    block_has_dead: IndexVec<RBlockId, bool>,
    queue: Vec<(RBlockId, usize)>,
}

impl DeadWorklist {
    fn new(func: &Func) -> Option<Self> {
        let n_blocks = func.blocks.len();
        let mut block_offsets: IndexVec<RBlockId, usize> = IndexVec::with_capacity(n_blocks);
        let mut total_plain_ops = 0usize;
        for block in &func.blocks {
            block_offsets.push(total_plain_ops);
            total_plain_ops += block.plain_ops.len();
        }
        if total_plain_ops == 0 {
            return None;
        }
        Some(Self {
            block_offsets,
            dead_mask: vec![false; total_plain_ops],
            block_has_dead: IndexVec::from_elem(false, n_blocks),
            queue: Vec::new(),
        })
    }

    #[inline]
    fn push(&mut self, b_id: RBlockId, op_idx: usize) {
        let flat = self.block_offsets[b_id] + op_idx;
        if !self.dead_mask[flat] {
            self.dead_mask[flat] = true;
            self.block_has_dead[b_id] = true;
            self.queue.push((b_id, op_idx));
        }
    }

    fn sweep_blocks(&self, func: &mut Func) {
        for (b_id, block) in func.blocks.iter_enumerated_mut() {
            if !self.block_has_dead[b_id] {
                continue;
            }
            let base = self.block_offsets[b_id];
            let mut idx = 0usize;
            block.plain_ops.retain(|_| {
                let keep = !self.dead_mask[base + idx];
                idx += 1;
                keep
            });
        }
    }
}

/// Deletes ops whose result nothing reads and whose own work is `Const` or `Read`.
///
/// Uses a single `O(Ops)` backward def-use and cell-observation refcount worklist so arbitrarily
/// deep chains of dead definitions and unobserved `CellLoad`/`CellStore`/`CellAlloc` trees are
/// swept in one linear pass. `pure_call` is the D7 extension: a `Call` with an unused result is
/// `Effect` to [`op_purity`], but an oracle backed by the effects summaries can vouch that a
/// particular callee neither writes nor observes, and then the dead call goes too.
pub(super) fn remove_dead_ops(
    func: &mut Func,
    pure_call: Option<&dyn Fn(&RCallee) -> bool>,
) -> bool {
    let Some(mut work) = DeadWorklist::new(func) else {
        return false;
    };

    let n_values = func.values.len();
    let n_cells = func.cells.len();
    let mut val_uses: IndexVec<ValueId, u32> = IndexVec::from_elem(0, n_values);
    let mut deletable_def: IndexVec<ValueId, Option<(RBlockId, usize)>> =
        IndexVec::from_elem(None, n_values);
    let mut cell_used: IndexVec<CellId, u32> = IndexVec::from_elem(0, n_cells);
    let mut cell_observed: IndexVec<CellId, u32> = IndexVec::from_elem(0, n_cells);
    let mut cell_stores: IndexVec<CellId, Vec<(RBlockId, usize)>> =
        IndexVec::from_elem(Vec::new(), n_cells);
    let mut cell_allocs: IndexVec<CellId, Vec<(RBlockId, usize)>> =
        IndexVec::from_elem(Vec::new(), n_cells);

    for (block_id, block) in func.blocks.iter_enumerated() {
        // The embedded Invoke op and its terminator form one exception boundary, even when a
        // purity oracle says the call has no ordinary effects and its result is otherwise dead.
        if let Some(invoke_op) = block.invoke_op() {
            if let Some(result) = invoke_op.result {
                if let Some(slot) = val_uses.get_mut(result) {
                    *slot += 1;
                }
            }
            record_cell_counts(&invoke_op.kind, &mut cell_used, &mut cell_observed);
            invoke_op.kind.for_each_use(|v| {
                if let Some(slot) = val_uses.get_mut(v) {
                    *slot += 1;
                }
            });
        }
        block.term.for_each_use(|v| {
            if let Some(slot) = val_uses.get_mut(v) {
                *slot += 1;
            }
        });
        for (op_idx, op) in block.plain_ops.iter().enumerate() {
            record_cell_counts(&op.kind, &mut cell_used, &mut cell_observed);
            op.kind.for_each_use(|v| {
                if let Some(slot) = val_uses.get_mut(v) {
                    *slot += 1;
                }
            });
            match op.result {
                Some(result) => {
                    if is_deletable_value_op(&op.kind, pure_call) {
                        if let Some(slot) = deletable_def.get_mut(result) {
                            *slot = Some((block_id, op_idx));
                        }
                    }
                }
                None => match &op.kind {
                    OpKind::CellAlloc(cell) => {
                        if let Some(list) = cell_allocs.get_mut(*cell) {
                            list.push((block_id, op_idx));
                        }
                    }
                    OpKind::CellStore { cell, .. } => {
                        if let Some(list) = cell_stores.get_mut(*cell) {
                            list.push((block_id, op_idx));
                        }
                    }
                    kind if is_dead_nop_call(kind) => work.push(block_id, op_idx),
                    _ => {}
                },
            }
        }
    }

    for (v, def) in deletable_def.iter_enumerated() {
        if let Some((b_id, op_idx)) = *def {
            if val_uses[v] == 0 {
                work.push(b_id, op_idx);
            }
        }
    }
    for (cell, stores) in cell_stores.iter_enumerated() {
        if cell_observed[cell] == 0 {
            for &(b_id, op_idx) in stores {
                work.push(b_id, op_idx);
            }
        }
    }
    for (cell, allocs) in cell_allocs.iter_enumerated() {
        if cell_used[cell] == 0 {
            for &(b_id, op_idx) in allocs {
                work.push(b_id, op_idx);
            }
        }
    }

    if work.queue.is_empty() {
        return false;
    }

    while let Some((b_id, op_idx)) = work.queue.pop() {
        let op = &func.blocks[b_id].plain_ops[op_idx];
        op.kind.for_each_use(|v| {
            if let Some(count) = val_uses.get_mut(v) {
                *count -= 1;
                if *count == 0 {
                    if let Some((def_b, def_oi)) = deletable_def[v] {
                        work.push(def_b, def_oi);
                    }
                }
            }
        });
        match &op.kind {
            OpKind::CellLoad(cell)
            | OpKind::BorrowView {
                root: Root::Cell(cell),
                ..
            }
            | OpKind::RawView {
                root: Root::Cell(cell),
                ..
            } => {
                if let Some(obs) = cell_observed.get_mut(*cell) {
                    *obs -= 1;
                    if *obs == 0 {
                        for &(sb, soi) in &cell_stores[*cell] {
                            work.push(sb, soi);
                        }
                    }
                }
                if let Some(used) = cell_used.get_mut(*cell) {
                    *used -= 1;
                    if *used == 0 {
                        for &(ab, aoi) in &cell_allocs[*cell] {
                            work.push(ab, aoi);
                        }
                    }
                }
            }
            OpKind::CellStore { cell, .. } => {
                if let Some(used) = cell_used.get_mut(*cell) {
                    *used -= 1;
                    if *used == 0 {
                        for &(ab, aoi) in &cell_allocs[*cell] {
                            work.push(ab, aoi);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    work.sweep_blocks(func);
    true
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

type TrivialParamCandidates = (
    Vec<(RBlockId, usize)>,
    Vec<(RBlockId, usize, ValueId, Replacement)>,
);

/// Collects dead non-entry block parameters and trivial replacement candidates in one analysis pass.
fn collect_trivial_param_candidates(
    func: &Func,
    table: &TypeTable,
    constant_merge: bool,
) -> TrivialParamCandidates {
    let n_values = func.values.len();
    // Incoming edge arguments per block, in (predecessor, edge) order. Only the values matter.
    let incoming: IndexVec<RBlockId, Vec<&[ValueId]>> = IndexVec::from(Cfg::incoming_args(func));

    // How many places name each value, and whether a value is a parameter or a constant. Both
    // decide whether the replacement below is worth making; see `stays_named`. `constants` is
    // what lets two different `Const` ops count as one incoming value — restricted to direct,
    // non-cloned (or ZST) constants so mutable indirect aggregates are never rematerialized.
    let mut uses: IndexVec<ValueId, usize> = IndexVec::from_elem(0, n_values);
    let mut leaf: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_values);
    let mut is_view: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_values);
    let mut moved: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_values);
    let mut mutated: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_values);
    let mut constants: IndexVec<ValueId, Option<&ConstTree>> = IndexVec::from_elem(None, n_values);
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
                        if table.is_zst(ty) || (!table.is_indirect(ty) && !table.needs_clone(ty)) {
                            constants[result] = Some(tree);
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
    let mut dead_params: Vec<(RBlockId, usize)> = Vec::new();

    // Every parameter that could go, and what would replace it.
    let mut candidates: Vec<(RBlockId, usize, ValueId, Replacement)> = Vec::new();
    for (block_id, block) in func.blocks.iter_enumerated().skip(1) {
        for (position, &param) in block.params.iter().enumerate() {
            if !live_param[param] {
                dead_params.push((block_id, position));
                continue;
            }
            if incoming[block_id].is_empty() {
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
            } else if let (true, Some(tree)) =
                (constant_merge, constants.get(first).copied().flatten())
            {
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
                            && constants
                                .get(arg)
                                .copied()
                                .flatten()
                                .is_some_and(|other| other == tree)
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
    if func.blocks.iter().skip(1).all(|b| b.params.is_empty()) {
        return false;
    }
    let n_values = func.values.len();
    let (dead_params, candidates) = collect_trivial_param_candidates(func, table, constant_merge);

    if candidates.is_empty() && dead_params.is_empty() {
        return false;
    }

    // A parameter replaced by another parameter that is itself going would end up standing for
    // whatever THAT one stands for, which is how the guard above gets bypassed — and a cycle of
    // two such parameters would leave both undefined. Neither is worth chasing: the round loop
    // above runs this pass again, and the chain resolves one link per round.
    let mut going: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_values);
    for &(_, _, param, _) in &candidates {
        going[param] = true;
    }
    let mut dropped: IndexVec<RBlockId, Vec<usize>> =
        IndexVec::from_elem(Vec::new(), func.blocks.len());
    for &(block, position) in &dead_params {
        dropped[block].push(position);
    }
    let mut inserted: IndexVec<RBlockId, Vec<Op>> =
        IndexVec::from_elem(Vec::new(), func.blocks.len());
    let mut substitution: IndexVec<ValueId, Option<ValueId>> = IndexVec::from_elem(None, n_values);
    let mut has_substitution = false;
    for (block_id, position, param, replacement) in candidates {
        let value = match replacement {
            Replacement::Value(value) => {
                if going[value] {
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
        substitution[param] = Some(value);
        has_substitution = true;
    }
    if !has_substitution && dead_params.is_empty() {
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
    if has_substitution {
        substitute(func, &substitution);
    }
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

/// Drops the value-table entries of every definition the rounds above deleted.
///
/// Deleting an op, a block or a block parameter leaves its `ValueDef` behind with nothing defining
/// it, and `Func::verify` rejects that ("value vN is never defined"). Every one of them is
/// unreferenced by construction: a deleted op's result was unused, a removed parameter's uses were
/// substituted first, and only unreachable blocks can name a value an unreachable block defined.
pub(crate) fn compact_values(func: &mut Func) {
    let n_values = func.values.len();
    let mut alive: IndexVec<ValueId, bool> = IndexVec::from_elem(false, n_values);
    let mut alive_count = 0usize;
    for block in &func.blocks {
        for &param in &block.params {
            if let Some(slot) = alive.get_mut(param) {
                if !*slot {
                    *slot = true;
                    alive_count += 1;
                }
            }
        }
        for op in block.all_ops() {
            if let Some(result) = op.result {
                if let Some(slot) = alive.get_mut(result) {
                    if !*slot {
                        *slot = true;
                        alive_count += 1;
                    }
                }
            }
        }
    }
    if alive_count == n_values {
        return;
    }
    let mut remap: IndexVec<ValueId, Option<ValueId>> = IndexVec::with_capacity(n_values);
    let mut values = IndexVec::with_capacity(alive_count);
    for (v, def) in func.values.iter_enumerated() {
        if alive[v] {
            remap.push(Some(values.push(*def)));
        } else {
            remap.push(None);
        }
    }
    let renumber = |v: ValueId| -> ValueId { remap.get(v).copied().flatten().unwrap_or(v) };
    func.values = values;
    for block in &mut func.blocks {
        for param in &mut block.params {
            *param = renumber(*param);
        }
        for mut op in block.all_ops_mut() {
            if let Some(result) = op.result_mut() {
                *result = renumber(*result);
            }
            op.visit_values_mut(|v| *v = renumber(*v));
        }
        block.term.visit_values_mut(|v| *v = renumber(*v));
    }
}
