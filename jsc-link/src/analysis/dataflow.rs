//! Shared intra-procedural SSA + cell-alias + block-parameter monotone dataflow solver.
//!
//! Precomputes reachable blocks in reverse postorder (RPO), block-parameter copy edges
//! `(arg, param)`, and transitive `BorrowView`/`RawView` aliases (`cell_alias` and `val_alias`)
//! once per [`Func`] in [`SsaFlowGraph`], then iterates [`solve_ssa_dataflow`] to exact
//! least-fixpoint convergence over any finite-height [`Lattice`].

use std::collections::BTreeSet;

use mires_jir_ssa::repr::{CellId, Func, Op, OpKind, RBlockId, RTerm, Root, ValueId};

use crate::analysis::graph::Lattice;

/// Precomputed intra-procedural SSA control-flow and alias structure for one [`Func`].
///
/// Built once per function and reusable across multiple dataflow queries (for example, summary
/// propagation, demand propagation, and auxiliary boolean provenance queries).
#[derive(Clone, Debug)]
pub struct SsaFlowGraph {
    /// Reachable block indices in reverse postorder (RPO) from entry.
    rpo_blocks: Vec<RBlockId>,
    /// Per-block `(start, end)` slices into `edges`, aligned with `rpo_blocks`.
    edge_ranges: Vec<(usize, usize)>,
    /// Flattened `(arg, param)` block-parameter copy edges across reachable CFG edges.
    edges: Vec<(ValueId, ValueId)>,
    /// Direct cell alias of each SSA pointer value (`BorrowView`/`RawView` of `Root::Cell`),
    /// closed transitively through `Copy`/`Move`.
    cell_alias: Vec<Option<CellId>>,
    /// Direct base-value alias of each SSA pointer value (`BorrowView`/`RawView` of `Root::Value`),
    /// closed transitively through `Copy`/`Move`.
    val_alias: Vec<Option<ValueId>>,
}

impl SsaFlowGraph {
    /// Builds the precomputed dataflow graph over the reachable blocks `reached` of `func`.
    pub fn build(func: &Func, reached: &BTreeSet<RBlockId>) -> Self {
        let rpo_blocks = compute_rpo(func, reached);

        let mut edge_ranges = Vec::with_capacity(rpo_blocks.len());
        let mut edges = Vec::new();
        for &b_idx in &rpo_blocks {
            let start = edges.len();
            for_each_term_edge(&func.blocks[b_idx].term, |target, edge_args| {
                if edge_args.is_empty() || !reached.contains(&target) {
                    return;
                }
                let Some(tblock) = func.blocks.get(target) else {
                    return;
                };
                for (&param, &arg) in tblock.params.iter().zip(edge_args.iter()) {
                    edges.push((arg, param));
                }
            });
            edge_ranges.push((start, edges.len()));
        }

        let n = func.values.len();
        let mut cell_alias: Vec<Option<CellId>> = vec![None; n];
        let mut val_alias: Vec<Option<ValueId>> = vec![None; n];

        for &b_idx in &rpo_blocks {
            for op in func.blocks[b_idx].all_ops() {
                let Some(res) = op.result else { continue };
                let r = res.0 as usize;
                match &op.kind {
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    } => {
                        cell_alias[r] = Some(*c);
                    }
                    OpKind::BorrowView {
                        root: Root::Value(v),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(v),
                        ..
                    } => {
                        val_alias[r] = Some(*v);
                    }
                    _ => {}
                }
            }
        }

        // Close cell/value aliases through `Copy`/`Move` to exact convergence.
        loop {
            let mut changed = false;
            for &b_idx in &rpo_blocks {
                for op in func.blocks[b_idx].all_ops() {
                    let Some(res) = op.result else { continue };
                    if let OpKind::Copy(v) | OpKind::Move(v) = &op.kind {
                        let r = res.0 as usize;
                        let vi = v.0 as usize;
                        if cell_alias[r].is_none() && cell_alias[vi].is_some() {
                            cell_alias[r] = cell_alias[vi];
                            changed = true;
                        }
                        if val_alias[r].is_none() && val_alias[vi].is_some() {
                            val_alias[r] = val_alias[vi];
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        Self {
            rpo_blocks,
            edge_ranges,
            edges,
            cell_alias,
            val_alias,
        }
    }

    /// Reachable block indices in reverse postorder.
    pub fn reached_blocks(&self) -> &[RBlockId] {
        &self.rpo_blocks
    }

    /// Cell aliased by pointer value `v`, if known.
    pub fn cell_alias(&self, v: ValueId) -> Option<CellId> {
        self.cell_alias.get(v.0 as usize).copied().flatten()
    }

    /// Base SSA value aliased by pointer value `v`, if known.
    pub fn val_alias(&self, v: ValueId) -> Option<ValueId> {
        self.val_alias.get(v.0 as usize).copied().flatten()
    }
}

/// Per-value and per-cell lattice states maintained by [`solve_ssa_dataflow`].
#[derive(Clone, Debug)]
pub struct DataflowState<L: Lattice> {
    pub values: Vec<L>,
    pub cells: Vec<L>,
    changed: bool,
}

impl<L: Lattice> DataflowState<L> {
    fn new(value_count: usize, cell_count: usize) -> Self {
        Self {
            values: vec![L::bottom(); value_count],
            cells: vec![L::bottom(); cell_count],
            changed: false,
        }
    }

    /// Current lattice state of SSA value `v`.
    pub fn val(&self, v: ValueId) -> &L {
        &self.values[v.0 as usize]
    }

    /// Current lattice state of cell `c`.
    pub fn cell(&self, c: CellId) -> &L {
        &self.cells[c.0 as usize]
    }

    /// Current lattice state of a borrow/raw view [`Root`].
    pub fn root(&self, root: Root) -> &L {
        match root {
            Root::Cell(c) => self.cell(c),
            Root::Value(v) => self.val(v),
        }
    }

    /// Joins `incoming` into SSA value `v` monotonically, returning `true` iff it changed.
    pub fn join_val(&mut self, v: ValueId, incoming: &L) -> bool {
        let did_change = self.values[v.0 as usize].join(incoming);
        self.changed |= did_change;
        did_change
    }

    /// Joins `incoming` into cell `c` monotonically, returning `true` iff it changed.
    pub fn join_cell(&mut self, c: CellId, incoming: &L) -> bool {
        let did_change = self.cells[c.0 as usize].join(incoming);
        self.changed |= did_change;
        did_change
    }

    /// Consumes the state and returns the converged per-value lattice table.
    pub fn into_values(self) -> Vec<L> {
        self.values
    }
}

/// Transfer function for intra-procedural SSA + cell-alias + block-parameter dataflow.
pub trait ValueTransfer<L: Lattice> {
    /// Seeds initial lattice facts before fixpoint iteration starts.
    fn seed(&mut self, _func: &Func, _state: &mut DataflowState<L>) {}

    /// Projects a value's lattice element when flowing through memory stores
    /// (`CellStore`, `StoreThrough`, `SetField`). Defaults to cloning the full element.
    fn store_value(&self, value: &L) -> L {
        value.clone()
    }

    /// Whether `OpKind::SetField { base, field, v }` should propagate `store_value(v)` into `base`.
    fn propagate_set_field(&self, _func: &Func, _base: ValueId, _field: u32, _v: ValueId) -> bool {
        true
    }

    /// Computes the lattice contribution of `op` (in block `block_idx` at `op_idx`) to its result
    /// `res`. The solver joins the returned value monotonically into `state.values[res]`.
    fn transfer_op(
        &mut self,
        func: &Func,
        block_idx: RBlockId,
        op_idx: usize,
        op: &Op,
        res: ValueId,
        state: &DataflowState<L>,
    ) -> L;
}

/// Runs monotone intra-procedural SSA + cell-alias + block-parameter dataflow over `graph` until
/// exact least-fixpoint convergence.
///
/// Soundness & termination require `L` to be a finite-height [`Lattice`] and `transfer` to be
/// monotone with respect to `L::join`.
pub fn solve_ssa_dataflow<L: Lattice, T: ValueTransfer<L>>(
    func: &Func,
    graph: &SsaFlowGraph,
    transfer: &mut T,
) -> DataflowState<L> {
    let mut state = DataflowState::new(func.values.len(), func.cells.len());
    transfer.seed(func, &mut state);
    let bottom = L::bottom();

    loop {
        state.changed = false;
        for (pos, &b_idx) in graph.rpo_blocks.iter().enumerate() {
            let block = &func.blocks[b_idx];
            for (o_idx, op) in block.all_ops().enumerate() {
                match &op.kind {
                    OpKind::CellStore { cell, v } => {
                        let sv = transfer.store_value(state.val(*v));
                        if sv != bottom {
                            state.join_cell(*cell, &sv);
                        }
                    }
                    OpKind::StoreThrough { ptr, v } => {
                        let sv = transfer.store_value(state.val(*v));
                        if sv != bottom {
                            if let Some(cell) = graph.cell_alias(*ptr) {
                                state.join_cell(cell, &sv);
                            }
                            if let Some(base) = graph.val_alias(*ptr) {
                                state.join_val(base, &sv);
                            }
                        }
                    }
                    OpKind::SetField { base, field, v, .. } => {
                        let sv = transfer.store_value(state.val(*v));
                        if sv != bottom && transfer.propagate_set_field(func, *base, *field, *v) {
                            state.join_val(*base, &sv);
                        }
                    }
                    _ => {}
                }

                if let Some(res) = op.result {
                    let produced = transfer.transfer_op(func, b_idx, o_idx, op, res, &state);
                    if produced != bottom {
                        state.join_val(res, &produced);
                    }
                }
            }

            let (start, end) = graph.edge_ranges[pos];
            for &(arg, param) in &graph.edges[start..end] {
                let incoming = state.values[arg.0 as usize].clone();
                if incoming != bottom {
                    state.join_val(param, &incoming);
                }
            }
        }
        if !state.changed {
            break;
        }
    }

    state
}

fn term_target_at(term: &RTerm, index: usize) -> Option<RBlockId> {
    match term {
        RTerm::Goto(t, _) => (index == 0).then_some(*t),
        RTerm::Switch { cases, default, .. } => {
            if index < cases.len() {
                Some(cases[index].1)
            } else if index == cases.len() {
                Some(default.0)
            } else {
                None
            }
        }
        RTerm::Invoke { normal, unwind, .. } => match index {
            0 => Some(normal.0),
            1 => Some(unwind.0),
            _ => None,
        },
        RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => None,
    }
}

fn for_each_term_edge(term: &RTerm, mut f: impl FnMut(RBlockId, &[ValueId])) {
    match term {
        RTerm::Goto(t, args) => f(*t, args),
        RTerm::Switch { cases, default, .. } => {
            for (_, t, args) in cases {
                f(*t, args);
            }
            f(default.0, &default.1);
        }
        RTerm::Invoke { normal, unwind, .. } => {
            f(normal.0, &normal.1);
            f(unwind.0, &unwind.1);
        }
        RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => {}
    }
}

fn compute_rpo(func: &Func, reached: &BTreeSet<RBlockId>) -> Vec<RBlockId> {
    let n_blocks = func.blocks.len();
    let mut visited = vec![false; n_blocks];
    let mut postorder = Vec::with_capacity(reached.len().min(n_blocks));

    if let Some(entry_block) = func.blocks.first() {
        let entry_idx = RBlockId(0);
        if reached.contains(&entry_block.id) {
            visited[0] = true;
            let mut stack: Vec<(RBlockId, usize)> = vec![(entry_idx, 0)];
            while let Some((b_idx, edge_pos)) = stack.last_mut() {
                if let Some(target) = term_target_at(&func.blocks[*b_idx].term, *edge_pos) {
                    *edge_pos += 1;
                    let ti = target.0 as usize;
                    if ti < n_blocks
                        && !visited[ti]
                        && func
                            .blocks
                            .get(target)
                            .is_some_and(|tb| reached.contains(&tb.id))
                    {
                        visited[ti] = true;
                        stack.push((target, 0));
                    }
                } else {
                    let done = stack.pop().expect("non-empty DFS stack").0;
                    postorder.push(done);
                }
            }
        }
    }

    postorder.reverse();
    // Append any remaining blocks marked reached (e.g. disconnected blocks in synthetic tests).
    for (b_idx, block) in func.blocks.iter_enumerated() {
        if !visited[b_idx.0 as usize] && reached.contains(&block.id) {
            postorder.push(b_idx);
        }
    }
    postorder
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::origin::OriginId;
    use crate::jir::repr::FuncBuilder;
    use crate::jir::semantic::{AbiSignature, ConstTree, DefinitionId, ItemId, Signature, TypeId};

    const U32: TypeId = TypeId(1);
    const O: OriginId = OriginId(0);

    fn builder() -> FuncBuilder {
        FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature::default(),
                arguments: vec![U32],
                result: U32,
            },
        )
    }

    #[test]
    fn exact_convergence_exceeds_eight_hop_chain() {
        // 16-block chain of block-parameter hops: verifies exact convergence with no 8-step cap.
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let p0 = b.param(U32, O);
        let mut cur_block = entry;
        let mut cur_val = p0;
        let mut all_blocks = BTreeSet::from([entry]);

        for _ in 0..16 {
            let next = b.block();
            all_blocks.insert(next);
            let np = b.block_param(next, U32, O);
            let copied = b.op(next, OpKind::Copy(np), U32, O);
            b.terminate(cur_block, RTerm::Goto(next, vec![cur_val]));
            cur_block = next;
            cur_val = copied;
        }
        b.terminate(cur_block, RTerm::Return(Some(cur_val)));
        let func = b.finish();

        struct CopyBoolTransfer {
            seed_val: ValueId,
        }
        impl ValueTransfer<bool> for CopyBoolTransfer {
            fn seed(&mut self, _func: &Func, state: &mut DataflowState<bool>) {
                state.join_val(self.seed_val, &true);
            }

            fn transfer_op(
                &mut self,
                _func: &Func,
                _block_idx: RBlockId,
                _op_idx: usize,
                op: &Op,
                _res: ValueId,
                state: &DataflowState<bool>,
            ) -> bool {
                match &op.kind {
                    OpKind::Copy(v) | OpKind::Move(v) => *state.val(*v),
                    _ => false,
                }
            }
        }

        let graph = SsaFlowGraph::build(&func, &all_blocks);
        let mut transfer = CopyBoolTransfer { seed_val: p0 };
        let values = solve_ssa_dataflow(&func, &graph, &mut transfer).into_values();
        assert!(values[cur_val.0 as usize]);
    }

    #[test]
    fn store_value_projects_auxiliary_channel_and_cell_alias_propagates() {
        #[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
        struct Pair {
            val: bool,
            aux: bool,
        }
        impl Lattice for Pair {
            fn bottom() -> Self {
                Self::default()
            }
            fn join(&mut self, other: &Self) -> bool {
                let prev = *self;
                self.val |= other.val;
                self.aux |= other.aux;
                *self != prev
            }
        }

        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let p0 = b.param(U32, O);
        let cell = b.cell(U32, false, O);
        let cell_ptr = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: true,
            },
            U32,
            O,
        );
        let cell_ptr_copy = b.op(entry, OpKind::Copy(cell_ptr), U32, O);
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
            U32,
            O,
        );
        b.effect(
            entry,
            OpKind::StoreThrough {
                ptr: cell_ptr_copy,
                v: p0,
            },
            O,
        );
        let loaded = b.op(entry, OpKind::CellLoad(cell), U32, O);
        b.terminate(entry, RTerm::Return(Some(zero)));
        let func = b.finish();

        struct PairTransfer {
            seed_val: ValueId,
        }
        impl ValueTransfer<Pair> for PairTransfer {
            fn seed(&mut self, _func: &Func, state: &mut DataflowState<Pair>) {
                state.join_val(
                    self.seed_val,
                    &Pair {
                        val: true,
                        aux: true,
                    },
                );
            }

            fn store_value(&self, value: &Pair) -> Pair {
                Pair {
                    val: value.val,
                    aux: false,
                }
            }

            fn transfer_op(
                &mut self,
                _func: &Func,
                _block_idx: RBlockId,
                _op_idx: usize,
                op: &Op,
                _res: ValueId,
                state: &DataflowState<Pair>,
            ) -> Pair {
                match &op.kind {
                    OpKind::CellLoad(c) => Pair {
                        val: state.cell(*c).val,
                        aux: false,
                    },
                    _ => Pair::bottom(),
                }
            }
        }

        let reached = BTreeSet::from([entry]);
        let graph = SsaFlowGraph::build(&func, &reached);
        assert_eq!(graph.cell_alias(cell_ptr_copy), Some(cell));
        let mut transfer = PairTransfer { seed_val: p0 };
        let state = solve_ssa_dataflow(&func, &graph, &mut transfer);
        assert_eq!(
            *state.val(loaded),
            Pair {
                val: true,
                aux: false
            }
        );
    }
}
