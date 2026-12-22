//! Shared intra-procedural SSA + cell-alias + block-parameter monotone dataflow solver.
//!
//! Precomputes reachable blocks in reverse postorder (RPO), block-parameter copy edges
//! `(arg, param)`, and transitive `BorrowView`/`RawView` root aliases once per [`Func`] in
//! [`SsaFlowGraph`], then iterates [`solve_ssa_dataflow`] to exact least-fixpoint convergence over
//! any finite-height [`Lattice`].

use std::collections::BTreeSet;

use mires_jir_ssa::repr::{CellId, Func, Op, OpKind, RBlockId, RTerm, Root, ValueId};
use mires_object::index_vec::IndexVec;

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
    /// Direct borrow/raw-view [`Root`] alias of each SSA pointer value (`Root::Cell` or
    /// `Root::Value`), closed transitively through `Copy`/`Move`.
    alias: IndexVec<ValueId, Option<Root>>,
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

        let mut alias: IndexVec<ValueId, Option<Root>> =
            IndexVec::from_elem(None, func.values.len());

        for &b_idx in &rpo_blocks {
            for op in func.blocks[b_idx].all_ops() {
                let Some(res) = op.result else { continue };
                if let OpKind::BorrowView { root, .. } | OpKind::RawView { root, .. } = &op.kind {
                    alias[res] = Some(*root);
                }
            }
        }

        // Close root aliases through `Copy`/`Move` to exact convergence.
        loop {
            let mut changed = false;
            for &b_idx in &rpo_blocks {
                for op in func.blocks[b_idx].all_ops() {
                    let Some(res) = op.result else { continue };
                    if let OpKind::Copy(v) | OpKind::Move(v) = &op.kind {
                        if alias[res].is_none() && alias[*v].is_some() {
                            alias[res] = alias[*v];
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
            alias,
        }
    }

    /// Reachable block indices in reverse postorder.
    pub fn reached_blocks(&self) -> &[RBlockId] {
        &self.rpo_blocks
    }

    /// Direct borrow/raw-view [`Root`] aliased by pointer value `v`, if known.
    pub fn alias(&self, v: ValueId) -> Option<Root> {
        self.alias.get(v).copied().flatten()
    }

    /// Cell aliased by pointer value `v`, if known.
    #[cfg(test)]
    pub fn cell_alias(&self, v: ValueId) -> Option<CellId> {
        match self.alias(v) {
            Some(Root::Cell(c)) => Some(c),
            _ => None,
        }
    }
}

/// Per-value and per-cell lattice states maintained by [`solve_ssa_dataflow`].
///
/// Backing tables are private so every mutation flows through [`Self::join_val`],
/// [`Self::join_cell`], or [`Self::join_root`] and updates the fixpoint `changed` flag.
#[derive(Clone, Debug)]
pub struct DataflowState<L: Lattice> {
    values: IndexVec<ValueId, L>,
    cells: IndexVec<CellId, L>,
    changed: bool,
}

impl<L: Lattice> DataflowState<L> {
    fn new(value_count: usize, cell_count: usize) -> Self {
        Self {
            values: IndexVec::from_elem(L::bottom(), value_count),
            cells: IndexVec::from_elem(L::bottom(), cell_count),
            changed: false,
        }
    }

    /// Current lattice state of SSA value `v`.
    pub fn val(&self, v: ValueId) -> &L {
        &self.values[v]
    }

    /// Current lattice state of cell `c`.
    pub fn cell(&self, c: CellId) -> &L {
        &self.cells[c]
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
        let did_change = self.values[v].join(incoming);
        self.changed |= did_change;
        did_change
    }

    /// Joins `incoming` into cell `c` monotonically, returning `true` iff it changed.
    pub fn join_cell(&mut self, c: CellId, incoming: &L) -> bool {
        let did_change = self.cells[c].join(incoming);
        self.changed |= did_change;
        did_change
    }

    /// Joins `incoming` into a borrow/raw view [`Root`] monotonically, returning `true` iff it
    /// changed.
    pub fn join_root(&mut self, root: Root, incoming: &L) -> bool {
        match root {
            Root::Cell(c) => self.join_cell(c, incoming),
            Root::Value(v) => self.join_val(v, incoming),
        }
    }

    /// Consumes the state and returns the converged per-value lattice table.
    pub fn into_values(self) -> IndexVec<ValueId, L> {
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
                            if let Some(root) = graph.alias(*ptr) {
                                state.join_root(root, &sv);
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
                let incoming = state.val(arg).clone();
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
        RTerm::Goto(t) => (index == 0).then_some(t.block),
        RTerm::Switch { cases, default, .. } => {
            if index < cases.len() {
                Some(cases[index].target.block)
            } else if index == cases.len() {
                Some(default.block)
            } else {
                None
            }
        }
        RTerm::Invoke { normal, unwind, .. } => match index {
            0 => Some(normal.block),
            1 => Some(unwind.block),
            _ => None,
        },
        RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => None,
    }
}

fn for_each_term_edge(term: &RTerm, mut f: impl FnMut(RBlockId, &[ValueId])) {
    match term {
        RTerm::Goto(t) => f(t.block, &t.args),
        RTerm::Switch { cases, default, .. } => {
            for case in cases {
                f(case.target.block, &case.target.args);
            }
            f(default.block, &default.args);
        }
        RTerm::Invoke { normal, unwind, .. } => {
            f(normal.block, &normal.args);
            f(unwind.block, &unwind.args);
        }
        RTerm::Return(_) | RTerm::Throw(_) | RTerm::Unreachable => {}
    }
}

fn compute_rpo(func: &Func, reached: &BTreeSet<RBlockId>) -> Vec<RBlockId> {
    let n_blocks = func.blocks.len();
    let mut visited: IndexVec<RBlockId, bool> = IndexVec::from_elem(false, n_blocks);
    let mut postorder = Vec::with_capacity(reached.len().min(n_blocks));

    if !func.blocks.is_empty() {
        let entry_idx = RBlockId(0);
        if reached.contains(&entry_idx) {
            visited[entry_idx] = true;
            let mut stack: Vec<(RBlockId, usize)> = vec![(entry_idx, 0)];
            while let Some((b_idx, edge_pos)) = stack.last_mut() {
                if let Some(target) = term_target_at(&func.blocks[*b_idx].term, *edge_pos) {
                    *edge_pos += 1;
                    if visited.get(target) == Some(&false)
                        && func.blocks.get(target).is_some()
                        && reached.contains(&target)
                    {
                        visited[target] = true;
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
    for b_idx in func.blocks.indices() {
        if !visited[b_idx] && reached.contains(&b_idx) {
            postorder.push(b_idx);
        }
    }
    postorder
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::origin::OriginId;
    use crate::jir::repr::{BlockTarget, FuncBuilder};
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
            b.terminate(
                cur_block,
                RTerm::Goto(BlockTarget::new(next, vec![cur_val])),
            );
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
        assert!(values[cur_val]);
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
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: mires_object::jir::types::IntWidth::W32,
            }),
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
