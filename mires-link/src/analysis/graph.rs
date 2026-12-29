//! Shared graph, loop, and lattice-fixpoint primitives for JIR analyses and passes.
//!
//! Centralizes three algorithms that previously lived in multiple copies across `analysis/` and
//! `opt/`:
//!
//! * [`tarjan_scc`] / [`cyclic_nodes`]: iterative O(V + E) Tarjan strongly connected components
//!   in reverse topological order (sinks/callees before sources/callers).
//! * [`natural_loops`] / [`natural_loop_of`]: dominator-based natural-loop discovery and nesting
//!   depth computation over precomputed [`Dominators`] adjacency lists.
//! * [`Lattice`] / [`Worklist`] / [`WorklistSolver`]: deduplicated O(edges) worklist fixpoint
//!   infrastructure backed by a dense `Vec<bool>` membership mask.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use mires_object::index_vec::{Idx, IndexVec};

use crate::jir::repr::{Dominators, RBlockId};

/// Iterative Tarjan strongly connected components over dense node indices `0..node_count`.
///
/// Returns components in reverse topological order of the condensation DAG (sinks / callees
/// before sources / callers). Each component's member indices are sorted in ascending order.
/// Out-of-range successor indices (`>= node_count`) are ignored.
pub fn tarjan_scc<I>(node_count: usize, mut succs: impl FnMut(usize) -> I) -> Vec<Vec<usize>>
where
    I: IntoIterator<Item = usize>,
{
    const UNVISITED: usize = usize::MAX;
    let mut index = vec![UNVISITED; node_count];
    let mut low = vec![0usize; node_count];
    let mut on_stack = vec![false; node_count];
    let mut tarjan_stack: Vec<usize> = Vec::new();
    let mut frames: Vec<(usize, I::IntoIter)> = Vec::new();
    let mut next_index = 0usize;
    let mut components: Vec<Vec<usize>> = Vec::new();

    for root in 0..node_count {
        if index[root] != UNVISITED {
            continue;
        }
        index[root] = next_index;
        low[root] = next_index;
        next_index += 1;
        tarjan_stack.push(root);
        on_stack[root] = true;
        frames.push((root, succs(root).into_iter()));

        while let Some((v, iter)) = frames.last_mut() {
            let v = *v;
            if let Some(w) = iter.next() {
                if w >= node_count {
                    continue;
                }
                if index[w] == UNVISITED {
                    index[w] = next_index;
                    low[w] = next_index;
                    next_index += 1;
                    tarjan_stack.push(w);
                    on_stack[w] = true;
                    frames.push((w, succs(w).into_iter()));
                } else if on_stack[w] {
                    low[v] = low[v].min(index[w]);
                }
            } else {
                frames.pop();
                if let Some(&(parent, _)) = frames.last() {
                    low[parent] = low[parent].min(low[v]);
                }
                if low[v] == index[v] {
                    let mut component = Vec::new();
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w] = false;
                        component.push(w);
                        if w == v {
                            break;
                        }
                    }
                    component.sort_unstable();
                    components.push(component);
                }
            }
        }
    }

    components
}

/// Returns a dense mask marking every node in `0..node_count` that sits on a directed cycle
/// (either belongs to an SCC of size >= 2 or has a self-edge `v -> v`).
pub fn cyclic_nodes<I>(node_count: usize, mut succs: impl FnMut(usize) -> I) -> Vec<bool>
where
    I: IntoIterator<Item = usize>,
{
    let sccs = tarjan_scc(node_count, &mut succs);
    let mut cyclic = vec![false; node_count];
    for scc in sccs {
        if scc.len() > 1 {
            for node in scc {
                cyclic[node] = true;
            }
        } else if let Some(&node) = scc.first() {
            if succs(node).into_iter().any(|w| w == node) {
                cyclic[node] = true;
            }
        }
    }
    cyclic
}

/// Returns a dense mask marking every CFG block of `func` that sits on a directed cycle
/// (either belongs to an SCC of size >= 2 or has a self-edge).
pub fn cyclic_cfg_blocks(func: &crate::jir::repr::Func) -> Vec<bool> {
    cyclic_nodes(func.blocks.len(), |b| {
        let mut out = Vec::new();
        func.blocks[RBlockId(b as u32)]
            .term
            .for_each_succ(|s| out.push(s.0 as usize));
        out
    })
}

/// Natural-loop bodies and nesting depths of a function's CFG.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct LoopInfo {
    /// For each natural-loop header, the sorted list of reachable blocks inside its natural loop
    /// (including the header itself). Back edges sharing a header merge into one loop.
    pub loops: BTreeMap<RBlockId, Vec<RBlockId>>,
    /// Per-block natural-loop nesting depth, indexed by [`RBlockId`]. Unreachable blocks and
    /// blocks outside every natural loop have depth `0`.
    pub depths: IndexVec<RBlockId, u32>,
}

impl LoopInfo {
    /// Whether `block` lies inside at least one natural loop.
    pub fn is_in_loop(&self, block: RBlockId) -> bool {
        self.depths.get(block).copied().unwrap_or(0) > 0
    }

    /// Natural-loop nesting depth of `block` (`0` if outside every natural loop).
    pub fn depth(&self, block: RBlockId) -> u32 {
        self.depths.get(block).copied().unwrap_or(0)
    }
}

/// Computes all natural loops and per-block natural-loop nesting depths from `doms`.
///
/// A back edge is an edge `latch -> header` whose target dominates its source (which implies both
/// endpoints are reachable from entry). Multiple back edges to the same header merge into a single
/// natural loop; unreachable blocks are never included in any loop.
pub fn natural_loops(block_count: usize, doms: &Dominators) -> LoopInfo {
    let mut loops_by_header: BTreeMap<RBlockId, BTreeSet<RBlockId>> = BTreeMap::new();
    let mut stack: Vec<RBlockId> = Vec::new();

    for (latch, succs) in doms.succs.iter_enumerated().take(block_count) {
        if !doms.is_reachable(latch) {
            continue;
        }
        for &header in succs {
            if header.index() >= block_count || !doms.dominates(header, latch) {
                continue;
            }
            let body = loops_by_header.entry(header).or_default();
            // Insert header first so the reverse walk stops when reaching it.
            body.insert(header);
            if body.insert(latch) {
                stack.push(latch);
            }
            while let Some(node) = stack.pop() {
                if let Some(preds) = doms.preds.get(node) {
                    for &pred in preds {
                        if pred.index() < block_count
                            && doms.is_reachable(pred)
                            && body.insert(pred)
                        {
                            stack.push(pred);
                        }
                    }
                }
            }
        }
    }

    let mut depths: IndexVec<RBlockId, u32> = IndexVec::from_elem(0u32, block_count);
    let mut loops = BTreeMap::new();
    for (header, body) in loops_by_header {
        for &block in &body {
            depths[block] += 1;
        }
        loops.insert(header, body.into_iter().collect());
    }

    LoopInfo { loops, depths }
}

/// The natural loop of a single `header`: `header` together with every reachable block that can
/// reach a back-edge source (`pred -> header` with `header` dominating `pred`) without leaving
/// through `header`.
pub fn natural_loop_of(doms: &Dominators, header: RBlockId) -> BTreeSet<RBlockId> {
    let mut loop_blocks = BTreeSet::new();
    loop_blocks.insert(header);
    let mut worklist = Vec::new();
    if let Some(preds) = doms.preds.get(header) {
        for &pred in preds {
            if doms.dominates(header, pred) && loop_blocks.insert(pred) {
                worklist.push(pred);
            }
        }
    }
    while let Some(block) = worklist.pop() {
        if let Some(preds) = doms.preds.get(block) {
            for &pred in preds {
                if doms.is_reachable(pred) && loop_blocks.insert(pred) {
                    worklist.push(pred);
                }
            }
        }
    }
    loop_blocks
}

/// A bounded join-semilattice element for monotone dataflow fixpoints.
pub trait Lattice: Clone + Eq {
    /// Least element (initial seed for least-fixpoint iteration).
    fn bottom() -> Self;

    /// Joins `other` into `self` in place (`self = self ⊔ other`), returning `true` iff `self`
    /// strictly changed.
    fn join(&mut self, other: &Self) -> bool;
}

impl Lattice for bool {
    fn bottom() -> Self {
        false
    }

    fn join(&mut self, other: &Self) -> bool {
        if *other && !*self {
            *self = true;
            true
        } else {
            false
        }
    }
}

/// A deduplicated FIFO/LIFO worklist over dense typed node indices `I: Idx`, backed by a dense
/// [`IndexVec`] membership mask so every push/pop is O(1) and no node is queued twice at once.
#[derive(Clone, Debug)]
pub struct Worklist<I: Idx> {
    queue: VecDeque<I>,
    in_queue: IndexVec<I, bool>,
}

impl<I: Idx> Worklist<I> {
    /// Creates an empty worklist for node indices in `0..len`.
    pub fn new(len: usize) -> Self {
        Self {
            queue: VecDeque::new(),
            in_queue: IndexVec::from_elem(false, len),
        }
    }

    /// Creates a worklist seeded with every node index `0..len` in ascending order.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "shared worklist constructor for full-pass fixpoints and tests"
        )
    )]
    pub fn all(len: usize) -> Self {
        let mut queue = VecDeque::with_capacity(len);
        queue.extend((0..len).map(I::new));
        Self {
            queue,
            in_queue: IndexVec::from_elem(true, len),
        }
    }

    /// Enqueues `node` at the back if in range and not already queued. Returns `true` if inserted.
    pub fn push(&mut self, node: I) -> bool {
        let Some(slot) = self.in_queue.get_mut(node) else {
            return false;
        };
        if *slot {
            return false;
        }
        *slot = true;
        self.queue.push_back(node);
        true
    }

    /// Pops the next node in FIFO order, clearing its membership bit.
    pub fn pop_front(&mut self) -> Option<I> {
        let node = self.queue.pop_front()?;
        self.in_queue[node] = false;
        Some(node)
    }

    /// Pops the next node in LIFO order, clearing its membership bit.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "LIFO pop order for DFS-oriented worklist callers and tests"
        )
    )]
    pub fn pop_back(&mut self) -> Option<I> {
        let node = self.queue.pop_back()?;
        self.in_queue[node] = false;
        Some(node)
    }

    /// Whether the worklist currently holds no queued nodes.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "shared worklist emptiness query for callers and tests"
        )
    )]
    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }
}

/// Generic worklist-driven monotone fixpoint solver over dense typed nodes `I: Idx`.
#[derive(Clone, Debug)]
pub struct WorklistSolver<I: Idx, L: Lattice> {
    states: IndexVec<I, L>,
    worklist: Worklist<I>,
}

impl<I: Idx, L: Lattice> WorklistSolver<I, L> {
    /// Creates a solver with `node_count` nodes initialized to [`Lattice::bottom`] and all queued.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "shared bottom-seeded solver constructor for fixpoint callers and tests"
        )
    )]
    pub fn new(node_count: usize) -> Self {
        Self {
            states: IndexVec::from_elem(L::bottom(), node_count),
            worklist: Worklist::all(node_count),
        }
    }

    /// Creates a solver with explicit initial `states` and an empty worklist. Call
    /// [`Self::enqueue`] or [`Self::enqueue_all`] before [`Self::solve`].
    pub fn with_states(states: IndexVec<I, L>) -> Self {
        let len = states.len();
        Self {
            states,
            worklist: Worklist::new(len),
        }
    }

    /// Enqueues `node` for evaluation if not already queued.
    pub fn enqueue(&mut self, node: I) -> bool {
        self.worklist.push(node)
    }

    /// Enqueues every node in `0..self.states.len()`.
    #[expect(
        dead_code,
        reason = "shared bulk-enqueue helper for fixpoint callers and tests"
    )]
    pub fn enqueue_all(&mut self) {
        for node in self.states.indices() {
            self.worklist.push(node);
        }
    }

    /// Runs FIFO worklist propagation until convergence.
    ///
    /// For each popped `node`, `transfer(node, &states)` computes the candidate lattice value;
    /// when joining it into `states[node]` strictly advances the state, `for_each_dependent`
    /// schedules every affected node onto the worklist.
    pub fn solve(
        &mut self,
        mut transfer: impl FnMut(I, &IndexVec<I, L>) -> L,
        mut for_each_dependent: impl FnMut(I, &mut dyn FnMut(I)),
    ) {
        while let Some(node) = self.worklist.pop_front() {
            let next = transfer(node, &self.states);
            if self.states[node].join(&next) {
                let worklist = &mut self.worklist;
                for_each_dependent(node, &mut |dep| {
                    worklist.push(dep);
                });
            }
        }
    }

    /// Borrows the current per-node lattice states.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "shared state inspection accessor for fixpoint callers and tests"
        )
    )]
    pub fn states(&self) -> &IndexVec<I, L> {
        &self.states
    }

    /// Consumes the solver and returns the converged per-node states.
    pub fn into_states(self) -> IndexVec<I, L> {
        self.states
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::origin::OriginId;
    use crate::jir::repr::{BlockTarget, FuncBuilder, OpKind, RTerm, SwitchCase};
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
                arguments: Vec::new(),
                result: U32,
            },
        )
    }

    #[test]
    fn tarjan_scc_chain_cycle_diamond_and_missing_targets() {
        // Chain: 0 -> 1 -> 2 => sinks first.
        let chain: &[&[usize]] = &[&[1], &[2], &[]];
        assert_eq!(
            tarjan_scc(3, |v| chain[v].iter().copied()),
            vec![vec![2], vec![1], vec![0]]
        );

        // Cycle: 0 -> 1 <-> 2, 2 -> 3 => [3], [1, 2], [0].
        let cycle: &[&[usize]] = &[&[1], &[2], &[1, 3], &[]];
        assert_eq!(
            tarjan_scc(4, |v| cycle[v].iter().copied()),
            vec![vec![3], vec![1, 2], vec![0]]
        );

        // Diamond: 0 -> 1, 0 -> 2, 1 -> 3, 2 -> 3 => 3 first, 0 last.
        let diamond: &[&[usize]] = &[&[1, 2], &[3], &[3], &[]];
        let sccs = tarjan_scc(4, |v| diamond[v].iter().copied());
        assert_eq!(sccs.first(), Some(&vec![3]));
        assert_eq!(sccs.last(), Some(&vec![0]));
        assert_eq!(sccs.len(), 4);

        // Out-of-range edges are ignored safely.
        let oob: &[&[usize]] = &[&[99]];
        assert_eq!(tarjan_scc(1, |v| oob[v].iter().copied()), vec![vec![0]]);
    }

    #[test]
    fn tarjan_scc_is_iterative_on_deep_chains() {
        let n = 5_000usize;
        let sccs = tarjan_scc(n, |v| (v + 1 < n).then_some(v + 1));
        assert_eq!(sccs.len(), n);
        assert_eq!(sccs[0], vec![n - 1]);
        assert_eq!(sccs[n - 1], vec![0]);
    }

    #[test]
    fn cyclic_nodes_detects_self_loops_and_multi_node_sccs() {
        // 0 -> 1 <-> 2 -> 3, plus self-loop 4 -> 4 and isolated acyclic 5.
        let adj: &[&[usize]] = &[&[1], &[2], &[1, 3], &[], &[4], &[]];
        assert_eq!(
            cyclic_nodes(6, |v| adj[v].iter().copied()),
            vec![false, true, true, false, true, false]
        );
    }

    #[test]
    fn natural_loops_handles_nesting_shared_headers_and_unreachable_preds() {
        // entry(0) -> outer(1) -> inner(2) -> latch(3) -> inner(2)
        //                       inner(2) -> inner(2), inner(2) -> outer(1), outer(1) -> exit(4)
        // dead(5) -> inner(2) (unreachable; must NOT enter any natural loop)
        let mut b = builder();
        let entry = FuncBuilder::ENTRY;
        let outer = b.block();
        let inner = b.block();
        let latch = b.block();
        let exit = b.block();
        let dead = b.block();
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            U32,
            O,
        );
        b.terminate(entry, RTerm::Goto(BlockTarget::bare(outer)));
        b.terminate(
            outer,
            RTerm::Switch {
                scrut: zero,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, exit)],
                default: BlockTarget::bare(inner),
            },
        );
        b.terminate(
            inner,
            RTerm::Switch {
                scrut: zero,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, inner), SwitchCase::bare(1, latch)],
                default: BlockTarget::bare(outer),
            },
        );
        b.terminate(latch, RTerm::Goto(BlockTarget::bare(inner)));
        b.terminate(exit, RTerm::Return(Some(zero)));
        b.terminate(dead, RTerm::Goto(BlockTarget::bare(inner)));

        let func = b.finish();
        let doms = Dominators::of(&func);
        let info = natural_loops(func.blocks.len(), &doms);

        assert_eq!(info.depths.as_slice(), &[0, 1, 2, 2, 0, 0]);
        assert!(!info.is_in_loop(entry));
        assert!(info.is_in_loop(outer));
        assert_eq!(info.depth(inner), 2);
        assert!(!info.is_in_loop(dead));
        assert_eq!(info.loops.get(&outer), Some(&vec![outer, inner, latch]));
        assert_eq!(info.loops.get(&inner), Some(&vec![inner, latch]));
        assert_eq!(
            natural_loop_of(&doms, inner),
            BTreeSet::from([inner, latch])
        );
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    struct TestNode(u32);

    impl Idx for TestNode {
        fn new(idx: usize) -> Self {
            Self(idx as u32)
        }

        fn index(self) -> usize {
            self.0 as usize
        }
    }

    #[test]
    fn worklist_deduplicates_and_supports_fifo_and_lifo() {
        let mut wl: Worklist<TestNode> = Worklist::new(4);
        assert!(wl.is_empty());
        assert!(wl.push(TestNode(1)));
        assert!(!wl.push(TestNode(1)), "duplicate push is ignored");
        assert!(wl.push(TestNode(2)));
        assert!(wl.push(TestNode(3)));
        assert!(!wl.push(TestNode(4)), "out-of-range push is ignored");

        assert_eq!(wl.pop_front(), Some(TestNode(1)));
        assert_eq!(wl.pop_back(), Some(TestNode(3)));
        assert!(wl.push(TestNode(1)), "re-enqueue succeeds once popped");
        assert_eq!(wl.pop_front(), Some(TestNode(2)));
        assert_eq!(wl.pop_front(), Some(TestNode(1)));
        assert!(wl.is_empty());
        assert_eq!(wl.pop_front(), None);
    }

    #[test]
    fn worklist_solver_converges_on_cyclic_multi_level_lattice() {
        #[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
        enum Level {
            Low,
            Mid,
            High,
        }

        impl Lattice for Level {
            fn bottom() -> Self {
                Self::Low
            }

            fn join(&mut self, other: &Self) -> bool {
                let next = (*self).max(*other);
                if next != *self {
                    *self = next;
                    true
                } else {
                    false
                }
            }
        }

        // Graph: 0 -> 1 <-> 2 -> 3, with seeds: 0 starts Mid, 2 starts High; node 4 is isolated.
        let deps: IndexVec<TestNode, &[TestNode]> = IndexVec::from(vec![
            &[][..],
            &[TestNode(0), TestNode(2)],
            &[TestNode(1)],
            &[TestNode(2)],
            &[],
        ]);
        let rev_deps: IndexVec<TestNode, &[TestNode]> = IndexVec::from(vec![
            &[TestNode(1)][..],
            &[TestNode(2)],
            &[TestNode(1), TestNode(3)],
            &[],
            &[],
        ]);
        let mut solver: WorklistSolver<TestNode, Level> = WorklistSolver::new(5);
        solver.solve(
            |node, states| {
                let seed = match node {
                    TestNode(0) => Level::Mid,
                    TestNode(2) => Level::High,
                    _ => Level::Low,
                };
                deps[node]
                    .iter()
                    .fold(seed, |acc, &pred| acc.max(states[pred]))
            },
            |node, enqueue| {
                for &dep in rev_deps[node] {
                    enqueue(dep);
                }
            },
        );

        assert_eq!(
            solver.states().as_slice(),
            &[
                Level::Mid,
                Level::High,
                Level::High,
                Level::High,
                Level::Low
            ]
        );
    }
}
