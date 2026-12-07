//! The lane-time call graph over phase A's [`Func`]s, and its strongly connected components.
//!
//! Nodes are the offered functions phase A built (`link/lane.rs`), identified by [`JsName`]:
//! the link name is the one identity a body has exactly one of ([`ItemId`] is NOT unique --
//! rustc emits `FnOnce::call_once` both as the instance and as its by-value shim, two bodies
//! under one item), and a direct call names its target by `link_name`. An edge points from a
//! caller to everything whose *body* the caller's effects depend on:
//!
//! * the callee of a plain direct call ([`RCallee::Direct`]), except a [`CallSemantic::Standard`]
//!   call the semantic-operation registry covers, whose contract
//!   ([`crate::lower::semantic_ops::SemanticOp::effect_mask`]) stands in for the body;
//! * the drop glue a [`OpKind::Drop`] names directly;
//! * every reified target of a fn-pointer signature the caller dispatches through
//!   ([`RCallee::Indirect`]), where the program-wide reference scan ([`refs::scan_op`]) bounds that
//!   signature's target set. An unbounded signature contributes no edge; the effects transfer
//!   treats such a call as unknowable instead.
//!
//! The components come out of Tarjan's algorithm in reverse topological order (callees before
//! callers), which is the order a bottom-up interprocedural fixpoint wants
//! ([`crate::analysis::effects`]) and the order the inliner visits (phase 5, D6). Everything is
//! deterministic: nodes and edge sets are `BTreeMap`/`BTreeSet`, members of one component are
//! sorted by `ItemId`.

use std::collections::{BTreeMap, BTreeSet};

use rcgjs_object::index_vec::{Idx, IndexVec};

use crate::analysis::refs::{self, RefScan};
use crate::item::JsName;
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::repr::{Func, OpKind, RCallee};
use crate::jir::semantic::{CallSemantic, DropGlue, ItemId, TypeId};

/// Dense index identifying one strongly connected component in [`Callgraph::sccs`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct SccId(pub u32);

impl Idx for SccId {
    #[inline]
    fn new(idx: usize) -> Self {
        Self(idx as u32)
    }

    #[inline]
    fn index(self) -> usize {
        self.0 as usize
    }
}

/// The direct-call graph of one lane pass, with its condensation.
#[derive(Clone, Debug, Default)]
pub struct Callgraph {
    /// The body-dependency edges of each node: every offered function phase A built, by name.
    /// Targets outside the map's keys (a callee the lane did not build) are kept: the effects
    /// transfer must see the call and find no summary.
    pub callees: BTreeMap<JsName, BTreeSet<JsName>>,
    /// The program-wide reified fn-pointer targets by fn-pointer type: the bound on
    /// [`RCallee::Indirect`] dispatch where one exists. Targets are items, as the reference
    /// scan records them; [`Callgraph::by_item`] maps each to its bodies.
    pub fn_pointer_targets: BTreeMap<TypeId, BTreeSet<ItemId>>,
    /// Every name whose `Func` carries the item: more than one where rustc emitted an item and
    /// its shim as separate bodies.
    pub by_item: BTreeMap<ItemId, BTreeSet<JsName>>,
    /// Strongly connected components in reverse topological order (callees before callers),
    /// members sorted by name.
    pub sccs: IndexVec<SccId, Vec<JsName>>,
}

impl Callgraph {
    /// Whether `name` sits on a cycle: in a component with others, or calling itself.
    pub fn recursive(&self, name: &JsName) -> bool {
        self.sccs
            .iter()
            .any(|scc| scc.len() > 1 && scc.contains(name))
            || self
                .callees
                .get(name)
                .is_some_and(|callees| callees.contains(name))
    }

    /// Groups [`SccId`]s into [`Self::sccs`] into bottom-up topological wavefront levels.
    ///
    /// Level 0 contains SCCs with no outgoing edge to a different SCC; level `k > 0` contains
    /// SCCs whose deepest cross-SCC callee sits at level `k - 1`. Within each level, [`SccId`]s
    /// stay in ascending order and have no inter-SCC dependencies on one another.
    #[cfg(test)]
    pub fn scc_wavefronts(&self) -> Vec<Vec<SccId>> {
        if self.sccs.is_empty() {
            return Vec::new();
        }
        let mut scc_of: BTreeMap<&JsName, SccId> = BTreeMap::new();
        for (scc_id, members) in self.sccs.iter_enumerated() {
            for name in members {
                scc_of.insert(name, scc_id);
            }
        }
        // `self.sccs` is in reverse topological order (callees before callers), so every
        // cross-SCC callee has already been assigned its level before its caller is visited.
        let mut levels: IndexVec<SccId, usize> = IndexVec::from_elem(0usize, self.sccs.len());
        let mut max_level = 0usize;
        for (scc_id, members) in self.sccs.iter_enumerated() {
            let mut level = 0usize;
            for name in members {
                if let Some(callees) = self.callees.get(name) {
                    for callee in callees {
                        if let Some(&callee_scc) = scc_of.get(callee) {
                            if callee_scc != scc_id {
                                level = level.max(levels[callee_scc] + 1);
                            }
                        }
                    }
                }
            }
            levels[scc_id] = level;
            max_level = max_level.max(level);
        }
        let mut waves = vec![Vec::new(); max_level + 1];
        for (scc_id, &level) in levels.iter_enumerated() {
            waves[level].push(scc_id);
        }
        waves
    }
}

/// Builds the graph of every `Ok` func, with `interns` mapping each item to the interns of the
/// object it was read from (the caller builds it from `LinkJir::interns`).
pub fn build<F: std::borrow::Borrow<Func>>(
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    interns: &BTreeMap<JsName, &Interns>,
) -> Callgraph {
    // The program-wide fn-pointer target scan, shared with the flat-ABI plan's facts.
    let mut scan = RefScan::default();
    for (name, func) in funcs {
        let Ok(func) = func else { continue };
        let func: &Func = func.borrow();
        let table = interns.get(name).map(|interns| &interns.types);
        for block in &func.blocks {
            for op in block.all_ops() {
                refs::scan_op(func, op, table, &mut scan);
            }
        }
    }

    let mut graph = Callgraph {
        fn_pointer_targets: scan.fn_pointer_targets,
        ..Callgraph::default()
    };
    for (name, func) in funcs {
        let Ok(func) = func else { continue };
        let func: &Func = func.borrow();
        graph
            .by_item
            .entry(func.item)
            .or_default()
            .insert(name.clone());
    }
    for (name, func) in funcs {
        let Ok(func) = func else { continue };
        let func: &Func = func.borrow();
        let interns = interns.get(name).copied();
        let callees = graph.callees.entry(name.clone()).or_default();
        for block in &func.blocks {
            for op in block.all_ops() {
                edge_targets(
                    func,
                    op,
                    interns,
                    &graph.fn_pointer_targets,
                    &graph.by_item,
                    callees,
                );
            }
        }
    }
    let nodes: Vec<JsName> = graph.callees.keys().cloned().collect();
    graph.sccs = tarjan(&nodes, &graph.callees);
    graph
}

/// Adds the names whose bodies `op` makes the enclosing function's effects depend on. A direct
/// callee resolves by its `link_name` through the caller's interns; an unresolvable one adds
/// no edge, and the effects transfer then finds no summary at the site, which is the same
/// conservative answer.
fn edge_targets(
    func: &Func,
    op: &crate::jir::repr::Op,
    interns: Option<&Interns>,
    fn_pointer_targets: &BTreeMap<TypeId, BTreeSet<ItemId>>,
    by_item: &BTreeMap<ItemId, BTreeSet<JsName>>,
    out: &mut BTreeSet<JsName>,
) {
    let resolve = |link_name: &crate::jir::interns::StrId| {
        interns
            .and_then(|interns| interns.str(*link_name))
            .map(|name| JsName::new(name.to_owned()))
    };
    let types = interns.map(|interns| &interns.types);
    match &op.kind {
        OpKind::Call {
            callee,
            semantic,
            args,
            ..
        } => match callee {
            RCallee::Direct { link_name, .. } => {
                let covered = matches!(
                    semantic,
                    CallSemantic::Standard(operation)
                        if crate::lower::semantic_ops::call_effect_mask(
                            *operation,
                            types,
                            func,
                            op.result,
                            args,
                        )
                        .is_some()
                );
                if !covered {
                    out.extend(resolve(link_name));
                }
            }
            RCallee::Indirect { signature, .. } => {
                if let Some(targets) = fn_pointer_targets.get(signature) {
                    for target in targets {
                        if let Some(names) = by_item.get(target) {
                            out.extend(names.iter().cloned());
                        }
                    }
                }
            }
            _ => {}
        },
        OpKind::Drop {
            glue: DropGlue::Direct(target),
            ..
        } => {
            out.extend(resolve(&target.link_name));
        }
        _ => {}
    }
}

/// Tarjan's strongly connected components, iteratively (a corpus body chain can be deep).
///
/// `order` fixes node numbering and the DFS root order; the result lists components in reverse
/// topological order of the condensation.
fn tarjan<T: Clone + Ord>(
    order: &[T],
    edges: &BTreeMap<T, BTreeSet<T>>,
) -> IndexVec<SccId, Vec<T>> {
    let index_of: BTreeMap<&T, usize> = order
        .iter()
        .enumerate()
        .map(|(index, id)| (id, index))
        .collect();
    let adjacency: Vec<Vec<usize>> = order
        .iter()
        .map(|id| {
            edges
                .get(id)
                .into_iter()
                .flatten()
                .filter_map(|target| index_of.get(target).copied())
                .collect()
        })
        .collect();

    crate::analysis::graph::tarjan_scc(order.len(), |v| adjacency[v].iter().copied())
        .into_iter()
        .map(|component| {
            let mut members: Vec<T> = component
                .into_iter()
                .map(|idx| order[idx].clone())
                .collect();
            members.sort();
            members
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::semantic::DefinitionId;

    fn id(n: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: n,
            },
            instantiation: 0,
        }
    }

    fn edges(pairs: &[(u64, u64)]) -> BTreeMap<ItemId, BTreeSet<ItemId>> {
        let mut edges: BTreeMap<ItemId, BTreeSet<ItemId>> = BTreeMap::new();
        for (from, to) in pairs {
            edges.entry(id(*from)).or_default().insert(id(*to));
        }
        edges
    }

    #[test]
    fn a_chain_condenses_to_singletons_callees_first() {
        let order = [id(1), id(2), id(3)];
        let sccs = tarjan(&order, &edges(&[(1, 2), (2, 3)]));
        assert_eq!(sccs.as_slice(), &[vec![id(3)], vec![id(2)], vec![id(1)]]);
    }

    #[test]
    fn a_cycle_is_one_component_and_sits_before_its_callers() {
        // 1 -> 2 <-> 3, 3 -> 4: the {2,3} cycle must come after 4 and before 1.
        let sccs = tarjan(
            &[id(1), id(2), id(3), id(4)],
            &edges(&[(1, 2), (2, 3), (3, 2), (3, 4)]),
        );
        assert_eq!(
            sccs.as_slice(),
            &[vec![id(4)], vec![id(2), id(3)], vec![id(1)]]
        );
    }

    #[test]
    fn a_diamond_lists_the_join_point_first() {
        let sccs = tarjan(
            &[id(1), id(2), id(3), id(4)],
            &edges(&[(1, 2), (1, 3), (2, 4), (3, 4)]),
        );
        assert_eq!(sccs.first(), Some(&vec![id(4)]));
        assert_eq!(sccs.last(), Some(&vec![id(1)]));
        assert_eq!(sccs.len(), 4);
    }

    #[test]
    fn edges_to_missing_nodes_are_ignored_by_the_condensation() {
        let sccs = tarjan(&[id(1)], &edges(&[(1, 9)]));
        assert_eq!(sccs.as_slice(), &[vec![id(1)]]);
    }

    #[test]
    fn a_self_loop_is_recursive() {
        let name = |n: u64| JsName::new(format!("f{n}"));
        let graph = Callgraph {
            callees: BTreeMap::from([(name(1), BTreeSet::from([name(1)]))]),
            sccs: IndexVec::from(vec![vec![name(1)]]),
            ..Callgraph::default()
        };
        assert!(graph.recursive(&name(1)));
        assert!(!graph.recursive(&name(2)));
    }

    #[test]
    fn scc_wavefronts_preserve_topological_levels_for_chain_diamond_and_cycle() {
        let name = |n: u64| JsName::new(format!("f{n}"));
        let build_graph = |nodes: &[u64], pairs: &[(u64, u64)]| -> Callgraph {
            let mut callees: BTreeMap<JsName, BTreeSet<JsName>> =
                nodes.iter().map(|&n| (name(n), BTreeSet::new())).collect();
            for &(from, to) in pairs {
                callees.entry(name(from)).or_default().insert(name(to));
            }
            let order: Vec<JsName> = callees.keys().cloned().collect();
            let sccs = tarjan(&order, &callees);
            Callgraph {
                callees,
                sccs,
                ..Callgraph::default()
            }
        };
        let assert_invariants = |graph: &Callgraph, waves: &[Vec<SccId>]| {
            let mut level_of_scc: BTreeMap<SccId, usize> = BTreeMap::new();
            let mut scc_of_node: BTreeMap<&JsName, SccId> = BTreeMap::new();
            for (scc_id, members) in graph.sccs.iter_enumerated() {
                for m in members {
                    scc_of_node.insert(m, scc_id);
                }
            }
            for (level, wave) in waves.iter().enumerate() {
                assert!(!wave.is_empty());
                assert!(
                    wave.windows(2).all(|w| w[0] < w[1]),
                    "scc indices inside a wave must be strictly ascending"
                );
                for &scc_id in wave {
                    assert!(level_of_scc.insert(scc_id, level).is_none());
                }
            }
            assert_eq!(level_of_scc.len(), graph.sccs.len());
            for (caller, targets) in &graph.callees {
                let caller_scc = scc_of_node[caller];
                for callee in targets {
                    if let Some(&callee_scc) = scc_of_node.get(callee) {
                        if callee_scc != caller_scc {
                            assert!(
                                level_of_scc[&callee_scc] < level_of_scc[&caller_scc],
                                "cross-SCC callee must sit in a strictly lower level"
                            );
                        }
                    }
                }
            }
        };

        // Empty graph.
        assert!(Callgraph::default().scc_wavefronts().is_empty());

        // Chain: 1 -> 2 -> 3 (strictly 3 levels).
        let chain = build_graph(&[1, 2, 3], &[(1, 2), (2, 3)]);
        let chain_waves = chain.scc_wavefronts();
        assert_invariants(&chain, &chain_waves);
        assert_eq!(chain_waves.len(), 3);
        assert_eq!(chain.sccs[chain_waves[0][0]], vec![name(3)]);
        assert_eq!(chain.sccs[chain_waves[1][0]], vec![name(2)]);
        assert_eq!(chain.sccs[chain_waves[2][0]], vec![name(1)]);

        // Diamond: 1 -> {2, 3}, 2 -> 4, 3 -> 4 (independent siblings 2 and 3 share level 1).
        let diamond = build_graph(&[1, 2, 3, 4], &[(1, 2), (1, 3), (2, 4), (3, 4)]);
        let diamond_waves = diamond.scc_wavefronts();
        assert_invariants(&diamond, &diamond_waves);
        assert_eq!(diamond_waves.len(), 3);
        assert_eq!(diamond_waves[0].len(), 1);
        assert_eq!(diamond.sccs[diamond_waves[0][0]], vec![name(4)]);
        assert_eq!(diamond_waves[1].len(), 2);
        let mid_nodes: BTreeSet<&JsName> = diamond_waves[1]
            .iter()
            .flat_map(|&idx| diamond.sccs[idx].iter())
            .collect();
        assert_eq!(mid_nodes, BTreeSet::from([&name(2), &name(3)]));
        assert_eq!(diamond_waves[2].len(), 1);
        assert_eq!(diamond.sccs[diamond_waves[2][0]], vec![name(1)]);

        // Cycle + sibling + external missing callee (99):
        // 1 -> 2 <-> 3 -> 4, 1 -> 5 -> 4, 5 -> 99 (missing), 4 -> 4 (self-loop).
        let cyclic = build_graph(
            &[1, 2, 3, 4, 5],
            &[
                (1, 2),
                (2, 3),
                (3, 2),
                (3, 4),
                (1, 5),
                (5, 4),
                (5, 99),
                (4, 4),
            ],
        );
        let cyclic_waves = cyclic.scc_wavefronts();
        assert_invariants(&cyclic, &cyclic_waves);
        assert_eq!(cyclic_waves.len(), 3);
        assert_eq!(cyclic.sccs[cyclic_waves[0][0]], vec![name(4)]);
        let level1: Vec<&Vec<JsName>> = cyclic_waves[1]
            .iter()
            .map(|&idx| &cyclic.sccs[idx])
            .collect();
        assert_eq!(level1.len(), 2);
        assert!(level1.contains(&&vec![name(2), name(3)]));
        assert!(level1.contains(&&vec![name(5)]));
        assert_eq!(cyclic.sccs[cyclic_waves[2][0]], vec![name(1)]);
    }
}
