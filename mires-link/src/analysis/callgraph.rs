//! Key dependencies by link name. An instance and its by-value shim can share
//! an item ID even though the two bodies have different effects.
//!
//! Include drop glue and bounded indirect targets. For unbounded calls, the effects
//! analysis must assume unknown behavior even when there is no graph edge.

use std::collections::{BTreeMap, BTreeSet};

use mires_object::index_vec::{Idx, IndexVec};

use crate::fast_hash::LookupMap;
use crate::item::JsName;
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::repr::{Func, OpKind, RCallee};
use crate::jir::semantic::{CallSemantic, DropGlue, ItemId, TypeId};
use crate::jir::types::{TypeKind, TypeTable};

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
#[derive(Clone, Debug, Default, Eq, PartialEq)]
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

/// Per-function callgraph contribution extracted in a single pass over one [`Func`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FuncCallgraphFacts {
    pub item: ItemId,
    pub direct_callees: BTreeSet<JsName>,
    pub indirect_sigs: BTreeSet<TypeId>,
    pub fn_pointer_targets: BTreeMap<TypeId, BTreeSet<ItemId>>,
}

/// Incremental callgraph cache that rescans only added or dirty functions and materializes a
/// [`Callgraph`] bit-identical to [`build`].
#[derive(Clone, Debug, Default)]
pub struct IncrementalCallgraph {
    facts: BTreeMap<JsName, FuncCallgraphFacts>,
}

impl IncrementalCallgraph {
    /// Clears all cached per-function facts so the next [`Self::sync_and_build`] rescans every
    /// `Ok` function from scratch.
    #[cfg(test)]
    pub fn invalidate_all(&mut self) {
        self.facts.clear();
    }

    /// Synchronizes cached facts with `funcs` (removing dropped/declined entries, scanning new
    /// entries and entries named in `dirty`) and returns a [`Callgraph`] bit-identical to
    /// [`build`].
    pub fn sync_and_build<F: std::borrow::Borrow<Func>>(
        &mut self,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        interns: &BTreeMap<JsName, &Interns>,
        dirty: &BTreeSet<JsName>,
    ) -> Callgraph {
        self.facts
            .retain(|name, _| funcs.get(name).is_some_and(Result::is_ok));
        let to_scan: Vec<(&JsName, &Func, Option<&Interns>)> = funcs
            .iter()
            .filter_map(|(name, res)| {
                let Ok(func) = res else { return None };
                if dirty.contains(name) || !self.facts.contains_key(name) {
                    Some((name, func.borrow(), interns.get(name).copied()))
                } else {
                    None
                }
            })
            .collect();
        if !to_scan.is_empty() {
            let scanned: Vec<(JsName, FuncCallgraphFacts)> =
                if to_scan.len() > 64 && crate::par::num_threads() > 1 {
                    crate::par::map(&to_scan, |&(name, func, ins)| {
                        (name.clone(), scan_func_facts(func, ins))
                    })
                } else {
                    to_scan
                        .iter()
                        .map(|&(name, func, ins)| (name.clone(), scan_func_facts(func, ins)))
                        .collect()
                };
            for (name, facts) in scanned {
                self.facts.insert(name, facts);
            }
        }
        assemble_from_facts(&self.facts)
    }
}

/// Scans a single function's ops for reified fn-pointer coercion targets (`ReifyFnPointer` /
/// `ClosureFnPointer`), matching [`crate::analysis::refs::scan_op`]'s `fn_pointer_targets`
/// without allocating `named` or `dropped` sets.
pub(crate) fn scan_func_fn_pointer_targets(
    func: &Func,
    table: Option<&TypeTable>,
) -> BTreeMap<TypeId, BTreeSet<ItemId>> {
    let mut out: BTreeMap<TypeId, BTreeSet<ItemId>> = BTreeMap::new();
    let Some(table) = table else {
        return out;
    };
    for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::Cast { from, to, .. } = &op.kind {
                record_reify_cast(*from, *to, table, &mut out);
            }
        }
    }
    out
}

#[inline]
fn record_reify_cast(
    from: TypeId,
    to: TypeId,
    table: &TypeTable,
    out: &mut BTreeMap<TypeId, BTreeSet<ItemId>>,
) {
    let to = table.peeled(to);
    if !matches!(
        table.get(to).map(|descriptor| &descriptor.kind),
        Some(TypeKind::FnPtr { .. })
    ) {
        return;
    }
    let target = match table
        .get(table.peeled(from))
        .map(|descriptor| &descriptor.kind)
    {
        Some(TypeKind::FnDef {
            instance: Some(instance),
            ..
        }) => instance.item,
        Some(TypeKind::Closure {
            fn_pointer_shim: Some(shim),
            ..
        }) => shim.item,
        _ => return,
    };
    out.entry(to).or_default().insert(target);
}

/// Extracts a single function's callgraph facts (item id, direct/drop callees, indirect call
/// signatures, and reified fn-pointer targets) in one pass over its ops.
pub fn scan_func_facts(func: &Func, interns: Option<&Interns>) -> FuncCallgraphFacts {
    let mut facts = FuncCallgraphFacts {
        item: func.item,
        direct_callees: BTreeSet::new(),
        indirect_sigs: BTreeSet::new(),
        fn_pointer_targets: BTreeMap::new(),
    };
    let types = interns.map(|interns| &interns.types);
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Cast { from, to, .. } => {
                    if let Some(table) = types {
                        record_reify_cast(*from, *to, table, &mut facts.fn_pointer_targets);
                    }
                }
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
                            if let Some(name) = interns.and_then(|i| i.str(*link_name)) {
                                if !facts.direct_callees.contains(name) {
                                    facts.direct_callees.insert(JsName::new(name.to_owned()));
                                }
                            }
                        }
                    }
                    RCallee::Indirect { signature, .. } => {
                        facts.indirect_sigs.insert(*signature);
                    }
                    _ => {}
                },
                OpKind::Drop {
                    glue: DropGlue::Direct(target),
                    ..
                } => {
                    if let Some(name) = interns.and_then(|i| i.str(target.link_name)) {
                        if !facts.direct_callees.contains(name) {
                            facts.direct_callees.insert(JsName::new(name.to_owned()));
                        }
                    }
                }
                _ => {}
            }
        }
    }
    facts
}

fn assemble_from_facts(facts: &BTreeMap<JsName, FuncCallgraphFacts>) -> Callgraph {
    let mut graph = Callgraph::default();
    for (name, f) in facts {
        graph
            .by_item
            .entry(f.item)
            .or_default()
            .insert(name.clone());
        for (&sig, targets) in &f.fn_pointer_targets {
            graph
                .fn_pointer_targets
                .entry(sig)
                .or_default()
                .extend(targets.iter().copied());
        }
    }
    for (name, f) in facts {
        let mut callees = f.direct_callees.clone();
        if !f.indirect_sigs.is_empty() && !graph.fn_pointer_targets.is_empty() {
            for sig in &f.indirect_sigs {
                if let Some(targets) = graph.fn_pointer_targets.get(sig) {
                    for target in targets {
                        if let Some(names) = graph.by_item.get(target) {
                            callees.extend(names.iter().cloned());
                        }
                    }
                }
            }
        }
        graph.callees.insert(name.clone(), callees);
    }
    let nodes: Vec<JsName> = graph.callees.keys().cloned().collect();
    graph.sccs = tarjan_js_names(&nodes, &graph.callees);
    graph
}

/// Builds the graph of every `Ok` func, with `interns` mapping each item to the interns of the
/// object it was read from (the caller builds it from `LinkJir::interns`).
pub fn build<F: std::borrow::Borrow<Func>>(
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    interns: &BTreeMap<JsName, &Interns>,
) -> Callgraph {
    let entries: Vec<(&JsName, &Func, Option<&Interns>)> = funcs
        .iter()
        .filter_map(|(name, res)| {
            let Ok(func) = res else { return None };
            Some((name, func.borrow(), interns.get(name).copied()))
        })
        .collect();
    let facts: BTreeMap<JsName, FuncCallgraphFacts> =
        if entries.len() > 64 && crate::par::num_threads() > 1 {
            crate::par::map(&entries, |&(name, func, ins)| {
                (name.clone(), scan_func_facts(func, ins))
            })
            .into_iter()
            .collect()
        } else {
            entries
                .iter()
                .map(|&(name, func, ins)| (name.clone(), scan_func_facts(func, ins)))
                .collect()
        };
    assemble_from_facts(&facts)
}

/// Specialized O(1)-lookup Tarjan SCC condensation for [`JsName`] graphs where `order` and
/// `edges` iteration orders remain strictly deterministic.
fn tarjan_js_names(
    order: &[JsName],
    edges: &BTreeMap<JsName, BTreeSet<JsName>>,
) -> IndexVec<SccId, Vec<JsName>> {
    let mut index_of: LookupMap<&str, usize> = LookupMap::with_capacity(order.len());
    for (index, id) in order.iter().enumerate() {
        index_of.insert(id.as_str(), index);
    }
    let adjacency: Vec<Vec<usize>> = order
        .iter()
        .map(|id| {
            edges
                .get(id)
                .into_iter()
                .flatten()
                .filter_map(|target| index_of.get(target.as_str()).copied())
                .collect()
        })
        .collect();

    crate::analysis::graph::tarjan_scc(order.len(), |v| adjacency[v].iter().copied())
        .into_iter()
        .map(|component| {
            let mut members: Vec<JsName> = component
                .into_iter()
                .map(|idx| order[idx].clone())
                .collect();
            members.sort();
            members
        })
        .collect()
}

/// Tarjan's strongly connected components, iteratively (a corpus body chain can be deep).
///
/// `order` fixes node numbering and the DFS root order; the result lists components in reverse
/// topological order of the condensation.
#[cfg(test)]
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

    #[test]
    fn incremental_callgraph_matches_full_build_across_mutations_indirect_and_parallel() {
        use crate::jir::origin::{CallerLocation, OriginId};
        use crate::jir::repr::{FuncBuilder, RTerm};
        use crate::jir::semantic::{AbiSignature, CastKind, DirectItemRef, Signature};
        use crate::jir::types::{
            IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, SigAbi, SigDescriptor,
            TypeDescriptor,
        };

        const O: OriginId = OriginId(0);
        const I32: TypeId = TypeId(1);
        const FN_DEF: TypeId = TypeId(2);
        const FN_PTR: TypeId = TypeId(3);

        let mut ins = Interns::new();
        ins.intern_type(TypeDescriptor {
            id: I32,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::unknown(true),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: true,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(I32)
            },
        });
        let target_sym = ins.intern_str("fn_target");
        let sig_id = ins.intern_sig(SigDescriptor {
            inputs: vec![I32],
            output: I32,
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        ins.intern_type(TypeDescriptor {
            id: FN_DEF,
            name: None,
            kind: TypeKind::FnDef {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 99,
                },
                sig: sig_id,
                instance: Some(DirectItemRef {
                    item: id(99),
                    link_name: target_sym,
                }),
            },
            layout: LayoutFacts::unknown(false),
            js: JsFacts::plain(FN_DEF),
        });
        ins.intern_type(TypeDescriptor {
            id: FN_PTR,
            name: None,
            kind: TypeKind::FnPtr { sig: sig_id },
            layout: LayoutFacts::unknown(false),
            js: JsFacts::plain(FN_PTR),
        });

        let sig = || Signature {
            arguments: vec![I32],
            result: I32,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        let make_direct_caller = |ins: &mut Interns, item_id: u64, callees: &[(u64, &str)]| {
            let mut b = FuncBuilder::new(id(item_id), sig());
            let mut cur = b.param(I32, O);
            for &(cid, cname) in callees {
                let sym = ins.intern_str(cname);
                cur = b.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: id(cid),
                            link_name: sym,
                        },
                        args: vec![cur],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    I32,
                    O,
                );
            }
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cur)));
            b.finish()
        };
        let make_indirect_and_reify = |item_id: u64, reify: bool| {
            let mut b = FuncBuilder::new(id(item_id), sig());
            let p = b.param(I32, O);
            let fp = if reify {
                b.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: p,
                        from: FN_DEF,
                        to: FN_PTR,
                    },
                    FN_PTR,
                    O,
                )
            } else {
                p
            };
            let res = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Indirect {
                        function: fp,
                        signature: FN_PTR,
                    },
                    args: vec![p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                I32,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
            b.finish()
        };

        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        // >64 functions so both parallel and sequential scan paths are exercised.
        funcs.insert(
            JsName::new("fn_target".to_owned()),
            Ok(make_direct_caller(&mut ins, 99, &[])),
        );
        for i in 0..70u64 {
            let nm = format!("f_{i:02}");
            let next = format!("f_{:02}", (i + 1) % 70);
            let callees: Vec<(u64, &str)> = if i < 69 {
                vec![(i + 1, next.as_str())]
            } else {
                vec![]
            };
            funcs.insert(
                JsName::new(nm),
                Ok(make_direct_caller(&mut ins, i, &callees)),
            );
        }
        funcs.insert(
            JsName::new("ind_caller".to_owned()),
            Ok(make_indirect_and_reify(200, true)),
        );

        fn build_im<'a>(
            fs: &BTreeMap<JsName, Result<Func, Decline>>,
            ins_ref: &'a Interns,
        ) -> BTreeMap<JsName, &'a Interns> {
            fs.keys().map(|k| (k.clone(), ins_ref)).collect()
        }

        let mut inc = IncrementalCallgraph::default();
        let im0 = build_im(&funcs, &ins);
        let g0_inc = inc.sync_and_build(&funcs, &im0, &BTreeSet::new());
        let g0_full = build(&funcs, &im0);
        assert_eq!(g0_inc, g0_full);
        assert!(g0_inc.callees[&JsName::new("ind_caller".to_owned())]
            .contains(&JsName::new("fn_target".to_owned())));

        // Verify `scan_func_fn_pointer_targets` matches `refs::scan_op` on `ind_caller`.
        let ind_func = funcs[&JsName::new("ind_caller".to_owned())]
            .as_ref()
            .unwrap();
        let mut ref_scan = crate::analysis::refs::RefScan::default();
        for block in &ind_func.blocks {
            for op in block.all_ops() {
                crate::analysis::refs::scan_op(ind_func, op, Some(&ins.types), &mut ref_scan);
            }
        }
        assert_eq!(
            scan_func_fn_pointer_targets(ind_func, Some(&ins.types)),
            ref_scan.fn_pointer_targets
        );

        // Mutate direct edges, remove reify cast, add a new function, and remove one.
        let mut dirty = BTreeSet::new();
        let f_05 = JsName::new("f_05".to_owned());
        funcs.insert(
            f_05.clone(),
            Ok(make_direct_caller(&mut ins, 5, &[(99, "fn_target")])),
        );
        dirty.insert(f_05);

        let ind = JsName::new("ind_caller".to_owned());
        funcs.insert(ind.clone(), Ok(make_indirect_and_reify(200, false)));
        dirty.insert(ind);

        let added = JsName::new("f_new".to_owned());
        funcs.insert(added, Ok(make_direct_caller(&mut ins, 201, &[(0, "f_00")])));
        funcs.remove(&JsName::new("f_10".to_owned()));

        let im1 = build_im(&funcs, &ins);
        let g1_inc = inc.sync_and_build(&funcs, &im1, &dirty);
        let g1_full = build(&funcs, &im1);
        assert_eq!(g1_inc, g1_full);
        assert!(
            !g1_inc.callees[&JsName::new("ind_caller".to_owned())]
                .contains(&JsName::new("fn_target".to_owned())),
            "removing the reify cast must clear indirect edges bit-identically"
        );

        // Invalidate and rebuild matches full build.
        inc.invalidate_all();
        let g2_inc = inc.sync_and_build(&funcs, &im1, &BTreeSet::new());
        assert_eq!(g2_inc, g1_full);
    }
}
