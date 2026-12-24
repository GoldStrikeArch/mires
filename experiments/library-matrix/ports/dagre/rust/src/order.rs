//! Orders the nodes of each rank to reduce edge crossings: sweeps over the layers by barycenter.

use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use crate::graph::{Graph, GraphOptions};
use crate::labels::{Dummy, LayoutGraph, NodeLabel, NodeMap};
use crate::ordered_map::OrderedMap;
use crate::util::{build_layer_matrix, compare_by_old_order, max_of, max_rank, Ids, CLUSTERS};

struct LayerEdge {
    weight: f64,
}

/// One rank with its neighbours in the adjacent rank, below a root whose name is the label. The node
/// labels are those of the layout graph; the root has a blank one.
type LayerGraph<'g> = Graph<'g, String, Rc<NodeLabel>, LayerEdge>;

/// Constraints between clusters; it stays empty in a flat graph.
type ConstraintGraph = Graph<'static, (), (), ()>;

/// Keeps the node `left` to the left of the node `right`.
pub struct Constraint {
    pub left: String,
    pub right: String,
}

pub fn run(
    g: &LayoutGraph,
    ids: &mut Ids,
    constraints: &[Constraint],
    old_nodes: Option<&NodeMap>,
) {
    let max = max_rank(g);
    let down_layer_graphs = build_layer_graphs(g, ids, (1..=max).collect(), true);
    let up_layer_graphs = build_layer_graphs(g, ids, (0..=max).rev().collect(), false);

    let mut best = init_order(g, old_nodes);
    assign_order(g, &best);

    let mut best_cc = f64::INFINITY;
    let mut i = 0;
    let mut last_best = 0;
    while last_best < 4 {
        let layer_graphs = if i % 2 != 0 {
            &down_layer_graphs
        } else {
            &up_layer_graphs
        };
        sweep_layer_graphs(layer_graphs, i % 4 >= 2, constraints, old_nodes);
        let layering = build_layer_matrix(g);
        let cc = cross_count(g, &layering);
        if cc < best_cc {
            last_best = 0;
            best = layering;
            best_cc = cc;
        } else if cc == best_cc {
            best = layering.clone();
        }
        i += 1;
        last_best += 1;
    }
    assign_order(g, &best);
}

fn assign_order(g: &LayoutGraph, layering: &[Vec<&str>]) {
    for layer in layering {
        for (i, v) in layer.iter().enumerate() {
            g.node(v).order.set(i);
        }
    }
}

// --- layer graphs

fn build_layer_graphs<'g>(
    g: &'g LayoutGraph,
    ids: &mut Ids,
    ranks: Vec<i32>,
    in_edges: bool,
) -> Vec<LayerGraph<'g>> {
    let mut nodes_by_rank: HashMap<i32, Vec<&str>> = HashMap::new();
    for v in g.nodes() {
        let node = g.node(v);
        if let Some(rank) = node.rank.get() {
            nodes_by_rank.entry(rank).or_default().push(v);
        }
        assert!(node.min_rank.is_none(), "{CLUSTERS}");
    }
    let mut graphs = Vec::with_capacity(ranks.len());
    for rank in ranks {
        let nodes = nodes_by_rank.get(&rank).map_or(&[][..], Vec::as_slice);
        graphs.push(build_layer_graph(g, ids, rank, in_edges, nodes));
    }
    graphs
}

fn build_layer_graph<'g>(
    g: &'g LayoutGraph,
    ids: &mut Ids,
    rank: i32,
    in_edges: bool,
    nodes_with_rank: &[&str],
) -> LayerGraph<'g> {
    let root = create_root_node(g, ids);
    let options = GraphOptions {
        compound: true,
        ..GraphOptions::default()
    };
    let mut result = Graph::new(root.clone(), options).with_defaults(g);
    for &v in nodes_with_rank {
        let node = g.node(v);
        let parent = g.parent(v);
        if node.rank.get() != Some(rank) {
            continue;
        }
        result.ensure_node(v);
        result.set_parent(v, parent.unwrap_or(&root));
        // This assumes we have only short edges!
        let edges = if in_edges {
            g.in_edges(v)
        } else {
            g.out_edges(v)
        };
        for e in edges {
            let u = if e.v == v { &e.w } else { &e.v };
            let weight = result
                .edge_between(u, v)
                .map_or(0.0, |edge: &LayerEdge| edge.weight);
            let label = LayerEdge {
                weight: g.edge(e).weight + weight,
            };
            result.set_edge(u, v, label, None);
        }
        assert!(node.min_rank.is_none(), "{CLUSTERS}");
    }
    result
}

fn create_root_node(g: &LayoutGraph, ids: &mut Ids) -> String {
    let mut v = ids.unique("_root");
    while g.has_node(&v) {
        v = ids.unique("_root");
    }
    v
}

// --- initial order

struct Walk<'g, 'o> {
    g: &'g LayoutGraph,
    old_nodes: Option<&'o NodeMap>,
    visited: HashSet<&'g str>,
    layers: Vec<Vec<&'g str>>,
}

impl<'g> Walk<'g, '_> {
    fn dfs(&mut self, v: &'g str) {
        if self.visited.contains(v) {
            return;
        }
        self.visited.insert(v);
        let g = self.g;
        self.layers[g.node(v).ranked() as usize].push(v);
        let mut successors = g.successors(v).clone();
        successors.sort_by(|a, b| compare_by_old_order(self.old_nodes, g.node(a), g.node(b)));
        for w in successors {
            self.dfs(w);
        }
    }
}

/// Assigns an initial order by a depth-first walk from the nodes with the smallest rank.
fn init_order<'g>(g: &'g LayoutGraph, old_nodes: Option<&NodeMap>) -> Vec<Vec<&'g str>> {
    let mut simple_nodes = g.nodes();
    simple_nodes.retain(|v| g.children(v).is_empty());
    let mut ranks = Vec::with_capacity(simple_nodes.len());
    for v in &simple_nodes {
        ranks.push(g.node(v).ranked());
    }
    let mut layers = Vec::new();
    for _ in 0..=max_of(&ranks) {
        layers.push(Vec::new());
    }
    let mut walk = Walk {
        g,
        old_nodes,
        visited: HashSet::new(),
        layers,
    };
    simple_nodes.sort_by(|a, b| g.node(a).ranked().cmp(&g.node(b).ranked()));
    for v in simple_nodes {
        walk.dfs(v);
    }
    walk.layers
}

// --- crossings

struct SouthEntry {
    pos: usize,
    weight: f64,
}

/// The weighted number of edge crossings between adjacent layers.
fn cross_count(g: &LayoutGraph, layering: &[Vec<&str>]) -> f64 {
    let mut cc = 0.0;
    for i in 1..layering.len() {
        cc += two_layer_cross_count(g, &layering[i - 1], &layering[i]);
    }
    cc
}

fn two_layer_cross_count(g: &LayoutGraph, north_layer: &[&str], south_layer: &[&str]) -> f64 {
    // Sort all of the edges between the north and south layers by their position in the north layer
    // and then the south. Map these edges to the position of their head in the south layer.
    let mut south_pos = HashMap::new();
    for (i, &v) in south_layer.iter().enumerate() {
        south_pos.insert(v, i);
    }
    let mut south_entries = Vec::new();
    for v in north_layer {
        let mut entries = Vec::new();
        for e in g.out_edges(v) {
            entries.push(SouthEntry {
                pos: south_pos[e.w.as_str()],
                weight: g.edge(e).weight,
            });
        }
        entries.sort_by(|a, b| a.pos.cmp(&b.pos));
        south_entries.append(&mut entries);
    }

    // Build the accumulator tree
    let mut first_index = 1;
    while first_index < south_layer.len() {
        first_index <<= 1;
    }
    let tree_size = 2 * first_index - 1;
    first_index -= 1;
    let mut tree = vec![0.0; tree_size];

    // Calculate the weighted crossings
    let mut cc = 0.0;
    for entry in &south_entries {
        let mut index = entry.pos + first_index;
        tree[index] += entry.weight;
        let mut weight_sum = 0.0;
        while index > 0 {
            if index % 2 != 0 {
                weight_sum += tree[index + 1];
            }
            index = (index - 1) >> 1;
            tree[index] += entry.weight;
        }
        cc += entry.weight * weight_sum;
    }
    cc
}

// --- sweeps

fn sweep_layer_graphs(
    layer_graphs: &[LayerGraph<'_>],
    bias_right: bool,
    constraints: &[Constraint],
    old_nodes: Option<&NodeMap>,
) {
    let mut cg = Graph::new((), GraphOptions::default());
    for lg in layer_graphs {
        for Constraint { left, right } in constraints {
            cg.set_edge(left, right, (), None);
        }
        let sorted = sort_subgraph(lg, &lg.label, &cg, old_nodes, bias_right);
        for (i, v) in sorted.vs.iter().enumerate() {
            lg.node(v).order.set(i);
        }
        add_subgraph_constraints(lg, &mut cg, &sorted.vs);
    }
}

fn add_subgraph_constraints(g: &LayerGraph<'_>, cg: &mut ConstraintGraph, vs: &[&str]) {
    let mut prev: HashMap<&str, &str> = HashMap::new();
    let mut root_prev = None;
    for v in vs {
        let mut child = g.parent(v);
        while let Some(c) = child {
            let parent = g.parent(c);
            let prev_child = match parent {
                Some(parent) => prev.insert(parent, c),
                None => root_prev.replace(c),
            };
            if let Some(prev_child) = prev_child.filter(|&prev_child| prev_child != c) {
                cg.set_edge(prev_child, c, (), None);
                break;
            }
            child = parent;
        }
    }
}

/// A node and the weighted mean position of its neighbours; the mean is absent without neighbours.
struct Barycenter<'g> {
    v: &'g str,
    barycenter: Option<f64>,
    weight: f64,
}

fn barycenter<'g>(g: &'g LayerGraph<'_>, movable: Vec<&'g str>) -> Vec<Barycenter<'g>> {
    let mut result = Vec::with_capacity(movable.len());
    for v in movable {
        let in_v = g.in_edges(v);
        if in_v.is_empty() {
            result.push(Barycenter {
                v,
                barycenter: None,
                weight: 0.0,
            });
            continue;
        }
        let mut sum = 0.0;
        let mut weight = 0.0;
        for e in in_v {
            let edge_weight = g.edge(e).weight;
            sum += edge_weight * g.node(&e.v).order.get() as f64;
            weight += edge_weight;
        }
        result.push(Barycenter {
            v,
            barycenter: Some(sum / weight),
            weight,
        });
    }
    result
}

/// Nodes that move as one, with their common barycenter.
struct SortEntry<'g> {
    vs: Vec<&'g str>,
    i: usize,
    barycenter: Option<f64>,
    weight: f64,
}

/// The order of a layer, and the barycenter of all its nodes for the layer above in the cluster
/// hierarchy.
struct Sorted<'g> {
    vs: Vec<&'g str>,
    barycenter: Option<f64>,
    weight: f64,
}

fn sort_subgraph<'g>(
    g: &'g LayerGraph<'_>,
    v: &str,
    cg: &ConstraintGraph,
    old_nodes: Option<&NodeMap>,
    bias_right: bool,
) -> Sorted<'g> {
    let movable = g.children(v);
    assert!(g.node(v).min_rank.is_none(), "{CLUSTERS}");
    let mut subgraphs = HashMap::new();
    let mut barycenters = barycenter(g, movable);
    for entry in &mut barycenters {
        if !g.children(entry.v).is_empty() {
            let result = sort_subgraph(g, entry.v, cg, old_nodes, bias_right);
            merge_barycenters(entry, &result);
            subgraphs.insert(entry.v, result);
        }
    }
    let mut entries = resolve_conflicts(barycenters, cg);
    expand_subgraphs(&mut entries, &subgraphs);

    // Dummy nodes of parallel edges with the same barycenter stay next to each other.
    let mut reversed_pairs = OrderedMap::new();
    let mut i = 0;
    'next: while i < entries.len() {
        let mut j = i + 1;
        while j < entries.len() {
            if same_barycenter(&entries[i], &entries[j]) {
                let name_i = entries[i].vs[0];
                let name_j = entries[j].vs[0];
                let node_i = g.node(name_i);
                if are_parallel(node_i, g.node(name_j)) {
                    let label = node_i.edge_label.as_ref();
                    if label.is_some_and(|label| label.reversed.get()) {
                        reversed_pairs.insert(name_j, entries.remove(i));
                        // The entry that takes the place of the removed one is next.
                        continue 'next;
                    } else if !reversed_pairs.contains(name_i) {
                        reversed_pairs.insert(name_i, entries.remove(j));
                        continue;
                    }
                }
            }
            j += 1;
        }
        i += 1;
    }
    sort(entries, reversed_pairs, old_nodes, g, bias_right)
}

fn merge_barycenters(target: &mut Barycenter<'_>, other: &Sorted<'_>) {
    let Some(other_barycenter) = other.barycenter else {
        return;
    };
    if let Some(barycenter) = target.barycenter {
        let weight = target.weight + other.weight;
        let sum = barycenter * target.weight + other_barycenter * other.weight;
        target.barycenter = Some(sum / weight);
        target.weight = weight;
    } else {
        target.barycenter = other.barycenter;
        target.weight = other.weight;
    }
}

/// Replaces each cluster in the entries by its sorted nodes.
fn expand_subgraphs<'g>(entries: &mut [SortEntry<'g>], subgraphs: &HashMap<&str, Sorted<'g>>) {
    for entry in entries {
        let mut vs = Vec::new();
        for &v in &entry.vs {
            match subgraphs.get(v) {
                Some(subgraph) => vs.extend_from_slice(&subgraph.vs),
                None => vs.push(v),
            }
        }
        entry.vs = vs;
    }
}

/// True for dummy nodes of edges between the same nodes.
fn are_parallel(a: &NodeLabel, b: &NodeLabel) -> bool {
    if a.dummy.get() != Some(Dummy::Edge) || b.dummy.get() != Some(Dummy::Edge) {
        return false;
    }
    match (&a.edge_obj, &b.edge_obj) {
        (Some(a), Some(b)) => a.v == b.v && a.w == b.w,
        _ => false,
    }
}

fn same_barycenter(a: &SortEntry<'_>, b: &SortEntry<'_>) -> bool {
    match (a.barycenter, b.barycenter) {
        (Some(a), Some(b)) => a != 0.0 && a == b,
        _ => false,
    }
}

/// An entry of the conflict graph; `ins` and `outs` are places in the vector of all entries.
struct ConflictEntry<'g> {
    indegree: usize,
    ins: Vec<usize>,
    outs: Vec<usize>,
    vs: Vec<&'g str>,
    i: usize,
    barycenter: Option<f64>,
    weight: f64,
    merged: bool,
}

/// Merges entries whose barycenters contradict the constraints.
fn resolve_conflicts<'g>(
    barycenters: Vec<Barycenter<'g>>,
    cg: &ConstraintGraph,
) -> Vec<SortEntry<'g>> {
    let mut entries = Vec::with_capacity(barycenters.len());
    let mut mapped_entries = HashMap::new();
    for (i, entry) in barycenters.into_iter().enumerate() {
        mapped_entries.insert(entry.v, i);
        entries.push(ConflictEntry {
            indegree: 0,
            ins: Vec::new(),
            outs: Vec::new(),
            vs: vec![entry.v],
            i,
            barycenter: entry.barycenter,
            weight: entry.weight,
            merged: false,
        });
    }
    for e in cg.edges() {
        let entry_v = mapped_entries.get(e.v.as_str());
        let entry_w = mapped_entries.get(e.w.as_str());
        if let (Some(&entry_v), Some(&entry_w)) = (entry_v, entry_w) {
            entries[entry_w].indegree += 1;
            entries[entry_v].outs.push(entry_w);
        }
    }
    let mut source_set = Vec::new();
    for (i, entry) in entries.iter().enumerate() {
        if entry.indegree == 0 {
            source_set.push(i);
        }
    }
    do_resolve_conflicts(entries, source_set)
}

fn do_resolve_conflicts<'g>(
    mut entries: Vec<ConflictEntry<'g>>,
    mut source_set: Vec<usize>,
) -> Vec<SortEntry<'g>> {
    let mut resolved = Vec::new();
    while let Some(v) = source_set.pop() {
        resolved.push(v);
        for u in core::mem::take(&mut entries[v].ins).into_iter().rev() {
            if entries[u].merged {
                continue;
            }
            let out_of_order = match (entries[u].barycenter, entries[v].barycenter) {
                (Some(u), Some(v)) => u >= v,
                _ => true,
            };
            if out_of_order {
                merge_entries(&mut entries, v, u);
            }
        }
        for w in core::mem::take(&mut entries[v].outs) {
            let entry = &mut entries[w];
            entry.ins.push(v);
            entry.indegree -= 1;
            if entry.indegree == 0 {
                source_set.push(w);
            }
        }
    }

    let mut result = Vec::new();
    for v in resolved {
        let entry = &mut entries[v];
        if !entry.merged {
            result.push(SortEntry {
                vs: core::mem::take(&mut entry.vs),
                i: entry.i,
                barycenter: entry.barycenter,
                weight: entry.weight,
            });
        }
    }
    result
}

fn merge_entries(entries: &mut [ConflictEntry<'_>], target: usize, source: usize) {
    let mut sum = 0.0;
    let mut weight = 0.0;
    for entry in [&entries[target], &entries[source]] {
        if entry.weight != 0.0 {
            sum += entry.barycenter.unwrap_or(0.0) * entry.weight;
            weight += entry.weight;
        }
    }
    let mut vs = entries[source].vs.clone();
    vs.append(&mut entries[target].vs);
    let i = entries[source].i.min(entries[target].i);
    entries[source].merged = true;
    let target = &mut entries[target];
    target.vs = vs;
    target.barycenter = Some(sum / weight);
    target.weight = weight;
    target.i = i;
}

fn sort<'g>(
    entries: Vec<SortEntry<'g>>,
    reversed_pairs: OrderedMap<&'g str, SortEntry<'g>>,
    old_nodes: Option<&NodeMap>,
    g: &LayerGraph<'_>,
    bias_right: bool,
) -> Sorted<'g> {
    let mut sortable = Vec::new();
    let mut unsortable = Vec::new();
    for entry in entries {
        if entry.barycenter.is_some() {
            sortable.push(entry);
        } else {
            unsortable.push(entry);
        }
    }
    unsortable.sort_by(|a, b| b.i.cmp(&a.i));
    sortable.sort_by(|a, b| compare_entries(a, b, old_nodes, g, bias_right));
    for (key, value) in reversed_pairs {
        // An unknown key puts the entry first.
        let place = sortable.iter().position(|entry| entry.vs[0] == key);
        sortable.insert(place.map_or(0, |i| i + 1), value);
    }

    let mut vs = Vec::new();
    let mut sum = 0.0;
    let mut weight = 0.0;
    let mut vs_index = consume_unsortable(&mut vs, &mut unsortable, 0);
    for entry in sortable {
        vs_index += entry.vs.len();
        sum += entry.barycenter.unwrap_or(0.0) * entry.weight;
        weight += entry.weight;
        vs.push(entry.vs);
        vs_index = consume_unsortable(&mut vs, &mut unsortable, vs_index);
    }
    let vs = vs.concat();
    if weight != 0.0 {
        Sorted {
            vs,
            barycenter: Some(sum / weight),
            weight,
        }
    } else {
        Sorted {
            vs,
            barycenter: None,
            weight: 0.0,
        }
    }
}

fn compare_entries(
    a: &SortEntry<'_>,
    b: &SortEntry<'_>,
    old_nodes: Option<&NodeMap>,
    g: &LayerGraph<'_>,
    bias_right: bool,
) -> Ordering {
    let by_barycenter = a.barycenter.partial_cmp(&b.barycenter);
    by_barycenter
        .unwrap_or(Ordering::Equal)
        .then_with(|| compare_by_old_order(old_nodes, g.node(a.vs[0]), g.node(b.vs[0])))
        .then_with(|| {
            if bias_right {
                b.i.cmp(&a.i)
            } else {
                a.i.cmp(&b.i)
            }
        })
}

fn consume_unsortable<'g>(
    vs: &mut Vec<Vec<&'g str>>,
    unsortable: &mut Vec<SortEntry<'g>>,
    mut index: usize,
) -> usize {
    while let Some(last) = unsortable.pop_if(|last| last.i <= index) {
        vs.push(last.vs);
        index += 1;
    }
    index
}
