use alloc::rc::Rc;
use alloc::string::{String, ToString};

use crate::graph::{owned, ROOT};
use crate::labels::{Dummy, EdgeLabel, LayoutGraph, NodeLabel};
use crate::ordered_map::OrderedMap;
use crate::util::{add_dummy_node, Ids, CLUSTERS};

/// Connects all nodes to one root, so that the graph is connected for the ranker.
pub fn run(g: &mut LayoutGraph, ids: &mut Ids) {
    let root = add_dummy_node(g, ids, Dummy::Root, Rc::new(NodeLabel::default()), "_root");
    let depths = tree_depths(g);
    let max_depth = depths.values().into_iter().max();
    let height = max_depth.expect("the graph has nodes") - 1;
    let node_sep = 2 * height + 1;
    g.label.nesting_root.replace(Some(root.clone()));

    // Multiply minlen by node_sep to align nodes on non-border ranks.
    for e in g.edges() {
        let edge = g.edge(e);
        edge.minlen.set(edge.minlen.get() * node_sep);
    }
    let weight = sum_weights(g) + 1.0;
    for child in owned(g.children(ROOT)) {
        connect(g, &root, node_sep, weight, &child);
    }
    g.label.node_rank_factor.set(node_sep);
}

/// Adds an edge from the root to `v`. The weight is for the edges that keep a cluster together.
fn connect(g: &mut LayoutGraph, root: &str, node_sep: i32, _weight: f64, v: &str) {
    assert!(g.children(v).is_empty(), "{CLUSTERS}");
    if v != root {
        g.set_edge(root, v, Rc::new(EdgeLabel::new(0.0, node_sep)), None);
    }
}

fn sum_weights(g: &LayoutGraph) -> f64 {
    let mut sum = 0.0;
    for e in g.edges() {
        sum += g.edge(e).weight;
    }
    sum
}

fn tree_depths(g: &LayoutGraph) -> OrderedMap<String, i32> {
    fn dfs(g: &LayoutGraph, depths: &mut OrderedMap<String, i32>, v: &str, depth: i32) {
        for child in g.children(v) {
            dfs(g, depths, child, depth + 1);
        }
        depths.insert(v.to_string(), depth);
    }

    let mut depths = OrderedMap::new();
    for v in g.children(ROOT) {
        dfs(g, &mut depths, v, 1);
    }
    depths
}

pub fn cleanup(g: &mut LayoutGraph) {
    if let Some(root) = g.label.nesting_root.take() {
        g.remove_node(&root);
    }
    for e in g.owned_edges() {
        if g.edge(&e).nesting_edge {
            g.remove_edge(&e);
        }
    }
}
