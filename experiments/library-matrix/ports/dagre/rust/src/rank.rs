//! The network simplex ranker of Gansner, et al., "A Technique for Drawing Directed Graphs".

use alloc::rc::Rc;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::cell::{Cell, RefCell};
use std::collections::HashSet;

use crate::graph::{owned, Edge, Graph, GraphOptions};
use crate::labels::{GraphLabel, LayoutGraph, NodeLabel};
use crate::util::min_of;

/// The label of an edge that stands for all edges between its nodes.
struct RankEdge {
    weight: f64,
    minlen: i32,
}

type RankGraph = Graph<'static, Rc<GraphLabel>, Rc<NodeLabel>, RankEdge>;

#[derive(Clone, Default)]
struct TreeNode {
    low: Cell<i32>,
    lim: Cell<i32>,
    parent: RefCell<Option<String>>,
}

#[derive(Default)]
struct TreeEdge {
    cutvalue: Cell<f64>,
}

type Tree = Graph<'static, (), TreeNode, TreeEdge>;

pub fn network_simplex(graph: &LayoutGraph) {
    let g = simplify(graph);
    longest_path(&g);
    let mut t = feasible_tree(&g);
    init_low_lim_values(&t);
    init_cut_values(&t, &g);
    while let Some(e) = leave_edge(&t) {
        let f = enter_edge(&t, &g, &e);
        exchange_edges(&mut t, &g, &e, f);
    }
}

fn simplify(g: &LayoutGraph) -> RankGraph {
    let mut simplified = Graph::new(Rc::clone(&g.label), GraphOptions::default());
    for v in g.nodes() {
        simplified.set_node(v, Rc::clone(g.node(v)));
    }
    for e in g.edges() {
        let (weight, minlen) = simplified
            .edge_between(&e.v, &e.w)
            .map_or((0.0, 1), |simple: &RankEdge| (simple.weight, simple.minlen));
        let label = g.edge(e);
        let label = RankEdge {
            weight: weight + label.weight,
            minlen: minlen.max(label.minlen.get()),
        };
        simplified.set_edge(&e.v, &e.w, label, None);
    }
    simplified
}

/// Pushes every node to the lowest rank that its out-edges allow.
fn longest_path(g: &RankGraph) {
    fn dfs<'g>(g: &'g RankGraph, visited: &mut HashSet<&'g str>, v: &'g str) -> i32 {
        let label = g.node(v);
        if visited.contains(v) {
            return label.ranked();
        }
        visited.insert(v);
        let mut ranks = Vec::new();
        for e in g.out_edges(v) {
            ranks.push(dfs(g, visited, &e.w) - g.edge(e).minlen);
        }
        let rank = if ranks.is_empty() { 0 } else { min_of(&ranks) };
        label.rank.set(Some(rank));
        rank
    }

    let mut visited = HashSet::new();
    for v in g.sources() {
        dfs(g, &mut visited, v);
    }
}

fn slack(g: &RankGraph, e: &Edge) -> i32 {
    g.node(&e.w).ranked() - g.node(&e.v).ranked() - g.edge(e).minlen
}

// --- feasible tree

fn feasible_tree(g: &RankGraph) -> Tree {
    let options = GraphOptions {
        undirected: true,
        ..GraphOptions::default()
    };
    let mut tree = Graph::new((), options);
    let start = g.nodes()[0];
    let size = g.node_count();
    tree.set_node(start, TreeNode::default());
    while tight_tree(&mut tree, g) < size {
        let Some(edge) = find_min_slack_edge(&tree, g) else {
            break;
        };
        let delta = if tree.has_node(&edge.v) {
            slack(g, edge)
        } else {
            -slack(g, edge)
        };
        shift_ranks(&tree, g, delta);
    }
    tree
}

/// Adds the nodes that tight edges connect to the tree; returns its size.
fn tight_tree(tree: &mut Tree, g: &RankGraph) -> usize {
    fn dfs(tree: &mut Tree, g: &RankGraph, v: &str) {
        for e in g.node_edges(v) {
            let w = if v == e.v { &e.w } else { &e.v };
            if !tree.has_node(w) && slack(g, e) == 0 {
                tree.set_node(w, TreeNode::default());
                tree.set_edge(v, w, TreeEdge::default(), None);
                dfs(tree, g, w);
            }
        }
    }

    for v in owned(tree.nodes()) {
        dfs(tree, g, &v);
    }
    tree.node_count()
}

/// The edge with the smallest slack that is incident on the tree.
fn find_min_slack_edge<'g>(tree: &Tree, g: &'g RankGraph) -> Option<&'g Rc<Edge>> {
    let mut min = 0;
    let mut result = None;
    for e in g.edges() {
        if tree.has_node(&e.v) != tree.has_node(&e.w) {
            let edge_slack = slack(g, e);
            if result.is_none() || edge_slack < min {
                min = edge_slack;
                result = Some(e);
            }
        }
    }
    result
}

fn shift_ranks(tree: &Tree, g: &RankGraph, delta: i32) {
    for v in tree.nodes() {
        let node = g.node(v);
        node.rank.set(Some(node.ranked() + delta));
    }
}

// --- network simplex

/// Initializes cut values for all edges in the tree.
fn init_cut_values(tree: &Tree, g: &RankGraph) {
    let visited = tree.postorder(&tree.nodes());
    for v in &visited[..visited.len() - 1] {
        assign_cut_value(tree, g, v);
    }
}

fn assign_cut_value(tree: &Tree, g: &RankGraph, child: &str) {
    if let Some(parent) = tree.node(child).parent.borrow().as_deref() {
        let edge = tree.edge_between(child, parent).expect("a tree edge");
        edge.cutvalue.set(calc_cut_value(tree, g, child));
    }
}

/// The cut value of the edge between `child` and its parent, from those of the child's edges.
fn calc_cut_value(tree: &Tree, g: &RankGraph, child: &str) -> f64 {
    let child_label = tree.node(child).parent.borrow();
    let parent = child_label.as_deref().expect("the child has a parent");
    // True if the child is on the tail end of the edge in the directed graph.
    let mut child_is_tail = true;
    let mut graph_edge = g.edge_between(child, parent);
    if graph_edge.is_none() {
        child_is_tail = false;
        graph_edge = g.edge_between(parent, child);
    }
    let mut cut_value = graph_edge.expect("a graph edge").weight;

    let in_edges = g.in_edges(child);
    let out_edges = g.out_edges(child);
    let in_count = in_edges.len();
    for i in 0..in_count + out_edges.len() {
        let edge = if i < in_count {
            in_edges[i]
        } else {
            out_edges[i - in_count]
        };
        let is_out_edge = edge.v == child;
        // A self loop is in both lists.
        if i >= in_count && edge.w == child {
            continue;
        }
        let other = if is_out_edge { &edge.w } else { &edge.v };
        if other == parent {
            continue;
        }
        let points_to_head = is_out_edge == child_is_tail;
        let other_weight = g.edge(edge).weight;
        cut_value += if points_to_head {
            other_weight
        } else {
            -other_weight
        };
        if let Some(tree_edge) = tree.edge_between(child, other) {
            let other_cut_value = tree_edge.cutvalue.get();
            cut_value += if points_to_head {
                -other_cut_value
            } else {
                other_cut_value
            };
        }
    }
    cut_value
}

fn init_low_lim_values(tree: &Tree) {
    let root = tree.nodes()[0];
    dfs_assign_low_lim(tree, &mut HashSet::new(), 1, root, None);
}

fn dfs_assign_low_lim<'t>(
    tree: &'t Tree,
    visited: &mut HashSet<&'t str>,
    low: i32,
    v: &'t str,
    parent: Option<&str>,
) -> i32 {
    let mut next_lim = low;
    let label = tree.node(v);
    visited.insert(v);
    for w in tree.neighbors(v) {
        if !visited.contains(w) {
            next_lim = dfs_assign_low_lim(tree, visited, next_lim, w, Some(v));
        }
    }
    label.low.set(low);
    label.lim.set(next_lim);
    label.parent.replace(parent.map(str::to_string));
    next_lim + 1
}

/// A tree edge with a negative cut value.
fn leave_edge(tree: &Tree) -> Option<Rc<Edge>> {
    for e in tree.edges() {
        if tree.edge(e).cutvalue.get() < 0.0 {
            return Some(Rc::clone(e));
        }
    }
    None
}

fn enter_edge<'g>(tree: &Tree, g: &'g RankGraph, edge: &Edge) -> &'g Rc<Edge> {
    // Orient the tree edge as in the directed graph: v is the tail, w the head.
    let (v, w) = if g.has_edge(&edge.v, &edge.w) {
        (&edge.v, &edge.w)
    } else {
        (&edge.w, &edge.v)
    };
    let v_label = tree.node(v);
    let w_label = tree.node(w);
    // If the root is in the tail of the edge then flip the logic that checks for the head and tail
    // nodes in the candidates below.
    let flip = v_label.lim.get() > w_label.lim.get();
    let tail_label = if flip { w_label } else { v_label };

    let mut candidates = g.edges();
    candidates.retain(|e| {
        flip == is_descendant(tree.node(&e.v), tail_label)
            && flip != is_descendant(tree.node(&e.w), tail_label)
    });
    let mut min = candidates[0];
    for &e in &candidates[1..] {
        if slack(g, e) < slack(g, min) {
            min = e;
        }
    }
    min
}

fn exchange_edges(t: &mut Tree, g: &RankGraph, e: &Edge, f: &Edge) {
    t.remove_edge(e);
    t.set_edge(&f.v, &f.w, TreeEdge::default(), None);
    init_low_lim_values(t);
    init_cut_values(t, g);
    update_ranks(t, g);
}

fn update_ranks(t: &Tree, g: &RankGraph) {
    let nodes = t.nodes();
    let Some(&root) = nodes.iter().find(|v| t.node(v).parent.borrow().is_none()) else {
        return;
    };
    for v in &t.preorder(&[root])[1..] {
        let label = t.node(v).parent.borrow();
        let parent = label.as_deref().expect("only the root has no parent");
        let mut edge = g.edge_between(v, parent);
        let mut flipped = false;
        if edge.is_none() {
            edge = g.edge_between(parent, v);
            flipped = true;
        }
        let minlen = edge.expect("a graph edge").minlen;
        let rank = g.node(parent).ranked() + if flipped { minlen } else { -minlen };
        g.node(v).rank.set(Some(rank));
    }
}

/// True if the node with this label is in the subtree of the node with the root label.
fn is_descendant(label: &TreeNode, root: &TreeNode) -> bool {
    root.low.get() <= label.lim.get() && label.lim.get() <= root.lim.get()
}
