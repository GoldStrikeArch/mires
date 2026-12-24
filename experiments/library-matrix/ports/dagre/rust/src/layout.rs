//! The pipeline of dagre's `layout()` for flat graphs.

use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use std::collections::HashSet;

use crate::graph::{owned, Graph, GraphOptions, ROOT};
use crate::labels::{
    copy_nodes, Dummy, EdgeLabel, GraphLabel, LabelPos, LayoutGraph, NodeLabel, Point,
    PreviousLayout, RankDir, SelfEdge,
};
use crate::order::Constraint;
use crate::util::{
    add_dummy_node, as_non_compound_graph, build_layer_matrix, intersect_rect, max, min,
    normalize_ranks, remove_empty_ranks, Ids, CLUSTERS,
};
use crate::{acyclic, nesting_graph, normalize, order, parent_dummy_chains, position, rank};

#[derive(Default)]
pub struct LayoutOptions {
    pub core_path: Option<Vec<String>>,
    pub constraints: Vec<Constraint>,
}

/// Lays out `g`: sets the coordinates of its nodes and edges and its size. Returns what a later
/// dynamic layout would start from.
pub fn layout(g: &LayoutGraph, ids: &mut Ids, options: &LayoutOptions) -> PreviousLayout {
    check_flat(g);
    // The children of the clusters that are laid out on their own; their edges are set aside.
    let isolated: HashSet<&str> = HashSet::new();
    for e in g.edges() {
        let set_aside = isolated.contains(e.v.as_str()) || isolated.contains(e.w.as_str());
        assert!(!set_aside, "{CLUSTERS}");
    }
    let result = run_layout(build_layout_graph(g), ids, options);
    update_input_graph(g, &result.graph);
    result
}

fn check_flat(g: &LayoutGraph) {
    for v in g.nodes() {
        assert!(g.children(v).is_empty(), "{CLUSTERS}");
    }
}

fn run_layout(mut graph: LayoutGraph, ids: &mut Ids, options: &LayoutOptions) -> PreviousLayout {
    let g = &mut graph;
    make_space_for_edge_labels(g);
    remove_self_edges(g);
    acyclic::run(g, ids);
    nesting_graph::run(g, ids);
    rank::network_simplex(&as_non_compound_graph(g));
    inject_edge_label_proxies(g, ids);
    remove_empty_ranks(g);
    nesting_graph::cleanup(g);
    normalize_ranks(g);
    assign_rank_min_max(g);
    remove_edge_label_proxies(g);
    normalize::run(g, ids);
    parent_dummy_chains::run(g);
    add_border_segments(g);
    order::run(g, ids, &options.constraints, None);
    insert_self_edges(g, ids);
    adjust_coordinate_system(g);
    position::run(g, options.core_path.as_deref());
    position_self_edges(g);
    let raw_nodes = copy_nodes(g);
    remove_border_nodes(g);
    normalize::undo(g);
    fixup_edge_label_coords(g);
    undo_coordinate_system(g);
    translate_graph(g);
    assign_node_intersects(g);
    reverse_points_for_reversed_edges(g);
    acyclic::undo(g);
    PreviousLayout { graph, raw_nodes }
}

/// A copy of the input graph with only the attributes that the layout uses.
fn build_layout_graph(input: &LayoutGraph) -> LayoutGraph {
    let label = &input.label;
    let margin = Point {
        x: label.marginx,
        y: label.marginy,
    };
    let label = GraphLabel {
        rankalign: label.rankalign,
        align: label.align,
        ..GraphLabel::new(
            label.rankdir,
            label.nodesep,
            label.edgesep,
            label.ranksep.get(),
            margin,
        )
    };
    let options = GraphOptions {
        multigraph: true,
        compound: true,
        ..GraphOptions::default()
    };
    let mut g = Graph::new(Rc::new(label), options);
    for v in input.nodes() {
        let node = input.node(v);
        let copy = NodeLabel::new(node.width.get(), node.height.get(), node.rank.get());
        g.set_node(v, Rc::new(copy));
        if let Some(parent) = input.parent(v) {
            g.set_parent(v, parent);
        }
    }
    for e in input.edges() {
        let edge = input.edge(e);
        let copy = EdgeLabel {
            width: edge.width.clone(),
            height: edge.height.clone(),
            labeloffset: edge.labeloffset,
            labelpos: edge.labelpos,
            ..EdgeLabel::new(edge.weight, edge.minlen.get())
        };
        g.set_edge(&e.v, &e.w, Rc::new(copy), e.name.as_deref());
    }
    g
}

/// Copies the final layout information from the layout graph back to the input graph.
fn update_input_graph(input: &LayoutGraph, g: &LayoutGraph) {
    for v in input.nodes() {
        let input_label = input.node(v);
        let layout_label = g.node(v);
        input_label.x.set(layout_label.x.get());
        input_label.y.set(layout_label.y.get());
        input_label.order.set(layout_label.order.get());
        input_label.rank.set(layout_label.rank.get());
        assert!(g.children(v).is_empty(), "{CLUSTERS}");
    }
    for e in input.edges() {
        let input_label = input.edge(e);
        let layout_label = g.edge(e);
        let points = layout_label.points.borrow().clone();
        input_label.points.replace(points);
        if layout_label.x.get().is_some() {
            input_label.x.set(layout_label.x.get());
            input_label.y.set(layout_label.y.get());
        }
    }
    input.label.width.set(g.label.width.get());
    input.label.height.set(g.label.height.get());
}

// --- before ranking

/// Halves the rank separation and doubles minlen, which leaves a rank for each edge label, and adds
/// the label's offset to its size.
fn make_space_for_edge_labels(g: &LayoutGraph) {
    let graph = &g.label;
    graph.ranksep.set(graph.ranksep.get() / 2.0);
    for e in g.edges() {
        let edge = g.edge(e);
        edge.minlen.set(edge.minlen.get() * 2);
        if edge.labelpos != LabelPos::C {
            if matches!(graph.rankdir, RankDir::Tb | RankDir::Bt) {
                edge.width.set(edge.width.get() + edge.labeloffset);
            } else {
                edge.height.set(edge.height.get() + edge.labeloffset);
            }
        }
    }
}

fn remove_self_edges(g: &mut LayoutGraph) {
    for e in g.owned_edges() {
        if e.v == e.w {
            let label = Rc::clone(g.edge(&e));
            let self_edge = SelfEdge {
                e: Rc::clone(&e),
                label,
            };
            g.node(&e.v).self_edges.borrow_mut().push(self_edge);
            g.remove_edge(&e);
        }
    }
}

// --- edge label ranks

/// Adds a node in the middle of each edge that has a label, so that `remove_empty_ranks` keeps its
/// rank.
fn inject_edge_label_proxies(g: &mut LayoutGraph, ids: &mut Ids) {
    for e in g.owned_edges() {
        let edge = g.edge(&e);
        if edge.width.get() != 0.0 && edge.height.get() != 0.0 {
            let v_rank = g.node(&e.v).ranked();
            let w_rank = g.node(&e.w).ranked();
            // The difference is even: every minlen was doubled.
            let rank = (w_rank - v_rank) / 2 + v_rank;
            let label = Rc::new(NodeLabel {
                edge_obj: Some(e),
                ..NodeLabel::new(0.0, 0.0, Some(rank))
            });
            add_dummy_node(g, ids, Dummy::EdgeProxy, label, "_ep");
        }
    }
}

/// Gives each cluster the ranks of its borders.
fn assign_rank_min_max(g: &LayoutGraph) {
    for v in g.nodes() {
        assert!(g.node(v).border_top.is_none(), "{CLUSTERS}");
    }
    g.label.max_rank.set(0);
}

fn remove_edge_label_proxies(g: &mut LayoutGraph) {
    for v in owned(g.nodes()) {
        let node = g.node(&v);
        if node.dummy.get() == Some(Dummy::EdgeProxy) {
            if let Some(e) = &node.edge_obj {
                g.edge(e).label_rank.set(node.rank.get());
            }
            g.remove_node(&v);
        }
    }
}

/// Adds the border nodes of each cluster at each of its ranks.
fn add_border_segments(g: &LayoutGraph) {
    fn dfs(g: &LayoutGraph, v: &str) {
        let children = g.children(v);
        let node = g.node(v);
        for child in children {
            dfs(g, child);
        }
        assert!(node.min_rank.is_none(), "{CLUSTERS}");
    }

    for v in g.children(ROOT) {
        dfs(g, v);
    }
}

// --- self edges

fn has_self_edge_points(label: &EdgeLabel) -> bool {
    let points = label.points.borrow();
    points.as_ref().is_some_and(|points| points.len() == 7)
}

fn self_edge_points(x: f64, y: f64, dx: f64, dy: f64) -> Vec<Point> {
    let right = Point {
        x: x + dx,
        y: y - dy,
    };
    let left = Point {
        x: x - dx,
        y: y + dy,
    };
    let center = Point { x, y };
    vec![right, right, center, left, left, center, center]
}

fn insert_self_edges(g: &mut LayoutGraph, ids: &mut Ids) {
    let layers: Vec<_> = build_layer_matrix(g).into_iter().map(owned).collect();
    for layer in layers {
        let mut order_shift = 0;
        for (i, v) in layer.iter().enumerate() {
            let node = Rc::clone(g.node(v));
            if node.rank.get().is_none() {
                node.rank.set(Some(0));
            }
            node.order.set(i + order_shift);
            for SelfEdge { e, label } in node.self_edges.take() {
                order_shift += 1;
                let dummy = Rc::new(NodeLabel {
                    edge_obj: Some(e),
                    edge_label: Some(Rc::clone(&label)),
                    ..NodeLabel::new(label.width.get(), label.height.get(), node.rank.get())
                });
                dummy.order.set(i + order_shift);
                add_dummy_node(g, ids, Dummy::SelfEdge, dummy, "_se");
                if !has_self_edge_points(&label) {
                    let points = self_edge_points(0.0, 0.0, 0.0, 10.0);
                    label.points.replace(Some(points));
                }
            }
        }
    }
}

fn finite_or(value: Option<f64>, other: f64) -> f64 {
    value.filter(|value| value.is_finite()).unwrap_or(other)
}

fn position_self_edges(g: &mut LayoutGraph) {
    for v in owned(g.nodes()) {
        let node = Rc::clone(g.node(&v));
        if node.dummy.get() != Some(Dummy::SelfEdge) {
            for SelfEdge { label, .. } in node.self_edges.borrow().iter() {
                if !has_self_edge_points(label) {
                    let x = finite_or(node.x.get(), 0.0);
                    let y = finite_or(node.y.get(), 0.0);
                    let dx = finite_or(Some(node.width.get()), 0.0) / 2.0;
                    let dy = finite_or(Some(node.height.get()), 0.0) / 2.0;
                    label.points.replace(Some(self_edge_points(x, y, dx, dy)));
                }
            }
            continue;
        }
        let (Some(e), Some(label)) = (&node.edge_obj, &node.edge_label) else {
            continue;
        };
        let self_node = g.node(&e.v);
        let x = finite_or(node.x.get(), finite_or(self_node.x.get(), 0.0));
        let y = finite_or(node.y.get(), finite_or(self_node.y.get(), 0.0));
        let dx = finite_or(Some(self_node.width.get()), 0.0) / 2.0;
        let dy = finite_or(Some(self_node.height.get()), 0.0) / 2.0;
        label.points.replace(Some(self_edge_points(x, y, dx, dy)));
        label.x.set(Some(x));
        label.y.set(Some(y));
        g.set_edge(&e.v, &e.w, Rc::clone(label), e.name.as_deref());
        g.remove_node(&v);
    }
}

fn remove_border_nodes(g: &mut LayoutGraph) {
    check_flat(g);
    for v in owned(g.nodes()) {
        if g.node(&v).dummy.get() == Some(Dummy::Border) {
            g.remove_node(&v);
        }
    }
}

// --- coordinate system

fn adjust_coordinate_system(g: &LayoutGraph) {
    if matches!(g.label.rankdir, RankDir::Lr | RankDir::Rl) {
        swap_width_height(g);
    }
}

fn undo_coordinate_system(g: &LayoutGraph) {
    if matches!(g.label.rankdir, RankDir::Bt | RankDir::Rl) {
        reverse_y(g);
    }
    if matches!(g.label.rankdir, RankDir::Lr | RankDir::Rl) {
        swap_xy(g);
        swap_width_height(g);
    }
}

fn swap_width_height(g: &LayoutGraph) {
    for v in g.nodes() {
        let node = g.node(v);
        node.width.swap(&node.height);
    }
    for e in g.edges() {
        let edge = g.edge(e);
        edge.width.swap(&edge.height);
    }
}

fn reverse_y(g: &LayoutGraph) {
    for v in g.nodes() {
        let node = g.node(v);
        node.y.set(node.y.get().map(|y| -y));
    }
    for e in g.edges() {
        let edge = g.edge(e);
        if let Some(points) = edge.points.borrow_mut().as_mut() {
            for p in points {
                p.y = -p.y;
            }
        }
        edge.y.set(edge.y.get().map(|y| -y));
    }
}

fn swap_xy(g: &LayoutGraph) {
    for v in g.nodes() {
        let node = g.node(v);
        node.x.swap(&node.y);
    }
    for e in g.edges() {
        let edge = g.edge(e);
        if let Some(points) = edge.points.borrow_mut().as_mut() {
            for p in points {
                core::mem::swap(&mut p.x, &mut p.y);
            }
        }
        edge.x.swap(&edge.y);
    }
}

// --- final coordinates

/// Moves the center of each edge label away from the line by its offset.
fn fixup_edge_label_coords(g: &LayoutGraph) {
    for e in g.edges() {
        let edge = g.edge(e);
        let Some(x) = edge.x.get() else {
            continue;
        };
        if edge.labelpos != LabelPos::C {
            edge.width.set(edge.width.get() - edge.labeloffset);
        }
        let shift = edge.width.get() / 2.0 + edge.labeloffset;
        match edge.labelpos {
            LabelPos::L => edge.x.set(Some(x - shift)),
            LabelPos::C => {}
            LabelPos::R => edge.x.set(Some(x + shift)),
        }
    }
}

/// The bounding box of the boxes added to it.
struct Extremes {
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}

impl Extremes {
    fn add(&mut self, x: f64, y: f64, w: f64, h: f64) {
        self.min_x = min(self.min_x, x - w / 2.0);
        self.max_x = max(self.max_x, x + w / 2.0);
        self.min_y = min(self.min_y, y - h / 2.0);
        self.max_y = max(self.max_y, y + h / 2.0);
    }
}

fn translate_graph(g: &LayoutGraph) {
    let mut extremes = Extremes {
        min_x: f64::INFINITY,
        max_x: 0.0,
        min_y: f64::INFINITY,
        max_y: 0.0,
    };
    let label = &g.label;
    for v in g.nodes() {
        let node = g.node(v);
        let Point { x, y } = node.center();
        extremes.add(x, y, node.width.get(), node.height.get());
    }
    for e in g.edges() {
        let edge = g.edge(e);
        if let (Some(x), Some(y)) = (edge.x.get(), edge.y.get()) {
            extremes.add(x, y, edge.width.get(), edge.height.get());
        }
    }

    let min_x = extremes.min_x - label.marginx;
    let min_y = extremes.min_y - label.marginy;

    for v in g.nodes() {
        let node = g.node(v);
        node.x.set(node.x.get().map(|x| x - min_x));
        node.y.set(node.y.get().map(|y| y - min_y));
    }
    for e in g.edges() {
        let edge = g.edge(e);
        if let Some(points) = edge.points.borrow_mut().as_mut() {
            for p in points {
                p.x -= min_x;
                p.y -= min_y;
            }
        }
        edge.x.set(edge.x.get().map(|x| x - min_x));
        edge.y.set(edge.y.get().map(|y| y - min_y));
    }

    label.width.set(extremes.max_x - min_x + label.marginx);
    label.height.set(extremes.max_y - min_y + label.marginy);
}

/// Adds the points where each edge meets the borders of its nodes.
fn assign_node_intersects(g: &LayoutGraph) {
    for e in g.edges() {
        // Self edges have their points already.
        if e.v == e.w {
            continue;
        }
        let node_v = g.node(&e.v);
        let node_w = g.node(&e.w);
        let mut points = g.edge(e).points.borrow_mut();
        let points = points.get_or_insert_default();
        let p1 = points.first().copied().unwrap_or_else(|| node_w.center());
        let p2 = points.last().copied().unwrap_or_else(|| node_v.center());
        points.insert(0, intersect_rect(node_v, p1));
        points.push(intersect_rect(node_w, p2));
    }
}

fn reverse_points_for_reversed_edges(g: &LayoutGraph) {
    for e in g.edges() {
        let edge = g.edge(e);
        if edge.reversed.get() {
            if let Some(points) = edge.points.borrow_mut().as_mut() {
                points.reverse();
            }
        }
    }
}
