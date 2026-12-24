use alloc::rc::Rc;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::graph::{Graph, GraphOptions};
use crate::labels::{Dummy, LayoutGraph, NodeLabel, NodeMap, Point};

/// The generator of `uniqueId`: one counter for all layouts of a run.
#[derive(Default)]
pub struct Ids {
    counter: u32,
}

impl Ids {
    pub fn unique(&mut self, prefix: &str) -> String {
        self.counter += 1;
        let mut id = prefix.to_string();
        id.push_str(&self.counter.to_string());
        id
    }
}

pub const CLUSTERS: &str = "clusters are not supported";

pub fn add_dummy_node(
    g: &mut LayoutGraph,
    ids: &mut Ids,
    dummy: Dummy,
    attrs: Rc<NodeLabel>,
    name: &str,
) -> String {
    let mut v = name.to_string();
    while g.has_node(&v) {
        v = ids.unique(name);
    }
    attrs.dummy.set(Some(dummy));
    g.set_node(&v, attrs);
    v
}

/// The graph without its hierarchy, over the same labels.
pub fn as_non_compound_graph(g: &LayoutGraph) -> LayoutGraph {
    let options = GraphOptions {
        multigraph: g.options.multigraph,
        ..GraphOptions::default()
    };
    let mut simplified = Graph::new(Rc::clone(&g.label), options);
    for v in g.nodes() {
        if g.children(v).is_empty() {
            simplified.set_node(v, Rc::clone(g.node(v)));
        }
    }
    for e in g.edges() {
        simplified.set_edge(&e.v, &e.w, Rc::clone(g.edge(e)), e.name.as_deref());
    }
    simplified
}

/// The point where the line from `point` to the center of `rect` crosses its border.
pub fn intersect_rect(rect: &NodeLabel, point: Point) -> Point {
    let Point { x, y } = rect.center();
    let dx = point.x - x;
    let dy = point.y - y;
    let mut w = rect.width.get() / 2.0;
    let mut h = rect.height.get() / 2.0;
    assert!(
        dx != 0.0 || dy != 0.0,
        "Not possible to find intersection inside of the rectangle"
    );
    if dx == 0.0 || dy.abs() * w > dx.abs() * h {
        if dy < 0.0 {
            h = -h;
        }
        Point {
            x: x + h * dx / dy,
            y: y + h,
        }
    } else {
        if dx < 0.0 {
            w = -w;
        }
        Point {
            x: x + w,
            y: y + w * dy / dx,
        }
    }
}

/// The node ids by rank and order.
pub fn build_layer_matrix(g: &LayoutGraph) -> Vec<Vec<&str>> {
    let mut layering = Vec::new();
    for _ in 0..=max_rank(g) {
        layering.push(Vec::new());
    }
    for v in g.nodes() {
        let node = g.node(v);
        if let Some(rank) = node.rank.get() {
            let layer = &mut layering[rank as usize];
            let order = node.order.get();
            // The nodes of a layer come in any order; the gaps are filled by the end.
            while layer.len() <= order {
                layer.push("");
            }
            layer[order] = v;
        }
    }
    layering
}

pub fn max_rank(g: &LayoutGraph) -> i32 {
    let mut ranks = Vec::new();
    for v in g.nodes() {
        ranks.push(g.node(v).rank.get().unwrap_or(0));
    }
    max_of(&ranks)
}

pub fn normalize_ranks(g: &LayoutGraph) {
    let mut ranks = Vec::new();
    for v in g.nodes() {
        ranks.push(g.node(v).rank.get().unwrap_or(i32::MAX));
    }
    let min = min_of(&ranks);
    for v in g.nodes() {
        let node = g.node(v);
        if let Some(rank) = node.rank.get() {
            node.rank.set(Some(rank - min));
        }
    }
}

pub fn remove_empty_ranks(g: &LayoutGraph) {
    // Ranks may not start at 0, so we need to offset them.
    let mut ranks = Vec::new();
    for v in g.nodes() {
        if let Some(rank) = g.node(v).rank.get() {
            ranks.push(rank);
        }
    }
    let offset = min_of(&ranks);
    let mut layers: Vec<Vec<&str>> = Vec::new();
    for v in g.nodes() {
        let rank = (g.node(v).ranked() - offset) as usize;
        while layers.len() <= rank {
            layers.push(Vec::new());
        }
        layers[rank].push(v);
    }

    let mut delta = 0;
    let node_rank_factor = g.label.node_rank_factor.get();
    for (i, vs) in layers.iter().enumerate() {
        if vs.is_empty() {
            if i as i32 % node_rank_factor != 0 {
                delta -= 1;
            }
        } else if delta != 0 {
            for v in vs {
                let node = g.node(v);
                node.rank.set(Some(node.ranked() + delta));
            }
        }
    }
}

pub fn min_of(values: &[i32]) -> i32 {
    let mut min = values[0];
    for &value in values {
        if value < min {
            min = value;
        }
    }
    min
}

pub fn max_of(values: &[i32]) -> i32 {
    let mut max = values[0];
    for &value in values {
        if value > max {
            max = value;
        }
    }
    max
}

/// The smaller of two numbers, neither of which is NaN.
pub fn min(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

/// The greater of two numbers, neither of which is NaN.
pub fn max(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

/// The comparison that orders dummy nodes as the previous layout did. A layout without a previous one
/// has no old nodes; dynamic layout is not part of the port.
pub fn compare_by_old_order(
    old_nodes: Option<&NodeMap>,
    _a: &NodeLabel,
    _b: &NodeLabel,
) -> Ordering {
    assert!(old_nodes.is_none(), "dynamic layout is not supported");
    Ordering::Equal
}
