//! Coordinate assignment: y by rank, x after Brandes and Koepf, "Fast and Simple Horizontal
//! Coordinate Assignment".

use alloc::borrow::Cow;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use crate::graph::{Graph, GraphOptions};
use crate::labels::{Align, BorderType, Dummy, LabelPos, LayoutGraph, RankAlign};
use crate::ordered_map::OrderedMap;
use crate::util::{as_non_compound_graph, build_layer_matrix, max, min};

/// The x coordinate of each node.
type Positions = OrderedMap<String, f64>;

type Conflicts<'g> = HashMap<&'g str, HashSet<&'g str>>;

struct Alignment<'g> {
    root: HashMap<&'g str, &'g str>,
    align: OrderedMap<&'g str, &'g str>,
}

pub fn run(layout_graph: &LayoutGraph, core_path: Option<&[String]>) {
    let g = as_non_compound_graph(layout_graph);
    position_y(&g);
    for (v, &x) in position_x(&g, core_path).iter() {
        g.node(v).x.set(Some(x));
    }
}

fn position_y(g: &LayoutGraph) {
    let layering = build_layer_matrix(g);
    let rank_sep = g.label.ranksep.get();
    let rank_align = g.label.rankalign;
    let mut prev_y = 0.0;
    for layer in &layering {
        let mut max_height = 0.0;
        for v in layer {
            max_height = max(max_height, g.node(v).height.get());
        }
        for v in layer {
            let node = g.node(v);
            let y = match rank_align {
                RankAlign::Top => prev_y + node.height.get() / 2.0,
                RankAlign::Center => prev_y + max_height / 2.0,
                RankAlign::Bottom => prev_y + max_height - node.height.get() / 2.0,
            };
            node.y.set(Some(y));
        }
        prev_y += max_height + rank_sep;
    }
}

fn position_x(g: &LayoutGraph, core_path: Option<&[String]>) -> Positions {
    let layering = build_layer_matrix(g);
    let mut conflicts = find_type1_conflicts(g, &layering);
    conflicts.extend(find_type2_conflicts(g, &layering));

    // The four alignments in the order ul, ur, dl, dr.
    let mut xss = Vec::with_capacity(4);
    for up in [true, false] {
        let mut adjusted_layering = layering.clone();
        if !up {
            adjusted_layering.reverse();
        }
        for right in [false, true] {
            if right {
                for layer in &mut adjusted_layering {
                    layer.reverse();
                }
            }
            let alignment = vertical_alignment(g, &adjusted_layering, &conflicts, up, core_path);
            let xs = horizontal_compaction(g, &adjusted_layering, &alignment, right);
            xss.push(if right {
                map_positions(&xs, |x| -x)
            } else {
                xs
            });
        }
    }

    let smallest_width = find_smallest_width_alignment(g, &xss);
    align_coordinates(&mut xss, smallest_width);
    balance(&xss, g.label.align)
}

fn map_positions(xs: &Positions, transform: impl Fn(f64) -> f64) -> Positions {
    let mut result = OrderedMap::new();
    for (v, &x) in xs.iter() {
        result.insert(v.clone(), transform(x));
    }
    result
}

// --- conflicts

/// Marks the edges where a non-inner segment crosses an inner segment, one between two dummy nodes.
fn find_type1_conflicts<'g>(g: &'g LayoutGraph, layering: &[Vec<&'g str>]) -> Conflicts<'g> {
    let mut conflicts = HashMap::new();
    for l in 1..layering.len() {
        let layer = &layering[l];
        // The last visited node in the previous layer that is incident on an inner segment.
        let mut k0 = 0;
        // The last node in this layer scanned for crossings with a type-1 segment.
        let mut scan_pos = 0;
        let prev_layer_length = layering[l - 1].len();
        for (i, v) in layer.iter().enumerate() {
            let w = find_other_inner_segment_node(g, v);
            let k1 = w.map_or(prev_layer_length, |w| g.node(w).order.get());
            if w.is_none() && i != layer.len() - 1 {
                continue;
            }
            for &scan_node in &layer[scan_pos..=i] {
                for u in g.predecessors(scan_node) {
                    let u_label = g.node(u);
                    let u_pos = u_label.order.get();
                    if (u_pos < k0 || k1 < u_pos)
                        && !(u_label.dummy.get().is_some()
                            && g.node(scan_node).dummy.get().is_some())
                    {
                        add_conflict(&mut conflicts, u, scan_node);
                    }
                }
            }
            scan_pos = i + 1;
            k0 = k1;
        }
    }
    conflicts
}

/// Marks the edges where a segment between dummy nodes crosses the border of a cluster.
fn find_type2_conflicts<'g>(g: &'g LayoutGraph, layering: &[Vec<&'g str>]) -> Conflicts<'g> {
    let is_border = |v: &str| g.node(v).dummy.get() == Some(Dummy::Border);
    let mut conflicts = HashMap::new();
    if !g.nodes().into_iter().any(is_border) {
        return conflicts;
    }
    let mut scan = |south: &[&'g str], prev_north_border: i32, next_north_border: i32| {
        for &v in south {
            if g.node(v).dummy.get().is_none() {
                continue;
            }
            for u in g.predecessors(v) {
                let u_node = g.node(u);
                let order = u_node.order.get() as i32;
                if u_node.dummy.get().is_some()
                    && (order < prev_north_border || order > next_north_border)
                {
                    add_conflict(&mut conflicts, u, v);
                }
            }
        }
    };
    for l in 1..layering.len() {
        let north = &layering[l - 1];
        let south = &layering[l];
        let mut prev_north_pos = -1;
        let mut next_north_pos = -1;
        let mut south_pos = 0;
        for (south_lookahead, v) in south.iter().enumerate() {
            if is_border(v) {
                if let Some(u) = g.predecessors(v).first() {
                    next_north_pos = g.node(u).order.get() as i32;
                    let passed = &south[south_pos..south_lookahead];
                    scan(passed, prev_north_pos, next_north_pos);
                    south_pos = south_lookahead;
                    prev_north_pos = next_north_pos;
                }
            }
            scan(&south[south_pos..], next_north_pos, north.len() as i32);
        }
    }
    conflicts
}

/// The dummy predecessor of a dummy node.
fn find_other_inner_segment_node<'g>(g: &'g LayoutGraph, v: &str) -> Option<&'g str> {
    g.node(v).dummy.get()?;
    let mut preds = g.predecessors(v).into_iter();
    preds.find(|u| g.node(u).dummy.get().is_some())
}

fn add_conflict<'g>(conflicts: &mut Conflicts<'g>, v: &'g str, w: &'g str) {
    let (v, w) = if v > w { (w, v) } else { (v, w) };
    conflicts.entry(v).or_default().insert(w);
}

fn has_conflict(conflicts: &Conflicts<'_>, v: &str, w: &str) -> bool {
    let (v, w) = if v > w { (w, v) } else { (v, w) };
    conflicts.get(v).is_some_and(|ws| ws.contains(w))
}

// --- alignment

/// Aligns nodes into vertical blocks with one of their median neighbours where possible.
fn vertical_alignment<'g>(
    g: &'g LayoutGraph,
    layering: &[Vec<&'g str>],
    conflicts: &Conflicts<'g>,
    up: bool,
    core_path: Option<&[String]>,
) -> Alignment<'g> {
    let mut root = HashMap::new();
    let mut align = OrderedMap::new();
    let mut pos = HashMap::new();

    // The position is cached here, because the graph and the layering may be out of sync: the
    // layering is manipulated to generate the extreme alignments.
    for layer in layering {
        for (order, &v) in layer.iter().enumerate() {
            root.insert(v, v);
            align.insert(v, v);
            pos.insert(v, order as i32);
        }
    }

    for layer in layering {
        let mut prev_idx = -1;
        let mut already_aligned_index = -1;
        let mut has_shifted = false;
        let mut modified_layer = Cow::Borrowed(layer);
        let core_node_index = layer
            .iter()
            .position(|v| includes(core_path, v) || is_in_core_path(v, g, core_path));
        if let Some(i) = core_node_index.filter(|&i| i > 0) {
            modified_layer.to_mut()[..=i].rotate_right(1);
            has_shifted = true;
        }
        for &v in modified_layer.iter() {
            let mut ws = if up {
                g.predecessors(v)
            } else {
                g.successors(v)
            };
            if ws.is_empty() {
                continue;
            }
            if includes(core_path, v) {
                ws.retain(|w| is_in_core_path(w, g, core_path));
            }
            ws.sort_by(|a, b| pos[a].cmp(&pos[b]));
            // From the floor to the ceil of (len - 1) / 2.
            let last = ws.len() / 2;
            for &w in ws
                .iter()
                .take(last + 1)
                .skip(ws.len().saturating_sub(1) / 2)
            {
                let pos_w = pos[w];
                if align.get(v) == Some(&v)
                    && prev_idx < pos_w
                    && pos_w != already_aligned_index
                    && !has_conflict(conflicts, v, w)
                {
                    let root_w = root[w];
                    align.insert(w, v);
                    root.insert(v, root_w);
                    align.insert(v, root_w);
                    prev_idx = pos_w;
                    if has_shifted {
                        prev_idx = -1;
                        already_aligned_index = pos_w;
                        has_shifted = false;
                    }
                }
            }
        }
    }
    Alignment { root, align }
}

fn includes(core_path: Option<&[String]>, v: &str) -> bool {
    core_path.is_some_and(|core_path| core_path.iter().any(|id| id == v))
}

/// True for a dummy node of an edge between neighbours in the core path.
fn is_in_core_path(v: &str, g: &LayoutGraph, core_path: Option<&[String]>) -> bool {
    let Some(core_path) = core_path else {
        return false;
    };
    let node = g.node(v);
    let (Some(edge), Some(label)) = (&node.edge_obj, &node.edge_label) else {
        return false;
    };
    if label.reversed.get() {
        return false;
    }
    let index_of = |wanted: &str| {
        let index = core_path.iter().position(|id| id == wanted);
        index.map_or(-1, |index| index as i32)
    };
    let source = index_of(&edge.v);
    let target = index_of(&edge.w);
    let length = core_path.len() as i32;
    (source != -1 && target != -1 && source == (target + 1) % length)
        || source == (target - 1) % length
}

/// The blocks and the smallest distances between them.
type BlockGraph = Graph<'static, (), (), f64>;

fn position_or_zero(xs: &Positions, v: &str) -> f64 {
    xs.get(v).copied().unwrap_or(0.0)
}

/// Places the blocks with two sweeps over the graph of blocks: the first assigns the smallest
/// possible coordinates, the second moves blocks to the greatest ones to remove unused space.
fn horizontal_compaction(
    g: &LayoutGraph,
    layering: &[Vec<&str>],
    alignment: &Alignment<'_>,
    reverse_sep: bool,
) -> Positions {
    let mut xs = OrderedMap::new();
    let block_g = build_block_graph(g, layering, &alignment.root, reverse_sep);
    let border_type = if reverse_sep {
        BorderType::Left
    } else {
        BorderType::Right
    };

    // First pass, assign smallest coordinates
    iterate(
        &block_g,
        |elem| block_g.predecessors(elem),
        |elem| {
            let mut x = 0.0;
            for e in block_g.in_edges(elem) {
                x = max(x, position_or_zero(&xs, &e.v) + block_g.edge(e));
            }
            xs.insert(elem.to_string(), x);
        },
    );

    // Second pass, assign greatest coordinates
    iterate(
        &block_g,
        |elem| block_g.successors(elem),
        |elem| {
            let mut smallest = f64::INFINITY;
            for e in block_g.out_edges(elem) {
                smallest = min(smallest, position_or_zero(&xs, &e.w) - block_g.edge(e));
            }
            if smallest != f64::INFINITY && g.node(elem).border_type.get() != Some(border_type) {
                let x = max(position_or_zero(&xs, elem), smallest);
                xs.insert(elem.to_string(), x);
            }
        },
    );

    // Assign x coordinates to all nodes
    for v in alignment.align.keys() {
        let x = position_or_zero(&xs, alignment.root[v]);
        xs.insert(v.to_string(), x);
    }
    xs
}

/// Calls `set_xs` for every block after the blocks that `next_nodes` gives for it.
fn iterate<'b>(
    block_g: &'b BlockGraph,
    next_nodes: impl Fn(&str) -> Vec<&'b str>,
    mut set_xs: impl FnMut(&str),
) {
    let mut stack = block_g.nodes();
    let mut visited = HashSet::new();
    while let Some(elem) = stack.pop() {
        if visited.contains(elem) {
            set_xs(elem);
        } else {
            visited.insert(elem);
            // The element goes back on the stack, to be processed again after its next nodes.
            stack.push(elem);
            for next in next_nodes(elem) {
                stack.push(next);
            }
        }
    }
}

fn build_block_graph(
    g: &LayoutGraph,
    layering: &[Vec<&str>],
    root: &HashMap<&str, &str>,
    reverse_sep: bool,
) -> BlockGraph {
    let mut block_graph = Graph::new((), GraphOptions::default());
    let node_sep = g.label.nodesep;
    let edge_sep = g.label.edgesep;
    for layer in layering {
        let mut u: Option<&str> = None;
        for &v in layer {
            let v_root = root[v];
            block_graph.ensure_node(v_root);
            if let Some(u) = u {
                let u_root = root[u];
                let prev_max = block_graph.edge_between(u_root, v_root).copied();
                let distance = sep(g, node_sep, edge_sep, reverse_sep, v, u);
                let label = max(distance, prev_max.unwrap_or(0.0));
                block_graph.set_edge(u_root, v_root, label, None);
            }
            u = Some(v);
        }
    }
    block_graph
}

/// The distance between the centers of the neighbours `v` and `w`.
fn sep(g: &LayoutGraph, node_sep: f64, edge_sep: f64, reverse_sep: bool, v: &str, w: &str) -> f64 {
    let v_label = g.node(v);
    let w_label = g.node(w);
    let mut sum = 0.0;

    sum += v_label.width.get() / 2.0;
    let delta = match v_label.labelpos.get() {
        Some(LabelPos::L) => -v_label.width.get() / 2.0,
        Some(LabelPos::R) => v_label.width.get() / 2.0,
        _ => 0.0,
    };
    if delta != 0.0 {
        sum += if reverse_sep { delta } else { -delta };
    }

    sum += if v_label.dummy.get().is_some() {
        edge_sep
    } else {
        node_sep
    } / 2.0;
    sum += if w_label.dummy.get().is_some() {
        edge_sep
    } else {
        node_sep
    } / 2.0;

    sum += w_label.width.get() / 2.0;
    let delta = match w_label.labelpos.get() {
        Some(LabelPos::L) => w_label.width.get() / 2.0,
        Some(LabelPos::R) => -w_label.width.get() / 2.0,
        _ => 0.0,
    };
    if delta != 0.0 {
        sum += if reverse_sep { delta } else { -delta };
    }
    sum
}

// --- choice of the coordinates

/// Returns the place of the alignment that has the smallest width.
fn find_smallest_width_alignment(g: &LayoutGraph, xss: &[Positions]) -> usize {
    let mut min_width = f64::INFINITY;
    let mut result = 0;
    for (i, xs) in xss.iter().enumerate() {
        let mut greatest = f64::NEG_INFINITY;
        let mut smallest = f64::INFINITY;
        for (v, &x) in xs.iter() {
            let half_width = g.node(v).width.get() / 2.0;
            greatest = max(x + half_width, greatest);
            smallest = min(x - half_width, smallest);
        }
        let width = greatest - smallest;
        if width < min_width {
            min_width = width;
            result = i;
        }
    }
    result
}

fn min_value(xs: &Positions) -> f64 {
    let mut result = f64::INFINITY;
    for &x in xs.values() {
        result = min(result, x);
    }
    result
}

fn max_value(xs: &Positions) -> f64 {
    let mut result = f64::NEG_INFINITY;
    for &x in xs.values() {
        result = max(result, x);
    }
    result
}

/// Moves the left-biased alignments to the minimum coordinate of the alignment at `align_to` and the
/// right-biased ones to its maximum.
fn align_coordinates(xss: &mut [Positions], align_to: usize) {
    let align_to_min = min_value(&xss[align_to]);
    let align_to_max = max_value(&xss[align_to]);
    for (i, xs) in xss.iter_mut().enumerate() {
        if i == align_to {
            continue;
        }
        let mut delta = align_to_min - min_value(xs);
        if i % 2 != 0 {
            delta = align_to_max - max_value(xs);
        }
        if delta != 0.0 {
            *xs = map_positions(xs, |x| x + delta);
        }
    }
}

/// The mean of the two median coordinates of each node.
fn balance(xss: &[Positions], align: Option<Align>) -> Positions {
    let mut result = OrderedMap::new();
    for v in xss[0].keys() {
        if let Some(align) = align {
            result.insert(v.to_string(), position_or_zero(&xss[align as usize], v));
            continue;
        }
        let mut xs = Vec::with_capacity(xss.len());
        for alignment in xss {
            xs.push(position_or_zero(alignment, v));
        }
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        result.insert(v.to_string(), (xs[1] + xs[2]) / 2.0);
    }
    result
}
