//! Entry of the Rust port: the seeded program of libraries/dagre/reference.mjs. The parameters are
//! read from the corpus object as numbers, a string and a boolean; the result is a JS array of rows.

#![forbid(unsafe_code)]

extern crate alloc;

mod acyclic;
mod graph;
mod labels;
mod layout;
mod nesting_graph;
mod normalize;
mod order;
mod ordered_map;
mod parent_dummy_chains;
mod position;
mod rank;
mod util;

use alloc::rc::Rc;
use alloc::string::{String, ToString};

use mires::{js_bindings, js_export, JsArray, JsValue};

use crate::graph::{Graph, GraphOptions};
use crate::labels::{EdgeLabel, GraphLabel, LabelPos, LayoutGraph, NodeLabel, Point, RankDir};
use crate::layout::LayoutOptions;
use crate::util::Ids;

js_bindings! {
    #[js(call = "Reflect.get")]
    fn property(target: JsValue, key: JsValue) -> JsValue;
}

fn number(input: JsValue, key: &str) -> f64 {
    property(input, JsValue::erase(key)).read::<f64>()
}

fn integer(input: JsValue, key: &str) -> i32 {
    number(input, key) as i32
}

fn rank_dir(input: JsValue) -> RankDir {
    match property(input, JsValue::erase("rankdir")).read::<&str>() {
        "TB" => RankDir::Tb,
        "BT" => RankDir::Bt,
        "LR" => RankDir::Lr,
        "RL" => RankDir::Rl,
        other => panic!("unknown rankdir {other}"),
    }
}

struct Input {
    seed: i32,
    salt: i32,
    graphs: i32,
    nodes: i32,
    window: i32,
    dense: i32,
    labels: i32,
    rankdir: RankDir,
    nodesep: f64,
    ranksep: f64,
    detail: bool,
}

impl Input {
    fn read(input: JsValue) -> Self {
        Self {
            seed: integer(input, "seed"),
            salt: integer(input, "salt"),
            graphs: integer(input, "graphs"),
            nodes: integer(input, "nodes"),
            window: integer(input, "window"),
            dense: integer(input, "dense"),
            labels: integer(input, "labels"),
            rankdir: rank_dir(input),
            nodesep: number(input, "nodesep"),
            ranksep: number(input, "ranksep"),
            detail: property(input, JsValue::erase("detail")).read::<bool>(),
        }
    }
}

/// mulberry32: a seeded generator of [0, 1).
struct Mulberry32(u32);

impl Mulberry32 {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6d2b_79f5);
        let s = self.0;
        let mut t = (s ^ (s >> 15)).wrapping_mul(1 | s);
        t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t)) ^ t;
        f64::from(t ^ (t >> 14)) / 4_294_967_296.0
    }

    fn int(&mut self, n: i32) -> i32 {
        (self.next() * f64::from(n)).floor() as i32
    }
}

/// `(Math.imul(hash, 31) + value) | 0` for a value that may be fractional.
fn mix(hash: i32, value: f64) -> i32 {
    // The remainder has the sign of the sum, so it takes one step at most to the range of i32.
    let sum = (f64::from(hash.wrapping_mul(31)) + value).trunc() % 4_294_967_296.0;
    if sum >= 2_147_483_648.0 {
        (sum - 4_294_967_296.0) as i32
    } else if sum < -2_147_483_648.0 {
        (sum + 4_294_967_296.0) as i32
    } else {
        sum as i32
    }
}

fn numbered(prefix: &str, i: i32) -> String {
    let mut id = prefix.to_string();
    id.push_str(&i.to_string());
    id
}

fn random_edge_label(input: &Input, shape: &mut Mulberry32, size: &mut Mulberry32) -> EdgeLabel {
    if shape.int(100) < input.labels {
        let width = 20.0 + (size.next() * 60.0).floor();
        let minlen = 1 + shape.int(2);
        let weight = 1 + shape.int(3);
        let mut label = EdgeLabel::new(f64::from(weight), minlen);
        label.width.set(width);
        label.height.set(14.0);
        label.labelpos = match shape.int(3) {
            0 => LabelPos::L,
            1 => LabelPos::C,
            _ => LabelPos::R,
        };
        label
    } else {
        EdgeLabel::new(f64::from(1 + shape.int(2)), 1)
    }
}

fn build(input: &Input, seed: i32) -> LayoutGraph {
    let mut shape = Mulberry32(seed as u32);
    let mut size = Mulberry32(seed.wrapping_add(input.salt) as u32);
    let margin = Point { x: 8.0, y: 8.0 };
    let label = GraphLabel::new(input.rankdir, input.nodesep, 20.0, input.ranksep, margin);
    let options = GraphOptions {
        multigraph: true,
        ..GraphOptions::default()
    };
    let mut graph = Graph::new(Rc::new(label), options);
    for i in 0..input.nodes {
        let width = 40.0 + (size.next() * 160.0).floor();
        let height = 24.0 + (size.next() * 40.0).floor();
        let label = NodeLabel::new(width, height, None);
        graph.set_node(&numbered("n", i), Rc::new(label));
    }
    let mut add_edge = |shape: &mut Mulberry32, v: i32, w: i32, name: &str| {
        let label = Rc::new(random_edge_label(input, shape, &mut size));
        graph.set_edge(&numbered("n", v), &numbered("n", w), label, Some(name));
    };
    for i in 1..input.nodes {
        let parents = if shape.int(100) < input.dense { 2 } else { 1 };
        for k in 0..parents {
            let parent = (i - 1 - shape.int(input.window)).max(0);
            add_edge(&mut shape, parent, i, &numbered("e", k));
        }
        let odd = shape.int(100);
        if odd < 3 {
            let target = shape.int(i);
            add_edge(&mut shape, i, target, "back");
        } else if odd < 5 {
            add_edge(&mut shape, i, i, "self");
        }
    }
    graph
}

fn row(cells: &[JsValue]) -> JsValue {
    let mut row = JsArray::new();
    for &cell in cells {
        row.push(cell);
    }
    row.as_value()
}

#[js_export]
pub fn matrix_run(input: JsValue) -> JsValue {
    let input = Input::read(input);
    let mut ids = Ids::default();
    let mut out: JsArray<JsValue> = JsArray::new();
    for g in 0..input.graphs {
        let graph = build(&input, input.seed + g);
        let previous = layout::layout(&graph, &mut ids, &LayoutOptions::default());
        graph.label.previous.replace(Some(previous));
        let mut hash = 0;
        let mut points = 0;
        let mut sum_x = 0.0;
        let mut sum_y = 0.0;
        let mut nodes: JsArray<JsValue> = JsArray::new();
        for v in graph.nodes() {
            let node = graph.node(v);
            let Point { x, y } = node.center();
            let rank = node.ranked();
            let order = node.order.get();
            hash = mix(mix(hash, x * 64.0), y * 64.0);
            hash = mix(mix(hash, f64::from(rank)), order as f64);
            if input.detail {
                nodes.push(row(&[
                    JsValue::erase(v),
                    JsValue::erase(x),
                    JsValue::erase(y),
                    JsValue::erase(rank),
                    JsValue::erase(order),
                ]));
            }
        }
        let mut edges: JsArray<JsValue> = JsArray::new();
        for e in graph.edges() {
            let edge = graph.edge(e);
            let edge_points = edge.points.borrow();
            let edge_points = edge_points.as_deref().unwrap_or_default();
            points += edge_points.len();
            for p in edge_points {
                sum_x += p.x;
                sum_y += p.y;
                hash = mix(mix(hash, p.x * 64.0), p.y * 64.0);
            }
            if input.detail {
                let mut pairs: JsArray<JsValue> = JsArray::new();
                for p in edge_points {
                    pairs.push(row(&[JsValue::erase(p.x), JsValue::erase(p.y)]));
                }
                let label_position = match (edge.x.get(), edge.y.get()) {
                    (Some(x), Some(y)) => row(&[JsValue::erase(x), JsValue::erase(y)]),
                    _ => row(&[]),
                };
                edges.push(row(&[
                    JsValue::erase(e.v.as_str()),
                    JsValue::erase(e.w.as_str()),
                    JsValue::erase(e.name.as_deref().unwrap_or_default()),
                    label_position,
                    pairs.as_value(),
                ]));
            }
        }
        let mut result: JsArray<JsValue> = JsArray::new();
        for cell in [
            JsValue::erase(graph.node_count()),
            JsValue::erase(graph.edge_count()),
            JsValue::erase(points),
            JsValue::erase(graph.label.width.get()),
            JsValue::erase(graph.label.height.get()),
            JsValue::erase(sum_x),
            JsValue::erase(sum_y),
            JsValue::erase(hash),
        ] {
            result.push(cell);
        }
        if input.detail {
            result.push(nodes.as_value());
            result.push(edges.as_value());
        }
        out.push(result.as_value());
    }
    out.as_value()
}
