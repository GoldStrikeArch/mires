//! The records that the layout reads and writes. The original shares them by reference between the
//! layout graph and the graphs derived from it and changes them in place, so they are reference
//! counted here and their changing fields are cells. An `Option` is a field that may be absent.

use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::{Cell, RefCell};

use crate::graph::{Edge, Graph};
use crate::ordered_map::OrderedMap;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RankDir {
    Tb,
    Bt,
    Lr,
    Rl,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum LabelPos {
    L,
    C,
    R,
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[expect(dead_code, reason = "the program lays out with the default")]
pub enum RankAlign {
    Top,
    Center,
    Bottom,
}

/// The four alignments of the coordinate assignment, in the order in which it makes them.
#[derive(Clone, Copy, PartialEq, Eq)]
#[expect(dead_code, reason = "the program lays out with the default")]
pub enum Align {
    Ul,
    Ur,
    Dl,
    Dr,
}

/// The kinds of dummy nodes.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Dummy {
    Edge,
    Border,
    EdgeLabel,
    EdgeProxy,
    SelfEdge,
    Root,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BorderType {
    Left,
    Right,
}

#[derive(Clone, Copy)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

pub struct SelfEdge {
    pub e: Rc<Edge>,
    pub label: Rc<EdgeLabel>,
}

#[derive(Default)]
pub struct NodeLabel {
    pub width: Cell<f64>,
    pub height: Cell<f64>,
    pub rank: Cell<Option<i32>>,
    pub order: Cell<usize>,
    pub x: Cell<Option<f64>>,
    pub y: Cell<Option<f64>>,
    pub dummy: Cell<Option<Dummy>>,
    pub border_type: Cell<Option<BorderType>>,
    pub labelpos: Cell<Option<LabelPos>>,
    pub self_edges: RefCell<Vec<SelfEdge>>,
    /// The edge that a dummy node stands for, and its label.
    pub edge_obj: Option<Rc<Edge>>,
    pub edge_label: Option<Rc<EdgeLabel>>,
    /// The first border node and rank of a cluster; a flat graph has none.
    pub border_top: Option<String>,
    pub min_rank: Option<i32>,
}

impl NodeLabel {
    pub fn new(width: f64, height: f64, rank: Option<i32>) -> Self {
        Self {
            width: Cell::new(width),
            height: Cell::new(height),
            rank: Cell::new(rank),
            ..Self::default()
        }
    }

    /// The rank of a node that the ranker has seen.
    pub fn ranked(&self) -> i32 {
        self.rank.get().expect("the node has a rank")
    }

    /// The center of a node that has a position.
    pub fn center(&self) -> Point {
        Point {
            x: self.x.get().expect("the node has a position"),
            y: self.y.get().expect("the node has a position"),
        }
    }
}

pub struct EdgeLabel {
    pub minlen: Cell<i32>,
    pub weight: f64,
    pub width: Cell<f64>,
    pub height: Cell<f64>,
    pub labeloffset: f64,
    pub labelpos: LabelPos,
    pub label_rank: Cell<Option<i32>>,
    pub points: RefCell<Option<Vec<Point>>>,
    pub x: Cell<Option<f64>>,
    pub y: Cell<Option<f64>>,
    pub reversed: Cell<bool>,
    pub forward_name: RefCell<Option<String>>,
    /// Set on the edges between the borders of a cluster and its nodes.
    pub nesting_edge: bool,
}

impl EdgeLabel {
    /// A label with the defaults of dagre for the other fields.
    pub fn new(weight: f64, minlen: i32) -> Self {
        Self {
            minlen: Cell::new(minlen),
            weight,
            width: Cell::new(0.0),
            height: Cell::new(0.0),
            labeloffset: 10.0,
            labelpos: LabelPos::R,
            label_rank: Cell::new(None),
            points: RefCell::new(None),
            x: Cell::new(None),
            y: Cell::new(None),
            reversed: Cell::new(false),
            forward_name: RefCell::new(None),
            nesting_edge: false,
        }
    }
}

pub struct GraphLabel {
    pub rankdir: RankDir,
    pub nodesep: f64,
    pub edgesep: f64,
    pub ranksep: Cell<f64>,
    pub marginx: f64,
    pub marginy: f64,
    pub rankalign: RankAlign,
    pub align: Option<Align>,
    pub width: Cell<f64>,
    pub height: Cell<f64>,
    pub nesting_root: RefCell<Option<String>>,
    pub node_rank_factor: Cell<i32>,
    pub max_rank: Cell<i32>,
    pub dummy_chains: RefCell<Vec<String>>,
    /// The original keeps this in a `WeakMap` keyed by the input graph.
    pub previous: RefCell<Option<PreviousLayout>>,
}

impl GraphLabel {
    pub fn new(rankdir: RankDir, nodesep: f64, edgesep: f64, ranksep: f64, margin: Point) -> Self {
        Self {
            rankdir,
            nodesep,
            edgesep,
            ranksep: Cell::new(ranksep),
            marginx: margin.x,
            marginy: margin.y,
            rankalign: RankAlign::Center,
            align: None,
            width: Cell::new(0.0),
            height: Cell::new(0.0),
            nesting_root: RefCell::new(None),
            node_rank_factor: Cell::new(1),
            max_rank: Cell::new(0),
            dummy_chains: RefCell::new(Vec::new()),
            previous: RefCell::new(None),
        }
    }
}

pub type LayoutGraph = Graph<'static, Rc<GraphLabel>, Rc<NodeLabel>, Rc<EdgeLabel>>;

pub type NodeMap = OrderedMap<String, NodeLabel>;

/// What a layout leaves for a later dynamic layout: the layout graph and a deep copy of its node
/// labels as they were after `position`.
#[expect(dead_code, reason = "dynamic layout is not part of the port")]
pub struct PreviousLayout {
    pub graph: LayoutGraph,
    pub raw_nodes: NodeMap,
}

fn copy_edge(e: &Edge) -> Rc<Edge> {
    Rc::new(Edge {
        v: e.v.clone(),
        w: e.w.clone(),
        name: e.name.clone(),
    })
}

fn copy_edge_label(label: &EdgeLabel) -> Rc<EdgeLabel> {
    Rc::new(EdgeLabel {
        minlen: label.minlen.clone(),
        weight: label.weight,
        width: label.width.clone(),
        height: label.height.clone(),
        labeloffset: label.labeloffset,
        labelpos: label.labelpos,
        label_rank: label.label_rank.clone(),
        points: label.points.clone(),
        x: label.x.clone(),
        y: label.y.clone(),
        reversed: label.reversed.clone(),
        forward_name: label.forward_name.clone(),
        nesting_edge: label.nesting_edge,
    })
}

fn copy_node_label(label: &NodeLabel) -> NodeLabel {
    let mut self_edges = Vec::new();
    for self_edge in label.self_edges.borrow().iter() {
        self_edges.push(SelfEdge {
            e: copy_edge(&self_edge.e),
            label: copy_edge_label(&self_edge.label),
        });
    }
    NodeLabel {
        width: label.width.clone(),
        height: label.height.clone(),
        rank: label.rank.clone(),
        order: label.order.clone(),
        x: label.x.clone(),
        y: label.y.clone(),
        dummy: label.dummy.clone(),
        border_type: label.border_type.clone(),
        labelpos: label.labelpos.clone(),
        self_edges: RefCell::new(self_edges),
        edge_obj: label.edge_obj.as_deref().map(copy_edge),
        edge_label: label.edge_label.as_deref().map(copy_edge_label),
        border_top: label.border_top.clone(),
        min_rank: label.min_rank,
    }
}

/// `JSON.parse(JSON.stringify(g._nodes))`: every label is copied with all it refers to.
pub fn copy_nodes(g: &LayoutGraph) -> NodeMap {
    let mut copy = OrderedMap::new();
    for v in g.nodes() {
        copy.insert(String::from(v), copy_node_label(g.node(v)));
    }
    copy
}
