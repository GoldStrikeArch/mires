//! The records of `@xyflow/system`.

use std::rc::Rc;

use crate::ordered_map::OrderedMap;
use crate::shared::Shared;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Position {
    Left,
    Top,
    Right,
    Bottom,
}

impl Position {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Left => "left",
            Self::Top => "top",
            Self::Right => "right",
            Self::Bottom => "bottom",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum HandleKind {
    Source,
    Target,
}

impl HandleKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Source => "source",
            Self::Target => "target",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ConnectionMode {
    Strict,
    Loose,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ZIndexMode {
    Basic,
    Manual,
}

#[derive(Clone, Copy)]
pub struct XyPosition {
    pub x: f64,
    pub y: f64,
}

#[derive(Clone, Copy)]
pub struct Dimensions {
    pub width: f64,
    pub height: f64,
}

#[derive(Clone, Copy)]
pub struct Measured {
    pub width: Option<f64>,
    pub height: Option<f64>,
}

#[derive(Clone, Copy)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

#[derive(Clone, Copy)]
pub struct BoundingBox {
    pub x: f64,
    pub y: f64,
    pub x2: f64,
    pub y2: f64,
}

#[derive(Clone, Copy)]
pub struct Transform {
    pub x: f64,
    pub y: f64,
    pub zoom: f64,
}

#[derive(Clone, Copy)]
pub struct CoordinateExtent {
    pub min: XyPosition,
    pub max: XyPosition,
}

#[derive(Clone)]
pub struct NodeData {
    pub label: String,
}

/// A handle as the user gives it.
pub struct NodeHandle {
    pub id: Option<String>,
    pub kind: HandleKind,
    pub position: Position,
    pub x: f64,
    pub y: f64,
    pub width: Option<f64>,
    pub height: Option<f64>,
}

pub struct HandleBounds {
    pub id: Option<String>,
    pub width: f64,
    pub height: f64,
    pub node_id: String,
    pub x: f64,
    pub y: f64,
    pub position: Position,
    pub kind: HandleKind,
}

pub struct NodeHandleBounds {
    pub source: Vec<HandleBounds>,
    pub target: Vec<HandleBounds>,
}

#[derive(Clone)]
pub struct FlowNode {
    pub id: String,
    pub position: XyPosition,
    pub data: Rc<NodeData>,
    pub width: Option<f64>,
    pub height: Option<f64>,
    pub handles: Option<Rc<Vec<NodeHandle>>>,
    pub measured: Option<Measured>,
    pub selected: Option<bool>,
    pub dragging: Option<bool>,
    pub draggable: Option<bool>,
    pub selectable: Option<bool>,
    pub connectable: Option<bool>,
    pub focusable: Option<bool>,
    pub hidden: Option<bool>,
    pub parent_id: Option<String>,
    pub z_index: Option<f64>,
}

#[derive(Clone)]
pub struct Internals {
    pub position_absolute: XyPosition,
    pub handle_bounds: Option<Rc<NodeHandleBounds>>,
    pub z: f64,
    pub user_node: Shared<FlowNode>,
    pub is_parent: bool,
}

/// The store's node: all fields of the user's node, its measured size and what the store derives.
#[derive(Clone)]
pub struct InternalNode {
    pub node: FlowNode,
    pub internals: Internals,
}

#[derive(Clone)]
pub struct FlowEdge {
    pub id: String,
    pub source: String,
    pub target: String,
    pub source_handle: Option<String>,
    pub target_handle: Option<String>,
    pub selected: Option<bool>,
    pub selectable: Option<bool>,
    pub focusable: Option<bool>,
    pub z_index: Option<f64>,
    pub interaction_width: Option<f64>,
}

pub struct Connection {
    pub edge_id: String,
    pub source: String,
    pub target: String,
    pub source_handle: Option<String>,
    pub target_handle: Option<String>,
}

pub type NodeList = Rc<Vec<Shared<FlowNode>>>;
pub type EdgeList = Rc<Vec<Shared<FlowEdge>>>;
pub type NodeLookup = OrderedMap<Shared<InternalNode>>;
pub type ParentLookup = OrderedMap<NodeLookup>;
pub type EdgeLookup = OrderedMap<Shared<FlowEdge>>;
pub type Connections = OrderedMap<Rc<Connection>>;
pub type ConnectionLookup = OrderedMap<Connections>;
