//! `utils/general.ts` and `utils/graph.ts` of `@xyflow/system`.

use crate::model::{
    BoundingBox, CoordinateExtent, Dimensions, FlowNode, InternalNode, NodeLookup, Rect, Transform,
    XyPosition,
};
use crate::shared::Shared;

fn clamp(value: f64, low: f64, high: f64) -> f64 {
    value.max(low).min(high)
}

pub fn clamp_position(
    position: XyPosition,
    extent: &CoordinateExtent,
    size: Dimensions,
) -> XyPosition {
    XyPosition {
        x: clamp(position.x, extent.min.x, extent.max.x - size.width),
        y: clamp(position.y, extent.min.y, extent.max.y - size.height),
    }
}

pub fn node_width(node: &FlowNode) -> Option<f64> {
    node.measured
        .and_then(|measured| measured.width)
        .or(node.width)
}

pub fn node_height(node: &FlowNode) -> Option<f64> {
    node.measured
        .and_then(|measured| measured.height)
        .or(node.height)
}

pub fn node_dimensions(node: &FlowNode) -> Dimensions {
    Dimensions {
        width: node_width(node).unwrap_or(0.0),
        height: node_height(node).unwrap_or(0.0),
    }
}

pub fn node_has_dimensions(node: &FlowNode) -> bool {
    node_width(node).is_some() && node_height(node).is_some()
}

pub fn node_position_with_origin(node: &FlowNode, origin: XyPosition) -> XyPosition {
    let size = node_dimensions(node);
    let offset_x = size.width * origin.x;
    let offset_y = size.height * origin.y;
    XyPosition {
        x: node.position.x - offset_x,
        y: node.position.y - offset_y,
    }
}

pub fn node_to_box(node: &InternalNode) -> BoundingBox {
    let XyPosition { x, y } = node.internals.position_absolute;
    BoundingBox {
        x,
        y,
        x2: x + node_width(&node.node).unwrap_or(0.0),
        y2: y + node_height(&node.node).unwrap_or(0.0),
    }
}

pub fn bounds_of_boxes(a: &BoundingBox, b: &BoundingBox) -> BoundingBox {
    BoundingBox {
        x: a.x.min(b.x),
        y: a.y.min(b.y),
        x2: a.x2.max(b.x2),
        y2: a.y2.max(b.y2),
    }
}

pub fn box_to_rect(bounds: &BoundingBox) -> Rect {
    Rect {
        x: bounds.x,
        y: bounds.y,
        width: bounds.x2 - bounds.x,
        height: bounds.y2 - bounds.y,
    }
}

pub fn rects_overlapping_area(a: &Rect, b: &Rect) -> f64 {
    let x_overlap = ((a.x + a.width).min(b.x + b.width) - a.x.max(b.x)).max(0.0);
    let y_overlap = ((a.y + a.height).min(b.y + b.height) - a.y.max(b.y)).max(0.0);
    (x_overlap * y_overlap).ceil()
}

pub fn nodes_inside(
    nodes: &NodeLookup,
    rect: &Rect,
    transform: Transform,
    partially: bool,
) -> Vec<Shared<InternalNode>> {
    let pane = Rect {
        x: (rect.x - transform.x) / transform.zoom,
        y: (rect.y - transform.y) / transform.zoom,
        width: rect.width / transform.zoom,
        height: rect.height / transform.zoom,
    };
    let is_inside = |node: &InternalNode| {
        if node.node.hidden.unwrap_or(false) {
            return false;
        }
        let XyPosition { x, y } = node.internals.position_absolute;
        let width = node_width(&node.node).unwrap_or(0.0);
        let height = node_height(&node.node).unwrap_or(0.0);
        let overlapping_area = rects_overlapping_area(
            &pane,
            &Rect {
                x,
                y,
                width,
                height,
            },
        );
        let area = width * height;
        let partially_visible = partially && overlapping_area > 0.0;
        let force_initial_render = node.internals.handle_bounds.is_none();
        let is_visible = force_initial_render || partially_visible || overlapping_area >= area;
        is_visible || node.node.dragging.unwrap_or(false)
    };
    let mut visible = Vec::new();
    for node in nodes.values() {
        if is_inside(node) {
            visible.push(node.clone());
        }
    }
    visible
}
