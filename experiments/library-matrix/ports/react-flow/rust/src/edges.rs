//! `utils/edges/{positions,bezier-edge,general}.ts` of `@xyflow/system`.

use crate::geometry::{bounds_of_boxes, box_to_rect, node_to_box, rects_overlapping_area};
use crate::model::{
    ConnectionMode, HandleBounds, InternalNode, Position, Rect, Transform, XyPosition, ZIndexMode,
};

#[derive(Clone, Copy, PartialEq)]
pub struct EdgePosition {
    pub source_x: f64,
    pub source_y: f64,
    pub target_x: f64,
    pub target_y: f64,
    pub source_position: Position,
    pub target_position: Position,
}

/// A bezier path with the position of its label.
pub struct BezierPath {
    pub path: String,
    pub label: XyPosition,
    pub offset: XyPosition,
}

fn is_set(width: Option<f64>) -> bool {
    width.is_some_and(|width| width != 0.0)
}

fn is_node_initialized(node: &InternalNode) -> bool {
    let has_handles = node
        .node
        .handles
        .as_ref()
        .is_some_and(|handles| !handles.is_empty());
    (node.internals.handle_bounds.is_some() || has_handles)
        && (is_set(node.node.measured.and_then(|measured| measured.width))
            || is_set(node.node.width))
}

fn find_handle<'a>(
    mut bounds: impl Iterator<Item = &'a HandleBounds>,
    handle_id: Option<&str>,
) -> Option<&'a HandleBounds> {
    match handle_id {
        None => bounds.next(),
        Some(_) => bounds.find(|handle| handle.id.as_deref() == handle_id),
    }
}

fn handle_position(node: &InternalNode, handle: &HandleBounds) -> XyPosition {
    let x = handle.x + node.internals.position_absolute.x;
    let y = handle.y + node.internals.position_absolute.y;
    let HandleBounds { width, height, .. } = *handle;
    match handle.position {
        Position::Top => XyPosition {
            x: x + width / 2.0,
            y,
        },
        Position::Right => XyPosition {
            x: x + width,
            y: y + height / 2.0,
        },
        Position::Bottom => XyPosition {
            x: x + width / 2.0,
            y: y + height,
        },
        Position::Left => XyPosition {
            x,
            y: y + height / 2.0,
        },
    }
}

pub fn edge_position(
    source_node: &InternalNode,
    target_node: &InternalNode,
    source_handle_id: Option<&str>,
    target_handle_id: Option<&str>,
    mode: ConnectionMode,
) -> Option<EdgePosition> {
    if !is_node_initialized(source_node) || !is_node_initialized(target_node) {
        return None;
    }
    let source_bounds = source_node.internals.handle_bounds.as_ref()?;
    let target_bounds = target_node.internals.handle_bounds.as_ref()?;
    let source_handle = find_handle(source_bounds.source.iter(), source_handle_id)?;
    let targets = target_bounds.target.iter();
    let target_handle = match mode {
        ConnectionMode::Strict => find_handle(targets, target_handle_id),
        ConnectionMode::Loose => {
            find_handle(targets.chain(target_bounds.source.iter()), target_handle_id)
        }
    }?;
    let source = handle_position(source_node, source_handle);
    let target = handle_position(target_node, target_handle);
    Some(EdgePosition {
        source_x: source.x,
        source_y: source.y,
        target_x: target.x,
        target_y: target.y,
        source_position: source_handle.position,
        target_position: target_handle.position,
    })
}

fn control_offset(distance: f64, curvature: f64) -> f64 {
    if distance >= 0.0 {
        0.5 * distance
    } else {
        curvature * 25.0 * (-distance).sqrt()
    }
}

fn control_with_curvature(
    position: Position,
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    curvature: f64,
) -> XyPosition {
    match position {
        Position::Left => XyPosition {
            x: x1 - control_offset(x1 - x2, curvature),
            y: y1,
        },
        Position::Right => XyPosition {
            x: x1 + control_offset(x2 - x1, curvature),
            y: y1,
        },
        Position::Top => XyPosition {
            x: x1,
            y: y1 - control_offset(y1 - y2, curvature),
        },
        Position::Bottom => XyPosition {
            x: x1,
            y: y1 + control_offset(y2 - y1, curvature),
        },
    }
}

pub fn bezier_path(edge: &EdgePosition, curvature: f64) -> BezierPath {
    let &EdgePosition {
        source_x,
        source_y,
        target_x,
        target_y,
        source_position,
        target_position,
    } = edge;
    let source = control_with_curvature(
        source_position,
        source_x,
        source_y,
        target_x,
        target_y,
        curvature,
    );
    let target = control_with_curvature(
        target_position,
        target_x,
        target_y,
        source_x,
        source_y,
        curvature,
    );
    // getBezierEdgeCenter
    let center_x = source_x * 0.125 + source.x * 0.375 + target.x * 0.375 + target_x * 0.125;
    let center_y = source_y * 0.125 + source.y * 0.375 + target.y * 0.375 + target_y * 0.125;
    BezierPath {
        path: format!(
            "M{source_x},{source_y} C{},{} {},{} {target_x},{target_y}",
            source.x, source.y, target.x, target.y
        ),
        label: XyPosition {
            x: center_x,
            y: center_y,
        },
        offset: XyPosition {
            x: (center_x - source_x).abs(),
            y: (center_y - source_y).abs(),
        },
    }
}

fn elevated_node_z(node: &InternalNode, elevate_on_select: bool) -> f64 {
    if node.node.parent_id.is_some() || (elevate_on_select && node.node.selected.unwrap_or(false)) {
        node.internals.z
    } else {
        0.0
    }
}

pub fn elevated_edge_z_index(
    source_node: &InternalNode,
    target_node: &InternalNode,
    selected: bool,
    z_index: f64,
    elevate_on_select: bool,
    mode: ZIndexMode,
) -> f64 {
    if mode == ZIndexMode::Manual {
        return z_index;
    }
    let edge_z = if elevate_on_select && selected {
        z_index + 1000.0
    } else {
        z_index
    };
    edge_z
        + elevated_node_z(source_node, elevate_on_select)
            .max(elevated_node_z(target_node, elevate_on_select))
}

pub fn is_edge_visible(
    source_node: &InternalNode,
    target_node: &InternalNode,
    width: f64,
    height: f64,
    transform: Transform,
) -> bool {
    let mut edge_box = bounds_of_boxes(&node_to_box(source_node), &node_to_box(target_node));
    if edge_box.x == edge_box.x2 {
        edge_box.x2 += 1.0;
    }
    if edge_box.y == edge_box.y2 {
        edge_box.y2 += 1.0;
    }
    let Transform { x, y, zoom } = transform;
    let view = Rect {
        x: -x / zoom,
        y: -y / zoom,
        width: width / zoom,
        height: height / zoom,
    };
    rects_overlapping_area(&view, &box_to_rect(&edge_box)) > 0.0
}
