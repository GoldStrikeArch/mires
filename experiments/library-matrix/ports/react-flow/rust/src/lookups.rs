//! `utils/store.ts` of `@xyflow/system`: node adoption (flat graphs) and the connection lookup.

use std::collections::HashSet;
use std::rc::Rc;

use crate::geometry::{clamp_position, node_dimensions, node_position_with_origin};
use crate::model::{
    Connection, ConnectionLookup, Connections, CoordinateExtent, EdgeLookup, FlowEdge, FlowNode,
    HandleBounds, HandleKind, InternalNode, Internals, Measured, NodeHandleBounds, NodeLookup,
    ParentLookup, XyPosition, ZIndexMode,
};
use crate::ordered_map::OrderedMap;
use crate::shared::Shared;

/// The ids of changed elements in the order of the changes.
pub type UpdatedIds = OrderedMap<()>;

const SELECTED_NODE_Z: f64 = 1000.0;

pub const INFINITE_EXTENT: CoordinateExtent = CoordinateExtent {
    min: XyPosition {
        x: f64::NEG_INFINITY,
        y: f64::NEG_INFINITY,
    },
    max: XyPosition {
        x: f64::INFINITY,
        y: f64::INFINITY,
    },
};

pub struct AdoptOptions {
    pub node_origin: Option<XyPosition>,
    pub node_extent: Option<CoordinateExtent>,
    pub elevate_nodes_on_select: Option<bool>,
    pub check_equality: Option<bool>,
    pub z_index_mode: Option<ZIndexMode>,
}

struct MergedOptions {
    node_origin: XyPosition,
    node_extent: CoordinateExtent,
    elevate_nodes_on_select: bool,
    check_equality: bool,
    z_index_mode: ZIndexMode,
}

const DEFAULT_OPTIONS: MergedOptions = MergedOptions {
    node_origin: XyPosition { x: 0.0, y: 0.0 },
    node_extent: INFINITE_EXTENT,
    elevate_nodes_on_select: true,
    check_equality: true,
    z_index_mode: ZIndexMode::Basic,
};

pub struct Adoption {
    pub nodes_initialized: bool,
    pub has_selected_nodes: bool,
    pub updated_nodes: UpdatedIds,
}

fn merge_options(base: &MergedOptions, incoming: &AdoptOptions) -> MergedOptions {
    MergedOptions {
        node_origin: incoming.node_origin.unwrap_or(base.node_origin),
        node_extent: incoming.node_extent.unwrap_or(base.node_extent),
        elevate_nodes_on_select: incoming
            .elevate_nodes_on_select
            .unwrap_or(base.elevate_nodes_on_select),
        check_equality: incoming.check_equality.unwrap_or(base.check_equality),
        z_index_mode: incoming.z_index_mode.unwrap_or(base.z_index_mode),
    }
}

fn parse_handles(
    user_node: &FlowNode,
    internal_node: Option<&Shared<InternalNode>>,
) -> Option<Rc<NodeHandleBounds>> {
    let Some(handles) = &user_node.handles else {
        user_node.measured.as_ref()?;
        return internal_node?.internals.handle_bounds.clone();
    };
    let mut bounds = NodeHandleBounds {
        source: Vec::new(),
        target: Vec::new(),
    };
    for handle in handles.iter() {
        let side = match handle.kind {
            HandleKind::Source => &mut bounds.source,
            HandleKind::Target => &mut bounds.target,
        };
        side.push(HandleBounds {
            id: handle.id.clone(),
            width: handle.width.unwrap_or(1.0),
            height: handle.height.unwrap_or(1.0),
            node_id: user_node.id.clone(),
            x: handle.x,
            y: handle.y,
            position: handle.position,
            kind: handle.kind,
        });
    }
    Some(Rc::new(bounds))
}

fn calculate_z(node: &FlowNode, selected_node_z: f64, mode: ZIndexMode) -> f64 {
    let z_index = node
        .z_index
        .filter(|z_index| z_index.is_finite())
        .unwrap_or(0.0);
    if mode == ZIndexMode::Manual || !node.selected.unwrap_or(false) {
        return z_index;
    }
    z_index + selected_node_z
}

fn update_node(
    node: Shared<InternalNode>,
    node_lookup: &mut NodeLookup,
    updated_nodes: &mut UpdatedIds,
) {
    if !updated_nodes.contains(&node.node.id) {
        updated_nodes.insert(node.node.id.clone(), ());
    }
    node_lookup.insert(node.node.id.clone(), node);
}

pub fn adopt_user_nodes(
    nodes: &[Shared<FlowNode>],
    node_lookup: &mut NodeLookup,
    parent_lookup: &mut ParentLookup,
    options: &AdoptOptions,
) -> Adoption {
    let merged = merge_options(&DEFAULT_OPTIONS, options);
    let previous_lookup = node_lookup.clone();
    let has_sub_flows = nodes.iter().any(|node| node.parent_id.is_some());
    assert!(!has_sub_flows, "sub-flows are not part of this port");
    let selected_node_z =
        if merged.elevate_nodes_on_select && merged.z_index_mode != ZIndexMode::Manual {
            SELECTED_NODE_Z
        } else {
            0.0
        };
    let mut result = Adoption {
        nodes_initialized: !nodes.is_empty(),
        has_selected_nodes: false,
        updated_nodes: OrderedMap::new(),
    };
    node_lookup.clear();
    parent_lookup.clear();
    for user_node in nodes {
        let previous = previous_lookup.get(&user_node.id);
        let kept =
            previous.filter(|node| merged.check_equality && node.internals.user_node.is(user_node));
        let internal_node = if let Some(node) = kept {
            node_lookup.insert(user_node.id.clone(), node.clone());
            node.clone()
        } else {
            let size = node_dimensions(user_node);
            let position = node_position_with_origin(user_node, merged.node_origin);
            let node = Shared::new(InternalNode {
                node: FlowNode {
                    measured: Some(Measured {
                        width: user_node.measured.and_then(|measured| measured.width),
                        height: user_node.measured.and_then(|measured| measured.height),
                    }),
                    ..FlowNode::clone(user_node)
                },
                internals: Internals {
                    position_absolute: clamp_position(position, &merged.node_extent, size),
                    handle_bounds: parse_handles(user_node, previous),
                    z: calculate_z(user_node, selected_node_z, merged.z_index_mode),
                    user_node: user_node.clone(),
                    is_parent: false,
                },
            });
            update_node(node.clone(), node_lookup, &mut result.updated_nodes);
            node
        };
        let measured = internal_node.node.measured;
        let is_measured =
            measured.is_some_and(|measured| measured.width.is_some() && measured.height.is_some());
        if !is_measured && !internal_node.node.hidden.unwrap_or(false) {
            result.nodes_initialized = false;
        }
        result.has_selected_nodes =
            result.has_selected_nodes || user_node.selected.unwrap_or(false);
    }
    for id in previous_lookup.keys() {
        let Some(node) = node_lookup.get(id) else {
            result.updated_nodes.insert(id.clone(), ());
            continue;
        };
        if node.internals.is_parent && !parent_lookup.contains(id) {
            let mut updated = InternalNode::clone(node);
            updated.internals.is_parent = false;
            update_node(Shared::new(updated), node_lookup, &mut result.updated_nodes);
        }
    }
    result
}

/// The connection maps that an update has changed; each was cloned the first time.
type UpdatedKeys = HashSet<String>;

fn connection_map<'a>(
    key: &str,
    lookup: &'a mut ConnectionLookup,
    updated_keys: &mut UpdatedKeys,
) -> &'a mut Connections {
    if !(lookup.contains(key) && updated_keys.contains(key)) {
        let map = lookup.get(key).cloned().unwrap_or_else(OrderedMap::new);
        updated_keys.insert(key.to_owned());
        lookup.insert(key.to_owned(), map);
    }
    lookup.get_mut(key).expect("the map was inserted above")
}

fn handle_keys(
    kind: HandleKind,
    node_id: &str,
    handle_id: Option<&str>,
) -> (String, Option<String>) {
    let kind = kind.as_str();
    let with_handle = handle_id.map(|handle_id| format!("{node_id}-{kind}-{handle_id}"));
    (format!("{node_id}-{kind}"), with_handle)
}

/// One end of an edge and the key of the edge's connection at that end.
struct ConnectionEnd<'a> {
    kind: HandleKind,
    node_id: &'a str,
    handle_id: Option<&'a str>,
    connection_key: String,
}

fn add_connection(
    end: ConnectionEnd<'_>,
    connection: &Rc<Connection>,
    lookup: &mut ConnectionLookup,
    updated_keys: &mut UpdatedKeys,
) {
    let (kind_key, handle_key) = handle_keys(end.kind, end.node_id, end.handle_id);
    connection_map(end.node_id, lookup, updated_keys)
        .insert(end.connection_key.clone(), Rc::clone(connection));
    connection_map(&kind_key, lookup, updated_keys)
        .insert(end.connection_key.clone(), Rc::clone(connection));
    if let Some(handle_key) = handle_key {
        connection_map(&handle_key, lookup, updated_keys)
            .insert(end.connection_key, Rc::clone(connection));
    }
}

fn remove_connection(
    end: ConnectionEnd<'_>,
    lookup: &mut ConnectionLookup,
    updated_keys: &mut UpdatedKeys,
) {
    let (kind_key, handle_key) = handle_keys(end.kind, end.node_id, end.handle_id);
    let mut keys = vec![end.node_id.to_owned(), kind_key];
    keys.extend(handle_key);
    for key in &keys {
        if !lookup.contains(key) {
            continue;
        }
        let map = connection_map(key, lookup, updated_keys);
        map.remove(&end.connection_key);
        if map.len() == 0 {
            lookup.remove(key);
        }
    }
}

fn sync_edge_connections(
    lookup: &mut ConnectionLookup,
    edge: &FlowEdge,
    add: bool,
    updated_keys: &mut UpdatedKeys,
) {
    let FlowEdge { source, target, .. } = edge;
    let source_handle = edge.source_handle.as_deref();
    let target_handle = edge.target_handle.as_deref();
    let source_name = source_handle.unwrap_or("null");
    let target_name = target_handle.unwrap_or("null");
    let connection = Rc::new(Connection {
        edge_id: edge.id.clone(),
        source: source.clone(),
        target: target.clone(),
        source_handle: edge.source_handle.clone(),
        target_handle: edge.target_handle.clone(),
    });
    let source_end = ConnectionEnd {
        kind: HandleKind::Source,
        node_id: source,
        handle_id: source_handle,
        connection_key: format!("{target}-{target_name}--{source}-{source_name}"),
    };
    let target_end = ConnectionEnd {
        kind: HandleKind::Target,
        node_id: target,
        handle_id: target_handle,
        connection_key: format!("{source}-{source_name}--{target}-{target_name}"),
    };
    if add {
        add_connection(source_end, &connection, lookup, updated_keys);
        add_connection(target_end, &connection, lookup, updated_keys);
    } else {
        remove_connection(source_end, lookup, updated_keys);
        remove_connection(target_end, lookup, updated_keys);
    }
}

fn has_same_ends(a: &FlowEdge, b: &FlowEdge) -> bool {
    a.source == b.source
        && a.target == b.target
        && a.source_handle == b.source_handle
        && a.target_handle == b.target_handle
}

/// Returns the ids of the edges that changed.
pub fn update_connection_lookup(
    connection_lookup: &mut ConnectionLookup,
    edge_lookup: &mut EdgeLookup,
    edges: &[Shared<FlowEdge>],
) -> UpdatedIds {
    let previous_lookup = edge_lookup.clone();
    let mut updated_edges = OrderedMap::new();
    let mut updated_keys = HashSet::new();
    let mut connections_to_add = Vec::new();
    edge_lookup.clear();
    for edge in edges {
        let existing = previous_lookup.get(&edge.id);
        if existing.is_some_and(|existing| existing.is(edge)) {
            edge_lookup.insert(edge.id.clone(), edge.clone());
            continue;
        }
        if !existing.is_some_and(|existing| has_same_ends(existing, edge)) {
            if let Some(existing) = existing {
                sync_edge_connections(connection_lookup, existing, false, &mut updated_keys);
            }
            connections_to_add.push(edge);
        }
        edge_lookup.insert(edge.id.clone(), edge.clone());
        updated_edges.insert(edge.id.clone(), ());
    }
    for edge in previous_lookup.values() {
        if !edge_lookup.contains(&edge.id) {
            sync_edge_connections(connection_lookup, edge, false, &mut updated_keys);
            updated_edges.insert(edge.id.clone(), ());
        }
    }
    for edge in connections_to_add {
        sync_edge_connections(connection_lookup, edge, true, &mut updated_keys);
    }
    updated_edges
}
