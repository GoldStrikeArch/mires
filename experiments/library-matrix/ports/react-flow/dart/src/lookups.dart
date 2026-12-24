// utils/store.ts of @xyflow/system: node adoption (flat graphs) and the connection lookup.
import 'geometry.dart';
import 'model.dart';

const _selectedNodeZ = 1000.0;
const infiniteExtent = CoordinateExtent(
    XYPosition(double.negativeInfinity, double.negativeInfinity), XYPosition(double.infinity, double.infinity));

final class AdoptOptions {
  final XYPosition? nodeOrigin;
  final CoordinateExtent? nodeExtent;
  final bool? elevateNodesOnSelect, checkEquality;
  final ZIndexMode? zIndexMode;
  const AdoptOptions({this.nodeOrigin, this.nodeExtent, this.elevateNodesOnSelect, this.checkEquality, this.zIndexMode});
}

final class _MergedOptions {
  final XYPosition nodeOrigin;
  final CoordinateExtent nodeExtent;
  final bool elevateNodesOnSelect, checkEquality;
  final ZIndexMode zIndexMode;
  const _MergedOptions(
      this.nodeOrigin, this.nodeExtent, this.elevateNodesOnSelect, this.checkEquality, this.zIndexMode);
}

const _defaultOptions = _MergedOptions(XYPosition(0, 0), infiniteExtent, true, true, ZIndexMode.basic);

typedef Adoption = ({bool nodesInitialized, bool hasSelectedNodes, Set<String> updatedNodes});

_MergedOptions _mergeOptions(_MergedOptions base, AdoptOptions incoming) => _MergedOptions(
      incoming.nodeOrigin ?? base.nodeOrigin,
      incoming.nodeExtent ?? base.nodeExtent,
      incoming.elevateNodesOnSelect ?? base.elevateNodesOnSelect,
      incoming.checkEquality ?? base.checkEquality,
      incoming.zIndexMode ?? base.zIndexMode,
    );

XYPosition _getPositionAbsolute(FlowNode node, XYPosition nodeOrigin, CoordinateExtent nodeExtent) =>
    clampPosition(getNodePositionWithOrigin(node, nodeOrigin), nodeExtent, getNodeDimensions(node));

NodeHandleBounds? _parseHandles(FlowNode userNode, InternalNode? internalNode) {
  final handles = userNode.handles;
  if (handles == null) return userNode.measured == null ? null : internalNode?.internals.handleBounds;
  final source = <HandleBounds>[], target = <HandleBounds>[];
  for (final handle in handles) {
    final bounds = HandleBounds(handle.id, handle.width ?? 1, handle.height ?? 1, userNode.id, handle.x, handle.y,
        handle.position, handle.type);
    switch (handle.type) {
      case HandleType.source:
        source.add(bounds);
      case HandleType.target:
        target.add(bounds);
    }
  }
  return NodeHandleBounds(source, target);
}

double _calculateZ(FlowNode node, double selectedNodeZ, ZIndexMode zIndexMode) {
  final value = node.zIndex;
  final zIndex = value != null && value.isFinite ? value : 0.0;
  if (zIndexMode == ZIndexMode.manual) return zIndex;
  return zIndex + (node.selected ?? false ? selectedNodeZ : 0);
}

Adoption adoptUserNodes(
    List<FlowNode> nodes, NodeLookup nodeLookup, ParentLookup parentLookup, AdoptOptions options) {
  final merged = _mergeOptions(_defaultOptions, options);
  final tmpLookup = NodeLookup.of(nodeLookup);
  if (nodes.any((node) => node.parentId != null)) throw UnsupportedError('sub-flows are not part of this port');
  final selectedNodeZ = merged.elevateNodesOnSelect && merged.zIndexMode != ZIndexMode.manual ? _selectedNodeZ : 0.0;
  var nodesInitialized = nodes.isNotEmpty;
  var hasSelectedNodes = false;
  final updatedNodes = <String>{};

  void updateNode(InternalNode node) {
    if (!updatedNodes.contains(node.id)) updatedNodes.add(node.id);
    nodeLookup[node.id] = node;
  }

  nodeLookup.clear();
  parentLookup.clear();
  for (final userNode in nodes) {
    var internalNode = tmpLookup[userNode.id];
    if (merged.checkEquality && internalNode != null && identical(userNode, internalNode.internals.userNode)) {
      nodeLookup[userNode.id] = internalNode;
    } else {
      internalNode = InternalNode(
        userNode,
        measured: Measured(userNode.measured?.width, userNode.measured?.height),
        internals: Internals(
          positionAbsolute: _getPositionAbsolute(userNode, merged.nodeOrigin, merged.nodeExtent),
          handleBounds: _parseHandles(userNode, internalNode),
          z: _calculateZ(userNode, selectedNodeZ, merged.zIndexMode),
          userNode: userNode,
          isParent: false,
        ),
      );
      updateNode(internalNode);
    }
    final measured = internalNode.measured;
    if ((measured?.width == null || measured?.height == null) && !(internalNode.hidden ?? false)) {
      nodesInitialized = false;
    }
    hasSelectedNodes = hasSelectedNodes || (userNode.selected ?? false);
  }
  for (final id in tmpLookup.keys) {
    final node = nodeLookup[id];
    if (node == null) {
      updatedNodes.add(id);
    } else if (node.internals.isParent && !parentLookup.containsKey(id)) {
      final internals = node.internals;
      updateNode(InternalNode(node,
          internals: Internals(
            positionAbsolute: internals.positionAbsolute,
            handleBounds: internals.handleBounds,
            z: internals.z,
            userNode: internals.userNode,
            isParent: false,
          )));
    }
  }
  return (nodesInitialized: nodesInitialized, hasSelectedNodes: hasSelectedNodes, updatedNodes: updatedNodes);
}

/// The connection map of [key], cloned the first time an update touches it.
Map<String, Connection> _connectionMap(String key, ConnectionLookup lookup, Set<String> updatedKeys) {
  final existing = lookup[key];
  if (existing != null && updatedKeys.contains(key)) return existing;
  final map = existing == null ? <String, Connection>{} : Map<String, Connection>.of(existing);
  updatedKeys.add(key);
  lookup[key] = map;
  return map;
}

void _addConnectionToLookup(HandleType type, Connection connection, String connectionKey, ConnectionLookup lookup,
    String nodeId, String? handleId, Set<String> updatedKeys) {
  _connectionMap(nodeId, lookup, updatedKeys)[connectionKey] = connection;
  _connectionMap('$nodeId-${type.name}', lookup, updatedKeys)[connectionKey] = connection;
  if (handleId != null) {
    _connectionMap('$nodeId-${type.name}-$handleId', lookup, updatedKeys)[connectionKey] = connection;
  }
}

void _removeConnectionFromLookup(HandleType type, String connectionKey, ConnectionLookup lookup, String nodeId,
    String? handleId, Set<String> updatedKeys) {
  final keys = [nodeId, '$nodeId-${type.name}', if (handleId != null) '$nodeId-${type.name}-$handleId'];
  for (final key in keys) {
    if (!lookup.containsKey(key)) continue;
    final map = _connectionMap(key, lookup, updatedKeys);
    map.remove(connectionKey);
    if (map.isEmpty) lookup.remove(key);
  }
}

void _syncEdgeConnections(ConnectionLookup lookup, FlowEdge edge, Set<String> updatedKeys, {required bool add}) {
  final FlowEdge(:source, :target, :sourceHandle, :targetHandle) = edge;
  final connection = Connection(edge.id, source, target, sourceHandle, targetHandle);
  final sourceKey = '$source-$sourceHandle--$target-$targetHandle';
  final targetKey = '$target-$targetHandle--$source-$sourceHandle';
  if (add) {
    _addConnectionToLookup(HandleType.source, connection, targetKey, lookup, source, sourceHandle, updatedKeys);
    _addConnectionToLookup(HandleType.target, connection, sourceKey, lookup, target, targetHandle, updatedKeys);
  } else {
    _removeConnectionFromLookup(HandleType.source, targetKey, lookup, source, sourceHandle, updatedKeys);
    _removeConnectionFromLookup(HandleType.target, sourceKey, lookup, target, targetHandle, updatedKeys);
  }
}

/// Returns the ids of the edges that changed.
Set<String> updateConnectionLookup(ConnectionLookup connectionLookup, EdgeLookup edgeLookup, List<FlowEdge> edges) {
  final tmpLookup = EdgeLookup.of(edgeLookup);
  final updatedEdges = <String>{};
  final updatedKeys = <String>{};
  final connectionsToAdd = <FlowEdge>[];
  edgeLookup.clear();
  for (final edge in edges) {
    final existing = tmpLookup[edge.id];
    if (identical(existing, edge)) {
      edgeLookup[edge.id] = edge;
      continue;
    }
    if (existing == null ||
        existing.source != edge.source ||
        existing.target != edge.target ||
        existing.sourceHandle != edge.sourceHandle ||
        existing.targetHandle != edge.targetHandle) {
      if (existing != null) _syncEdgeConnections(connectionLookup, existing, updatedKeys, add: false);
      connectionsToAdd.add(edge);
    }
    edgeLookup[edge.id] = edge;
    updatedEdges.add(edge.id);
  }
  for (final edge in tmpLookup.values) {
    if (!edgeLookup.containsKey(edge.id)) {
      _syncEdgeConnections(connectionLookup, edge, updatedKeys, add: false);
      updatedEdges.add(edge.id);
    }
  }
  for (final edge in connectionsToAdd) {
    _syncEdgeConnections(connectionLookup, edge, updatedKeys, add: true);
  }
  return updatedEdges;
}
