// The records of @xyflow/system. Absent optional fields are null.

enum Position { left, top, right, bottom }

enum HandleType { source, target }

enum ConnectionMode { strict, loose }

enum ZIndexMode { basic, auto, manual }

final class XYPosition {
  final double x, y;
  const XYPosition(this.x, this.y);
}

final class Dimensions {
  final double width, height;
  const Dimensions(this.width, this.height);
}

final class Measured {
  final double? width, height;
  const Measured(this.width, this.height);
}

final class Rect {
  final double x, y, width, height;
  const Rect(this.x, this.y, this.width, this.height);
}

final class Box {
  final double x, y;
  double x2, y2;
  Box(this.x, this.y, this.x2, this.y2);
}

final class Transform {
  final double x, y, zoom;
  const Transform(this.x, this.y, this.zoom);
}

final class CoordinateExtent {
  final XYPosition min, max;
  const CoordinateExtent(this.min, this.max);
}

final class NodeData {
  final String label;
  const NodeData(this.label);
}

/// A handle as the user gives it.
final class NodeHandle {
  final String? id;
  final HandleType type;
  final Position position;
  final double x, y;
  final double? width, height;
  const NodeHandle({this.id, required this.type, required this.position, required this.x, required this.y, this.width, this.height});
}

final class HandleBounds {
  final String? id;
  final double width, height;
  final String nodeId;
  final double x, y;
  final Position position;
  final HandleType type;
  const HandleBounds(this.id, this.width, this.height, this.nodeId, this.x, this.y, this.position, this.type);
}

final class NodeHandleBounds {
  final List<HandleBounds> source, target;
  const NodeHandleBounds(this.source, this.target);
}

/// What nodes and edges have in common. Fields that a change can set are mutable; only `applyTo`
/// sets them, on a copy.
abstract base class FlowElement {
  final String id;
  bool? selected;
  FlowElement(this.id, this.selected);
}

base class FlowNode extends FlowElement {
  XYPosition position;
  NodeData data;
  final double? width, height;
  final List<NodeHandle>? handles;
  final Measured? measured;
  bool? dragging;
  final bool? draggable, selectable, connectable, focusable, hidden;
  final String? parentId;
  final double? zIndex;

  FlowNode({
    required String id,
    required this.position,
    required this.data,
    this.width,
    this.height,
    this.handles,
    this.measured,
    bool? selected,
    this.dragging,
    this.draggable,
    this.selectable,
    this.connectable,
    this.focusable,
    this.hidden,
    this.parentId,
    this.zIndex,
  }) : super(id, selected);

  FlowNode.copy(FlowNode node, {Measured? measured})
      : position = node.position,
        data = node.data,
        width = node.width,
        height = node.height,
        handles = node.handles,
        measured = measured ?? node.measured,
        dragging = node.dragging,
        draggable = node.draggable,
        selectable = node.selectable,
        connectable = node.connectable,
        focusable = node.focusable,
        hidden = node.hidden,
        parentId = node.parentId,
        zIndex = node.zIndex,
        super(node.id, node.selected);
}

final class Internals {
  final XYPosition positionAbsolute;
  final NodeHandleBounds? handleBounds;
  final double z;
  final FlowNode userNode;
  final bool isParent;
  const Internals({
    required this.positionAbsolute,
    required this.handleBounds,
    required this.z,
    required this.userNode,
    required this.isParent,
  });
}

/// The store's node: all fields of the user's node, its measured size and what the store derives.
final class InternalNode extends FlowNode {
  final Internals internals;
  InternalNode(super.node, {super.measured, required this.internals}) : super.copy();
}

final class FlowEdge extends FlowElement {
  final String source, target;
  final String? sourceHandle, targetHandle;
  final bool? selectable, focusable;
  final double? zIndex, interactionWidth;

  FlowEdge({
    required String id,
    required this.source,
    required this.target,
    this.sourceHandle,
    this.targetHandle,
    bool? selected,
    this.selectable,
    this.focusable,
    this.zIndex,
    this.interactionWidth,
  }) : super(id, selected);

  FlowEdge.copy(FlowEdge edge)
      : source = edge.source,
        target = edge.target,
        sourceHandle = edge.sourceHandle,
        targetHandle = edge.targetHandle,
        selectable = edge.selectable,
        focusable = edge.focusable,
        zIndex = edge.zIndex,
        interactionWidth = edge.interactionWidth,
        super(edge.id, edge.selected);
}

final class Connection {
  final String edgeId, source, target;
  final String? sourceHandle, targetHandle;
  const Connection(this.edgeId, this.source, this.target, this.sourceHandle, this.targetHandle);
}

// Dart's map literals keep insertion order.
typedef NodeLookup = Map<String, InternalNode>;
typedef ParentLookup = Map<String, Map<String, InternalNode>>;
typedef EdgeLookup = Map<String, FlowEdge>;
typedef ConnectionLookup = Map<String, Map<String, Connection>>;
