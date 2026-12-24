// utils/general.ts and utils/graph.ts of @xyflow/system.
import 'dart:math' show max, min;

import 'model.dart';

double clamp(double value, double low, double high) => min(max(value, low), high);

XYPosition clampPosition(XYPosition position, CoordinateExtent extent, Dimensions dimensions) => XYPosition(
      clamp(position.x, extent.min.x, extent.max.x - dimensions.width),
      clamp(position.y, extent.min.y, extent.max.y - dimensions.height),
    );

double? nodeWidth(FlowNode node) => node.measured?.width ?? node.width;

double? nodeHeight(FlowNode node) => node.measured?.height ?? node.height;

Dimensions getNodeDimensions(FlowNode node) => Dimensions(nodeWidth(node) ?? 0, nodeHeight(node) ?? 0);

bool nodeHasDimensions(FlowNode node) => nodeWidth(node) != null && nodeHeight(node) != null;

XYPosition getNodePositionWithOrigin(FlowNode node, XYPosition nodeOrigin) {
  final dimensions = getNodeDimensions(node);
  final offsetX = dimensions.width * nodeOrigin.x;
  final offsetY = dimensions.height * nodeOrigin.y;
  return XYPosition(node.position.x - offsetX, node.position.y - offsetY);
}

Box nodeToBox(InternalNode node) {
  final position = node.internals.positionAbsolute;
  return Box(position.x, position.y, position.x + (nodeWidth(node) ?? 0), position.y + (nodeHeight(node) ?? 0));
}

Box getBoundsOfBoxes(Box a, Box b) => Box(min(a.x, b.x), min(a.y, b.y), max(a.x2, b.x2), max(a.y2, b.y2));

Rect boxToRect(Box box) => Rect(box.x, box.y, box.x2 - box.x, box.y2 - box.y);

double getRectsOverlappingArea(
    double aX, double aY, double aWidth, double aHeight, double bX, double bY, double bWidth, double bHeight) {
  final xOverlap = max(0.0, min(aX + aWidth, bX + bWidth) - max(aX, bX));
  final yOverlap = max(0.0, min(aY + aHeight, bY + bHeight) - max(aY, bY));
  return (xOverlap * yOverlap).ceilToDouble();
}

double getOverlappingArea(Rect a, Rect b) =>
    getRectsOverlappingArea(a.x, a.y, a.width, a.height, b.x, b.y, b.width, b.height);

List<InternalNode> getNodesInside(NodeLookup nodes, Rect rect, Transform transform, {bool partially = false}) {
  final paneX = (rect.x - transform.x) / transform.zoom;
  final paneY = (rect.y - transform.y) / transform.zoom;
  final paneWidth = rect.width / transform.zoom;
  final paneHeight = rect.height / transform.zoom;
  final visibleNodes = <InternalNode>[];
  for (final node in nodes.values) {
    if (node.hidden ?? false) continue;
    final width = nodeWidth(node) ?? 0;
    final height = nodeHeight(node) ?? 0;
    final position = node.internals.positionAbsolute;
    final overlappingArea =
        getRectsOverlappingArea(paneX, paneY, paneWidth, paneHeight, position.x, position.y, width, height);
    final area = width * height;
    final partiallyVisible = partially && overlappingArea > 0;
    final forceInitialRender = node.internals.handleBounds == null;
    final isVisible = forceInitialRender || partiallyVisible || overlappingArea >= area;
    if (isVisible || (node.dragging ?? false)) visibleNodes.add(node);
  }
  return visibleNodes;
}
