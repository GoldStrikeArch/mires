// utils/edges/{positions,bezier-edge,general}.ts of @xyflow/system.
import 'dart:math' show max, sqrt;

import 'geometry.dart';
import 'model.dart';

final class EdgePosition {
  final double sourceX, sourceY, targetX, targetY;
  final Position sourcePosition, targetPosition;
  const EdgePosition(this.sourceX, this.sourceY, this.targetX, this.targetY, this.sourcePosition, this.targetPosition);
}

/// A bezier path with the position of its label.
final class BezierPath {
  final String path;
  final double labelX, labelY, offsetX, offsetY;
  const BezierPath(this.path, this.labelX, this.labelY, this.offsetX, this.offsetY);
}

bool _isSet(double? width) => width != null && width != 0;

bool _isNodeInitialized(InternalNode node) =>
    (node.internals.handleBounds != null || (node.handles?.isNotEmpty ?? false)) &&
    (_isSet(node.measured?.width) || _isSet(node.width));

HandleBounds? _getHandle(List<HandleBounds> bounds, String? handleId) {
  if (handleId == null) return bounds.isEmpty ? null : bounds[0];
  for (final handle in bounds) {
    if (handle.id == handleId) return handle;
  }
  return null;
}

XYPosition _getHandlePosition(InternalNode node, HandleBounds handle) {
  final x = handle.x + node.internals.positionAbsolute.x;
  final y = handle.y + node.internals.positionAbsolute.y;
  final HandleBounds(:width, :height) = handle;
  return switch (handle.position) {
    Position.top => XYPosition(x + width / 2, y),
    Position.right => XYPosition(x + width, y + height / 2),
    Position.bottom => XYPosition(x + width / 2, y + height),
    Position.left => XYPosition(x, y + height / 2),
  };
}

EdgePosition? getEdgePosition(InternalNode sourceNode, InternalNode targetNode, String? sourceHandleId,
    String? targetHandleId, ConnectionMode connectionMode) {
  if (!_isNodeInitialized(sourceNode) || !_isNodeInitialized(targetNode)) return null;
  final sourceBounds = sourceNode.internals.handleBounds, targetBounds = targetNode.internals.handleBounds;
  final sources = sourceBounds?.source ?? <HandleBounds>[], targets = targetBounds?.target ?? <HandleBounds>[];
  final sourceHandle = _getHandle(sources, sourceHandleId);
  final targetHandle = _getHandle(
    connectionMode == ConnectionMode.strict ? targets : targets + (targetBounds?.source ?? <HandleBounds>[]),
    targetHandleId,
  );
  if (sourceHandle == null || targetHandle == null) return null;
  final source = _getHandlePosition(sourceNode, sourceHandle);
  final target = _getHandlePosition(targetNode, targetHandle);
  return EdgePosition(source.x, source.y, target.x, target.y, sourceHandle.position, targetHandle.position);
}

double _calculateControlOffset(double distance, double curvature) =>
    distance >= 0 ? 0.5 * distance : curvature * 25 * sqrt(-distance);

XYPosition _getControlWithCurvature(Position position, double x1, double y1, double x2, double y2, double c) =>
    switch (position) {
      Position.left => XYPosition(x1 - _calculateControlOffset(x1 - x2, c), y1),
      Position.right => XYPosition(x1 + _calculateControlOffset(x2 - x1, c), y1),
      Position.top => XYPosition(x1, y1 - _calculateControlOffset(y1 - y2, c)),
      Position.bottom => XYPosition(x1, y1 + _calculateControlOffset(y2 - y1, c)),
    };

BezierPath getBezierPath(double sourceX, double sourceY, Position sourcePosition, double targetX, double targetY,
    Position targetPosition,
    [double curvature = 0.25]) {
  final source = _getControlWithCurvature(sourcePosition, sourceX, sourceY, targetX, targetY, curvature);
  final target = _getControlWithCurvature(targetPosition, targetX, targetY, sourceX, sourceY, curvature);
  // getBezierEdgeCenter
  final centerX = sourceX * 0.125 + source.x * 0.375 + target.x * 0.375 + targetX * 0.125;
  final centerY = sourceY * 0.125 + source.y * 0.375 + target.y * 0.375 + targetY * 0.125;
  return BezierPath('M$sourceX,$sourceY C${source.x},${source.y} ${target.x},${target.y} $targetX,$targetY', centerX,
      centerY, (centerX - sourceX).abs(), (centerY - sourceY).abs());
}

double getElevatedEdgeZIndex(InternalNode sourceNode, InternalNode targetNode,
    {required bool selected,
    required double zIndex,
    required bool elevateOnSelect,
    required ZIndexMode zIndexMode}) {
  if (zIndexMode == ZIndexMode.manual) return zIndex;
  final edgeZ = elevateOnSelect && selected ? zIndex + 1000 : zIndex;
  final nodeZ = max(
    sourceNode.parentId != null || (elevateOnSelect && (sourceNode.selected ?? false)) ? sourceNode.internals.z : 0.0,
    targetNode.parentId != null || (elevateOnSelect && (targetNode.selected ?? false)) ? targetNode.internals.z : 0.0,
  );
  return edgeZ + nodeZ;
}

bool isEdgeVisible(
    InternalNode sourceNode, InternalNode targetNode, double width, double height, Transform transform) {
  final edgeBox = getBoundsOfBoxes(nodeToBox(sourceNode), nodeToBox(targetNode));
  if (edgeBox.x == edgeBox.x2) edgeBox.x2 += 1;
  if (edgeBox.y == edgeBox.y2) edgeBox.y2 += 1;
  final Transform(:x, :y, :zoom) = transform;
  final viewRect = Rect(-x / zoom, -y / zoom, width / zoom, height / zoom);
  return getOverlappingArea(viewRect, boxToRect(edgeBox)) > 0;
}
