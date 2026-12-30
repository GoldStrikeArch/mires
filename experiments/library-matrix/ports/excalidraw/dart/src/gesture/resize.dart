// The single-element half of element/resizeElements.ts.

import 'dart:math';

import '../element/element.dart';
import '../element/element_bounds.dart';
import '../element/rough.dart';
import '../element/update.dart';
import '../geometry/bounds.dart';
import '../geometry/point.dart';
import '../scene/scene.dart';
import 'gesture.dart';

enum _Anchor {
  topLeft,
  topRight,
  bottomLeft,
  bottomRight,
  center,
  eastSide,
  westSide,
  northSide,
  southSide,
}

List<Point> _rescale(
  List<Point> points,
  double size, {
  required bool normalize,
  required double Function(Point) get,
  required Point Function(Point, double) set,
}) {
  final coordinates = points.map(get).toList();
  final least = coordinates.fold(double.infinity, min);
  final extent = coordinates.fold(double.negativeInfinity, max) - least;
  final scale = extent == 0 ? 1.0 : size / extent;
  var nextLeast = double.infinity;
  final scaled = [
    for (final point in points)
      () {
        final value = get(point) * scale;
        if (value < nextLeast) nextLeast = value;
        return set(point, value);
      }(),
  ];
  // Lines of two points stay where they are.
  if (!normalize || scaled.length == 2) return scaled;
  final translation = least - nextLeast;
  return [for (final point in scaled) set(point, get(point) + translation)];
}

List<Point> rescaledPoints(
  Element element,
  double width,
  double height, {
  required bool normalize,
}) => _rescale(
  _rescale(
    element.points,
    height,
    normalize: normalize,
    get: (point) => point.y,
    set: (point, y) => Point(point.x, y),
  ),
  width,
  normalize: normalize,
  get: (point) => point.x,
  set: (point, x) => Point(x, point.y),
);

/// The bounds that an element would have with another size, without its
/// rotation.
Bounds _resizedCoords(Element element, double width, double height) {
  final Element(:x, :y) = element;
  if (!element.hasPoints) return Bounds(x, y, x + width, y + height);
  final points = rescaledPoints(element, width, height, normalize: true);
  if (element.kind == .freedraw) return Bounds.of(points).translate(x, y);
  final rough = Rough(roughOptions(element));
  final drawing = element.roundness == .sharp
      ? rough.linearPath(points)
      : rough.curve(points);
  return curveBounds(pathOps(drawing), (point) => point).translate(x, y);
}

_Anchor _anchorOf(Handle handle, Modifiers modifiers) {
  final (:keepRatio, :fromCenter, discreteAngle: _) = modifiers;
  if (fromCenter) return .center;
  return switch (handle) {
    .n => keepRatio ? .southSide : .bottomRight,
    .e => keepRatio ? .westSide : .topLeft,
    .s => keepRatio ? .northSide : .topLeft,
    .w => keepRatio ? .eastSide : .bottomRight,
    .ne => .bottomLeft,
    .nw => .bottomRight,
    .se => .topLeft,
    .sw => .topRight,
  };
}

/// Where the [corner] of a rotated element goes, so that the anchor stays in
/// place.
Point _resizedOrigin(
  _Anchor anchor,
  Point corner,
  Element original,
  double newW,
  double newH,
) {
  final Point(:x, :y) = corner;
  final Element(width: oldW, height: oldH) = original;
  final s = sin(original.angle);
  final c = cos(original.angle);
  return switch (anchor) {
    .topLeft => Point(
      x + (oldW - newW) / 2 + (newW - oldW) / 2 * c + (oldH - newH) / 2 * s,
      y + (oldH - newH) / 2 + (newW - oldW) / 2 * s + (newH - oldH) / 2 * c,
    ),
    .topRight => Point(
      x + (oldW - newW) / 2 * (c + 1) + (oldH - newH) / 2 * s,
      y + (oldH - newH) / 2 + (oldW - newW) / 2 * s + (newH - oldH) / 2 * c,
    ),
    .bottomLeft => Point(
      x + (oldW - newW) / 2 * (1 - c) + (newH - oldH) / 2 * s,
      y + (oldH - newH) / 2 * (c + 1) + (newW - oldW) / 2 * s,
    ),
    .bottomRight => Point(
      x + (oldW - newW) / 2 * (c + 1) + (newH - oldH) / 2 * s,
      y + (oldH - newH) / 2 * (c + 1) + (oldW - newW) / 2 * s,
    ),
    .center => Point(x - (newW - oldW) / 2, y - (newH - oldH) / 2),
    .eastSide => Point(
      x + (oldW - newW) / 2 * (c + 1),
      y + (oldW - newW) / 2 * s + (oldH - newH) / 2,
    ),
    .westSide => Point(
      x + (oldW - newW) / 2 * (1 - c),
      y + (newW - oldW) / 2 * s + (oldH - newH) / 2,
    ),
    .northSide => Point(
      x + (oldW - newW) / 2 + (oldH - newH) / 2 * s,
      y + (newH - oldH) / 2 * (c - 1),
    ),
    .southSide => Point(
      x + (oldW - newW) / 2 + (newH - oldH) / 2 * s,
      y + (oldH - newH) / 2 * (c + 1),
    ),
  };
}

/// The width and the height that put the dragged edge under the pointer.
(double, double) _sizeAtPointer(
  Target target,
  Handle handle,
  Point pointer,
  Modifiers modifiers,
) {
  final (:latest, :original) = target;
  final start = _resizedCoords(original, original.width, original.height);
  final Point(:x, :y) = pointer.rotate(start.middle, -original.angle);
  final current = _resizedCoords(latest, latest.width, latest.height);
  final nextWidth = handle.movesWest
      ? start.maxX - x
      : handle.movesEast
      ? x - start.minX
      : start.width;
  final nextHeight = handle.movesNorth
      ? start.maxY - y
      : handle.movesSouth
      ? y - start.minY
      : start.height;
  var width = latest.width * (nextWidth / current.width);
  var height = latest.height * (nextHeight / current.height);
  if (modifiers.fromCenter) {
    width = 2 * width - original.width;
    height = 2 * height - original.height;
  }
  if (!modifiers.keepRatio) return (width, height);
  final widthRatio = width.abs() / original.width;
  final heightRatio = height.abs() / original.height;
  if (!handle.isCorner) return (width * heightRatio, height * widthRatio);
  final ratio = max(widthRatio, heightRatio);
  return (
    original.width * ratio * width.sign,
    original.height * ratio * height.sign,
  );
}

void resizeOne(
  Scene scene,
  Target target,
  Handle handle,
  Point pointer,
  Modifiers modifiers,
) {
  final original = target.original;
  final (width, height) = _sizeAtPointer(target, handle, pointer, modifiers);
  final position = original.position;
  final corner = original.isLinear ? boundsOf(original).topLeft : position;
  final anchor = _anchorOf(handle, modifiers);
  var origin = _resizedOrigin(anchor, corner, original, width, height);
  var points = original.hasPoints
      ? rescaledPoints(original, width, height, normalize: true)
      : null;
  if (original.isLinear && points != null) {
    // Lines keep their first point at the position.
    final first = points.first;
    origin = origin + (position - corner) + first;
    points = [for (final point in points) point - first];
  }
  final x = width < 0 ? origin.x + width : origin.x;
  final y = height < 0 ? origin.y + height : origin.y;
  if (width != 0 && height != 0 && x.isFinite && y.isFinite) {
    scene.mutate(
      target.latest,
      Update(
        x: x,
        y: y,
        width: width.abs(),
        height: height.abs(),
        points: points,
      ),
    );
  }
}
