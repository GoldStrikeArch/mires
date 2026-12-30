// element/bounds.ts: where an element is, with and without its rotation.

import 'dart:math';

import '../geometry/bounds.dart';
import '../geometry/curve.dart';
import '../geometry/platform.dart';
import '../geometry/point.dart';
import 'element.dart';
import 'rough.dart';
import 'shape.dart';
import 'version_cache.dart';

final _rotatedCache = VersionCache<Bounds>();
final _unrotatedCache = VersionCache<Bounds>();

Bounds boundsOf(Element element) => _rotatedCache.getOrCompute(
  element,
  () => _calculate(element, element.angle),
);

Bounds unrotatedBoundsOf(Element element) => element.angle == 0
    ? boundsOf(element)
    : _unrotatedCache.getOrCompute(element, () => _calculate(element, 0));

Bounds commonBounds(List<Element> elements) => elements.isEmpty
    ? const Bounds(0, 0, 0, 0)
    : elements.fold(
        Bounds.empty,
        (bounds, element) => bounds.union(boundsOf(element)),
      );

/// `getElementAbsoluteCoords`: the box before rotation.
Bounds coordsOf(Element element) {
  final Element(:x, :y, :width, :height) = element;
  return element.hasPoints
      ? Bounds.of(element.points).translate(x, y)
      : Bounds(x, y, x + width, y + height);
}

/// The point that the element rotates around.
Point _pivotOf(Element element, Bounds coords) => element.hasPoints
    ? coords.middle
    : Point(element.x + element.width / 2, element.y + element.height / 2);

RoughOptions roughOptions(Element element) {
  final maxSize = max(element.width, element.height);
  final minSize = min(element.width, element.height);
  final roughness = element.roughness.toDouble();
  // Small elements get less roughness.
  final keeps =
      (minSize >= 20 && maxSize >= 50) ||
      (minSize >= 15 && element.roundness != .sharp && element.kind == .line) ||
      maxSize >= 50;
  return RoughOptions(
    seed: element.seed,
    roughness: keeps ? roughness : min(roughness / (maxSize < 10 ? 3 : 2), 2.5),
    multiStroke: element.strokeStyle == .solid,
    preserveVertices: element.roughness < 2,
    fill:
        element.kind == .line &&
        isLoop(element.points) &&
        element.backgroundColor != 'transparent',
  );
}

/// The bounds of the curves in a path.
Bounds curveBounds(List<PathOp> ops, Point Function(Point) transform) {
  var current = Point.origin;
  var bounds = Bounds.empty;
  for (final op in ops) {
    switch (op) {
      case Move(:final point):
        current = point;
      case LineTo():
        break;
      case CurveTo(:final control1, :final control2, :final end):
        final curve = Curve(
          transform(current),
          transform(control1),
          transform(control2),
          transform(end),
        );
        current = end;
        bounds = bounds.union(curve.bounds);
    }
  }
  return bounds;
}

Bounds _linearBounds(Element element, Point pivot, double angle) {
  final options = roughOptions(element);
  final rough = Rough(options);
  final drawing = element.roundness != .sharp
      ? rough.curve(element.points)
      : options.fill
      ? rough.polygon(element.points)
      : rough.linearPath(element.points);
  final position = element.position;
  return curveBounds(
    pathOps(drawing),
    (point) => (position + point).rotate(pivot, angle),
  );
}

Bounds _calculate(Element element, double angle) {
  final coords = coordsOf(element);
  final Bounds(:minX, :minY, :maxX, :maxY) = coords;
  final pivot = _pivotOf(element, coords);
  Point rotated(double x, double y) => Point(x, y).rotate(pivot, angle);
  switch (element.kind) {
    case .freedraw:
      final relative = pivot - element.position;
      return Bounds.of([
        for (final point in element.points) point.rotate(relative, angle),
      ]).translate(element.x, element.y);
    case .line || .arrow:
      return _linearBounds(element, pivot, angle);
    case .diamond:
      return Bounds.of([
        rotated(pivot.x, minY),
        rotated(pivot.x, maxY),
        rotated(minX, pivot.y),
        rotated(maxX, pivot.y),
      ]);
    case .ellipse:
      final w = (maxX - minX) / 2;
      final h = (maxY - minY) / 2;
      final halfWidth = hypot(w * cos(angle), h * sin(angle));
      final halfHeight = hypot(h * cos(angle), w * sin(angle));
      return Bounds(
        pivot.x - halfWidth,
        pivot.y - halfHeight,
        pivot.x + halfWidth,
        pivot.y + halfHeight,
      );
    case .rectangle || .selection:
      return Bounds.of([
        rotated(minX, minY),
        rotated(minX, maxY),
        rotated(maxX, maxY),
        rotated(maxX, minY),
      ]);
  }
}
