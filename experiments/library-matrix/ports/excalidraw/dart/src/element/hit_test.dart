// element/collision.ts and element/distance.ts: is a point on or in an element?

import 'dart:math';

import '../geometry/bounds.dart';
import '../geometry/oval.dart';
import '../geometry/point.dart';
import '../geometry/segment.dart';
import 'element.dart';
import 'element_bounds.dart';
import 'shape.dart';

bool isHit(Element element, Point point, double threshold) {
  // The box rules out almost every element before the exact test.
  final box = unrotatedBoundsOf(element);
  final margin = Bounds(
    box.minX - threshold,
    box.minY - threshold,
    box.maxX + threshold,
    box.maxY + threshold,
  );
  return margin.contains(point.rotate(box.center, -element.angle)) &&
      ((_testsInside(element) && _isInside(element, point)) ||
          _distance(element, point) <= threshold);
}

/// Is the element filled, so that a hit inside counts?
bool _testsInside(Element element) =>
    element.kind != .arrow &&
    !element.isTransparent &&
    (!element.hasPoints || isLoop(element.points));

/// Counts how often a ray from the point crosses the outline: an odd number
/// means inside.
bool _isInside(Element element, Point point) {
  if (element.hasPoints && !isLoop(element.points)) return false;
  final bounds = boundsOf(element);
  if (!bounds.contains(point)) return false;
  final center = bounds.middle;
  final fromCenter = point - center;
  final direction = fromCenter.magnitudeSquared < 0.1 * 0.1
      ? const Point(0, 1)
      : fromCenter;
  final away =
      direction.normalize() * (max(element.width, element.height) * 2) + center;
  final hits = _intersections(element, Segment(point, away));
  final distinct = hits.indexed.where(
    (entry) => hits.indexWhere(entry.$2.isNear) == entry.$1,
  );
  return distinct.length.isOdd;
}

Oval _ovalOf(Element element) =>
    Oval(boundsOf(element).center, element.width / 2, element.height / 2);

/// From the point to the outline. A box stays unrotated and the point turns the
/// other way.
double _distance(Element element, Point point) {
  if (element.hasPoints) return _shapeDistance(Shape.of(element), point);
  final unrotated = point.rotate(boundsOf(element).center, -element.angle);
  return element.kind == .ellipse
      ? _ovalOf(element).distance(unrotated)
      : _shapeDistance(Shape.of(element), unrotated);
}

double _shapeDistance(Shape shape, Point point) => [
  for (final line in shape.lines) line.distance(point),
  for (final curve in shape.curves) curve.distance(point),
].fold(double.infinity, min);

List<Point> _intersections(Element element, Segment segment) {
  final bounds = boundsOf(element);
  if (!segment.bounds.intersects(bounds)) return const [];
  if (element.hasPoints) {
    return _shapeIntersections(Shape.of(element), segment);
  }
  final center = bounds.center;
  final angle = element.angle;
  final unrotated = Segment(
    segment.start.rotate(center, -angle),
    segment.end.rotate(center, -angle),
  );
  final hits = element.kind == .ellipse
      ? _ovalOf(element).intersections(unrotated)
      : _shapeIntersections(Shape.of(element), unrotated);
  return [for (final hit in hits) hit.rotate(center, angle)];
}

List<Point> _shapeIntersections(Shape shape, Segment segment) {
  final bounds = segment.bounds;
  return [
    for (final line in shape.lines) ?line.intersection(segment),
    for (final curve in shape.curves)
      // The bounds are the cheap check.
      if (curve.bounds.intersects(bounds)) ?curve.intersection(segment),
  ];
}
