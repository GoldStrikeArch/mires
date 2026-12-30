// An element as line segments and curves, for hit tests: element/utils.ts and
// the collision part of element/shape.ts.

import 'dart:math';

import '../geometry/bounds.dart';
import '../geometry/curve.dart';
import '../geometry/point.dart';
import '../geometry/segment.dart';
import 'element.dart';
import 'rough.dart';
import 'version_cache.dart';

const _proportionalRadius = 0.25;
const _adaptiveRadius = 32.0;

/// Boxes are in their unrotated position, and elements with points in their
/// rotated one.
final class Shape {
  static final _cache = VersionCache<Shape>();

  final List<Segment> lines;
  final List<Curve> curves;

  const Shape(this.lines, this.curves);

  /// The outline of an element, computed once for each version. An ellipse has
  /// none.
  factory Shape.of(Element element) => _cache.getOrCompute(
    element,
    () => switch (element.kind) {
      .line || .arrow || .freedraw => _pathShape(element),
      .diamond => _diamondShape(element),
      .rectangle || .selection => _rectangleShape(element),
      .ellipse => const Shape([], []),
    },
  );

  /// The sides that join four corner curves, which are in order around the
  /// shape.
  Shape.withSides(Curve a, Curve b, Curve c, Curve d)
    : this(
        [
          Segment(a.end, b.start),
          Segment(b.end, c.start),
          Segment(c.end, d.start),
          Segment(d.end, a.start),
        ],
        [a, b, c, d],
      );
}

/// Are the first and the last point close enough to close the path?
bool isLoop(List<Point> points) =>
    points.length >= 3 && points.first.distance(points.last) <= 8;

double _distanceSquared(Point a, Point b) =>
    (pow(a.x - b.x, 2) + pow(a.y - b.y, 2)).toDouble();

double _distanceToSegmentSquared(Point p, Point v, Point w) {
  final length = _distanceSquared(v, w);
  if (length == 0) return _distanceSquared(p, v);
  final t = ((p.x - v.x) * (w.x - v.x) + (p.y - v.y) * (w.y - v.y)) / length;
  return _distanceSquared(p, v + (w - v) * max(0.0, min(1.0, t)));
}

/// Ramer–Douglas–Peucker, from points-on-curve.
List<Point> _simplify(List<Point> points, double epsilon) {
  final kept = [points.first];
  void go(int start, int end) {
    final first = points[start];
    final last = points[end - 1];
    var most = 0.0;
    var farthest = 1;
    for (var i = start + 1; i < end - 1; i++) {
      final distance = _distanceToSegmentSquared(points[i], first, last);
      if (distance > most) {
        most = distance;
        farthest = i;
      }
    }
    if (sqrt(most) > epsilon) {
      go(start, farthest + 1);
      go(farthest, end);
    } else {
      kept.add(last);
    }
  }

  go(0, points.length);
  return kept;
}

double _cornerRadius(double size, Element element) =>
    switch (element.roundness) {
      .sharp => 0,
      .adaptive when size > _adaptiveRadius / _proportionalRadius =>
        _adaptiveRadius,
      .adaptive || .proportional => size * _proportionalRadius,
    };

/// The path of an element with points, rotated but still relative to its
/// position.
List<PathOp> _collisionOps(Element element) {
  final points = element.points;
  final position = element.position;
  final center = Bounds.of([for (final point in points) position + point])
      .center;
  Point rotated(Point point) =>
      (position + point).rotate(center, element.angle) - position;
  List<PathOp> curve(List<Point> through) {
    final options = RoughOptions(
      seed: element.seed,
      roughness: 0,
      multiStroke: false,
      preserveVertices: true,
      fill: false,
    );
    return [
      for (final op in pathOps(
        Rough(options).curve(through),
      ).take(points.length))
        op.map(rotated),
    ];
  }

  if (element.kind == .freedraw) return curve(_simplify(points, 0.75));
  if (element.roundness != .sharp) return curve(points);
  return [
    for (final (i, point) in points.indexed)
      i == 0 ? Move(rotated(point)) : LineTo(rotated(point)),
  ];
}

Shape _pathShape(Element element) {
  final position = element.position;
  final lines = <Segment>[];
  final curves = <Curve>[];
  var previous = Point.origin;
  for (final op in _collisionOps(element)) {
    switch (op) {
      case Move(:final point):
        previous = point;
      case LineTo(:final point):
        lines.add(Segment(position + previous, position + point));
        previous = point;
      case CurveTo(:final control1, :final control2, :final end):
        curves.add(
          Curve(
            position + previous,
            position + control1,
            position + control2,
            position + end,
          ),
        );
        previous = end;
    }
  }
  return Shape(lines, curves);
}

Shape _rectangleShape(Element element) {
  final rounded = _cornerRadius(min(element.width, element.height), element);
  final radius = rounded == 0 ? 0.01 : rounded;
  final Point(x: left, y: top) = element.position;
  final right = left + element.width;
  final bottom = top + element.height;

  // From one end of a corner two thirds of the way to its vertex.
  Curve corner(Point start, Point vertex, Point end) {
    Point towards(Point point) => Point(
      point.x + 2.0 / 3 * (vertex.x - point.x),
      point.y + 2.0 / 3 * (vertex.y - point.y),
    );
    return Curve(start, towards(start), towards(end), end);
  }

  return Shape.withSides(
    corner(
      Point(left, top + radius),
      Point(left, top),
      Point(left + radius, top),
    ),
    corner(
      Point(right - radius, top),
      Point(right, top),
      Point(right, top + radius),
    ),
    corner(
      Point(right, bottom - radius),
      Point(right, bottom),
      Point(right - radius, bottom),
    ),
    corner(
      Point(left + radius, bottom),
      Point(left, bottom),
      Point(left, bottom - radius),
    ),
  );
}

Shape _diamondShape(Element element) {
  final Element(:x, :y, :width, :height) = element;
  // One more, because roughjs could not draw a 0.
  final topX = (width / 2).floorToDouble() + 1;
  final rightY = (height / 2).floorToDouble() + 1;
  double radius(double side) => element.roundness == .sharp
      ? side * 0.01
      : _cornerRadius(side.abs(), element);
  final vertical = radius(topX);
  final horizontal = radius(rightY);
  Curve corner(Point vertex, Point from, Point to) =>
      Curve(vertex + from, vertex, vertex, vertex + to);
  return Shape.withSides(
    corner(
      Point(x + width, y + rightY),
      Point(-vertical, -horizontal),
      Point(-vertical, horizontal),
    ),
    corner(
      Point(x + topX, y + height),
      Point(vertical, -horizontal),
      Point(-vertical, -horizontal),
    ),
    corner(
      Point(x + 0, y + rightY),
      Point(vertical, horizontal),
      Point(vertical, -horizontal),
    ),
    corner(
      Point(x + topX, y + 0),
      Point(-vertical, horizontal),
      Point(vertical, horizontal),
    ),
  );
}
