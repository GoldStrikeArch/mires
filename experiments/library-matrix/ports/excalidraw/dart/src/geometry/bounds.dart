import 'dart:math';

import 'point.dart';

/// An axis-aligned box.
final class Bounds {
  static const empty = Bounds(
    double.infinity,
    double.infinity,
    double.negativeInfinity,
    double.negativeInfinity,
  );

  final double minX;
  final double minY;
  final double maxX;
  final double maxY;

  const Bounds(this.minX, this.minY, this.maxX, this.maxY);

  factory Bounds.of(Iterable<Point> points) =>
      points.fold(empty, (bounds, point) => bounds.extend(point));

  double get width => maxX - minX;
  double get height => maxY - minY;
  Point get topLeft => Point(minX, minY);
  Point get bottomRight => Point(maxX, maxY);

  /// The center as the package computes it from bounds.
  Point get center => Point(minX + width / 2, minY + height / 2);

  /// The center of two corners, which rounds differently.
  Point get middle => topLeft.center(bottomRight);

  Bounds extend(Point point) => Bounds(
    min(minX, point.x),
    min(minY, point.y),
    max(maxX, point.x),
    max(maxY, point.y),
  );

  Bounds union(Bounds other) => Bounds(
    min(minX, other.minX),
    min(minY, other.minY),
    max(maxX, other.maxX),
    max(maxY, other.maxY),
  );

  Bounds translate(double x, double y) =>
      Bounds(minX + x, minY + y, maxX + x, maxY + y);

  bool contains(Point point) =>
      point.x <= maxX && point.x >= minX && point.y <= maxY && point.y >= minY;

  bool intersects(Bounds other) =>
      minX < other.maxX &&
      maxX > other.minX &&
      minY < other.maxY &&
      maxY > other.minY;
}
