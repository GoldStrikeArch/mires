import 'dart:math';

import 'bounds.dart';
import 'point.dart';

const _precision = 10e-5;

final class Segment {
  final Point start;
  final Point end;

  const Segment(this.start, this.end);

  Bounds get bounds => Bounds(
    min(start.x, end.x),
    min(start.y, end.y),
    max(start.x, end.x),
    max(start.y, end.y),
  );

  double distance(Point point) {
    final direction = end - start;
    final lengthSquared = direction.magnitudeSquared;
    final along = lengthSquared == 0
        ? -1
        : (point - start).dot(direction) / lengthSquared;
    final nearest = switch (along) {
      < 0 => start,
      > 1 => end,
      _ => start + direction * along.toDouble(),
    };
    return sqrt((point - nearest).magnitudeSquared);
  }

  Point? intersection(Segment other) {
    final point = _lineIntersection(other);
    return point != null && other._passes(point) && _passes(point)
        ? point
        : null;
  }

  bool _passes(Point point) => distance(point) < _precision;

  /// Where the infinite lines through two segments meet.
  Point? _lineIntersection(Segment other) {
    final a1 = end.y - start.y;
    final b1 = start.x - end.x;
    final a2 = other.end.y - other.start.y;
    final b2 = other.start.x - other.end.x;
    final d = a1 * b2 - a2 * b1;
    if (d == 0) return null;
    final c1 = a1 * start.x + b1 * start.y;
    final c2 = a2 * other.start.x + b2 * other.start.y;
    return Point((c1 * b2 - c2 * b1) / d, (a1 * c2 - a2 * c1) / d);
  }
}
