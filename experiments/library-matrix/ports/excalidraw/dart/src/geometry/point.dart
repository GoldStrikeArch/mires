import 'dart:math';

import 'platform.dart';

const _precision = 10e-5;

/// A point, or a vector between two points.
final class Point {
  static const origin = Point(0, 0);

  final double x;
  final double y;

  const Point(this.x, this.y);

  double get magnitudeSquared => dot(this);

  @override
  int get hashCode => Object.hash(x, y);

  @override
  bool operator ==(Object other) =>
      other is Point && x == other.x && y == other.y;

  Point operator +(Point other) => Point(x + other.x, y + other.y);
  Point operator -(Point other) => Point(x - other.x, y - other.y);
  Point operator *(double factor) => Point(x * factor, y * factor);

  double dot(Point other) => x * other.x + y * other.y;

  Point center(Point other) => Point((x + other.x) / 2, (y + other.y) / 2);

  double distance(Point other) => hypot(other.x - x, other.y - y);

  bool isNear(Point other) =>
      (x - other.x).abs() < _precision && (y - other.y).abs() < _precision;

  Point normalize() {
    final magnitude = sqrt(magnitudeSquared);
    return magnitude == 0 ? origin : Point(x / magnitude, y / magnitude);
  }

  Point rotate(Point center, double angle) {
    final dx = x - center.x;
    final dy = y - center.y;
    return Point(
      dx * cos(angle) - dy * sin(angle) + center.x,
      dx * sin(angle) + dy * cos(angle) + center.y,
    );
  }
}

const _fullTurn = 2 * pi;

// `%` is never negative in Dart; `remainder` is the operator of JavaScript.
double normalizeAngle(double angle) => angle < 0
    ? angle.remainder(_fullTurn) + _fullTurn
    : angle.remainder(_fullTurn);
