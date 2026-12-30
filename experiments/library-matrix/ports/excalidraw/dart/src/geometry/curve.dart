import 'dart:math';

import 'bounds.dart';
import 'point.dart';
import 'segment.dart';

double _blend(double t, double a, double b, double c, double d) =>
    pow(1 - t, 3) * a +
    3 * pow(1 - t, 2) * t * b +
    3 * (1 - t) * pow(t, 2) * c +
    pow(t, 3) * d;

bool _isUnit(double t) => t >= 0 && t <= 1;

/// A cubic Bézier curve.
final class Curve {
  final Point start;
  final Point control1;
  final Point control2;
  final Point end;

  const Curve(this.start, this.control1, this.control2, this.end);

  Bounds get bounds {
    final (minX, maxX) = _range(start.x, control1.x, control2.x, end.x);
    final (minY, maxY) = _range(start.y, control1.y, control2.y, end.y);
    return Bounds(minX, minY, maxX, maxY);
  }

  double distance(Point point) => point.distance(_closestPoint(point));

  /// The first point that the search finds, if any.
  Point? intersection(Segment segment) {
    Point difference(double t, double s) =>
        _at(t) - (segment.start + (segment.end - segment.start) * s);
    for (final guess in const [0.5, 0.2, 0.8]) {
      if (_solve(difference, guess, 0) case (final t, final s)
          when _isUnit(t) && _isUnit(s)) {
        return _at(t);
      }
    }
    return null;
  }

  Point _at(double t) => Point(
    _blend(t, start.x, control1.x, control2.x, end.x),
    _blend(t, start.y, control1.y, control2.y, end.y),
  );

  Point _closestPoint(Point point) {
    const tolerance = 1e-3;
    const maxSteps = 30;
    double distanceAt(double t) => point.distance(_at(t));

    var closest = 0;
    var least = double.infinity;
    for (var step = 0; step < maxSteps; step++) {
      final distance = distanceAt(step / maxSteps);
      if (distance < least) {
        least = distance;
        closest = step;
      }
    }
    // A binary search for the minimum between the neighbors of the closest
    // step.
    var low = max((closest - 1) / maxSteps, 0.0);
    var high = min((closest + 1) / maxSteps, 1.0);
    var middle = low;
    while (high - low > tolerance) {
      middle = (high + low) / 2;
      if (distanceAt(middle - tolerance) < distanceAt(middle + tolerance)) {
        high = middle;
      } else {
        low = middle;
      }
    }
    return _at(middle);
  }
}

/// The partial derivatives of [f], by central differences.
(double, double) _gradient(
  double Function(double, double) f,
  double t,
  double s,
) {
  const delta = 1e-6;
  return (
    (f(t + delta, s) - f(t - delta, s)) / (2 * delta),
    (f(t, s + delta) - f(t, s - delta)) / (2 * delta),
  );
}

/// Newton's method for a zero of [f] near `(t, s)`.
(double, double)? _solve(Point Function(double, double) f, double t, double s) {
  for (var step = 0; step < 10; step++) {
    final value = f(t, s);
    final (xt, xs) = _gradient((t, s) => f(t, s).x, t, s);
    final (yt, ys) = _gradient((t, s) => f(t, s).y, t, s);
    final determinant = xt * ys - xs * yt;
    if (determinant == 0) return null;
    t += ys / determinant * -value.x + -xs / determinant * -value.y;
    s += -yt / determinant * -value.x + xt / determinant * -value.y;
    final next = f(t, s);
    if (max(next.x.abs(), next.y.abs()) < 1e-3) return (t, s);
  }
  return null;
}

/// The values of one coordinate at its turning points.
Iterable<double> _extremes(double p0, double p1, double p2, double p3) {
  final i = p1 - p0;
  final j = p2 - p1;
  final k = p3 - p2;
  final a = 3 * i - 6 * j + 3 * k;
  final b = 6 * j - 6 * i;
  final c = 3 * i;
  final discriminant = b * b - 4 * a * c;
  final turningPoints = [
    if (discriminant >= 0)
      if (a == 0)
        -c / b
      else ...[
        (-b + sqrt(discriminant)) / (2 * a),
        (-b - sqrt(discriminant)) / (2 * a),
      ],
  ];
  return turningPoints.where(_isUnit).map((t) => _blend(t, p0, p1, p2, p3));
}

(double, double) _range(double p0, double p1, double p2, double p3) {
  var low = min(p0, p3);
  var high = max(p0, p3);
  for (final value in _extremes(p0, p1, p2, p3)) {
    low = min(low, value);
    high = max(high, value);
  }
  return (low, high);
}
