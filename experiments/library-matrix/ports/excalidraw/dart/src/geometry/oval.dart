import 'dart:math';

import 'platform.dart';
import 'point.dart';
import 'segment.dart';

/// An ellipse.
final class Oval {
  final Point center;
  final double halfWidth;
  final double halfHeight;

  const Oval(this.center, this.halfWidth, this.halfHeight);

  double distance(Point point) {
    final a = halfWidth;
    final b = halfHeight;
    final translated = point + center * -1;
    final px = translated.x.abs();
    final py = translated.y.abs();
    var tx = 0.707;
    var ty = 0.707;
    for (var step = 0; step < 3; step++) {
      final ex = (a * a - b * b) * pow(tx, 3) / a;
      final ey = (b * b - a * a) * pow(ty, 3) / b;
      final r = hypot(b * ty - ey, a * tx - ex);
      final qx = px - ex;
      final qy = py - ey;
      final q = hypot(qy, qx);
      final x = min(1.0, max(0.0, (qx * r / q + ex) / a));
      final y = min(1.0, max(0.0, (qy * r / q + ey) / b));
      final t = hypot(y, x);
      tx = x / t;
      ty = y / t;
    }
    return translated.distance(
      Point(a * tx * translated.x.sign, b * ty * translated.y.sign),
    );
  }

  Iterable<Point> intersections(Segment segment) {
    final direction = segment.end - segment.start;
    final offset = segment.start - center;
    Point scaled(Point v) =>
        Point(v.x / (halfWidth * halfWidth), v.y / (halfHeight * halfHeight));
    final a = direction.dot(scaled(direction));
    final b = direction.dot(scaled(offset));
    final c = offset.dot(scaled(offset)) - 1;
    final d = b * b - a * c;
    final hits = [
      if (d > 0) ...[(-b - sqrt(d)) / a, (-b + sqrt(d)) / a],
      if (d == 0) -b / a,
    ];
    return hits
        .where((t) => t >= 0 && t <= 1)
        .map((t) => segment.start + direction * t);
  }
}
