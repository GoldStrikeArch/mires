import 'dart:math';

import '../element/element.dart';
import '../geometry/point.dart';
import 'random.dart';

const backgroundColors = [
  'transparent',
  '#a5d8ff',
  '#ffec99',
  '#b2f2bb80',
  '#ffffff00',
];

const _kinds = <Kind>[
  .rectangle,
  .rectangle,
  .diamond,
  .ellipse,
  .line,
  .line,
  .arrow,
  .freedraw,
];

Roundness roundnessOf(Kind kind) =>
    kind == .rectangle ? .adaptive : .proportional;

/// Makes the elements a person draws: boxes, closed and open lines, arrows and
/// pencil strokes.
final class Generator {
  final Mulberry32 _random;
  final String _prefix;
  final double _spread;
  int _created = 0;

  Generator(this._random, this._prefix, this._spread);

  // The random numbers are drawn in this order, and the element takes its own
  // seed last.
  Element element() {
    final kind = _random.pick(_kinds);
    final id = '$_prefix${_created++}';
    final x = _random.next() * _spread;
    final y = _random.next() * _spread;
    final angle = _random.isOneIn(3) ? _random.next() * pi * 2 : 0.0;
    final backgroundColor = _random.pick(backgroundColors);
    final strokeWidth = 1 + _random.below(3);
    final strokeStyle = _random.pick(StrokeStyle.values);
    final roughness = _random.below(3);
    final roundness = _random.isOneIn(2) ? roundnessOf(kind) : Roundness.sharp;
    final points = _points(kind);
    final (width, height) = points.isEmpty
        ? (10 + _random.next() * 190, 10 + _random.next() * 190)
        : sizeOf(points);
    return Element(
      id: id,
      kind: kind,
      x: x,
      y: y,
      width: width,
      height: height,
      angle: angle,
      backgroundColor: backgroundColor,
      strokeWidth: strokeWidth,
      strokeStyle: strokeStyle,
      roughness: roughness,
      roundness: roundness,
      points: points,
    );
  }

  List<Point> _points(Kind kind) {
    switch (kind) {
      case .line:
        final closed = _random.isOneIn(2);
        return _path((closed ? 3 : 2) + _random.below(4), 160, closed: closed);
      case .arrow:
        return _path(2 + _random.below(3), 240, closed: false);
      case .freedraw:
        return _path(8 + _random.below(24), 24, closed: _random.isOneIn(2));
      case .rectangle || .diamond || .ellipse || .selection:
        return const [];
    }
  }

  List<Point> _path(int count, double reach, {required bool closed}) {
    final points = [Point.origin];
    for (var i = 1; i < count; i++) {
      final step = Point(
        (_random.next() - 0.5) * reach,
        (_random.next() - 0.5) * reach,
      );
      points.add(points.last + step);
    }
    if (closed) points.add(Point.origin);
    return points;
  }
}
