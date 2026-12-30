// The parts of roughjs 4.6 that the package gets curve geometry from: the paths
// of lines, polygons and curves with their solid fill.

import 'dart:math';

import '../geometry/point.dart';
import 'seeded_random.dart';

sealed class PathOp {
  const PathOp();

  PathOp map(Point Function(Point) f) => switch (this) {
    Move(:final point) => Move(f(point)),
    LineTo(:final point) => LineTo(f(point)),
    CurveTo(:final control1, :final control2, :final end) => CurveTo(
      f(control1),
      f(control2),
      f(end),
    ),
  };
}

final class Move extends PathOp {
  final Point point;

  const Move(this.point);
}

final class LineTo extends PathOp {
  final Point point;

  const LineTo(this.point);
}

final class CurveTo extends PathOp {
  final Point control1;
  final Point control2;
  final Point end;

  const CurveTo(this.control1, this.control2, this.end);
}

sealed class OpSet {
  final List<PathOp> ops;

  const OpSet(this.ops);
}

final class OutlineSet extends OpSet {
  const OutlineSet(super.ops);
}

final class FillSet extends OpSet {
  const FillSet(super.ops);
}

const _maxRandomnessOffset = 2.0;
const _bowing = 1.0;
const _curveTightness = 0.0;
const _fillShapeRoughnessGain = 0.8;

final class RoughOptions {
  final int seed;
  final double roughness;
  final bool multiStroke;
  final bool preserveVertices;
  final bool fill;
  final SeededRandom random;

  RoughOptions({
    required this.seed,
    required this.roughness,
    required this.multiStroke,
    required this.preserveVertices,
    required this.fill,
    SeededRandom? random,
  }) : random = random ?? SeededRandom(seed);

  RoughOptions copyWith({
    int? seed,
    double? roughness,
    bool? multiStroke,
    SeededRandom? random,
  }) => RoughOptions(
    seed: seed ?? this.seed,
    roughness: roughness ?? this.roughness,
    multiStroke: multiStroke ?? this.multiStroke,
    preserveVertices: preserveVertices,
    fill: fill,
    random: random ?? this.random,
  );

  double offset(double x, [double gain = 1]) =>
      roughness * gain * (random.next() * (x - -x) + -x);

  Point jitter(Point point, double reach) =>
      Point(point.x + offset(reach), point.y + offset(reach));
}

final class Rough {
  final RoughOptions _o;

  const Rough(this._o);

  List<OpSet> linearPath(List<Point> points) => [
    OutlineSet(_linearOps(points, close: false)),
  ];

  List<OpSet> polygon(List<Point> points) {
    final outline = OutlineSet(_linearOps(points, close: true));
    return [if (_o.fill) FillSet(_solidFill(points)), outline];
  }

  List<OpSet> curve(List<Point> points) {
    final outline = OutlineSet(_curveOps(points));
    if (!_o.fill || points.length < 3) return [outline];
    final roughness = _o.roughness == 0
        ? 0.0
        : _o.roughness + _fillShapeRoughnessGain;
    final smooth = Rough(_o.copyWith(multiStroke: false, roughness: roughness));
    return [FillSet(_mergeShape(smooth._curveOps(points))), outline];
  }

  List<PathOp> _line(Point a, Point b, {required bool isOverlay}) {
    final lengthSquared = (pow(a.x - b.x, 2) + pow(a.y - b.y, 2)).toDouble();
    final length = sqrt(lengthSquared);
    final gain = switch (length) {
      < 200 => 1.0,
      > 500 => 0.4,
      _ => -0.0016668 * length + 1.233334,
    };
    final full =
        _maxRandomnessOffset * _maxRandomnessOffset * 100 > lengthSquared
        ? length / 10
        : _maxRandomnessOffset;
    final reach = isOverlay ? full / 2 : full;
    double jitter() => _o.offset(reach, gain);
    double vertexJitter() => _o.preserveVertices ? 0 : jitter();
    final diverge = 0.2 + _o.random.next() * 0.2;
    final bendX = _o.offset(
      _bowing * _maxRandomnessOffset * (b.y - a.y) / 200,
      gain,
    );
    final bendY = _o.offset(
      _bowing * _maxRandomnessOffset * (a.x - b.x) / 200,
      gain,
    );
    final start = Point(a.x + vertexJitter(), a.y + vertexJitter());
    final control1 = Point(
      bendX + a.x + (b.x - a.x) * diverge + jitter(),
      bendY + a.y + (b.y - a.y) * diverge + jitter(),
    );
    final control2 = Point(
      bendX + a.x + 2 * (b.x - a.x) * diverge + jitter(),
      bendY + a.y + 2 * (b.y - a.y) * diverge + jitter(),
    );
    final end = Point(b.x + vertexJitter(), b.y + vertexJitter());
    return [Move(start), CurveTo(control1, control2, end)];
  }

  List<PathOp> _doubleLine(Point a, Point b) => [
    ..._line(a, b, isOverlay: false),
    if (_o.multiStroke) ..._line(a, b, isOverlay: true),
  ];

  List<PathOp> _linearOps(List<Point> points, {required bool close}) => [
    for (var i = 0; i < points.length - 1; i++)
      ..._doubleLine(points[i], points[i + 1]),
    if (close && points.length > 2) ..._doubleLine(points.last, points.first),
  ];

  List<PathOp> _curveOps(List<Point> points) {
    final first = _curveWithOffset(points, 1 * (1 + _o.roughness * 0.2));
    if (!_o.multiStroke) return first;
    final seed = _o.seed + 1;
    final second = Rough(_o.copyWith(seed: seed, random: SeededRandom(seed)));
    return [
      ...first,
      ...second._curveWithOffset(points, 1.5 * (1 + _o.roughness * 0.22)),
    ];
  }

  List<PathOp> _curveWithOffset(List<Point> points, double reach) =>
      _splineOps([
        _o.jitter(points.first, reach),
        _o.jitter(points.first, reach),
        for (var i = 1; i < points.length; i++) ...[
          _o.jitter(points[i], reach),
          if (i == points.length - 1) _o.jitter(points[i], reach),
        ],
      ]);

  List<PathOp> _solidFill(List<Point> points) => [
    for (final (i, point) in points.indexed)
      i == 0
          ? Move(_o.jitter(point, _maxRandomnessOffset))
          : LineTo(_o.jitter(point, _maxRandomnessOffset)),
  ];
}

/// A curve through all but the first and the last point.
List<PathOp> _splineOps(List<Point> points) {
  const s = 1 - _curveTightness;
  final ops = <PathOp>[Move(points[1])];
  for (var i = 1; i + 2 < points.length; i++) {
    final point = points[i];
    final previous = points[i - 1];
    final next = points[i + 1];
    final afterNext = points[i + 2];
    ops.add(
      CurveTo(
        Point(
          point.x + (s * next.x - s * previous.x) / 6,
          point.y + (s * next.y - s * previous.y) / 6,
        ),
        Point(
          next.x + (s * point.x - s * afterNext.x) / 6,
          next.y + (s * point.y - s * afterNext.y) / 6,
        ),
        next,
      ),
    );
  }
  return ops;
}

List<PathOp> _mergeShape(List<PathOp> ops) => [
  for (final (i, op) in ops.indexed)
    if (i == 0 || op is! Move) op,
];

/// The outline of a drawing.
List<PathOp> pathOps(List<OpSet> sets) =>
    sets.whereType<OutlineSet>().firstOrNull?.ops ?? const [];
