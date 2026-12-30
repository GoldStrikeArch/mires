// core/collision, core/geometry and core/layout.
import 'dart:js_interop';
import 'dart:math';

import 'model.dart';

@JS('Math.log2')
external double _log2(double value);

bool isInteger(double value) => value.isFinite && value.floorToDouble() == value;

/// The sign of `a - b`; numbers that cannot be compared count as equal.
int order(double a, double b) => a < b ? -1 : (a > b ? 1 : 0);

bool collides(LayoutItem a, LayoutItem b) =>
    a.i != b.i && !(a.x + a.w <= b.x) && !(a.x >= b.x + b.w) && !(a.y + a.h <= b.y) && !(a.y >= b.y + b.h);

/// The direction in which a layout is compacted, and the one across it.
sealed class Axis {
  const Axis();
  static const vertical = _Vertical();
  static const horizontal = _Horizontal();

  double pos(LayoutItem item);
  void setPos(LayoutItem item, double value);
  double size(LayoutItem item);
  double cross(LayoutItem item);
  double crossSize(LayoutItem item);
  double end(LayoutItem item) => pos(item) + size(item);

  /// Sorts items along the axis.
  int compare(LayoutItem a, LayoutItem b) =>
      pos(a) != pos(b) ? order(pos(a), pos(b)) : order(cross(a), cross(b));
}

final class _Vertical extends Axis {
  const _Vertical();
  @override
  double pos(LayoutItem item) => item.y;
  @override
  void setPos(LayoutItem item, double value) => item.y = value;
  @override
  double size(LayoutItem item) => item.h;
  @override
  double cross(LayoutItem item) => item.x;
  @override
  double crossSize(LayoutItem item) => item.w;
}

final class _Horizontal extends Axis {
  const _Horizontal();
  @override
  double pos(LayoutItem item) => item.x;
  @override
  void setPos(LayoutItem item, double value) => item.x = value;
  @override
  double size(LayoutItem item) => item.w;
  @override
  double cross(LayoutItem item) => item.y;
  @override
  double crossSize(LayoutItem item) => item.h;
}

double bottom(Iterable<LayoutItem> layout) {
  var max = 0.0;
  for (final item in layout) {
    if (item.y + item.h > max) max = item.y + item.h;
  }
  return max;
}

Layout allCollisions(Layout layout, LayoutItem item) => [
      for (final other in layout)
        if (collides(other, item)) other
    ];

/// The layout with a changed copy of an item, and that copy.
(Layout, LayoutItem)? withLayoutItem(Layout layout, String id, LayoutItem Function(LayoutItem found) change) {
  final found = layout.byId(id);
  if (found == null) return null;
  final item = change(found);
  return ([for (final other in layout) other.i == item.i ? item : other], item);
}

Layout statics(Layout layout) => [
      for (final item in layout)
        if (item.isStatic) item
    ];
Layout cloneLayout(Layout layout) => [for (final item in layout) item.copyWith()];

extension ById on Layout {
  LayoutItem? byId(String id) {
    for (final item in this) {
      if (item.i == id) return item;
    }
    return null;
  }
}

/// Replaces geometry that is not a number, and `y: Infinity` by the rows below the layout. Returns
/// the layout itself when there is nothing to replace.
Layout normalize(Layout layout, {bool appendAtBottom = true}) {
  double finite(double value, double fallback) => value.isFinite ? value : fallback;
  Layout? copy;
  var bottom = 0.0;
  var append = false;
  for (final (index, item) in layout.indexed) {
    final x = finite(item.x, 0);
    final y = item.y.isFinite || item.y == double.infinity ? item.y : 0.0;
    final w = finite(item.w, 1);
    final h = finite(item.h, 1);
    if (y == double.infinity) {
      append = true;
    } else {
      bottom = max(bottom, y + h);
    }
    if (x == item.x && y == item.y && w == item.w && h == item.h) continue;
    copy ??= layout.toList();
    copy[index] = item.copyWith(x: x, y: y, w: w, h: h);
  }
  if (append && appendAtBottom) {
    copy ??= layout.toList();
    for (final (index, item) in copy.indexed) {
      if (item.y != double.infinity) continue;
      copy[index] = item.copyWith(y: bottom);
      bottom += item.h;
    }
  }
  return copy ?? layout;
}

void _normalizeInPlace(Layout layout, {required bool appendAtBottom}) {
  final normalized = normalize(layout, appendAtBottom: appendAtBottom);
  if (identical(normalized, layout)) return;
  for (final (index, item) in layout.indexed) {
    final from = normalized[index];
    if (identical(from, item)) continue;
    item
      ..x = from.x
      ..y = from.y
      ..w = from.w
      ..h = from.h;
  }
}

/// `y + steps`, rounded as if the rows had been added one at a time.
double advanceRows(double y, double steps) {
  if (isInteger(y) || !steps.isFinite) return y + steps;
  if (y < 0) {
    final first = min(steps, (-y).ceilToDouble());
    y += first;
    steps -= first;
  }
  while (steps > 0) {
    if (isInteger(y)) return y + steps;
    final boundary = y < 1 ? 1.0 : pow(2.0, _log2(y).floorToDouble() + 1).toDouble();
    final withinRange = max(0.0, min(steps, (boundary - y).ceilToDouble() - 1));
    y += withinRange;
    steps -= withinRange;
    if (steps > 0) {
      y += 1;
      steps -= 1;
    }
  }
  return y;
}

/// The first index below [end] for which [isBefore] is false.
int partitionPoint(int end, bool Function(int index) isBefore) {
  var low = 0;
  var high = end;
  while (low < high) {
    final mid = (low + high) >>> 1;
    if (isBefore(mid)) {
      low = mid + 1;
    } else {
      high = mid;
    }
  }
  return low;
}

typedef _Blocker = ({LayoutItem item, int order});

/// Moves a static item down until it is free of the items before it.
void _correctStatic(LayoutItem item, Layout colliders) {
  final blockers = <_Blocker>[
    for (final (order, other) in colliders.indexed)
      if (other.i != item.i && !(other.x + other.w <= item.x || other.x >= item.x + item.w)) (item: other, order: order)
  ];
  // Dart's sort is not stable: the order decides ties.
  blockers.sort((a, b) => a.item.y == b.item.y ? a.order - b.order : order(a.item.y, b.item.y));
  final active = <_Blocker>[];
  var next = 0;
  while (true) {
    while (next < blockers.length && !(item.y + item.h <= blockers[next].item.y)) {
      final blocker = blockers[next++];
      active.insert(partitionPoint(active.length, (index) => active[index].order < blocker.order), blocker);
    }
    while (active.isNotEmpty && item.y >= active.first.item.y + active.first.item.h) {
      active.removeAt(0);
    }
    if (active.isEmpty) return;
    final first = active.first.item;
    item.y = advanceRows(item.y, max(1, (first.y + first.h - item.y).ceilToDouble()));
  }
}

Layout correctBounds(Layout layout, double cols) {
  _normalizeInPlace(layout, appendAtBottom: false);
  final collidesWith = statics(layout);
  for (final item in layout) {
    if (item.x + item.w > cols) item.x = cols - item.w;
    if (item.x < 0) {
      item.x = 0;
      item.w = cols;
    }
    if (item.y == double.infinity) item.y = bottom(collidesWith.where((other) => other.y.isFinite));
    if (item.isStatic) {
      _correctStatic(item, collidesWith);
    } else {
      collidesWith.add(item);
    }
  }
  return layout;
}
