// core/compaction/classic and core/compactors.
import 'dart:math';

import 'collision.dart';
import 'lane_index.dart';
import 'model.dart';

/// One pass over a layout, sorted along the axis; the items are placed one after another.
final class _CompactionPass {
  final Layout _sorted;
  final Axis _axis;
  final double _cols;

  /// The items placed so far, after the static ones in the order of the layout.
  final Layout _compareWith;
  final Map<String, int> _firstIndices = {};
  late final bool _hasStatics;
  LaneIndex? _placed, _pending;

  _CompactionPass(this._compareWith, this._sorted, this._axis, this._cols) {
    _hasStatics = _compareWith.isNotEmpty;
    for (final (index, item) in _sorted.indexed) {
      _firstIndices.putIfAbsent(item.i, () => index);
    }
    if (!LaneIndex.covers(_sorted, _cols) || !LaneIndex.isWorthwhile(_sorted, _axis)) return;
    final placed = _placed = LaneIndex(_compareWith, _axis, _sorted.length);
    for (var index = 0; index < _compareWith.length; index++) {
      placed.add(index);
    }
    if (!_hasStatics) return;
    final pending = _pending = LaneIndex(_sorted, _axis, _sorted.length);
    for (final (index, item) in _sorted.indexed) {
      if (!item.isStatic) pending.add(index);
    }
  }

  int _indexOf(LayoutItem item) => _firstIndices[item.i] ?? -1;

  void place(LayoutItem item, double maxY) {
    _compactItem(item, maxY);
    _compareWith.add(item);
    _placed?.add(_compareWith.length - 1);
  }

  void _compactItem(LayoutItem item, double maxY) {
    item.x = max(item.x, 0);
    item.y = max(item.y, 0);
    if (_axis == Axis.vertical) item.y = min(maxY, item.y);
    _moveTowardOrigin(item, _axis);
    for (var hit = _blockerOf(item); hit != null; hit = _blockerOf(item)) {
      _resolveCollision(item, _axis.end(hit), _indexOf(item));
      if (_axis == Axis.horizontal) _wrapOverflow(item);
    }
    _axis.setPos(item, max(_axis.pos(item), 0));
  }

  LayoutItem? _blockerOf(LayoutItem item) {
    if (_placed case final placed?) return placed.firstCollision(item);
    for (final other in _compareWith) {
      if (collides(other, item)) return other;
    }
    return null;
  }

  /// Puts [item] at [moveTo] after pushing the later items it would hit out of the way. Those are
  /// items of the input layout, which are compacted after this one.
  void _resolveCollision(LayoutItem item, double moveTo, int itemIndex) {
    final pending = _pending;
    final isTracked = pending != null && itemIndex >= 0 && identical(_sorted[itemIndex], item);
    if (isTracked) pending.remove(itemIndex);
    _axis.setPos(item, _axis.pos(item) + 1);
    void visit(LayoutItem other) {
      if (other.isStatic || !collides(item, other)) return;
      _resolveCollision(other, moveTo + _axis.size(item), _indexOf(other));
    }

    if (pending != null) {
      for (final index in pending.collisionsAfter(item, itemIndex)) {
        visit(_sorted[index]);
      }
    } else {
      for (final other in _sorted.skip(itemIndex + 1)) {
        if (other.isStatic) continue;
        if (!_hasStatics && other.y > item.y + item.h) break;
        visit(other);
      }
    }
    _axis.setPos(item, moveTo);
    if (isTracked) pending.add(itemIndex);
  }

  /// Moves the item one unit at a time towards 0 until it collides.
  void _moveTowardOrigin(LayoutItem item, Axis along) {
    final start = along.pos(item);
    if (start <= 0 || _blockerOf(item) != null) return;
    if (_placed case final placed?) return along.setPos(item, placed.stopPosition(item));
    var steps = start.ceilToDouble();
    for (final other in _compareWith) {
      steps = _reachSteps(item, other, along, start, steps);
    }
    along.setPos(item, start - steps);
  }

  double _reachSteps(LayoutItem item, LayoutItem other, Axis along, double start, double steps) {
    final passesBy = other.i == item.i ||
        along.cross(item) + along.crossSize(item) <= along.cross(other) ||
        along.cross(item) >= along.cross(other) + along.crossSize(other);
    if (passesBy) return steps;
    final double distance = max(1, (start - along.end(other)).floorToDouble() + 1);
    final position = start - distance;
    final misses =
        distance >= steps || position + along.size(item) <= along.pos(other) || position >= along.end(other);
    return misses ? steps : distance;
  }

  /// Wraps an item that no longer fits its row to a later one.
  void _wrapOverflow(LayoutItem item) {
    if (item.x + item.w <= _cols) return;
    item.x = _cols - item.w;
    final previous = item.y;
    item.y += 1;
    var blocker = _blockerOf(item);
    if (blocker != null) {
      var stop = _pushRow(item);
      if (stop + 1 <= stop) stop = double.infinity;
      while (item.y < stop && blocker != null && blocker.x + blocker.w + item.w > _cols) {
        final next = min(stop, _rowPast(item.y, blocker));
        if (next <= item.y) break;
        item.y = next;
        blocker = _blockerOf(item);
      }
    }
    if (item.y == previous && blocker != null) {
      final past = _rowPast(item.y, blocker);
      if (past > item.y) item.y = past;
    }
    _moveTowardOrigin(item, Axis.horizontal);
  }

  /// The last row the item can go to before it pushes a later one.
  double _pushRow(LayoutItem item) {
    final left = item.x + 1;
    final right = left + item.w;
    var stop = double.infinity;
    var barrier = double.negativeInfinity;
    for (final other in _sorted.skip(_indexOf(item) + 1)) {
      if (other.isStatic) continue;
      final from = max(other.y, barrier) - item.h;
      if (!_hasStatics) barrier = max(barrier, other.y);
      if (other.i == item.i || other.x >= right || other.x + other.w <= left) continue;
      if (other.y + other.h > max(from, item.y)) stop = min(stop, from);
    }
    if (stop == double.infinity) return stop;
    if (!(stop > item.y)) return item.y;
    return advanceRows(item.y, max(0, (stop - item.y).floorToDouble() - 1));
  }

  double _rowPast(double y, LayoutItem blocker) {
    final end = blocker.y + blocker.h;
    double steps = max(1, (end - y).ceilToDouble());
    while (steps > 1 && steps - 1 < steps && advanceRows(y, steps - 1) >= end) {
      steps--;
    }
    final next = advanceRows(y, steps);
    return next > y ? next : end;
  }
}

Layout _compactAlong(Axis axis, Layout input, double cols) {
  final layout = normalize(input);
  final fixed = statics(layout);
  var maxY = axis == Axis.vertical ? bottom(fixed) : 0.0;
  final originalIndices = Map<LayoutItem, int>.identity();
  for (final (index, item) in layout.indexed) {
    originalIndices.putIfAbsent(item, () => index);
  }
  // Dart's sort is not stable: the place in the layout decides ties.
  final sorted = layout.toList()
    ..sort((a, b) {
      final sign = axis.compare(a, b);
      return sign != 0 ? sign : originalIndices[a]! - originalIndices[b]!;
    });
  final pass = _CompactionPass(fixed, sorted, axis, cols);
  final out = layout.toList();
  for (final original in sorted) {
    final item = original.copyWith();
    if (!item.isStatic) {
      pass.place(item, maxY);
      maxY = max(maxY, item.y + item.h);
    }
    out[originalIndices[original]!] = item;
    item.moved = false;
  }
  return out;
}

Layout _compactVertical(Layout layout, double cols) => _compactAlong(Axis.vertical, layout, cols);
Layout _compactHorizontal(Layout layout, double cols) => _compactAlong(Axis.horizontal, layout, cols);
Layout _keepPlaces(Layout layout, double cols) => cloneLayout(normalize(layout));

const defaultCompactor = Compactor(CompactType.vertical, _compactVertical);

Compactor getCompactor(CompactType type, {bool allowOverlap = false, bool preventCollision = false}) => Compactor(
      type,
      switch (type) {
        CompactType.vertical when !allowOverlap => _compactVertical,
        CompactType.horizontal when !allowOverlap => _compactHorizontal,
        _ => _keepPlaces,
      },
      allowOverlap: allowOverlap,
      preventCollision: preventCollision,
    );
