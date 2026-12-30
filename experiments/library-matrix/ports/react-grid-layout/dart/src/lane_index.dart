// core/compaction/cellIndex: the items of each column (or row), sorted by position.
import 'dart:math';
import 'dart:typed_data';

import 'collision.dart';
import 'model.dart';

/// Items by position in the lanes they cross. Items are numbered by their place in the layout.
final class LaneIndex {
  static const _maxColumns = 48, _minIndexedItems = 32, _maxLanesPerItem = 32;
  static const _maxSafeInteger = 9007199254740991;

  final Layout _items;
  final Axis _axis;
  final Map<int, List<int>> _lanes = {};

  /// The longest item added: how far before a query an overlap can start.
  double _longest = 0;
  int _stamp = 0;
  final Int32List _stamps;

  LaneIndex(this._items, this._axis, int capacity) : _stamps = Int32List(capacity);

  static bool _isSafeInteger(double value) => isInteger(value) && value.abs() <= _maxSafeInteger;

  /// Whether an index covers this layout: whole, unique and not too wide.
  static bool covers(Layout layout, double cols) {
    if (layout.length < _minIndexedItems || !isInteger(cols) || cols < 1 || cols > _maxColumns) return false;
    final ids = <String>{};
    var maxBottom = 0.0;
    var totalH = 0.0;
    return layout.every((item) {
      final LayoutItem(:x, :y, :w, :h) = item;
      final isWhole = isInteger(x) && isInteger(y) && isInteger(w) && isInteger(h);
      final fits = x >= 0 && y >= 0 && w >= 1 && h >= 1 && w <= cols && x + w <= _maxColumns;
      maxBottom = max(maxBottom, y + h);
      totalH += h;
      return ids.add(item.i) && isWhole && fits && _isSafeInteger(y + h) && _isSafeInteger(maxBottom + 2 * totalH);
    });
  }

  static bool isWorthwhile(Layout layout, Axis axis) {
    var lanes = 0.0;
    var movable = 0;
    for (final item in layout) {
      if (!item.isStatic) movable++;
      lanes += axis.crossSize(item);
    }
    return lanes <= _maxLanesPerItem * movable;
  }

  void _forEachUnit(LayoutItem item, void Function(int unit) visit) {
    final start = _axis.cross(item).toInt();
    final end = start + _axis.crossSize(item).toInt();
    for (var unit = start; unit < end; unit++) {
      visit(unit);
    }
  }

  void _forEachLane(LayoutItem item, void Function(List<int> lane) visit) => _forEachUnit(item, (unit) {
        final lane = _lanes[unit];
        if (lane != null) visit(lane);
      });

  /// The first slot of the lane whose item starts at or after [from].
  int _lowerBound(List<int> lane, double from) =>
      partitionPoint(lane.length, (mid) => _axis.pos(_items[lane[mid]]) < from);

  void add(int index) {
    final item = _items[index];
    _longest = max(_longest, _axis.size(item));
    _forEachUnit(item, (unit) {
      final lane = _lanes[unit] ??= [];
      lane.insert(_lowerBound(lane, _axis.pos(item) + 1), index);
    });
  }

  void remove(int index) {
    final item = _items[index];
    _forEachLane(item, (lane) {
      final slot = lane.indexOf(index, _lowerBound(lane, _axis.pos(item)));
      if (slot >= 0) lane.removeAt(slot);
    });
  }

  void _forEachOverlap(LayoutItem query, void Function(int index) visit) {
    final from = _axis.pos(query);
    final to = _axis.end(query);
    _forEachLane(query, (lane) {
      for (var k = _lowerBound(lane, from - _longest + 1); k < lane.length; k++) {
        final item = _items[lane[k]];
        if (_axis.pos(item) >= to) break;
        if (_axis.end(item) > from) visit(lane[k]);
      }
    });
  }

  /// The colliding item with the lowest index.
  LayoutItem? firstCollision(LayoutItem query) {
    var first = -1;
    _forEachOverlap(query, (index) {
      if (first < 0 || index < first) first = index;
    });
    return first < 0 ? null : _items[first];
  }

  /// The indices after [after] of the items that collide with [query], in order.
  List<int> collisionsAfter(LayoutItem query, int after) {
    final stamp = ++_stamp;
    final found = <int>[];
    _forEachOverlap(query, (index) {
      if (index <= after || _stamps[index] == stamp) return;
      _stamps[index] = stamp;
      found.add(index);
    });
    return found..sort();
  }

  /// Where [query], which collides with nothing, stops on its way to 0: the first position that
  /// collides, so that the caller resolves it and pushes later items.
  double stopPosition(LayoutItem query) {
    var best = 0.0;
    _forEachLane(query, (lane) {
      for (var k = _lowerBound(lane, _axis.pos(query)) - 1; k >= 0; k--) {
        final item = _items[lane[k]];
        if (_axis.pos(item) + _longest <= best) break;
        best = max(best, _axis.end(item));
      }
    });
    return best > 0 ? best - 1 : 0;
  }
}
