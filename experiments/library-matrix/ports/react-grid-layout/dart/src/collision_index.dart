// core/interaction/DragCollisionIndex.
import 'dart:math';

import 'collision.dart';
import 'model.dart';

/// An item's place in the index; [order] is the one in the layout.
final class IndexEntry {
  LayoutItem item;
  final int order;
  int index;
  double maxEnd = 0;

  IndexEntry(this.item, this.order) : index = order;
}

/// The items sorted along the compaction axis, with the largest end up to each of them, so that a
/// search can start behind the items that end too early.
final class CollisionIndex {
  final Axis _axis;
  final bool _isSorted;
  final List<IndexEntry> _entries = [];
  final Map<LayoutItem, List<IndexEntry>> _byItem = Map.identity();
  bool _isSearchable;

  CollisionIndex(Layout layout, CompactType type)
      : _axis = type == CompactType.horizontal ? Axis.horizontal : Axis.vertical,
        _isSorted = type != CompactType.free,
        _isSearchable = type != CompactType.free {
    for (final (order, item) in layout.indexed) {
      final entry = IndexEntry(item, order);
      _entries.add(entry);
      (_byItem[item] ??= []).add(entry);
      _checkCoordinates(item);
    }
    if (_isSorted) _entries.sort(_compare);
    _refresh(0, _entries.length);
  }

  /// Dart's sort is not stable: the order in the layout decides ties.
  int _compare(IndexEntry a, IndexEntry b) {
    final sign = _axis.compare(a.item, b.item);
    return sign != 0 ? sign : a.order - b.order;
  }

  /// A coordinate that is not finite breaks the order binary search needs.
  void _checkCoordinates(LayoutItem item) {
    if (!item.x.isFinite || !item.y.isFinite) _isSearchable = false;
  }

  /// Recomputes from [start]; past [shifted], stops once the maxima agree.
  void _refresh(int start, int shifted) {
    var maxEnd = start > 0 ? _entries[start - 1].maxEnd : double.negativeInfinity;
    for (var i = start; i < _entries.length; i++) {
      final entry = _entries[i];
      final end = _axis.end(entry.item);
      if (!(end <= maxEnd)) maxEnd = end.isNaN ? double.infinity : end;
      if (i > shifted && entry.maxEnd == maxEnd) return;
      entry.maxEnd = maxEnd;
      entry.index = i;
    }
  }

  void replace(LayoutItem item, LayoutItem copy, Layout slots) {
    final occurrences = _byItem.remove(item);
    if (occurrences == null) return;
    for (final entry in occurrences) {
      entry.item = copy;
      slots[entry.order] = copy;
    }
    _byItem[copy] = occurrences;
  }

  void update(LayoutItem item) {
    _checkCoordinates(item);
    if (!_isSorted) return;
    final occurrences = _byItem[item];
    if (occurrences == null) return;
    if (_isSearchable) {
      _reinsert(occurrences);
    } else {
      _entries.sort((a, b) => a.order - b.order);
      _entries.sort(_compare);
      _refresh(0, _entries.length);
    }
  }

  void _reinsert(List<IndexEntry> occurrences) {
    var start = _entries.length;
    var end = 0;
    for (final IndexEntry(:index) in occurrences.reversed) {
      start = min(start, index);
      end = max(end, index);
      _entries.removeAt(index);
    }
    for (final entry in occurrences) {
      final slot = partitionPoint(_entries.length, (mid) => _compare(_entries[mid], entry) < 0);
      _entries.insert(slot, entry);
      start = min(start, slot);
      end = max(end, slot);
    }
    _refresh(start, end + occurrences.length);
  }

  void _scan(LayoutItem item, void Function(IndexEntry entry) visit) {
    final start = _axis.pos(item);
    final end = _axis.end(item);
    final canSkip = _isSearchable && start.isFinite && !end.isNaN;
    var i = canSkip ? partitionPoint(_entries.length, (mid) => _entries[mid].maxEnd <= start) : 0;
    for (; i < _entries.length; i++) {
      final entry = _entries[i];
      if (_isSearchable && _axis.pos(entry.item) >= end) return;
      if (collides(entry.item, item)) visit(entry);
    }
  }

  /// A snapshot in sorted order; later moves only repair the index.
  Layout collisions(LayoutItem item) {
    final found = <LayoutItem>[];
    _scan(item, (entry) => found.add(entry.item));
    return found;
  }

  /// The first collision in the order of the layout.
  LayoutItem? first(LayoutItem item) {
    IndexEntry? first;
    _scan(item, (entry) {
      if (entry.order < (first?.order ?? _entries.length)) first = entry;
    });
    return first?.item;
  }
}
