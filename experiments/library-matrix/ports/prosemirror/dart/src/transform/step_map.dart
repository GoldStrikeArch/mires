import 'dart:math';

/// Maps positions through changes. With `assoc` below zero, a position stays
/// before inserted content.
abstract interface class Mappable {
  int map(int pos, [int assoc = 1]);
  MapResult mapResult(int pos, [int assoc = 1]);
}

/// Where a position inside a replaced range was: enough to find it again in the
/// inverse of the map.
typedef Recovery = ({int range, int offset});

const _before = 1;
const _after = 2;
const _across = 4;
const _side = 8;

final class MapResult {
  final int pos;
  final int deletion;
  final Recovery? recover;

  MapResult(this.pos, this.deletion, [this.recover]);

  bool get deleted => deletion & _side > 0;
  bool get deletedBefore => deletion & (_before | _across) > 0;
  bool get deletedAfter => deletion & (_after | _across) > 0;
  bool get deletedAcross => deletion & _across > 0;
}

/// The replaced ranges of a step.
final class StepMap implements Mappable {
  /// Triples of a start, an old size and a new size.
  final List<int> ranges;
  final bool inverted;

  const StepMap(this.ranges, {this.inverted = false});

  static const empty = StepMap([]);

  int get _oldIndex => inverted ? 2 : 1;
  int get _newIndex => inverted ? 1 : 2;

  int recover(Recovery recovery) {
    var diff = 0;
    if (!inverted) {
      for (var i = 0; i < recovery.range * 3; i += 3) {
        diff += ranges[i + 2] - ranges[i + 1];
      }
    }
    return ranges[recovery.range * 3] + diff + recovery.offset;
  }

  @override
  int map(int pos, [int assoc = 1]) {
    var diff = 0;
    for (var i = 0; i < ranges.length; i += 3) {
      final start = ranges[i] - (inverted ? diff : 0);
      if (start > pos) break;
      final oldSize = ranges[i + _oldIndex];
      final newSize = ranges[i + _newIndex];
      if (pos <= start + oldSize) {
        return _mapInRange(pos, assoc, start, oldSize, newSize, diff);
      }
      diff += newSize - oldSize;
    }
    return pos + diff;
  }

  @override
  MapResult mapResult(int pos, [int assoc = 1]) {
    var diff = 0;
    for (var i = 0; i < ranges.length; i += 3) {
      final start = ranges[i] - (inverted ? diff : 0);
      if (start > pos) break;
      final oldSize = ranges[i + _oldIndex];
      final newSize = ranges[i + _newIndex];
      final end = start + oldSize;
      if (pos <= end) {
        final atKeptEdge = pos == (assoc < 0 ? start : end);
        var deletion = 0;
        if (oldSize > 0) {
          deletion = pos == start
              ? _after
              : pos == end
              ? _before
              : _across;
          if (!atKeptEdge) deletion |= _side;
        }
        return MapResult(
          _mapInRange(pos, assoc, start, oldSize, newSize, diff),
          deletion,
          atKeptEdge ? null : (range: i ~/ 3, offset: pos - start),
        );
      }
      diff += newSize - oldSize;
    }
    return MapResult(pos + diff, 0);
  }

  int _mapInRange(
    int pos,
    int assoc,
    int start,
    int oldSize,
    int newSize,
    int diff,
  ) {
    var side = assoc;
    if (oldSize > 0) {
      if (pos == start) {
        side = -1;
      } else if (pos == start + oldSize) {
        side = 1;
      }
    }
    return start + diff + (side < 0 ? 0 : newSize);
  }

  void forEach(
    void Function(int oldStart, int oldEnd, int newStart, int newEnd) visit,
  ) {
    var diff = 0;
    for (var i = 0; i < ranges.length; i += 3) {
      final oldStart = ranges[i] - (inverted ? diff : 0);
      final newStart = ranges[i] + (inverted ? 0 : diff);
      final oldSize = ranges[i + _oldIndex];
      final newSize = ranges[i + _newIndex];
      visit(oldStart, oldStart + oldSize, newStart, newStart + newSize);
      diff += newSize - oldSize;
    }
  }

  StepMap invert() => StepMap(ranges, inverted: !inverted);

  /// One map with the effect of this one followed by `other`.
  StepMap compose(StepMap other) {
    if (ranges.isEmpty) return other;
    if (other.ranges.isEmpty) return this;
    final first = _RangeCursor(this);
    final second = _RangeCursor(other);
    final result = <int>[];
    while (!first.done || !second.done) {
      final int from;
      int middleEnd, deleted, inserted;
      if (first.fromB < second.fromA) {
        from = first.fromA;
        deleted = first.deleted;
        inserted = first.inserted;
        middleEnd = first.fromB + inserted;
        first.advance();
      } else {
        from = second.fromA - first.offset;
        deleted = second.deleted;
        inserted = second.inserted;
        middleEnd = second.fromA + deleted;
        second.advance();
      }
      // Take in the ranges of both maps that touch the current one in the
      // middle document.
      while (true) {
        if (first.fromB < second.fromA && first.fromB < middleEnd) {
          final end = first.fromB + first.inserted;
          final overlap = min(end, middleEnd) - first.fromB;
          deleted += first.deleted - overlap;
          inserted += first.inserted - overlap;
          middleEnd = max(middleEnd, end);
          first.advance();
        } else if (second.fromA < middleEnd) {
          final end = second.fromA + second.deleted;
          final overlap = min(end, middleEnd) - second.fromA;
          deleted += second.deleted - overlap;
          inserted += second.inserted - overlap;
          middleEnd = max(middleEnd, end);
          second.advance();
        } else {
          break;
        }
      }
      result.addAll([from, deleted, inserted]);
    }
    return StepMap(result);
  }
}

/// Walks the ranges of a map with their positions in the documents before (A)
/// and after it (B).
final class _RangeCursor {
  static const _end = 1000000000;

  final StepMap _map;
  int _i = 0;
  int fromA = -1;
  int fromB = -1;
  int deleted = 0;
  int inserted = 0;
  int offset = 0;

  _RangeCursor(this._map) {
    advance();
  }

  bool get done => fromA == _end;

  void advance() {
    offset += inserted - deleted;
    final ranges = _map.ranges;
    if (_i == ranges.length) {
      fromA = fromB = _end;
      inserted = deleted = 0;
      return;
    }
    final start = ranges[_i];
    deleted = ranges[_i + _map._oldIndex];
    inserted = ranges[_i + _map._newIndex];
    fromA = _map.inverted ? start - offset : start;
    fromB = _map.inverted ? start : start + offset;
    _i += 3;
  }
}
