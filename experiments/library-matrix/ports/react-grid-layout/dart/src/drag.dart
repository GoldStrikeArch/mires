// core/interaction: moving an item and pushing the ones it hits.
import 'dart:math';

import 'collision.dart';
import 'collision_index.dart';
import 'model.dart';

enum _Outcome { moved, overlapped, rejected }

/// How a user's moves treat other items.
final class MoveRules {
  final CompactType type;
  final bool preventCollision, allowOverlap;
  const MoveRules(this.type, {this.preventCollision = false, this.allowOverlap = false});
}

/// Moves items of a working layout. Writes go to private copies, made on the first write.
final class _DragResolver {
  final CompactType _type;
  final Layout _slots;
  final Map<LayoutItem, LayoutItem> _copies = Map.identity();
  CollisionIndex? _builtIndex;

  /// The item each copy was made from.
  final Map<LayoutItem, LayoutItem> originals = Map.identity();

  _DragResolver(this._type, this._slots);

  bool get _isHorizontal => _type == CompactType.horizontal;
  bool get _isVertical => _type == CompactType.vertical;
  LayoutItem _latest(LayoutItem item) => _copies[item] ?? item;
  CollisionIndex get _index => _builtIndex ??= CollisionIndex(_slots, _type);

  LayoutItem _writable(LayoutItem item) {
    if (originals.containsKey(item)) return item;
    final existing = _copies[item];
    if (existing != null) return existing;
    final copy = item.copyWith();
    _copies[item] = copy;
    originals[copy] = item;
    if (_builtIndex case final index?) {
      index.replace(item, copy, _slots);
    } else {
      for (var n = 0; n < _slots.length; n++) {
        if (identical(_slots[n], item)) _slots[n] = copy;
      }
    }
    return copy;
  }

  _Outcome move(LayoutItem target, double? x, double? y,
      {required bool isUserAction, required bool preventCollision, bool allowOverlap = false}) {
    final current = _latest(target);
    if (current.isFixed || (current.y == y && current.x == x)) return _Outcome.moved;

    final item = _writable(current);
    final LayoutItem(x: oldX, y: oldY) = item;
    if (x != null) item.x = x;
    if (y != null) item.y = y;
    item.moved = true;
    _builtIndex?.update(item);

    var collisions = _index.collisions(item);
    final movesBack = switch (_type) {
      CompactType.vertical => y != null && oldY >= y,
      CompactType.horizontal => x != null && oldX >= x,
      CompactType.free => false,
    };
    if (movesBack) collisions = collisions.reversed.toList();
    if (collisions.isNotEmpty) {
      if (allowOverlap) return _Outcome.overlapped;
      if (preventCollision) {
        item
          ..x = oldX
          ..y = oldY
          ..moved = false;
        _index.update(item);
        return _Outcome.rejected;
      }
    }
    for (final hit in collisions) {
      final collision = _latest(hit);
      if (collision.moved) continue;
      if (collision.isStatic) {
        _pushAway(collision, item, isUserAction: isUserAction);
      } else {
        _pushAway(item, collision, isUserAction: isUserAction);
      }
    }
    return _Outcome.moved;
  }

  void _pushAway(LayoutItem collidesWith, LayoutItem item, {required bool isUserAction}) {
    void push(LayoutItem item, double x, double y) => move(item, _isHorizontal ? x : null, _isVertical ? y : null,
        isUserAction: false, preventCollision: collidesWith.isStatic);
    void pushOne() {
      if (_isHorizontal || _isVertical) push(item, item.x + 1, item.y + 1);
    }

    if (!isUserAction) return pushOne();
    // Is there room on the other side?
    final probe = LayoutItem(
      '-1',
      _isHorizontal ? max(collidesWith.x - item.w, 0) : item.x,
      _isVertical ? max(collidesWith.y - item.h, 0) : item.y,
      item.w,
      item.h,
    );
    final first = _index.first(probe);
    if (first == null) return push(item, probe.x, probe.y);
    if (_type == CompactType.free && first.y + first.h > collidesWith.y) {
      final above = _writable(collidesWith);
      final below = _writable(item);
      above.y = below.y;
      below.y = below.y + above.h;
    } else if (_isHorizontal && collidesWith.x + collidesWith.w > first.x) {
      push(collidesWith, item.x, item.y);
    } else {
      pushOne();
    }
  }
}

/// `identical` on numbers is Object.is: it tells -0 from 0.
bool _isShallowEqual(LayoutItem a, LayoutItem b) =>
    a.i == b.i &&
    identical(a.x, b.x) &&
    identical(a.y, b.y) &&
    identical(a.w, b.w) &&
    identical(a.h, b.h) &&
    identical(a.limits, b.limits) &&
    a.moved == b.moved &&
    a.isStatic == b.isStatic &&
    a.isDraggable == b.isDraggable &&
    a.isResizable == b.isResizable &&
    identical(a.resizeHandles, b.resizeHandles) &&
    identical(a.constraints, b.constraints) &&
    a.isBounded == b.isBounded;

/// Moves an item as the user does. Shares unchanged items with [layout], which stays as it is, and
/// returns [layout] itself when nothing changed.
Layout moveWithoutMutation(Layout layout, LayoutItem item, double x, double y, MoveRules rules) {
  final entry = layout.contains(item) ? item : layout.byId(item.i) ?? item;
  if (entry.isFixed || (entry.y == y && entry.x == x)) return layout.toList();
  final working = layout.toList();
  final resolver = _DragResolver(rules.type, working);
  final outcome = resolver.move(entry, x, y,
      isUserAction: true, preventCollision: rules.preventCollision, allowOverlap: rules.allowOverlap);
  final result = switch (outcome) {
    _Outcome.rejected => working,
    _Outcome.overlapped => cloneLayout(working),
    _Outcome.moved => working.toList(),
  };
  var isUnchanged = outcome == _Outcome.rejected;
  for (var n = 0; n < result.length; n++) {
    final original = resolver.originals[result[n]];
    if (original == null) continue;
    if (_isShallowEqual(result[n], original)) {
      result[n] = original;
    } else {
      isUnchanged = false;
    }
  }
  return isUnchanged ? layout : result;
}

typedef ResolvedDrag = ({Layout newLayout, Layout compacted, LayoutItem moved});

/// A horizontal drag resolves every step against the layout it started from, without the item.
final class HorizontalDragBase {
  final Layout _oldLayout, _restCompacted;
  final LayoutItem _oldItem;
  final int _slot;
  final double _cols;
  final Compactor _compactor;
  final Expando<bool> _owned = Expando();

  HorizontalDragBase._(this._oldLayout, this._oldItem, this._slot, this._cols, this._compactor)
      : _restCompacted = _compactor.compact(
            cloneLayout([..._oldLayout.take(_slot), ..._oldLayout.skip(_slot + 1)]), _cols) {
    _owned[_oldLayout] = true;
  }

  static HorizontalDragBase? of(Layout layout, LayoutItem item, Compactor compactor, double cols) {
    if (compactor.type != CompactType.horizontal || compactor.allowOverlap || compactor.preventCollision) return null;
    final slot = item.isFixed ? -1 : layout.indexOf(item);
    return slot < 0 ? null : HorizontalDragBase._(layout, item.copyWith(), slot, cols, compactor);
  }

  bool covers(Layout layout, LayoutItem item, Compactor compactor, double cols) =>
      _oldItem.i == item.i && _cols == cols && _owned[layout] == true && _compactor.isSame(compactor);

  ResolvedDrag resolve(double x, double y, Compactor compactor, double cols) {
    if (x == _oldItem.x && y == _oldItem.y) {
      return (newLayout: _oldLayout, compacted: _oldLayout, moved: _oldLayout[_slot]);
    }
    final placed = _oldItem.copyWith(x: max(cols, x) + 100, y: y);
    final working = _restCompacted.toList()..insert(_slot, placed);
    final newLayout = moveWithoutMutation(working, placed, x, y, MoveRules(compactor.type));
    final compacted = compactor.compact(cloneLayout(newLayout), cols);
    _owned[compacted] = true;
    return (newLayout: newLayout, compacted: compacted, moved: newLayout[_slot]);
  }
}
