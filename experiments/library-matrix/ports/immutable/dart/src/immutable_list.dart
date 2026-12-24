// List.js of Immutable.js 5.2.1 for int values: a 32-way trie of fixed depth plus a tail node with
// the last one to 32 values. `_origin` and `_capacity` are the raw indices of the first value and
// of the end, so shifting and unshifting move the origin.

import 'dart:math' as math;

import 'owner.dart';

const _maxListSize = 1073741824;

/// The value of a leaf slot outside the list's bounds, which nothing reads.
const _hole = 0;

/// `VNode`: inner nodes hold nodes and leaves hold values. An array may be shorter than 32.
sealed class VNode {
  VNode(this.owner);

  final Owner? owner;

  bool get isEmpty;
  VNode removeBefore(Owner owner, int level, int index);
  VNode removeAfter(Owner owner, int level, int index);
}

final class Branch extends VNode {
  Branch(super.owner, this.children);

  final List<VNode?> children;

  @override
  bool get isEmpty => children.isEmpty;

  VNode? childAt(int idx) => idx < children.length ? children[idx] : null;

  void setChild(int idx, VNode? child) {
    final children = this.children;
    while (children.length < idx) {
      children.add(null);
    }
    if (idx < children.length) {
      children[idx] = child;
    } else {
      children.add(child);
    }
  }

  @override
  VNode removeBefore(Owner owner, int level, int index) {
    if ((index & (spanAt(level + shiftStep) - 1)) == 0 || children.isEmpty) return this;
    final originIndex = slotAt(index, level);
    if (originIndex >= children.length) return Branch(owner, []);
    final removingFirst = originIndex == 0;
    final oldChild = children[originIndex];
    final newChild = oldChild?.removeBefore(owner, level - shiftStep, index);
    if (removingFirst && (newChild == null || identical(newChild, oldChild))) return this;
    final editable = _editableBranch(this, owner);
    for (var i = 0; i < originIndex; i++) {
      editable.children[i] = null;
    }
    if (newChild != null) editable.children[originIndex] = newChild;
    return editable;
  }

  @override
  VNode removeAfter(Owner owner, int level, int index) {
    final length = children.length;
    if (index == spanAt(level + shiftStep) || length == 0) return this;
    final sizeIndex = slotAt(index - 1, level);
    if (sizeIndex >= length) return this;
    final oldChild = children[sizeIndex];
    final newChild = oldChild?.removeAfter(owner, level - shiftStep, index);
    if (identical(newChild, oldChild) && sizeIndex == length - 1) return this;
    final editable = _editableBranch(this, owner);
    editable.children.length = sizeIndex + 1;
    if (newChild != null) editable.children[sizeIndex] = newChild;
    return editable;
  }
}

final class Leaf extends VNode {
  Leaf(super.owner, this.values);

  final List<int> values;

  @override
  bool get isEmpty => values.isEmpty;

  void setValue(int idx, int value) {
    final values = this.values;
    while (values.length < idx) {
      values.add(_hole);
    }
    if (idx < values.length) {
      values[idx] = value;
    } else {
      values.add(value);
    }
  }

  @override
  VNode removeBefore(Owner owner, int level, int index) {
    final originIndex = index & mask;
    if (originIndex == 0 || values.isEmpty) return this;
    if (originIndex >= values.length) return Leaf(owner, []);
    final editable = _editableLeaf(this, owner);
    for (var i = 0; i < originIndex; i++) {
      editable.values[i] = _hole;
    }
    return editable;
  }

  @override
  VNode removeAfter(Owner owner, int level, int index) {
    if (index == trieSize || values.isEmpty) return this;
    final sizeIndex = (index - 1) & mask;
    if (sizeIndex >= values.length) return this;
    final editable = _editableLeaf(this, owner);
    editable.values.length = sizeIndex + 1;
    return editable;
  }
}

/// `editableVNode` on an inner level.
Branch _editableBranch(VNode? node, Owner? owner) {
  if (node is! Branch) return Branch(owner, []);
  return owner != null && identical(owner, node.owner) ? node : Branch(owner, List.of(node.children));
}

/// `editableVNode` on level 0.
Leaf _editableLeaf(VNode? node, Owner? owner) {
  if (node is! Leaf) return Leaf(owner, []);
  return owner != null && identical(owner, node.owner) ? node : Leaf(owner, List.of(node.values));
}

VNode? _childAt(VNode? node, int idx) => node is Branch ? node.childAt(idx) : null;

/// Returns the node itself when it held the value already.
VNode? _updateVNode(VNode? node, Owner? owner, int level, int index, int value, Ref didAlter) {
  final idx = slotAt(index, level);
  if (level > 0) {
    final lowerNode = _childAt(node, idx);
    final newLowerNode = _updateVNode(lowerNode, owner, level - shiftStep, index, value, didAlter);
    if (identical(newLowerNode, lowerNode)) return node;
    return _editableBranch(node, owner)..setChild(idx, newLowerNode);
  }
  if (node is Leaf && idx < node.values.length && node.values[idx] == value) return node;
  didAlter.value = true;
  return _editableLeaf(node, owner)..setValue(idx, value);
}

int _tailOffset(int size) => size < trieSize ? 0 : ((size - 1) >>> shiftStep) << shiftStep;

/// Keeps the bounds in the trie's 32-bit range.
void _validateBounds(int origin, int capacity) {
  if (capacity > _maxListSize || origin < -_maxListSize || capacity - origin > _maxListSize) {
    throw RangeError('Invalid List size: a List cannot hold more than $_maxListSize (2 ** 30) values.');
  }
}

int _resolveIndex(int index, int size) => index < 0 ? math.max(0, size + index) : math.min(size, index);

final class ImmutableList {
  ImmutableList._(this._origin, this._capacity, this._level, this._root, this._tail, this._owner)
      : size = _capacity - _origin;

  ImmutableList.empty() : this._(0, 0, shiftStep, null, null, null);

  int size;
  int _origin;
  int _capacity;
  int _level;
  VNode? _root;
  VNode? _tail;
  Owner? _owner;
  bool _altered = false;

  /// `wrapIndex`: a negative index counts from the end.
  int _wrapIndex(int index) => index < 0 ? size + index : index;

  int get(int index, int notSet) {
    index = _wrapIndex(index);
    if (index >= 0 && index < size) {
      index += _origin;
      final node = _listNodeFor(index);
      return node is Leaf ? node.values[index & mask] : notSet;
    }
    return notSet;
  }

  /// The leaf that holds the raw index, or null for a region without one.
  VNode? _listNodeFor(int rawIndex) {
    if (rawIndex >= _tailOffset(_capacity)) return _tail;
    if (rawIndex >= spanAt(_level + shiftStep)) return null;
    var node = _root;
    var level = _level;
    while (node != null && level > 0) {
      node = _childAt(node, slotAt(rawIndex, level));
      level -= shiftStep;
    }
    return node;
  }

  ImmutableList set(int index, int value) {
    index = _wrapIndex(index);
    if (index >= size || index < 0) {
      return withMutations((list) {
        if (index < 0) {
          list._setBounds(index).set(0, value);
        } else {
          list._setBounds(0, index + 1).set(index, value);
        }
      });
    }

    index += _origin;
    var newTail = _tail;
    var newRoot = _root;
    final didAlter = Ref();
    if (index >= _tailOffset(_capacity)) {
      newTail = _updateVNode(newTail, _owner, 0, index, value, didAlter);
    } else {
      newRoot = _updateVNode(newRoot, _owner, _level, index, value, didAlter);
    }
    if (!didAlter.value) return this;
    if (_owner != null) {
      _root = newRoot;
      _tail = newTail;
      _altered = true;
      return this;
    }
    return ImmutableList._(_origin, _capacity, _level, newRoot, newTail, null);
  }

  ImmutableList push(int value) {
    final oldSize = size;
    return withMutations((list) {
      list._setBounds(0, oldSize + 1);
      list.set(oldSize, value);
    });
  }

  ImmutableList pop() => _setBounds(0, -1);

  ImmutableList unshift(int value) => withMutations((list) {
        list._setBounds(-1);
        list.set(0, value);
      });

  ImmutableList shift() => _setBounds(1);

  ImmutableList slice(int begin, int end) {
    if ((begin == 0 || begin <= -size) && end >= size) return this;
    return _setBounds(_resolveIndex(begin, size), _resolveIndex(end, size));
  }

  ImmutableList _clear() {
    if (size == 0) return this;
    if (_owner == null) return ImmutableList.empty();
    size = _origin = _capacity = 0;
    _level = shiftStep;
    _root = _tail = null;
    _altered = true;
    return this;
  }

  /// `setListBounds`: moves the start by [begin] and sets the end, relative to the old end when
  /// [end] is negative and unchanged when it is null.
  ImmutableList _setBounds(int begin, [int? end]) {
    final owner = _owner ?? Owner();
    var oldOrigin = _origin;
    var oldCapacity = _capacity;
    var newOrigin = oldOrigin + begin;
    var newCapacity = end == null
        ? oldCapacity
        : end < 0
            ? oldCapacity + end
            : oldOrigin + end;
    _validateBounds(newOrigin, newCapacity);
    if (newOrigin == oldOrigin && newCapacity == oldCapacity) return this;

    // If it's going to end after it starts, it's empty.
    if (newOrigin >= newCapacity) return _clear();

    var newLevel = _level;
    var newRoot = _root;

    // A new origin below zero needs a higher root, which shifts every raw index.
    var offsetShift = 0;
    while (newOrigin + offsetShift < 0) {
      newRoot = Branch(owner, newRoot != null && !newRoot.isEmpty ? [null, newRoot] : []);
      newLevel += shiftStep;
      offsetShift += spanAt(newLevel);
    }
    if (offsetShift != 0) {
      newOrigin += offsetShift;
      oldOrigin += offsetShift;
      newCapacity += offsetShift;
      oldCapacity += offsetShift;
    }

    final oldTailOffset = _tailOffset(oldCapacity);
    final newTailOffset = _tailOffset(newCapacity);

    // A new size might need a higher root. From 2 ** 31 on, a level holds every size.
    while (newLevel + shiftStep < 31 && newTailOffset >= spanAt(newLevel + shiftStep)) {
      newRoot = Branch(owner, newRoot != null && !newRoot.isEmpty ? [newRoot] : []);
      newLevel += shiftStep;
    }

    // Locate or create the new tail.
    final oldTail = _tail;
    var newTail = newTailOffset < oldTailOffset
        ? _listNodeFor(newCapacity - 1)
        : newTailOffset > oldTailOffset
            ? Leaf(owner, [])
            : oldTail;

    // Merge the old tail into the trie.
    if (oldTail != null && newTailOffset > oldTailOffset && newOrigin < oldCapacity && !oldTail.isEmpty) {
      var node = _editableBranch(newRoot, owner);
      newRoot = node;
      for (var level = newLevel; level > shiftStep; level -= shiftStep) {
        final idx = slotAt(oldTailOffset, level);
        final child = _editableBranch(node.childAt(idx), owner);
        node.setChild(idx, child);
        node = child;
      }
      node.setChild((oldTailOffset >>> shiftStep) & mask, oldTail);
    }

    // If the size has been reduced, the tail may need a trim.
    if (newCapacity < oldCapacity) newTail = newTail?.removeAfter(owner, 0, newCapacity);

    if (newOrigin >= newTailOffset) {
      // The new origin is within the tail: no root is needed.
      newOrigin -= newTailOffset;
      newCapacity -= newTailOffset;
      newLevel = shiftStep;
      newRoot = null;
      newTail = newTail?.removeBefore(owner, 0, newOrigin);
    } else if (newOrigin > oldOrigin || newTailOffset < oldTailOffset) {
      // The root has been trimmed: find the top node of what is left.
      offsetShift = 0;
      while (newRoot != null) {
        final beginIndex = slotAt(newOrigin, newLevel);
        if (beginIndex != newTailOffset >>> (newLevel & 31)) break;
        offsetShift += spanAt(newLevel) * beginIndex;
        newLevel -= shiftStep;
        newRoot = _childAt(newRoot, beginIndex);
      }

      // Trim the new sides of the new root.
      if (newRoot != null && newOrigin > oldOrigin) {
        newRoot = newRoot.removeBefore(owner, newLevel, newOrigin - offsetShift);
      }
      if (newRoot != null && newTailOffset < oldTailOffset) {
        newRoot = newRoot.removeAfter(owner, newLevel, newTailOffset - offsetShift);
      }
      newOrigin -= offsetShift;
      newCapacity -= offsetShift;
    }

    if (_owner != null) {
      size = newCapacity - newOrigin;
      _origin = newOrigin;
      _capacity = newCapacity;
      _level = newLevel;
      _root = newRoot;
      _tail = newTail;
      _altered = true;
      return this;
    }
    return ImmutableList._(newOrigin, newCapacity, newLevel, newRoot, newTail, null);
  }

  ImmutableList _ensureOwner(Owner? owner) {
    if (identical(owner, _owner)) return this;
    if (owner != null) return ImmutableList._(_origin, _capacity, _level, _root, _tail, owner);
    if (size == 0) return ImmutableList.empty();
    _owner = null;
    _altered = false;
    return this;
  }

  ImmutableList withMutations(void Function(ImmutableList) fn) {
    final draft = _owner != null ? this : _ensureOwner(Owner());
    fn(draft);
    return draft._altered ? draft._ensureOwner(_owner) : this;
  }

  /// `iterateList`: a function that returns the next value, and null at the end.
  int? Function() _iterator() {
    final left = _origin;
    final right = _capacity;
    final tailPos = _tailOffset(right);
    final tail = _tail;

    int? Function() iterateLeaf(VNode? node, int offset) {
      final leaf = offset == tailPos ? tail : node;
      final values = leaf is Leaf ? leaf.values : const <int>[];
      var from = offset > left ? 0 : left - offset;
      final to = math.min(right - offset, trieSize);
      return () => from == to ? null : values[from++];
    }

    int? Function() iterateNode(VNode? node, int level, int offset) {
      if (level == 0) return iterateLeaf(node, offset);
      int? Function()? values;
      var from = offset > left ? 0 : (left - offset) >>> level;
      final to = math.min(((right - offset) >>> level) + 1, trieSize);
      return () {
        while (true) {
          final value = values?.call();
          if (value != null) return value;
          if (from == to) return null;
          final idx = from++;
          values = iterateNode(_childAt(node, idx), level - shiftStep, offset + (idx << level));
        }
      };
    }

    return iterateNode(_root, _level, 0);
  }

  void forEach(void Function(int) fn) {
    final values = _iterator();
    for (var value = values(); value != null; value = values()) {
      fn(value);
    }
  }
}
