import 'dart:math';

/// Told about every change that moves items to other indexes.
abstract interface class ListObserver {
  void onTrim(int amount);
  void onInsert(int index, int amount);
  void onDelete(int index, int amount);
}

/// A list with a maximum length that drops items at the start when it overflows.
class CircularList<T extends Object> {
  CircularList(int maxLength, this.observer) : _slots = List.filled(maxLength, null);

  final ListObserver observer;
  List<T?> _slots;
  int _start = 0;
  int _length = 0;

  int get length => _length;
  bool get isFull => _length == _slots.length;
  int get maxLength => _slots.length;

  set maxLength(int value) {
    if (value == _slots.length) return;
    final slots = List<T?>.filled(value, null);
    for (var i = 0; i < min(value, _length); i++) {
      slots[i] = _slots[_slot(i)];
    }
    _slots = slots;
    _start = 0;
  }

  /// New items start out missing and must be set.
  set length(int value) => _length = value;

  int _slot(int index) => (_start + index) % _slots.length;

  /// Past the end, a slot may still hold an item that was popped or moved away.
  T? operator [](int index) => _slots[_slot(index)];

  void operator []=(int index, T? value) => _slots[_slot(index)] = value;

  /// Sets a slot by an index that may lie before the first item. As in the original, which has no
  /// bounds check, such an item lands on the end of the ring once the ring has turned.
  void setUnchecked(int index, T value) {
    final slot = (_start + index).remainder(_slots.length);
    if (slot >= 0) _slots[slot] = value;
  }

  void push(T value) {
    this[_length] = value;
    if (isFull) {
      _start = (_start + 1) % _slots.length;
      observer.onTrim(1);
    } else {
      _length++;
    }
  }

  /// Drops the first item of a full list and returns its slot's item, now the last, for reuse.
  T recycle() {
    _start = (_start + 1) % _slots.length;
    observer.onTrim(1);
    return this[_length - 1]!;
  }

  void pop() => _length--;

  void removeAt(int start) {
    for (var i = start; i < _length - 1; i++) {
      this[i] = this[i + 1];
    }
    _length--;
    observer.onDelete(start, 1);
  }

  void insert(int start, T value) {
    for (var i = _length - 1; i >= start; i--) {
      this[i + 1] = this[i];
    }
    this[start] = value;
    observer.onInsert(start, 1);
    if (isFull) {
      _start++;
      observer.onTrim(1);
    } else {
      _length++;
    }
  }

  void trimStart(int count) {
    count = min(count, _length);
    _start += count;
    _length -= count;
    observer.onTrim(count);
  }

  /// Moves [count] items by one index, over the item before or after them.
  void shiftDown(int start, int count) {
    for (var i = start; i < start + count; i++) {
      this[i - 1] = this[i];
    }
  }

  void shiftUp(int start, int count) {
    for (var i = start + count - 1; i >= start; i--) {
      this[i + 1] = this[i];
    }
  }
}
