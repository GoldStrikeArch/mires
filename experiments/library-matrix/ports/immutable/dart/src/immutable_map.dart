// Map.js of Immutable.js 5.2.1 for int values: a persistent hash trie, 32 ways per level. An
// update copies the path to the changed leaf, except for nodes that the map's own `withMutations`
// session created: those carry its owner and change in place.

import 'hash.dart';
import 'owner.dart';

const _maxArrayMapSize = 8;
const _maxBitmapIndexedSize = 16;
const _minHashArrayMapSize = 8;
const _minHashCollisionIndexSize = 16;

final class Entry {
  Entry(this.key, this.value);

  final Object key;
  int value;
}

sealed class Node {
  Node(this.owner);

  final Owner? owner;

  /// The value of [key], or null. [keyHash] is null until a node needs it.
  int? find(int shift, int? keyHash, Object key);

  /// Sets [key] to [value], or removes it when [value] is null. Returns this node when nothing
  /// changed, and null when nothing is left.
  Node? update(Owner? owner, int shift, int? keyHash, Object key, int? value, Ref? didChangeSize, Ref? didAlter);

  void iterate(void Function(Entry) fn);
}

/// The leaves of the trie: `isLeafNode`.
sealed class LeafNode extends Node {
  LeafNode(super.owner, this.keyHash);

  final int keyHash;
}

/// The position of [key], or the length of [entries].
int _scan(List<Entry> entries, Object key) {
  final length = entries.length;
  var idx = 0;
  while (idx < length && key != entries[idx].key) {
    idx++;
  }
  return idx;
}

/// The removal of `ArrayMapNode` and `HashCollisionNode`: the last entry fills the gap.
void _swapPop(List<Entry> entries, int idx) {
  final last = entries.removeLast();
  if (idx < entries.length) entries[idx] = last;
}

final class ArrayMapNode extends Node {
  ArrayMapNode(super.owner, this.entries);

  final List<Entry> entries;

  @override
  int? find(int shift, int? keyHash, Object key) {
    final idx = _scan(entries, key);
    return idx < entries.length ? entries[idx].value : null;
  }

  @override
  Node? update(Owner? owner, int shift, int? keyHash, Object key, int? value, Ref? didChangeSize, Ref? didAlter) {
    final entries = this.entries;
    final length = entries.length;
    final idx = _scan(entries, key);
    final exists = idx < length;
    if (exists ? entries[idx].value == value : value == null) return this;

    didAlter?.value = true;
    if (value == null || !exists) didChangeSize?.value = true;

    if (value == null && length == 1) return null;
    if (!exists && value != null && length >= _maxArrayMapSize) {
      return _createNodes(owner, entries, key, value);
    }

    final isEditable = owner != null && identical(owner, this.owner);
    final newEntries = isEditable ? entries : List.of(entries);
    if (value == null) {
      _swapPop(newEntries, idx);
    } else if (exists) {
      newEntries[idx] = Entry(key, value);
    } else {
      newEntries.add(Entry(key, value));
    }
    return isEditable ? this : ArrayMapNode(owner, newEntries);
  }

  @override
  void iterate(void Function(Entry) fn) {
    for (var i = 0; i < entries.length; i++) {
      fn(entries[i]);
    }
  }
}

final class BitmapIndexedNode extends Node {
  BitmapIndexedNode(super.owner, this.bitmap, this.nodes);

  int bitmap;
  List<Node> nodes;

  @override
  int? find(int shift, int? keyHash, Object key) {
    keyHash ??= hash(key);
    final bit = 1 << slotAt(keyHash, shift);
    final bitmap = this.bitmap;
    return (bitmap & bit) == 0
        ? null
        : nodes[_popCount(bitmap & (bit - 1))].find(shift + shiftStep, keyHash, key);
  }

  @override
  Node? update(Owner? owner, int shift, int? keyHash, Object key, int? value, Ref? didChangeSize, Ref? didAlter) {
    keyHash ??= hash(key);
    final keyHashFrag = slotAt(keyHash, shift);
    final bit = 1 << keyHashFrag;
    final bitmap = this.bitmap;
    final exists = (bitmap & bit) != 0;
    if (!exists && value == null) return this;

    final idx = _popCount(bitmap & (bit - 1));
    final nodes = this.nodes;
    final node = exists ? nodes[idx] : null;
    final newNode = _updateNode(node, owner, shift + shiftStep, keyHash, key, value, didChangeSize, didAlter);
    if (identical(newNode, node)) return this;

    final length = nodes.length;
    if (!exists && newNode != null && length >= _maxBitmapIndexedSize) {
      return _expandNodes(owner, nodes, bitmap, keyHashFrag, newNode);
    }
    if (exists && newNode == null && length == 2) {
      final other = nodes[idx ^ 1];
      if (other is LeafNode) return other;
    }
    if (exists && length == 1 && newNode is LeafNode) return newNode;

    final isEditable = owner != null && identical(owner, this.owner);
    final newBitmap = exists ? (newNode != null ? bitmap : bitmap ^ bit) : bitmap | bit;
    final newNodes = newNode == null
        ? _spliceOut(nodes, idx, isEditable)
        : exists
            ? _setAt(nodes, idx, newNode, isEditable)
            : _spliceIn(nodes, idx, newNode, isEditable);
    if (isEditable) {
      this.bitmap = newBitmap;
      this.nodes = newNodes;
      return this;
    }
    return BitmapIndexedNode(owner, newBitmap, newNodes);
  }

  @override
  void iterate(void Function(Entry) fn) {
    for (var i = 0; i < nodes.length; i++) {
      nodes[i].iterate(fn);
    }
  }
}

final class HashArrayMapNode extends Node {
  HashArrayMapNode(super.owner, this.count, this.nodes);

  int count;
  final List<Node?> nodes;

  @override
  int? find(int shift, int? keyHash, Object key) {
    keyHash ??= hash(key);
    return nodes[slotAt(keyHash, shift)]?.find(shift + shiftStep, keyHash, key);
  }

  @override
  Node? update(Owner? owner, int shift, int? keyHash, Object key, int? value, Ref? didChangeSize, Ref? didAlter) {
    keyHash ??= hash(key);
    final idx = slotAt(keyHash, shift);
    final nodes = this.nodes;
    final node = nodes[idx];
    if (value == null && node == null) return this;

    final newNode = _updateNode(node, owner, shift + shiftStep, keyHash, key, value, didChangeSize, didAlter);
    if (identical(newNode, node)) return this;

    var newCount = count;
    if (node == null) {
      newCount++;
    } else if (newNode == null) {
      newCount--;
      if (newCount < _minHashArrayMapSize) return _packNodes(owner, nodes, newCount, idx);
    }

    final isEditable = owner != null && identical(owner, this.owner);
    final newNodes = _setAt(nodes, idx, newNode, isEditable);
    if (isEditable) {
      count = newCount;
      return this;
    }
    return HashArrayMapNode(owner, newCount, newNodes);
  }

  @override
  void iterate(void Function(Entry) fn) {
    for (var i = 0; i < nodes.length; i++) {
      nodes[i]?.iterate(fn);
    }
  }
}

final class HashCollisionNode extends LeafNode {
  HashCollisionNode(super.owner, super.keyHash, this.entries);

  final List<Entry> entries;

  /// Entry positions by secondary hash, built on demand for a large node.
  Map<int, List<int>>? _index;

  /// The position of [key], or the length of the entries. Reads and in-place updates build the
  /// index of a large node; a persistent update copies the entries anyway and does not.
  int _positionOf(Object key, bool buildIndex) {
    final entries = this.entries;
    if (_index == null && buildIndex && entries.length >= _minHashCollisionIndexSize) _buildIndex();
    final index = _index;
    if (index == null) return _scan(entries, key);
    final positions = index[hashCollisionKey(key)];
    if (positions != null) {
      for (var i = 0; i < positions.length; i++) {
        final position = positions[i];
        if (key == entries[position].key) return position;
      }
    }
    return entries.length;
  }

  void _buildIndex() {
    final index = _index = <int, List<int>>{};
    for (var i = 0; i < entries.length; i++) {
      (index[hashCollisionKey(entries[i].key)] ??= []).add(i);
    }
  }

  @override
  int? find(int shift, int? keyHash, Object key) {
    final idx = _positionOf(key, true);
    return idx < entries.length ? entries[idx].value : null;
  }

  @override
  Node? update(Owner? owner, int shift, int? keyHash, Object key, int? value, Ref? didChangeSize, Ref? didAlter) {
    keyHash ??= hash(key);
    if (keyHash != this.keyHash) {
      if (value == null) return this;
      didAlter?.value = true;
      didChangeSize?.value = true;
      return _mergeIntoNode(this, owner, shift, keyHash, Entry(key, value));
    }

    final entries = this.entries;
    final length = entries.length;
    final isEditable = owner != null && identical(owner, this.owner);
    final idx = _positionOf(key, isEditable);
    final exists = idx < length;
    if (exists ? entries[idx].value == value : value == null) return this;

    didAlter?.value = true;
    if (value == null || !exists) didChangeSize?.value = true;
    if (value == null && length == 2) return ValueNode(owner, keyHash, entries[idx ^ 1]);

    final newEntries = isEditable ? entries : List.of(entries);
    if (value == null) {
      _swapPop(newEntries, idx);
      // The removal moved an entry: drop the stale index.
      if (isEditable) _index = null;
    } else if (exists) {
      newEntries[idx] = Entry(key, value);
    } else {
      newEntries.add(Entry(key, value));
      final index = _index;
      if (isEditable && index != null) (index[hashCollisionKey(key)] ??= []).add(length);
    }
    return isEditable ? this : HashCollisionNode(owner, keyHash, newEntries);
  }

  @override
  void iterate(void Function(Entry) fn) {
    for (var i = 0; i < entries.length; i++) {
      fn(entries[i]);
    }
  }
}

final class ValueNode extends LeafNode {
  ValueNode(super.owner, super.keyHash, this.entry);

  final Entry entry;

  @override
  int? find(int shift, int? keyHash, Object key) => key == entry.key ? entry.value : null;

  @override
  Node? update(Owner? owner, int shift, int? keyHash, Object key, int? value, Ref? didChangeSize, Ref? didAlter) {
    final keyMatch = key == entry.key;
    if (keyMatch ? value == entry.value : value == null) return this;

    didAlter?.value = true;
    if (value == null) {
      didChangeSize?.value = true;
      return null;
    }
    if (keyMatch) {
      if (owner != null && identical(owner, this.owner)) {
        entry.value = value;
        return this;
      }
      return ValueNode(owner, this.keyHash, Entry(key, value));
    }
    didChangeSize?.value = true;
    return _mergeIntoNode(this, owner, shift, hash(key), Entry(key, value));
  }

  @override
  void iterate(void Function(Entry) fn) => fn(entry);
}

Node? _updateNode(Node? node, Owner? owner, int shift, int keyHash, Object key, int? value, Ref? didChangeSize, Ref? didAlter) {
  if (node != null) return node.update(owner, shift, keyHash, key, value, didChangeSize, didAlter);
  if (value == null) return null;
  didAlter?.value = true;
  didChangeSize?.value = true;
  return ValueNode(owner, keyHash, Entry(key, value));
}

Node _mergeIntoNode(LeafNode node, Owner? owner, int shift, int keyHash, Entry entry) {
  // Only a value node can meet its own hash here.
  if (node.keyHash == keyHash && node is ValueNode) {
    return HashCollisionNode(owner, keyHash, [node.entry, entry]);
  }
  final idx1 = slotAt(node.keyHash, shift);
  final idx2 = slotAt(keyHash, shift);
  final List<Node> nodes;
  if (idx1 == idx2) {
    nodes = [_mergeIntoNode(node, owner, shift + shiftStep, keyHash, entry)];
  } else {
    final newNode = ValueNode(owner, keyHash, entry);
    nodes = idx1 < idx2 ? [node, newNode] : [newNode, node];
  }
  return BitmapIndexedNode(owner, (1 << idx1) | (1 << idx2), nodes);
}

/// Replaces a full array map by a trie, built in place under one owner.
Node _createNodes(Owner? owner, List<Entry> entries, Object key, int value) {
  owner ??= Owner();
  Node node = ValueNode(owner, hash(key), Entry(key, value));
  for (var i = 0; i < entries.length; i++) {
    final entry = entries[i];
    node = node.update(owner, 0, null, entry.key, entry.value, null, null)!;
  }
  return node;
}

Node _packNodes(Owner? owner, List<Node?> nodes, int count, int excluding) {
  var bitmap = 0;
  final packed = <Node>[];
  for (var i = 0, bit = 1; i < nodes.length; i++, bit <<= 1) {
    final node = nodes[i];
    if (node != null && i != excluding) {
      bitmap |= bit;
      packed.add(node);
    }
  }
  return BitmapIndexedNode(owner, bitmap, packed);
}

Node _expandNodes(Owner? owner, List<Node> nodes, int bitmap, int including, Node node) {
  var count = 0;
  final expanded = List<Node?>.filled(trieSize, null);
  for (var i = 0; bitmap != 0; i++, bitmap >>>= 1) {
    if ((bitmap & 1) != 0) expanded[i] = nodes[count++];
  }
  expanded[including] = node;
  return HashArrayMapNode(owner, count + 1, expanded);
}

int _popCount(int x) {
  x -= (x >>> 1) & 0x55555555;
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  x = (x + (x >>> 4)) & 0x0f0f0f0f;
  x += x >>> 8;
  x += x >>> 16;
  return x & 0x7f;
}

List<T> _setAt<T>(List<T> nodes, int idx, T node, bool canEdit) {
  final newNodes = canEdit ? nodes : List.of(nodes);
  newNodes[idx] = node;
  return newNodes;
}

List<Node> _spliceIn(List<Node> nodes, int idx, Node node, bool canEdit) {
  final length = nodes.length;
  if (canEdit && idx == length) {
    nodes.add(node);
    return nodes;
  }
  final newNodes = List.filled(length + 1, node, growable: true);
  for (var i = 0; i < idx; i++) {
    newNodes[i] = nodes[i];
  }
  for (var i = idx; i < length; i++) {
    newNodes[i + 1] = nodes[i];
  }
  return newNodes;
}

List<Node> _spliceOut(List<Node> nodes, int idx, bool canEdit) {
  final newLength = nodes.length - 1;
  if (canEdit && idx == newLength) {
    nodes.removeLast();
    return nodes;
  }
  final newNodes = nodes.sublist(0, newLength);
  for (var i = idx; i < newLength; i++) {
    newNodes[i] = nodes[i + 1];
  }
  return newNodes;
}

final class ImmutableMap {
  ImmutableMap._(this.size, this._root, this._owner);

  static final ImmutableMap empty = ImmutableMap._(0, null, null);

  int size;
  Node? _root;
  Owner? _owner;
  bool _altered = false;

  int? _find(Object key) => _root?.find(0, null, key);

  int get(Object key, int notSet) => _find(key) ?? notSet;
  bool has(Object key) => _find(key) != null;
  ImmutableMap set(Object key, int value) => _update(key, value);
  ImmutableMap remove(Object key) => _update(key, null);

  ImmutableMap update(Object key, int notSet, int Function(int) updater) {
    final value = get(key, notSet);
    final updated = updater(value);
    return updated == value ? this : set(key, updated);
  }

  ImmutableMap _update(Object key, int? value) {
    final root = _root;
    final Node? newRoot;
    final int newSize;
    if (root == null) {
      if (value == null) return this;
      newSize = 1;
      newRoot = ArrayMapNode(_owner, [Entry(key, value)]);
    } else {
      final didChangeSize = Ref();
      final didAlter = Ref();
      newRoot = root.update(_owner, 0, null, key, value, didChangeSize, didAlter);
      if (!didAlter.value) return this;
      newSize = size + (didChangeSize.value ? (value == null ? -1 : 1) : 0);
    }
    if (_owner != null) {
      size = newSize;
      _root = newRoot;
      _altered = true;
      return this;
    }
    return newRoot == null ? empty : ImmutableMap._(newSize, newRoot, null);
  }

  ImmutableMap _ensureOwner(Owner? owner) {
    if (identical(owner, _owner)) return this;
    if (owner != null) return ImmutableMap._(size, _root, owner);
    if (size == 0) return empty;
    _owner = null;
    _altered = false;
    return this;
  }

  ImmutableMap withMutations(void Function(ImmutableMap) fn) {
    final draft = _owner != null ? this : _ensureOwner(Owner());
    fn(draft);
    return draft._altered ? draft._ensureOwner(_owner) : this;
  }

  void forEach(void Function(int value, Object key) fn) => _root?.iterate((entry) => fn(entry.value, entry.key));
}
