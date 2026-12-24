// yjs/src/types: AbstractType with its search markers and list and map operations, YText, YArray
// and YMap.

import 'content.dart';
import 'doc.dart';
import 'structs.dart';
import 'transaction.dart';
import 'value.dart';

const _maxSearchMarker = 80;

/// Remembers the index of an item, so that positions near it are found without a walk from the
/// start of the list.
class ArraySearchMarker {
  Item p;
  int index;
  int timestamp;

  ArraySearchMarker(this.p, this.index, this.timestamp) {
    p.marker = true;
  }

  void overwrite(Item p, int index, int timestamp) {
    this.p.marker = false;
    this.p = p;
    p.marker = true;
    this.index = index;
    this.timestamp = timestamp;
  }
}

ArraySearchMarker _markPosition(Doc doc, List<ArraySearchMarker> searchMarker, Item p, int index) {
  if (searchMarker.length >= _maxSearchMarker) {
    // overwrite the oldest marker
    var marker = searchMarker[0];
    for (var i = 1; i < searchMarker.length; i++) {
      final b = searchMarker[i];
      if (marker.timestamp >= b.timestamp) marker = b;
    }
    marker.overwrite(p, index, doc.searchMarkerTimestamp++);
    return marker;
  }
  final marker = ArraySearchMarker(p, index, doc.searchMarkerTimestamp++);
  searchMarker.add(marker);
  return marker;
}

/// A marker at or before [index], or null for "start from the beginning".
ArraySearchMarker? findMarker(AbstractType yarray, int index) {
  final start = yarray.start;
  final searchMarker = yarray.searchMarker;
  if (start == null || index == 0 || searchMarker == null) return null;
  final doc = yarray.doc!;
  var p = start;
  var pindex = 0;
  ArraySearchMarker? marker;
  if (searchMarker.isNotEmpty) {
    // the closest marker
    var a = searchMarker[0];
    for (var i = 1; i < searchMarker.length; i++) {
      final b = searchMarker[i];
      if ((index - a.index).abs() >= (index - b.index).abs()) a = b;
    }
    marker = a;
    p = a.p;
    pindex = a.index;
    a.timestamp = doc.searchMarkerTimestamp++;
  }
  // iterate to the right if possible
  for (var right = p.right; right != null && pindex < index; right = p.right) {
    if (!p.deleted && p.countable) {
      if (index < pindex + p.length) break;
      pindex += p.length;
    }
    p = right;
  }
  // iterate to the left if necessary
  for (var left = p.left; left != null && pindex > index; left = p.left) {
    p = left;
    if (!p.deleted && p.countable) pindex -= p.length;
  }
  // p must not be mergeable with its left neighbour, or the marker would break
  for (var left = p.left;
      left != null && left.id.client == p.id.client && left.id.clock + left.length == p.id.clock;
      left = p.left) {
    p = left;
    if (!p.deleted && p.countable) pindex -= p.length;
  }
  if (marker != null && (marker.index - pindex).abs() < p.parent!.length / _maxSearchMarker) {
    // adjust the marker
    marker.overwrite(p, pindex, doc.searchMarkerTimestamp++);
    return marker;
  }
  return _markPosition(doc, searchMarker, p, pindex);
}

/// Moves the markers after an insertion ([len] > 0) or a deletion ([len] < 0) at [index].
void updateMarkerChanges(List<ArraySearchMarker> searchMarker, int index, int len) {
  for (var i = searchMarker.length - 1; i >= 0; i--) {
    final m = searchMarker[i];
    if (len > 0) {
      Item? p = m.p;
      p.marker = false;
      // go back to an item that counts, so that the positions can be compared
      while (p != null && (p.deleted || !p.countable)) {
        p = p.left;
        if (p != null && !p.deleted && p.countable) m.index -= p.length;
      }
      if (p == null || p.marker) {
        // there is no such item, or it has a marker
        searchMarker.removeAt(i);
        continue;
      }
      m.p = p;
      p.marker = true;
    }
    if (index < m.index || (len > 0 && index == m.index)) {
      final moved = m.index + len;
      m.index = index > moved ? index : moved;
    }
  }
}

/// What the observers of a type are told.
class YEvent {
  final AbstractType target;
  final Transaction transaction;

  /// The map keys that changed, for a text or a map.
  final Set<String?>? keysChanged;

  /// Whether the characters of a text changed.
  final bool childListChanged;

  YEvent(this.target, this.transaction, this.keysChanged, this.childListChanged);
}

/// Records the event under the type and all its parents.
void _callTypeObservers(AbstractType changedType, Transaction transaction, YEvent event) {
  final changedParentTypes = transaction.changedParentTypes;
  var type = changedType;
  while (true) {
    (changedParentTypes[type] ??= []).add(event);
    final item = type.item;
    if (item == null) break;
    type = item.parent!;
  }
}

abstract class AbstractType extends Value {
  /// The item that holds this type, or null for a root type.
  Item? item;
  Map<String, Item> map = {};
  Item? start;
  Doc? doc;
  int length = 0;
  List<ArraySearchMarker>? get searchMarker => null;

  int get typeRef;

  void integrate(Doc doc, Item? item) {
    this.doc = doc;
    this.item = item;
  }

  void callObserver(Transaction transaction, Set<String?> parentSubs) {
    if (!transaction.local) searchMarker?.clear();
  }
}

AbstractType createType(int typeRef) {
  switch (typeRef) {
    case 0:
      return YArray();
    case 1:
      return YMap();
    case 2:
      return YText();
    default:
      throw StateError('Unexpected type');
  }
}

/// Creates the next item of this client and integrates it.
Item _insertItem(
    Transaction transaction, AbstractType parent, Item? left, Item? right, String? parentSub, Content content) {
  final doc = transaction.doc;
  final item = Item(ID(doc.clientID, doc.store.getState(doc.clientID)), left, left?.lastId, right, right?.id,
      parent, null, parentSub, content);
  item.integrate(transaction, 0);
  return item;
}

Value? _typeListGet(AbstractType type, int index) {
  final marker = findMarker(type, index);
  var n = type.start;
  if (marker != null) {
    n = marker.p;
    index -= marker.index;
  }
  for (; n != null; n = n.right) {
    if (!n.deleted && n.countable) {
      if (index < n.length) return n.content.at(index);
      index -= n.length;
    }
  }
  return null;
}

void _typeListInsertAfter(
    Transaction transaction, AbstractType parent, Item? referenceItem, List<Value> content) {
  var left = referenceItem;
  final right = referenceItem == null ? parent.start : referenceItem.right;
  var jsonContent = <Value>[];
  for (var i = 0; i < content.length; i++) {
    final c = content[i];
    if (c is AbstractType) {
      if (jsonContent.isNotEmpty) {
        left = _insertItem(transaction, parent, left, right, null, ContentAny(jsonContent));
        jsonContent = [];
      }
      left = _insertItem(transaction, parent, left, right, null, ContentType(c));
    } else {
      jsonContent.add(c);
    }
  }
  if (jsonContent.isNotEmpty) {
    _insertItem(transaction, parent, left, right, null, ContentAny(jsonContent));
  }
}

void _typeListInsert(Transaction transaction, AbstractType parent, int index, List<Value> content) {
  if (index > parent.length) throw RangeError('Length exceeded!');
  final searchMarker = parent.searchMarker;
  if (index == 0) {
    if (searchMarker != null) updateMarkerChanges(searchMarker, index, content.length);
    return _typeListInsertAfter(transaction, parent, null, content);
  }
  final startIndex = index;
  final marker = findMarker(parent, index);
  var n = parent.start;
  if (marker != null) {
    final p = marker.p;
    n = p;
    index -= marker.index;
    if (index == 0) {
      // the left item that is not deleted, so that index can decrease
      final prev = n = p.prev;
      index += prev != null && prev.countable && !prev.deleted ? prev.length : 0;
    }
  }
  for (; n != null; n = n.right) {
    if (!n.deleted && n.countable) {
      if (index <= n.length) {
        if (index < n.length) {
          // insert in between
          transaction.doc.store.getItemCleanStart(transaction, ID(n.id.client, n.id.clock + index));
        }
        break;
      }
      index -= n.length;
    }
  }
  if (searchMarker != null) updateMarkerChanges(searchMarker, startIndex, content.length);
  _typeListInsertAfter(transaction, parent, n, content);
}

void _typeListDelete(Transaction transaction, AbstractType parent, int index, int length) {
  if (length == 0) return;
  final store = transaction.doc.store;
  final startIndex = index;
  final startLength = length;
  final marker = findMarker(parent, index);
  var n = parent.start;
  if (marker != null) {
    n = marker.p;
    index -= marker.index;
  }
  // find the first item to delete
  for (; n != null && index > 0; n = n.right) {
    if (!n.deleted && n.countable) {
      if (index < n.length) store.getItemCleanStart(transaction, ID(n.id.client, n.id.clock + index));
      index -= n.length;
    }
  }
  // delete items until done
  while (length > 0 && n != null) {
    if (!n.deleted) {
      if (length < n.length) store.getItemCleanStart(transaction, ID(n.id.client, n.id.clock + length));
      n.delete(transaction);
      length -= n.length;
    }
    n = n.right;
  }
  if (length > 0) throw RangeError('Length exceeded!');
  final searchMarker = parent.searchMarker;
  if (searchMarker != null) updateMarkerChanges(searchMarker, startIndex, -startLength + length);
}

final class YMap extends AbstractType {
  /// The entries set before the map is part of a document.
  Map<String, Value>? _prelimContent = {};

  @override
  int get typeRef => 1;

  @override
  void integrate(Doc doc, Item? item) {
    super.integrate(doc, item);
    _prelimContent!.forEach(set);
    _prelimContent = null;
  }

  @override
  void callObserver(Transaction transaction, Set<String?> parentSubs) =>
      _callTypeObservers(this, transaction, YEvent(this, transaction, parentSubs, false));

  void set(String key, Value value) {
    final doc = this.doc;
    if (doc == null) {
      _prelimContent![key] = value;
      return;
    }
    transact(doc, (transaction) {
      _insertItem(transaction, this, map[key], null, key,
          value is AbstractType ? ContentType(value) : ContentAny([value]));
    });
  }

  void delete(String key) {
    final doc = this.doc;
    if (doc == null) {
      _prelimContent!.remove(key);
      return;
    }
    transact(doc, (transaction) => map[key]?.delete(transaction));
  }

  /// The value of [key], or null for undefined.
  Value? get(String key) {
    final item = map[key];
    return item != null && !item.deleted ? item.content.at(item.length - 1) : null;
  }

  List<String> keys() {
    final keys = <String>[];
    map.forEach((key, item) {
      if (!item.deleted) keys.add(key);
    });
    return keys;
  }
}

final class YArray extends AbstractType {
  /// The elements inserted before the array is part of a document.
  List<Value>? _prelimContent = [];

  @override
  final List<ArraySearchMarker> searchMarker = [];

  @override
  int get typeRef => 0;

  @override
  void integrate(Doc doc, Item? item) {
    super.integrate(doc, item);
    insert(0, _prelimContent!);
    _prelimContent = null;
  }

  @override
  void callObserver(Transaction transaction, Set<String?> parentSubs) {
    super.callObserver(transaction, parentSubs);
    _callTypeObservers(this, transaction, YEvent(this, transaction, null, false));
  }

  void insert(int index, List<Value> content) {
    final doc = this.doc;
    if (doc == null) {
      _prelimContent!.insertAll(index, content);
      return;
    }
    transact(doc, (transaction) => _typeListInsert(transaction, this, index, content));
  }

  void delete(int index, int length) {
    final doc = this.doc;
    if (doc == null) {
      _prelimContent!.removeRange(index, index + length);
      return;
    }
    transact(doc, (transaction) => _typeListDelete(transaction, this, index, length));
  }

  Value? get(int index) => _typeListGet(this, index);

  List<T> mapValues<T>(T Function(Value) f) {
    final result = <T>[];
    for (var n = start; n != null; n = n.right) {
      if (n.countable && !n.deleted) {
        final content = n.content;
        for (var i = 0; i < n.length; i++) {
          result.add(f(content.at(i)));
        }
      }
    }
    return result;
  }
}

/// A position in a text: between two items, with the number of characters before it.
class ItemTextListPosition {
  Item? left;
  Item? right;
  int index;

  ItemTextListPosition(this.left, this.right, this.index);

  void forward() {
    final right = this.right!;
    if (!right.deleted) index += right.length;
    left = right;
    this.right = right.right;
  }
}

ItemTextListPosition _findNextPosition(Transaction transaction, ItemTextListPosition pos, int count) {
  for (var right = pos.right; right != null && count > 0; right = pos.right) {
    if (!right.deleted) {
      if (count < right.length) {
        // split right
        transaction.doc.store.getItemCleanStart(transaction, ID(right.id.client, right.id.clock + count));
      }
      pos.index += right.length;
      count -= right.length;
    }
    pos.left = right;
    pos.right = right.right;
  }
  return pos;
}

ItemTextListPosition _findPosition(Transaction transaction, AbstractType parent, int index) {
  final marker = findMarker(parent, index);
  if (marker != null) {
    final pos = ItemTextListPosition(marker.p.left, marker.p, marker.index);
    return _findNextPosition(transaction, pos, index - marker.index);
  }
  return _findNextPosition(transaction, ItemTextListPosition(null, parent.start, 0), index);
}

/// The walks of minimizeAttributeChanges and insertNegatedAttributes when no attribute is set:
/// past the deleted items.
void _skipDeleted(ItemTextListPosition pos) {
  for (var right = pos.right; right != null && right.deleted; right = pos.right) {
    pos.forward();
  }
}

void _insertText(Transaction transaction, YText parent, ItemTextListPosition pos, String text) {
  _skipDeleted(pos);
  final content = ContentString(text);
  updateMarkerChanges(parent.searchMarker, pos.index, content.length);
  pos.right = _insertItem(transaction, parent, pos.left, pos.right, null, content);
  pos.forward();
  _skipDeleted(pos);
}

/// cleanupFormattingGap: looks for formatting between [start] and the next visible character. This
/// port has no formatting contents, so it only walks and finds nothing to clean up.
int _cleanupFormattingGap(Item start) {
  Item? end = start;
  while (end != null && (!end.countable || end.deleted)) {
    end = end.right;
  }
  var cleanups = 0;
  for (Item? n = start; n != null && !identical(n, end); n = n.right) {
    if (!n.deleted && !n.countable) cleanups++;
  }
  return cleanups;
}

void _deleteText(Transaction transaction, YText parent, ItemTextListPosition pos, int length) {
  final startLength = length;
  final start = pos.right;
  for (var right = start; length > 0 && right != null; right = pos.right) {
    if (!right.deleted) {
      if (length < right.length) {
        transaction.doc.store.getItemCleanStart(transaction, ID(right.id.client, right.id.clock + length));
      }
      length -= right.length;
      right.delete(transaction);
    }
    pos.forward();
  }
  if (start != null && _cleanupFormattingGap(start) > 0) throw StateError('unexpected formatting');
  updateMarkerChanges(parent.searchMarker, pos.index, -startLength + length);
}

final class YText extends AbstractType {
  @override
  final List<ArraySearchMarker> searchMarker = [];

  @override
  int get typeRef => 2;

  @override
  void callObserver(Transaction transaction, Set<String?> parentSubs) {
    super.callObserver(transaction, parentSubs);
    final keysChanged = <String?>{};
    var childListChanged = false;
    for (final sub in parentSubs) {
      if (sub == null) {
        childListChanged = true;
      } else {
        keysChanged.add(sub);
      }
    }
    _callTypeObservers(this, transaction, YEvent(this, transaction, keysChanged, childListChanged));
  }

  void insert(int index, String text) {
    if (text.isEmpty) return;
    transact(doc!, (transaction) => _insertText(transaction, this, _findPosition(transaction, this, index), text));
  }

  void delete(int index, int length) {
    if (length == 0) return;
    transact(
        doc!, (transaction) => _deleteText(transaction, this, _findPosition(transaction, this, index), length));
  }

  @override
  String toString() {
    var str = '';
    for (var n = start; n != null; n = n.right) {
      if (!n.deleted && n.countable) {
        final content = n.content;
        if (content is ContentString) str += content.str;
      }
    }
    return str;
  }
}
