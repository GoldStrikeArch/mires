// ID, AbstractStruct, GC and Item of yjs/src/structs.

import 'content.dart';
import 'delete_set.dart';
import 'lib0.dart';
import 'store.dart';
import 'transaction.dart';
import 'types.dart';

class ID {
  final int client;
  int clock;

  ID(this.client, this.clock);
}

bool compareIDs(ID? a, ID? b) =>
    identical(a, b) || (a != null && b != null && a.client == b.client && a.clock == b.clock);

abstract class Struct {
  final ID id;
  int length;

  Struct(this.id, this.length);

  bool get deleted;

  /// Merges [right] into this struct if they are contiguous.
  bool mergeWith(Struct right);

  void write(Encoder encoder, int offset);

  /// The client whose structs must be integrated first, or null; then the ids of this struct are
  /// resolved.
  int? getMissing(Transaction transaction, StructStore store);

  void integrate(Transaction transaction, int offset);
}

final class GC extends Struct {
  GC(super.id, super.length);

  @override
  bool get deleted => true;

  @override
  bool mergeWith(Struct right) {
    if (right is! GC) return false;
    length += right.length;
    return true;
  }

  @override
  void integrate(Transaction transaction, int offset) {
    if (offset > 0) {
      id.clock += offset;
      length -= offset;
    }
    transaction.doc.store.addStruct(this);
  }

  @override
  void write(Encoder encoder, int offset) {
    encoder.write(0);
    encoder.writeVarUint(length - offset);
  }

  @override
  int? getMissing(Transaction transaction, StructStore store) => null;
}

const _keep = 1, _countable = 2, _deleted = 4, _marker = 8;

final class Item extends Struct {
  /// The item that was originally to the left.
  ID? origin;
  Item? left;
  Item? right;

  /// The item that was originally to the right.
  ID? rightOrigin;

  /// The type that holds the item. Until [getMissing] resolves it, a decoded item has [parentId].
  AbstractType? parent;
  ID? parentId;

  /// The key in a map, or null for an element of a list.
  String? parentSub;

  /// Set by an undo manager only.
  ID? redone;
  Content content;
  int info;

  Item(ID id, this.left, this.origin, this.right, this.rightOrigin, this.parent, this.parentId,
      this.parentSub, this.content)
      : info = content.isCountable ? _countable : 0,
        super(id, content.length);

  bool get marker => (info & _marker) > 0;

  set marker(bool isMarked) {
    if (((info & _marker) > 0) != isMarked) info ^= _marker;
  }

  bool get keep => (info & _keep) > 0;

  set keep(bool doKeep) {
    if (keep != doKeep) info ^= _keep;
  }

  bool get countable => (info & _countable) > 0;

  @override
  bool get deleted => (info & _deleted) > 0;

  void markDeleted() => info |= _deleted;

  ID get lastId => length == 1 ? id : ID(id.client, id.clock + length - 1);

  /// The previous item that is not deleted.
  Item? get prev {
    var n = left;
    while (n != null && n.deleted) {
      n = n.left;
    }
    return n;
  }

  @override
  int? getMissing(Transaction transaction, StructStore store) {
    final origin = this.origin, rightOrigin = this.rightOrigin, parentId = this.parentId;
    final client = id.client;
    if (origin != null && origin.client != client && origin.clock >= store.getState(origin.client)) {
      return origin.client;
    }
    if (rightOrigin != null &&
        rightOrigin.client != client &&
        rightOrigin.clock >= store.getState(rightOrigin.client)) {
      return rightOrigin.client;
    }
    if (parentId != null && client != parentId.client && parentId.clock >= store.getState(parentId.client)) {
      return parentId.client;
    }
    // All missing ids are here, now find the items. A neighbour that was collected takes this item
    // with it: without a parent it is integrated as a GC.
    var isCollected = false;
    if (origin != null) {
      final struct = store.getItemCleanEnd(transaction, origin);
      if (struct is Item) {
        left = struct;
        this.origin = struct.lastId;
      } else {
        isCollected = true;
      }
    }
    if (rightOrigin != null) {
      final struct = store.getItemCleanStart(transaction, rightOrigin);
      if (struct is Item) {
        right = struct;
        this.rightOrigin = struct.id;
      } else {
        isCollected = true;
      }
    }
    if (isCollected) {
      parent = null;
    } else if (parentId != null) {
      // The parent has no type any more when it was deleted and collected.
      final parentItem = store.find(parentId);
      final content = parentItem is Item ? parentItem.content : null;
      parent = content is ContentType ? content.type : null;
    } else if (parent == null) {
      final neighbour = left ?? right;
      if (neighbour != null) {
        parent = neighbour.parent;
        parentSub = neighbour.parentSub;
      }
    }
    this.parentId = null;
    return null;
  }

  @override
  void integrate(Transaction transaction, int offset) {
    final store = transaction.doc.store;
    if (offset > 0) {
      id.clock += offset;
      final struct = store.getItemCleanEnd(transaction, ID(id.client, id.clock - 1));
      this.left = struct as Item;
      origin = struct.lastId;
      content = content.splice(offset);
      length -= offset;
    }
    final parent = this.parent;
    if (parent == null) {
      // Without a parent, a GC takes the item's place.
      GC(id, length).integrate(transaction, 0);
      return;
    }
    final parentSub = this.parentSub;
    var left = this.left;
    var right = this.right;
    if ((left == null && (right == null || right.left != null)) ||
        (left != null && !identical(left.right, right))) {
      // Set o to the first conflicting item.
      Item? o;
      if (left != null) {
        o = left.right;
      } else if (parentSub != null) {
        o = _leftmost(parent.map[parentSub]);
      } else {
        o = parent.start;
      }
      final conflictingItems = Set<Struct>.identity();
      final itemsBeforeOrigin = Set<Struct>.identity();
      // Let c in conflictingItems, b in itemsBeforeOrigin
      // ***{origin}bbbb{this}{c,b}{c,b}{o}***
      // Note that conflictingItems is a subset of itemsBeforeOrigin
      while (o != null && !identical(o, right)) {
        itemsBeforeOrigin.add(o);
        conflictingItems.add(o);
        final otherOrigin = o.origin;
        if (compareIDs(origin, otherOrigin)) {
          // case 1
          if (o.id.client < id.client) {
            left = o;
            conflictingItems.clear();
          } else if (compareIDs(rightOrigin, o.rightOrigin)) {
            // Both have the same integration points: the id decides which comes first.
            break;
          }
        } else if (otherOrigin != null && itemsBeforeOrigin.contains(store.find(otherOrigin))) {
          // case 2
          if (!conflictingItems.contains(store.find(otherOrigin))) {
            left = o;
            conflictingItems.clear();
          }
        } else {
          break;
        }
        o = o.right;
      }
      this.left = left;
    }
    // Reconnect left and right, and update the parent's map or start.
    if (left != null) {
      right = left.right;
      left.right = this;
    } else if (parentSub != null) {
      right = _leftmost(parent.map[parentSub]);
    } else {
      right = parent.start;
      parent.start = this;
    }
    this.right = right;
    if (right != null) {
      right.left = this;
    } else if (parentSub != null) {
      // This is the current value of the key; the one before it goes.
      parent.map[parentSub] = this;
      if (left != null) left.delete(transaction);
    }
    if (parentSub == null && countable && !deleted) parent.length += length;
    store.addStruct(this);
    content.integrate(transaction, this);
    addChangedTypeToTransaction(transaction, parent, parentSub);
    final parentItem = parent.item;
    if ((parentItem != null && parentItem.deleted) || (parentSub != null && right != null)) {
      // The parent is deleted, or this is not the current value of the key.
      delete(transaction);
    }
  }

  static Item? _leftmost(Item? item) {
    if (item == null) return null;
    var o = item;
    for (var left = o.left; left != null; left = o.left) {
      o = left;
    }
    return o;
  }

  @override
  bool mergeWith(Struct right) {
    if (right is Item &&
        compareIDs(right.origin, lastId) &&
        identical(this.right, right) &&
        compareIDs(rightOrigin, right.rightOrigin) &&
        id.client == right.id.client &&
        id.clock + length == right.id.clock &&
        deleted == right.deleted &&
        redone == null &&
        right.redone == null &&
        content.mergeWith(right.content)) {
      final searchMarker = parent!.searchMarker;
      if (searchMarker != null) {
        for (var i = 0; i < searchMarker.length; i++) {
          final marker = searchMarker[i];
          if (identical(marker.p, right)) {
            // right is about to be forgotten
            marker.p = this;
            if (!deleted && countable) marker.index -= length;
          }
        }
      }
      if (right.keep) keep = true;
      final next = this.right = right.right;
      if (next != null) next.left = this;
      length += right.length;
      return true;
    }
    return false;
  }

  void delete(Transaction transaction) {
    if (!deleted) {
      final parent = this.parent!;
      if (countable && parentSub == null) parent.length -= length;
      markDeleted();
      transaction.deleteSet.add(id.client, id.clock, length);
      addChangedTypeToTransaction(transaction, parent, parentSub);
      content.delete(transaction);
    }
  }

  void gc(StructStore store, bool parentGCd) {
    if (!deleted) throw StateError('only deleted items are collected');
    content.gc(store);
    if (parentGCd) {
      store.replaceStruct(this, GC(id, length));
    } else {
      content = ContentDeleted(length);
    }
  }

  @override
  void write(Encoder encoder, int offset) {
    final origin = offset > 0 ? ID(id.client, id.clock + offset - 1) : this.origin;
    final rightOrigin = this.rightOrigin;
    final parentSub = this.parentSub;
    encoder.write((content.ref & 0x1f) |
        (origin == null ? 0 : 0x80) |
        (rightOrigin == null ? 0 : 0x40) |
        (parentSub == null ? 0 : 0x20));
    if (origin != null) encoder.writeId(origin);
    if (rightOrigin != null) encoder.writeId(rightOrigin);
    if (origin == null && rightOrigin == null) {
      final parent = this.parent!;
      final parentItem = parent.item;
      if (parentItem == null) {
        // a root type: write its key
        encoder.writeParentInfo(true);
        encoder.writeVarString(parent.doc!.findRootTypeKey(parent));
      } else {
        encoder.writeParentInfo(false);
        encoder.writeId(parentItem.id);
      }
      if (parentSub != null) encoder.writeVarString(parentSub);
    }
    content.write(encoder, offset);
  }
}

/// Splits [leftItem] at [diff] and returns the right part, which the caller puts into the store.
Item splitItem(Transaction transaction, Item leftItem, int diff) {
  final client = leftItem.id.client, clock = leftItem.id.clock;
  final parent = leftItem.parent, parentSub = leftItem.parentSub;
  final rightItem = Item(ID(client, clock + diff), leftItem, ID(client, clock + diff - 1), leftItem.right,
      leftItem.rightOrigin, parent, null, parentSub, leftItem.content.splice(diff));
  if (leftItem.deleted) rightItem.markDeleted();
  if (leftItem.keep) rightItem.keep = true;
  final redone = leftItem.redone;
  if (redone != null) rightItem.redone = ID(redone.client, redone.clock + diff);
  // The left item keeps its rightOrigin; changing it would break syncing.
  leftItem.right = rightItem;
  final next = rightItem.right;
  if (next != null) next.left = rightItem;
  transaction.mergeStructs.add(rightItem);
  if (parentSub != null && next == null) parent!.map[parentSub] = rightItem;
  leftItem.length = diff;
  return rightItem;
}
