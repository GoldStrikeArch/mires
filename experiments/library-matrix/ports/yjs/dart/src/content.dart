// The contents of an item: yjs/src/structs/Content*.js.

import 'lib0.dart';
import 'store.dart';
import 'structs.dart';
import 'transaction.dart';
import 'types.dart';
import 'value.dart';

abstract class Content {
  /// The number the format gives this kind of content.
  int get ref;
  int get length;
  bool get isCountable;

  /// `getContent()[index]`
  Value at(int index);

  /// Cuts this content at [offset] and returns the right part.
  Content splice(int offset);

  /// Appends [right] if it is of the same kind and that kind can be merged.
  bool mergeWith(Content right);
  void integrate(Transaction transaction, Item item) {}
  void delete(Transaction transaction) {}
  void gc(StructStore store) {}
  void write(Encoder encoder, int offset);
}

final class ContentString extends Content {
  String str;

  ContentString(this.str);

  @override
  int get ref => 4;

  @override
  int get length => str.length;

  @override
  bool get isCountable => true;

  @override
  Value at(int index) => StringValue(str[index]);

  @override
  ContentString splice(int offset) {
    final right = ContentString(str.substring(offset));
    str = str.substring(0, offset);
    final last = str.codeUnitAt(offset - 1);
    if (last >= 0xd800 && last <= 0xdbff) {
      // The split went through a surrogate pair: replace both halves with U+FFFD.
      str = '${str.substring(0, offset - 1)}\ufffd';
      right.str = '\ufffd${right.str.substring(1)}';
    }
    return right;
  }

  @override
  bool mergeWith(Content right) {
    if (right is! ContentString) return false;
    str += right.str;
    return true;
  }

  @override
  void write(Encoder encoder, int offset) => encoder.writeVarString(offset == 0 ? str : str.substring(offset));
}

final class ContentAny extends Content {
  List<Value> arr;

  ContentAny(this.arr);

  @override
  int get ref => 8;

  @override
  int get length => arr.length;

  @override
  bool get isCountable => true;

  @override
  Value at(int index) => arr[index];

  @override
  ContentAny splice(int offset) {
    final right = ContentAny(arr.sublist(offset));
    arr = arr.sublist(0, offset);
    return right;
  }

  @override
  bool mergeWith(Content right) {
    if (right is! ContentAny) return false;
    arr = arr + right.arr;
    return true;
  }

  @override
  void write(Encoder encoder, int offset) {
    final length = arr.length;
    encoder.writeVarUint(length - offset);
    for (var i = offset; i < length; i++) {
      encoder.writeAny(arr[i]);
    }
  }
}

final class ContentDeleted extends Content {
  @override
  int length;

  ContentDeleted(this.length);

  @override
  int get ref => 1;

  @override
  bool get isCountable => false;

  @override
  Value at(int index) => const UndefinedValue();

  @override
  ContentDeleted splice(int offset) {
    final right = ContentDeleted(length - offset);
    length = offset;
    return right;
  }

  @override
  bool mergeWith(Content right) {
    if (right is! ContentDeleted) return false;
    length += right.length;
    return true;
  }

  @override
  void integrate(Transaction transaction, Item item) {
    transaction.deleteSet.add(item.id.client, item.id.clock, length);
    item.markDeleted();
  }

  @override
  void write(Encoder encoder, int offset) => encoder.writeVarUint(length - offset);
}

final class ContentType extends Content {
  final AbstractType type;

  ContentType(this.type);

  @override
  int get ref => 7;

  @override
  int get length => 1;

  @override
  bool get isCountable => true;

  @override
  Value at(int index) => type;

  @override
  Content splice(int offset) => throw UnsupportedError('a shared type cannot be split');

  @override
  bool mergeWith(Content right) => false;

  @override
  void integrate(Transaction transaction, Item item) => type.integrate(transaction.doc, item);

  @override
  void delete(Transaction transaction) {
    for (var item = type.start; item != null; item = item.right) {
      _deleteChild(transaction, item);
    }
    type.map.forEach((_, item) => _deleteChild(transaction, item));
    transaction.changed.remove(type);
  }

  static void _deleteChild(Transaction transaction, Item item) {
    if (!item.deleted) {
      item.delete(transaction);
    } else if (item.id.clock < (transaction.beforeState[item.id.client] ?? 0)) {
      // It is deleted already and not in the transaction's delete set, but it is collected with
      // its parent, so it may have to be merged.
      transaction.mergeStructs.add(item);
    }
  }

  @override
  void gc(StructStore store) {
    for (var item = type.start; item != null; item = item.right) {
      item.gc(store, true);
    }
    type.start = null;
    type.map.forEach((_, last) {
      for (Item? item = last; item != null; item = item.left) {
        item.gc(store, true);
      }
    });
    type.map = {};
  }

  @override
  void write(Encoder encoder, int offset) => encoder.writeVarUint(type.typeRef);
}

Content readItemContent(Decoder decoder, int info) {
  switch (info & 0x1f) {
    case 1:
      return ContentDeleted(decoder.readVarUint());
    case 4:
      return ContentString(decoder.readVarString());
    case 7:
      return ContentType(createType(decoder.readVarUint()));
    case 8:
      final length = decoder.readVarUint();
      final arr = <Value>[];
      for (var i = 0; i < length; i++) {
        arr.add(decoder.readAny());
      }
      return ContentAny(arr);
    default:
      throw StateError('Unexpected content');
  }
}
