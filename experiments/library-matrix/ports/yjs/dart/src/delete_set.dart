// yjs/src/utils/DeleteSet.js

import 'lib0.dart';
import 'store.dart';
import 'structs.dart';
import 'transaction.dart';

class DeleteItem {
  final int clock;
  final int len;

  DeleteItem(this.clock, this.len);
}

class DeleteSet {
  final Map<int, List<DeleteItem>> clients = {};

  DeleteSet();

  /// The ranges of deleted structs of a store.
  factory DeleteSet.fromStructStore(StructStore store) {
    final ds = DeleteSet();
    store.clients.forEach((client, structs) {
      final dsitems = <DeleteItem>[];
      for (var i = 0; i < structs.length; i++) {
        final struct = structs[i];
        if (struct.deleted) {
          final clock = struct.id.clock;
          var len = struct.length;
          while (i + 1 < structs.length) {
            final next = structs[i + 1];
            if (!next.deleted) break;
            len += next.length;
            i++;
          }
          dsitems.add(DeleteItem(clock, len));
        }
      }
      if (dsitems.isNotEmpty) ds.clients[client] = dsitems;
    });
    return ds;
  }

  void add(int client, int clock, int length) {
    (clients[client] ??= []).add(DeleteItem(clock, length));
  }

  void sortAndMerge() {
    clients.forEach((_, dels) {
      // Not stable, which only reorders ranges that start at the same clock; those are merged.
      dels.sort((a, b) => a.clock - b.clock);
      // i is the current item, j the position after the last one that is kept
      var j = 1;
      for (var i = 1; i < dels.length; i++) {
        final left = dels[j - 1];
        final right = dels[i];
        if (left.clock + left.len >= right.clock) {
          final len = right.clock + right.len - left.clock;
          dels[j - 1] = DeleteItem(left.clock, left.len > len ? left.len : len);
        } else {
          if (j < i) dels[j] = right;
          j++;
        }
      }
      dels.length = j;
    });
  }

  void write(Encoder encoder) {
    encoder.writeVarUint(clients.length);
    // higher client ids first, so that the result is deterministic
    final entries = clients.entries.toList()..sort((a, b) => b.key - a.key);
    for (final entry in entries) {
      final dsitems = entry.value;
      final len = dsitems.length;
      encoder.writeVarUint(entry.key);
      encoder.writeVarUint(len);
      for (var i = 0; i < len; i++) {
        final item = dsitems[i];
        encoder.writeVarUint(item.clock);
        encoder.writeVarUint(item.len);
      }
    }
  }
}

/// Deletes what an update says is deleted.
void readAndApplyDeleteSet(Decoder decoder, Transaction transaction, StructStore store) {
  final numClients = decoder.readVarUint();
  for (var c = 0; c < numClients; c++) {
    final client = decoder.readVarUint();
    final numberOfDeletes = decoder.readVarUint();
    final structs = store.clients[client] ?? const <Struct>[];
    final state = store.getState(client);
    for (var d = 0; d < numberOfDeletes; d++) {
      final clock = decoder.readVarUint();
      final clockEnd = clock + decoder.readVarUint();
      if (state < clockEnd) throw StateError('the update deletes structs that are missing');
      var index = findIndexSS(structs, clock);
      var struct = structs[index];
      // split the first item if necessary
      if (!struct.deleted && struct.id.clock < clock) {
        structs.insert(index + 1, splitItem(transaction, struct as Item, clock - struct.id.clock));
        index++;
      }
      while (index < structs.length) {
        struct = structs[index++];
        if (struct.id.clock >= clockEnd) break;
        if (!struct.deleted) {
          final item = struct as Item;
          if (clockEnd < item.id.clock + item.length) {
            structs.insert(index, splitItem(transaction, item, clockEnd - item.id.clock));
          }
          item.delete(transaction);
        }
      }
    }
  }
}
