// yjs/src/utils/StructStore.js

import 'structs.dart';
import 'transaction.dart';

/// Finds the struct that contains [clock] by a binary search whose first pivot is a guess.
int findIndexSS(List<Struct> structs, int clock) {
  var left = 0;
  var right = structs.length - 1;
  var mid = structs[right];
  var midclock = mid.id.clock;
  if (midclock == clock) return right;
  var midindex = ((clock / (midclock + mid.length - 1)) * right).floor();
  while (left <= right) {
    mid = structs[midindex];
    midclock = mid.id.clock;
    if (midclock <= clock) {
      if (clock < midclock + mid.length) return midindex;
      left = midindex + 1;
    } else {
      right = midindex - 1;
    }
    midindex = (left + right) >>> 1;
  }
  throw StateError('no struct has clock $clock');
}

class StructStore {
  final Map<int, List<Struct>> clients = {};

  /// The next expected clock of every client.
  Map<int, int> getStateVector() {
    final vector = <int, int>{};
    clients.forEach((client, structs) {
      final struct = structs[structs.length - 1];
      vector[client] = struct.id.clock + struct.length;
    });
    return vector;
  }

  int getState(int client) {
    final structs = clients[client];
    if (structs == null) return 0;
    final last = structs[structs.length - 1];
    return last.id.clock + last.length;
  }

  void addStruct(Struct struct) {
    var structs = clients[struct.id.client];
    if (structs == null) {
      clients[struct.id.client] = structs = [];
    } else {
      final last = structs[structs.length - 1];
      if (last.id.clock + last.length != struct.id.clock) throw StateError('a struct is missing');
    }
    structs.add(struct);
  }

  Struct find(ID id) {
    final structs = clients[id.client]!;
    return structs[findIndexSS(structs, id.clock)];
  }

  int _findIndexCleanStart(Transaction transaction, List<Struct> structs, int clock) {
    final index = findIndexSS(structs, clock);
    final struct = structs[index];
    if (struct.id.clock < clock && struct is Item) {
      structs.insert(index + 1, splitItem(transaction, struct, clock - struct.id.clock));
      return index + 1;
    }
    return index;
  }

  /// The struct that starts at [id]; an item that only contains it is split.
  Struct getItemCleanStart(Transaction transaction, ID id) {
    final structs = clients[id.client]!;
    return structs[_findIndexCleanStart(transaction, structs, id.clock)];
  }

  /// The struct that ends at [id]; an item that only contains it is split.
  Struct getItemCleanEnd(Transaction transaction, ID id) {
    final structs = clients[id.client]!;
    final index = findIndexSS(structs, id.clock);
    final struct = structs[index];
    if (id.clock != struct.id.clock + struct.length - 1 && struct is Item) {
      structs.insert(index + 1, splitItem(transaction, struct, id.clock - struct.id.clock + 1));
    }
    return struct;
  }

  void replaceStruct(Struct struct, Struct newStruct) {
    final structs = clients[struct.id.client]!;
    structs[findIndexSS(structs, struct.id.clock)] = newStruct;
  }
}
