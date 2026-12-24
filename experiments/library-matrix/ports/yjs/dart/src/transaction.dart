// yjs/src/utils/Transaction.js

import 'delete_set.dart';
import 'doc.dart';
import 'lib0.dart';
import 'store.dart';
import 'structs.dart';
import 'types.dart';
import 'updates.dart';

class Transaction {
  final Doc doc;
  final DeleteSet deleteSet = DeleteSet();
  final Map<int, int> beforeState;
  Map<int, int> afterState = {};

  /// The types that changed, with the keys that changed; null stands for the list.
  final Map<AbstractType, Set<String?>> changed = Map.identity();

  /// The events of the changed types, for each of their parents.
  final Map<AbstractType, List<YEvent>> changedParentTypes = Map.identity();
  final List<Item> mergeStructs = [];
  final String? origin;
  bool local;

  Transaction(this.doc, this.origin, this.local) : beforeState = doc.store.getStateVector();
}

bool _writeUpdateMessage(Encoder encoder, Transaction transaction) {
  final beforeState = transaction.beforeState;
  if (transaction.deleteSet.clients.isEmpty &&
      !transaction.afterState.entries.any((entry) => beforeState[entry.key] != entry.value)) {
    return false;
  }
  transaction.deleteSet.sortAndMerge();
  writeClientsStructs(encoder, transaction.doc.store, beforeState);
  transaction.deleteSet.write(encoder);
  return true;
}

void addChangedTypeToTransaction(Transaction transaction, AbstractType type, String? parentSub) {
  final item = type.item;
  if (item == null || (item.id.clock < (transaction.beforeState[item.id.client] ?? 0) && !item.deleted)) {
    (transaction.changed[type] ??= {}).add(parentSub);
  }
}

/// Merges the struct at [pos] with the ones to its left. Returns how many were merged.
int _tryToMergeWithLefts(List<Struct> structs, int pos) {
  var right = structs[pos];
  var i = pos;
  while (i > 0) {
    final left = structs[i - 1];
    if (left.deleted != right.deleted || !left.mergeWith(right)) break;
    if (right is Item) {
      final parentSub = right.parentSub;
      if (parentSub != null) {
        final map = right.parent!.map;
        if (identical(map[parentSub], right)) map[parentSub] = left as Item;
      }
    }
    right = left;
    i--;
  }
  final merged = pos - i;
  if (merged > 0) structs.removeRange(pos + 1 - merged, pos + 1);
  return merged;
}

void _tryGcDeleteSet(DeleteSet ds, StructStore store) {
  ds.clients.forEach((client, deleteItems) {
    final structs = store.clients[client]!;
    for (var di = deleteItems.length - 1; di >= 0; di--) {
      final deleteItem = deleteItems[di];
      final end = deleteItem.clock + deleteItem.len;
      for (var si = findIndexSS(structs, deleteItem.clock); si < structs.length; si++) {
        final struct = structs[si];
        if (struct.id.clock >= end) break;
        if (struct is Item && struct.deleted && !struct.keep) struct.gc(store, false);
      }
    }
  });
}

void _tryMergeDeleteSet(DeleteSet ds, StructStore store) {
  // from right to left, so that no merge target is missed
  ds.clients.forEach((client, deleteItems) {
    final structs = store.clients[client]!;
    for (var di = deleteItems.length - 1; di >= 0; di--) {
      final deleteItem = deleteItems[di];
      // start with the struct next to the last deleted one
      final next = 1 + findIndexSS(structs, deleteItem.clock + deleteItem.len - 1);
      var si = next < structs.length ? next : structs.length - 1;
      while (si > 0 && structs[si].id.clock >= deleteItem.clock) {
        si -= 1 + _tryToMergeWithLefts(structs, si);
      }
    }
  });
}

void _cleanupTransactions(List<Transaction> transactionCleanups, int i) {
  if (i >= transactionCleanups.length) return;
  final transaction = transactionCleanups[i];
  final doc = transaction.doc;
  final store = doc.store;
  final ds = transaction.deleteSet;
  final mergeStructs = transaction.mergeStructs;
  ds.sortAndMerge();
  transaction.afterState = store.getStateVector();
  doc.emit('beforeObserverCalls');
  transaction.changed.forEach((type, subs) {
    final item = type.item;
    if (item == null || !item.deleted) type.callObserver(transaction, subs);
  });
  doc.emit('afterTransaction');
  // Replace deleted contents; this is where content is really removed.
  _tryGcDeleteSet(ds, store);
  _tryMergeDeleteSet(ds, store);
  // merge the new structs of every client
  transaction.afterState.forEach((client, clock) {
    final beforeClock = transaction.beforeState[client] ?? 0;
    if (beforeClock != clock) {
      final structs = store.clients[client]!;
      final found = findIndexSS(structs, beforeClock);
      final firstChangePos = found > 1 ? found : 1;
      for (var pos = structs.length - 1; pos >= firstChangePos;) {
        pos -= 1 + _tryToMergeWithLefts(structs, pos);
      }
    }
  });
  // merge what was split
  for (var m = mergeStructs.length - 1; m >= 0; m--) {
    final id = mergeStructs[m].id;
    final structs = store.clients[id.client]!;
    final pos = findIndexSS(structs, id.clock);
    if (pos + 1 < structs.length) {
      if (_tryToMergeWithLefts(structs, pos + 1) > 1) continue; // both are merged already
    }
    if (pos > 0) _tryToMergeWithLefts(structs, pos);
  }
  if (!transaction.local && transaction.afterState[doc.clientID] != transaction.beforeState[doc.clientID]) {
    throw StateError('another client uses this client id');
  }
  doc.emit('afterTransactionCleanup');
  if (doc.observers.containsKey('update')) {
    final encoder = Encoder(doc.scratch);
    if (_writeUpdateMessage(encoder, transaction)) {
      doc.emit('update', encoder.toUint8List(), transaction.origin);
    }
  }
  if (transactionCleanups.length <= i + 1) {
    doc.transactionCleanups = [];
    doc.emit('afterAllTransactions');
  } else {
    _cleanupTransactions(transactionCleanups, i + 1);
  }
}

/// Runs [f] in the current transaction of [doc], or in a new one, which is cleaned up and
/// broadcast when [f] returns.
void transact(Doc doc, void Function(Transaction) f, [String? origin, bool local = true]) {
  final transactionCleanups = doc.transactionCleanups;
  var transaction = doc.transaction;
  final initialCall = transaction == null;
  if (transaction == null) {
    doc.transaction = transaction = Transaction(doc, origin, local);
    transactionCleanups.add(transaction);
    if (transactionCleanups.length == 1) doc.emit('beforeAllTransactions');
    doc.emit('beforeTransaction');
  }
  f(transaction);
  if (initialCall) {
    final finishCleanup = identical(transaction, transactionCleanups[0]);
    doc.transaction = null;
    // Otherwise an observer started this one, and the loop that called it cleans it up.
    if (finishCleanup) _cleanupTransactions(transactionCleanups, 0);
  }
}
