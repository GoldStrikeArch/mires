// yjs/src/utils/Doc.js

import 'dart:typed_data';

import 'lib0.dart';
import 'store.dart';
import 'transaction.dart';
import 'types.dart';

/// Receives an event; only `update` has arguments.
typedef Listener = void Function(Uint8List? update, String? origin);

class Doc {
  final int clientID;
  final Scratch scratch;
  final Map<String, AbstractType> share = {};
  final StructStore store = StructStore();
  final Map<String, List<Listener>> observers = {};
  Transaction? transaction;
  List<Transaction> transactionCleanups = [];

  /// Orders the uses of the search markers. It is global in Yjs; only markers of the same type are
  /// compared, so one counter per document gives the same order.
  int searchMarkerTimestamp = 0;

  Doc(this.clientID, this.scratch);

  void on(String name, Listener f) => (observers[name] ??= []).add(f);

  void emit(String name, [Uint8List? update, String? origin]) {
    final listeners = observers[name];
    if (listeners != null) {
      for (var i = 0; i < listeners.length; i++) {
        listeners[i](update, origin);
      }
    }
  }

  T _define<T extends AbstractType>(String name, T Function() create) {
    final existing = share[name];
    if (existing is T) return existing;
    if (existing != null) throw StateError('Type with the name $name has another constructor');
    final type = create()..integrate(this, null);
    share[name] = type;
    return type;
  }

  YText getText(String name) => _define(name, YText.new);

  YArray getArray(String name) => _define(name, YArray.new);

  YMap getMap(String name) => _define(name, YMap.new);

  /// The root type an update names. The program opens every root type before it applies an update.
  AbstractType get(String name) => share[name] ?? (throw StateError('unknown root type $name'));

  String findRootTypeKey(AbstractType type) {
    for (final entry in share.entries) {
      if (identical(entry.value, type)) return entry.key;
    }
    throw StateError('not a root type');
  }
}
