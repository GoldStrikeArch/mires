// yjs/src/utils/encoding.js: writing and reading updates and state vectors.

import 'dart:typed_data';

import 'content.dart';
import 'delete_set.dart';
import 'doc.dart';
import 'lib0.dart';
import 'store.dart';
import 'structs.dart';
import 'transaction.dart';

void _writeStructs(Encoder encoder, List<Struct> structs, int client, int clock) {
  final firstClock = structs[0].id.clock;
  if (clock < firstClock) clock = firstClock; // make sure the first id exists
  final startNewStructs = findIndexSS(structs, clock);
  encoder.writeVarUint(structs.length - startNewStructs);
  encoder.writeVarUint(client);
  encoder.writeVarUint(clock);
  final firstStruct = structs[startNewStructs];
  firstStruct.write(encoder, clock - firstStruct.id.clock);
  for (var i = startNewStructs + 1; i < structs.length; i++) {
    structs[i].write(encoder, 0);
  }
}

/// Writes every struct that [stateVector] does not have.
void writeClientsStructs(Encoder encoder, StructStore store, Map<int, int> stateVector) {
  final sm = <int, int>{};
  stateVector.forEach((client, clock) {
    if (store.getState(client) > clock) sm[client] = clock;
  });
  store.getStateVector().forEach((client, _) {
    if (!stateVector.containsKey(client)) sm[client] = 0;
  });
  encoder.writeVarUint(sm.length);
  // Higher client ids first, which helps the conflict resolution.
  final entries = sm.entries.toList()..sort((a, b) => b.key - a.key);
  for (final entry in entries) {
    _writeStructs(encoder, store.clients[entry.key]!, entry.key, entry.value);
  }
}

/// The structs an update has for one client, and how many of them have been taken.
class _StructRefs {
  int i = 0;
  final List<Struct> refs;

  _StructRefs(this.refs);
}

Map<int, _StructRefs> _readClientsStructRefs(Decoder decoder, Doc doc) {
  final clientRefs = <int, _StructRefs>{};
  final numOfStateUpdates = decoder.readVarUint();
  for (var i = 0; i < numOfStateUpdates; i++) {
    final numberOfStructs = decoder.readVarUint();
    final refs = <Struct>[];
    final client = decoder.readVarUint();
    var clock = decoder.readVarUint();
    clientRefs[client] = _StructRefs(refs);
    for (var j = 0; j < numberOfStructs; j++) {
      final info = decoder.readUint8();
      if ((info & 0x1f) == 0) {
        final len = decoder.readVarUint();
        refs.add(GC(ID(client, clock), len));
        clock += len;
      } else {
        // An item without neighbours names its parent: a root type by its key, or an item.
        final cantCopyParentInfo = (info & 0xc0) == 0;
        final origin = (info & 0x80) != 0 ? decoder.readId() : null;
        final rightOrigin = (info & 0x40) != 0 ? decoder.readId() : null;
        final isRoot = cantCopyParentInfo && decoder.readParentInfo();
        final parent = isRoot ? doc.get(decoder.readVarString()) : null;
        final parentId = cantCopyParentInfo && !isRoot ? decoder.readId() : null;
        final parentSub = cantCopyParentInfo && (info & 0x20) != 0 ? decoder.readVarString() : null;
        final item = Item(ID(client, clock), null, origin, null, rightOrigin, parent, parentId, parentSub,
            readItemContent(decoder, info));
        refs.add(item);
        clock += item.length;
      }
    }
  }
  return clientRefs;
}

/// The structs of the highest client that has some left, or null.
_StructRefs? _getNextStructTarget(Map<int, _StructRefs> clientsStructRefs, List<int> ids) {
  while (ids.isNotEmpty) {
    final target = clientsStructRefs[ids[ids.length - 1]]!;
    if (target.refs.length != target.i) return target;
    ids.removeLast();
  }
  return null;
}

/// Integrates the structs of an update in causal order. Yjs keeps structs whose dependencies are
/// missing for later; here every update arrives after the ones it depends on.
void _integrateStructs(Transaction transaction, StructStore store, Map<int, _StructRefs> clientsStructRefs) {
  final stack = <Struct>[];
  // Take the higher id first: the lower id will probably not conflict with it.
  final clientsStructRefsIds = clientsStructRefs.keys.toList()..sort((a, b) => a - b);
  var curStructsTarget = _getNextStructTarget(clientsStructRefs, clientsStructRefsIds);
  if (curStructsTarget == null) return;
  var stackHead = curStructsTarget.refs[curStructsTarget.i++];
  // caching the state because it is used very often
  final state = <int, int>{};
  while (true) {
    final id = stackHead.id;
    final localClock = state[id.client] ??= store.getState(id.client);
    final offset = localClock - id.clock;
    if (offset < 0) throw StateError('an update of the same client is missing');
    final missing = stackHead.getMissing(transaction, store);
    if (missing != null) {
      stack.add(stackHead);
      // take the struct that has to come first
      final structRefs = clientsStructRefs[missing];
      if (structRefs == null || structRefs.refs.length == structRefs.i) {
        throw StateError('the update depends on one that is missing');
      }
      stackHead = structRefs.refs[structRefs.i++];
      continue;
    } else if (offset == 0 || offset < stackHead.length) {
      stackHead.integrate(transaction, offset);
      state[id.client] = id.clock + stackHead.length;
    }
    // the next struct
    if (stack.isNotEmpty) {
      stackHead = stack.removeLast();
    } else {
      if (curStructsTarget!.i >= curStructsTarget.refs.length) {
        curStructsTarget = _getNextStructTarget(clientsStructRefs, clientsStructRefsIds);
        if (curStructsTarget == null) break;
      }
      stackHead = curStructsTarget.refs[curStructsTarget.i++];
    }
  }
}

void applyUpdate(Doc doc, Uint8List update, String? origin) {
  final decoder = Decoder(update);
  transact(doc, (transaction) {
    transaction.local = false;
    final store = doc.store;
    final structRefs = _readClientsStructRefs(decoder, doc);
    _integrateStructs(transaction, store, structRefs);
    readAndApplyDeleteSet(decoder, transaction, store);
  }, origin, false);
}

Map<int, int> _decodeStateVector(Uint8List bytes) {
  final decoder = Decoder(bytes);
  final vector = <int, int>{};
  final length = decoder.readVarUint();
  for (var i = 0; i < length; i++) {
    final client = decoder.readVarUint();
    vector[client] = decoder.readVarUint();
  }
  return vector;
}

/// The whole document, or what a peer with [encodedTargetStateVector] does not have.
Uint8List encodeStateAsUpdate(Doc doc, [Uint8List? encodedTargetStateVector]) {
  final target = _decodeStateVector(encodedTargetStateVector ?? Uint8List(1));
  final encoder = Encoder(doc.scratch);
  writeClientsStructs(encoder, doc.store, target);
  DeleteSet.fromStructStore(doc.store).write(encoder);
  return encoder.toUint8List();
}

Uint8List encodeStateVector(Doc doc) {
  final encoder = Encoder(doc.scratch);
  final vector = doc.store.getStateVector();
  encoder.writeVarUint(vector.length);
  final entries = vector.entries.toList()..sort((a, b) => b.key - a.key);
  for (final entry in entries) {
    encoder.writeVarUint(entry.key);
    encoder.writeVarUint(entry.value);
  }
  return encoder.toUint8List();
}
