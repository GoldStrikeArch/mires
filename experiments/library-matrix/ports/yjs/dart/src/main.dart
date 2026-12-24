// Entry of the Dart port: the seeded program of libraries/yjs/reference.mjs. The input is read in
// place through a dart:js_interop extension type. dart2js emits a classic script, so main()
// publishes `run` on globalThis.__matrixExports for the builder's facade.

import 'dart:js_interop';
import 'dart:js_interop_unsafe';
import 'dart:typed_data';

import 'doc.dart';
import 'lib0.dart';
import 'transaction.dart';
import 'types.dart';
import 'updates.dart';
import 'value.dart';

extension type Input._(JSObject _) implements JSObject {
  external int get seed;
  external int get salt;
  external int get peers;
  external int get edits;
  external int get syncEvery;
  external int get keys;
  external bool get detail;
}

/// The only 32-bit wrapping multiplication: `*` on web ints is a double multiplication.
@JS('Math.imul')
external int _imul(int a, int b);

/// mulberry32: a seeded generator of [0, 1). Web bitwise operators give unsigned 32-bit results.
class Mulberry32 {
  int _state;

  Mulberry32(int seed) : _state = seed & 0xffffffff;

  double next() {
    final s = _state = (_state + 0x6d2b79f5) & 0xffffffff;
    var t = _imul(s ^ (s >>> 15), 1 | s);
    t = (t + _imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return (t ^ (t >>> 14)) / 4294967296;
  }

  int below(int n) => (next() * n).floor();
}

// The hashes are kept unsigned; `_signed` gives the int32 that is reported.
int _hashBytes(int h, Uint8List bytes) {
  for (var i = 0; i < bytes.length; i++) {
    h = (_imul(h, 31) + bytes[i]) & 0xffffffff;
  }
  return h;
}

int _hashString(int h, String s) {
  for (var i = 0; i < s.length; i++) {
    h = (_imul(h, 31) + s.codeUnitAt(i)) & 0xffffffff;
  }
  return h;
}

int _signed(int h) => (h & 0x7fffffff) - (h & 0x80000000);

const _letters = 'etaoinshrdlucmfwypvbgkjqxz      ETAOIN.,;0123456789\n';
const _remote = 'remote';

class LogEntry {
  final int from;
  final Uint8List update;

  LogEntry(this.from, this.update);
}

class Peer {
  final Doc doc;
  final YText text;
  final YMap map;
  final YArray list;
  int cursor = 0;
  int seen = 0;

  Peer(this.doc, this.text, this.map, this.list);
}

/// What the program reads from a document.
class Contents {
  final String text;
  final List<(String, Value?)> map;
  final List<List<Value?>> list;
  final int structs;

  Contents(this.text, this.map, this.list, this.structs);
}

class Program {
  final Input input;
  final Mulberry32 random;
  final Mulberry32 content;
  final int keys;
  final Scratch scratch = Scratch();
  final List<LogEntry> log = [];

  Program(this.input)
      : random = Mulberry32(input.seed),
        content = Mulberry32(input.seed + input.salt),
        keys = input.keys;

  String word(int length) {
    var s = '';
    for (var i = 0; i < length; i++) {
      s += _letters[content.below(_letters.length)];
    }
    return s;
  }

  Value value() {
    switch (random.below(6)) {
      case 0:
        return NumberValue((content.below(200) - 100).toDouble());
      case 1:
        return NumberValue((content.below(1000000) * 1000).toDouble());
      case 2:
        return NumberValue(content.below(64) / 8 + 0.125);
      case 3:
        return NumberValue(content.below(1000) / 7 + 0.1);
      case 4:
        return BoolValue(content.below(2) == 1);
      default:
        return StringValue(word(3 + random.below(6)));
    }
  }

  Peer open(int clientID) {
    final doc = Doc(clientID, scratch);
    doc.on('update', (update, origin) {
      if (origin != _remote) log.add(LogEntry(clientID, update!));
    });
    final text = doc.getText('text');
    final map = doc.getMap('map');
    return Peer(doc, text, map, doc.getArray('list'));
  }

  void sync(Peer peer) {
    for (; peer.seen < log.length; peer.seen++) {
      final entry = log[peer.seen];
      if (entry.from != peer.doc.clientID) applyUpdate(peer.doc, entry.update, _remote);
    }
  }

  void edit(Peer peer) {
    final random = this.random;
    final text = peer.text, map = peer.map, list = peer.list;
    final op = random.below(100);
    if (op < 50) {
      // Typing at a cursor that sometimes jumps.
      if (random.below(12) == 0 || peer.cursor > text.length) peer.cursor = random.below(text.length + 1);
      final typed = word(1 + (random.below(10) == 0 ? random.below(40) : random.below(3)));
      text.insert(peer.cursor, typed);
      peer.cursor += typed.length;
    } else if (op < 62) {
      final wanted = 1 + (random.below(8) == 0 ? random.below(30) : random.below(3));
      final length = text.length < wanted ? text.length : wanted;
      if (length > 0) {
        final at = random.below(text.length - length + 1);
        text.delete(at, length);
        peer.cursor = at;
      }
    } else if (op < 72) {
      final key = 'key${random.below(keys)}';
      map.set(key, value());
    } else if (op < 75) {
      map.delete('key${random.below(keys)}');
    } else if (op < 85) {
      transact(peer.doc, (_) {
        final item = YMap();
        list.insert(random.below(list.length + 1), [item]);
        item.set('title', StringValue(word(4 + random.below(12))));
        item.set('done', const BoolValue(false));
        final first = NumberValue(content.below(10).toDouble());
        final second = StringValue(word(3));
        final rank = NumberValue(content.below(5).toDouble());
        final pinned = BoolValue(content.below(2) == 1);
        item.set('tags', ArrayValue([first, second, ObjectValue(['rank', 'pinned'], [rank, pinned])]));
      });
    } else if (op < 95) {
      if (list.length > 0) {
        final item = list.get(random.below(list.length)) as YMap;
        if (random.below(2) == 0) {
          final done = item.get('done');
          item.set('done', BoolValue(!(done is BoolValue && done.value)));
        } else {
          item.set('title', StringValue(word(4 + random.below(12))));
        }
      }
    } else if (list.length > 0) {
      list.delete(random.below(list.length), 1);
    }
  }

  Contents read(Peer peer) {
    var structs = 0;
    for (final items in peer.doc.store.clients.values) {
      structs += items.length;
    }
    final keys = peer.map.keys()..sort();
    return Contents(
      peer.text.toString(),
      [for (final key in keys) (key, peer.map.get(key))],
      peer.list.mapValues((value) {
        final item = value as YMap;
        return [item.get('title'), item.get('done'), item.get('tags')];
      }),
      structs,
    );
  }

  JSArray<JSArray<JSAny?>> run() {
    final peers = [for (var i = 0; i < input.peers; i++) open(1000 + i * 77)];
    final edits = input.edits, syncEvery = input.syncEvery;
    for (var i = 0; i < edits; i++) {
      edit(peers[random.below(peers.length)]);
      if (random.below(syncEvery) == 0) sync(peers[random.below(peers.length)]);
    }
    for (var i = 0; i < peers.length; i++) {
      sync(peers[i]);
    }

    final out = JSArray<JSArray<JSAny?>>();
    var hash = 0;
    var bytes = 0;
    for (var i = 0; i < log.length; i++) {
      final update = log[i].update;
      bytes += update.length;
      hash = _hashBytes(hash, update);
    }
    out.add([log.length.toJS, bytes.toJS, _signed(hash).toJS].toJS);
    final reader = open(1);
    applyUpdate(reader.doc, encodeStateAsUpdate(peers[0].doc), _remote);
    for (final peer in [...peers, reader]) {
      final contents = read(peer);
      final state = encodeStateAsUpdate(peer.doc);
      out.add(<JSAny?>[
        contents.text.length.toJS,
        _signed(_hashString(0, contents.text)).toJS,
        contents.map.length.toJS,
        contents.list.length.toJS,
        contents.structs.toJS,
        state.length.toJS,
        _signed(_hashBytes(0, state)).toJS,
        _signed(_hashBytes(0, encodeStateVector(peer.doc))).toJS,
      ].toJS);
      if (input.detail) out.add(_detail(contents));
    }
    // What a reconnecting peer with an old copy is sent.
    final late = open(2);
    for (var i = 0; i < log.length >> 1; i++) {
      applyUpdate(late.doc, log[i].update, _remote);
    }
    final missing = encodeStateAsUpdate(peers[0].doc, encodeStateVector(late.doc));
    applyUpdate(late.doc, missing, _remote);
    out.add([
      missing.length.toJS,
      _signed(_hashBytes(0, missing)).toJS,
      _signed(_hashBytes(0, encodeStateAsUpdate(late.doc))).toJS,
    ].toJS);
    return out;
  }
}

JSArray<JSAny?> _detail(Contents contents) => <JSAny?>[
      contents.text.toJS,
      [for (final (key, value) in contents.map) <JSAny?>[key.toJS, _toJS(value)].toJS].toJS,
      [for (final row in contents.list) row.map(_toJS).toList().toJS].toJS,
    ].toJS;

JSAny? _toJS(Value? value) {
  switch (value) {
    case BoolValue():
      return value.value.toJS;
    case NumberValue():
      return value.value.toJS;
    case StringValue():
      return value.value.toJS;
    case ArrayValue(:final items):
      return items.map(_toJS).toList().toJS;
    case ObjectValue(:final keys, :final values):
      final object = JSObject();
      for (var i = 0; i < keys.length; i++) {
        object[keys[i]] = _toJS(values[i]);
      }
      return object;
    default:
      return null;
  }
}

JSArray<JSArray<JSAny?>> run(Input input) => Program(input).run();

void main() {
  final exports = JSObject();
  exports['run'] = run.toJS;
  globalContext['__matrixExports'] = exports;
}
