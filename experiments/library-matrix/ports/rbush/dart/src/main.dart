// Entry of the Dart port: the seeded program of libraries/rbush/reference.mjs. The input is read in
// place through a dart:js_interop extension type; the rows are JS arrays of numbers and booleans.
// dart2js emits a classic script, so main() publishes `run` on globalThis.__matrixExports for the
// builder's facade.

import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'rbush.dart';

extension type Input._(JSObject _) implements JSObject {
  external int get seed;
  external double get salt;
  external int get maxEntries;
  external double get world;
  external double get size;
  external JSArray<JSNumber> get loads;
  external int get rounds;
  external int get inserts;
  external int get removes;
  external int get searches;
  external int get collides;
  external double get query;
  external bool get detail;
}

/// The only 32-bit wrapping multiplication: `*` on web ints is a double multiplication.
@JS('Math.imul')
external int _imul(int a, int b);

/// mulberry32: a seeded generator of [0, 1). Web bitwise operators give unsigned 32-bit results.
class Mulberry32 {
  int _state;

  Mulberry32(this._state);

  double next() {
    final s = _state = (_state + 0x6d2b79f5) & 0xffffffff;
    var t = _imul(s ^ (s >>> 15), 1 | s);
    t = (t + _imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return (t ^ (t >>> 14)) / 4294967296;
  }
}

int _mix(int hash, int value) => (_imul(hash, 31) + value).toSigned(32);

JSArray<JSArray<JSAny>> run(Input input) {
  final random = Mulberry32(input.seed);
  final world = input.world, salt = input.salt, itemSize = input.size, query = input.query;
  final detail = input.detail;
  var id = 0;
  Item box(double size) {
    final minX = random.next() * world + salt;
    final minY = random.next() * world + salt;
    final maxX = minX + random.next() * size;
    final maxY = minY + random.next() * size;
    return Item(minX, minY, maxX, maxY, id++);
  }

  final tree = RBush(input.maxEntries);
  final live = <Item>[];
  final out = JSArray<JSArray<JSAny>>();

  for (final size in input.loads.toDart) {
    final items = <Item>[];
    final count = size.toDartInt;
    for (var i = 0; i < count; i++) {
      items.add(box(itemSize));
    }
    for (var i = 0; i < items.length; i++) {
      live.add(items[i]);
    }
    tree.load(items);
  }

  final rounds = input.rounds, inserts = input.inserts, removes = input.removes;
  final searches = input.searches, collides = input.collides;
  var hits = 0;
  var hash = 0;
  var collisions = 0;
  for (var round = 0; round < rounds; round++) {
    for (var i = 0; i < inserts; i++) {
      final item = box(itemSize);
      live.add(item);
      tree.insert(item);
    }
    for (var i = 0; i < removes && live.isNotEmpty; i++) {
      final index = (random.next() * live.length).floor();
      final item = live[index];
      live[index] = live[live.length - 1];
      live.removeLast();
      tree.remove(item);
    }
    for (var i = 0; i < searches; i++) {
      final found = tree.search(box(query));
      hits += found.length;
      for (var j = 0; j < found.length; j++) {
        hash = _mix(hash, found[j].id);
      }
    }
    for (var i = 0; i < collides; i++) {
      if (tree.collides(box(query))) collisions++;
    }
    if (detail) out.add([hits.toJS, hash.toJS, collisions.toJS].toJS);
  }

  final all = tree.all();
  var order = 0;
  for (var i = 0; i < all.length; i++) {
    order = _mix(order, all[i].id);
  }
  final root = tree.data;
  out.add(
    <JSAny>[
      hits.toJS,
      hash.toJS,
      collisions.toJS,
      all.length.toJS,
      order.toJS,
      root.height.toJS,
      root.minX.toJS,
      root.minY.toJS,
      root.maxX.toJS,
      root.maxY.toJS,
    ].toJS,
  );
  if (detail) {
    void visit(Node node) {
      out.add(
        <JSAny>[
          node.height.toJS,
          node.leaf.toJS,
          node.children.length.toJS,
          node.minX.toJS,
          node.minY.toJS,
          node.maxX.toJS,
          node.maxY.toJS,
        ].toJS,
      );
      if (!node.leaf) {
        for (final child in node.children) {
          visit(child as Node);
        }
      }
    }

    visit(root);
  }
  return out;
}

void main() {
  final exports = JSObject();
  exports['run'] = run.toJS;
  globalContext['__matrixExports'] = exports;
}
