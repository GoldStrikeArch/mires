/// The seeded program of `libraries/alien-signals/reference.mjs`.
library;

import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'signals.dart';
import 'system.dart' show reset;

extension type Input._(JSObject _) implements JSObject {
  external int get seed;
  external int get salt;
  external int get width;
  external int get layers;
  external int get scopes;
  external int get effects;
  external int get steps;
  external int get writes;
  external int get churn;
  external bool get detail;
}

/// `*` on web ints is a double multiplication; this is the 32-bit wrapping one.
@JS('Math.imul')
external int _imul(int a, int b);

/// `x | 0`. `int.toSigned` is a dynamically dispatched call when its operand comes from a closure.
int _int32(int x) => (x & 0x7fffffff) - (x & 0x80000000);

double Function() mulberry32(int seed) {
  var state = seed;
  return () {
    state = _int32(state + 0x6d2b79f5);
    var t = _imul(state ^ (state >>> 15), 1 | state);
    t = (t + _imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return (t ^ (t >>> 14)) / 4294967296;
  };
}

int mix(int hash, int value) => _int32(_imul(hash, 31) + value);

List<List<int>> program(Input input) {
  reset();
  final next = mulberry32(input.seed);
  int random(int n) => (next() * n).toInt();
  final offset = 16 * input.salt;
  int value() => _int32(random(1000) + offset);
  final width = input.width;
  var computes = 0;
  var runs = 0;
  var cleanups = 0;
  var sink = 0;

  final sources = [for (var i = 0; i < width; i++) signal(value())];
  void write() {
    final source = sources[random(width)];
    source.write(value());
  }

  var layer = [for (final source in sources) source.read];
  final layers = input.layers;
  for (var depth = 0; depth < layers; depth++) {
    final below = layer;
    layer = [];
    for (var i = 0; i < width; i++) {
      final a = below[i];
      final b = below[random(width)];
      final c = below[random(width)];
      final kind = random(4);
      layer.add(
        computed(() {
          computes++;
          final x = a();
          if (kind == 0) return _int32(x & 1 == 1 ? x + b() : x - c());
          if (kind == 1) return _int32(x + b() + c());
          if (kind == 2) return x & 15;
          return _int32(x + 1);
        }),
      );
    }
  }
  final top = layer;

  void watch(bool nested) {
    final a = top[random(width)];
    final b = top[random(width)];
    final c = sources[random(width)].read;
    effect(() {
      runs++;
      sink = mix(sink, _int32(a() + b()));
      if (nested) {
        effect(() {
          runs++;
          sink = mix(sink, c());
          return null;
        });
      }
      return () {
        cleanups++;
      };
    });
  }

  final effects = input.effects;
  Cleanup group() => effectScope(() {
    for (var i = 0; i < effects; i++) {
      watch(i % 4 == 3);
    }
  });

  final scopes = [for (var i = 0; i < input.scopes; i++) group()];
  final out = <List<int>>[];
  final steps = input.steps;
  final writes = input.writes;
  final churn = input.churn;
  final detail = input.detail;
  for (var step = 0; step < steps; step++) {
    startBatch();
    for (var i = 0; i < writes; i++) {
      write();
    }
    endBatch();
    write();
    if (churn > 0 && scopes.isNotEmpty && step % churn == churn - 1) {
      final index = random(scopes.length);
      scopes[index]();
      scopes[index] = group();
    }
    if (detail) out.add([sink, computes, runs, cleanups]);
  }
  var values = 0;
  for (final read in top) {
    values = mix(values, read());
  }
  for (final dispose in scopes) {
    dispose();
  }
  sources[0].write(value());
  out.add([sink, computes, runs, cleanups, values]);
  return out;
}

JSArray<JSArray<JSNumber>> run(Input input) => [
  for (final row in program(input)) [for (final x in row) x.toJS].toJS,
].toJS;

void main() {
  final exports = JSObject();
  exports['run'] = run.toJS;
  globalContext['__matrixExports'] = exports;
}
