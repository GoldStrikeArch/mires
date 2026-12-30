import 'dart:js_interop';

/// The only 32-bit wrapping multiplication: `*` on web ints is a double
/// multiplication.
@JS('Math.imul')
external int imul(int a, int b);

/// mulberry32: a seeded generator of [0, 1). Web bitwise operators give
/// unsigned 32-bit results.
final class Mulberry32 {
  int _state;

  Mulberry32(int seed) : _state = seed & 0xffffffff;

  double next() {
    final s = _state = (_state + 0x6d2b79f5) & 0xffffffff;
    var t = imul(s ^ (s >>> 15), 1 | s);
    t = (t + imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return (t ^ (t >>> 14)) / 4294967296;
  }

  int below(int n) => (next() * n).floor();
}
