import 'dart:js_interop';

@JS('Math.imul')
external int _imul(int a, int b);

/// The mulberry32 generator.
class Random {
  Random(this._state);

  int _state;

  double _next() {
    _state = (_state + 0x6d2b79f5) & 0xffffffff;
    var t = _imul(_state ^ (_state >>> 15), 1 | _state) & 0xffffffff;
    t = ((t + _imul(t ^ (t >>> 7), 61 | t)) & 0xffffffff) ^ t;
    return (t ^ (t >>> 14)) / 4294967296;
  }

  int below(int limit) => (_next() * limit).floor();

  T pick<T>(List<T> list) => list[below(list.length)];
}
