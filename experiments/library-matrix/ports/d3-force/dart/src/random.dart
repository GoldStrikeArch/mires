// The random sources: lcg.js and jiggle.js of d3-force, and the driver's mulberry32.

typedef Random = double Function();

Random lcg() {
  var s = 1.0;
  return () =>
      (s = (1664525 * s + 1013904223).remainder(4294967296)) / 4294967296;
}

double jiggle(Random random) => (random() - 0.5) * 1e-6;

/// `Math.imul` on unsigned 32-bit operands. dart2js ints are doubles, so the product is split.
int _imul(int a, int b) {
  final high = ((a >>> 16) * b) & 0xffff;
  return ((high << 16) + (a & 0xffff) * b) & 0xffffffff;
}

Random mulberry32(int seed) {
  var state = seed & 0xffffffff;
  return () {
    state = (state + 0x6d2b79f5) & 0xffffffff;
    var t = _imul(state ^ (state >>> 15), 1 | state);
    t = ((t + _imul(t ^ (t >>> 7), 61 | t)) & 0xffffffff) ^ t;
    return (t ^ (t >>> 14)) / 4294967296;
  };
}
