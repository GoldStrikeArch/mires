/// The generator and the hash of program.mjs.
library;

typedef Random = double Function();

int _imul(int a, int b) {
  final high = (a >>> 16) & 0xffff;
  final low = a & 0xffff;
  return (low * b.toSigned(32) + (((high * (b & 0xffff)) & 0xffff) << 16)).toSigned(32);
}

Random mulberry32(int seed) {
  var state = seed.toUnsigned(32);
  return () {
    state = (state + 0x6d2b79f5).toUnsigned(32);
    var t = _imul(state ^ (state >>> 15), 1 | state).toUnsigned(32);
    t = ((t + _imul(t ^ (t >>> 7), 61 | t)).toUnsigned(32) ^ t).toUnsigned(32);
    return (t ^ (t >>> 14)).toUnsigned(32) / 4294967296;
  };
}

int mix(int hash, int value) => (hash * 31 + value).toSigned(32);

int hashString(int hash, String text) {
  for (var i = 0; i < text.length; i++) {
    hash = mix(hash, text.codeUnitAt(i));
  }
  return hash;
}
