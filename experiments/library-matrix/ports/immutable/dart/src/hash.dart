// Hash.js of Immutable.js 5.2.1 for the two key kinds of the contract. Like the original, `hash`
// and `is` (Dart's `==`) decide by the type of the key at run time. Hashes are unsigned here:
// dart2js returns every bitwise result as an unsigned 32-bit number.

/// `smi`: copies the sign bit into bit 30.
int _smi(int u32) => ((u32 >>> 1) & 0x40000000) | (u32 & 0xbfffffff);

int _polynomial(int base, String text) {
  var hashed = 0;
  for (var i = 0; i < text.length; i++) {
    hashed = (base * hashed + text.codeUnitAt(i)) & 0xffffffff;
  }
  return hashed;
}

int hash(Object key) => switch (key) {
      String() => _smi(_polynomial(31, key)),
      int() => _smi(key & 0xffffffff),
      _ => throw ArgumentError.value(key, 'key', 'cannot be hashed'),
    };

/// `hashCollisionKey`, the secondary hash that indexes a large collision node. Immutable draws an
/// odd base at random per process. This is the fallback of its formula.
int hashCollisionKey(Object key) => key is String ? _polynomial(0x9e37, key) : hash(key);
