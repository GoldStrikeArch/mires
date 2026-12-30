// fractional-indexing 3.2: strings that sort between two others. A key is an
// integer part, whose first character gives its length, and a fraction.

const _digits =
    '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz';
final _smallestInteger = 'A${'0' * 26}';

final class InvalidKeyException implements Exception {
  final String message;

  const InvalidKeyException(this.message);

  @override
  String toString() => message;
}

extension on String {
  bool operator <(String other) => compareTo(other) < 0;
}

/// `generateNKeysBetween`: [count] keys in order. Without a bound, they are
/// open on that side.
List<String> keysBetween(String? a, String? b, int count) {
  if (count == 0) return const [];
  if (count == 1) return [_keyBetween(a, b)];
  if (b == null) {
    final keys = [_keyBetween(a, null)];
    while (keys.length < count) {
      keys.add(_keyBetween(keys.last, null));
    }
    return keys;
  }
  if (a == null) {
    final keys = [_keyBetween(null, b)];
    while (keys.length < count) {
      keys.add(_keyBetween(null, keys.last));
    }
    return keys.reversed.toList();
  }
  final middle = count ~/ 2;
  final key = _keyBetween(a, b);
  return [
    ...keysBetween(a, key, middle),
    key,
    ...keysBetween(key, b, count - middle - 1),
  ];
}

/// `generateKeyBetween`
String _keyBetween(String? a, String? b) {
  if (a != null) _validate(a);
  if (b != null) _validate(b);
  if (a != null && b != null && !(a < b)) {
    throw InvalidKeyException('$a >= $b');
  }
  if (a == null) {
    if (b == null) return 'a0';
    final (integer, fraction) = _split(b);
    if (integer == _smallestInteger) return integer + _midpoint('', fraction);
    if (integer < b) return integer;
    return _decrement(integer) ??
        (throw const InvalidKeyException('cannot decrement any more'));
  }
  final (integerA, fractionA) = _split(a);
  if (b == null) {
    return _increment(integerA) ?? integerA + _midpoint(fractionA, null);
  }
  final (integerB, fractionB) = _split(b);
  if (integerA == integerB) return integerA + _midpoint(fractionA, fractionB);
  final next =
      _increment(integerA) ??
      (throw const InvalidKeyException('cannot increment any more'));
  return next < b ? next : integerA + _midpoint(fractionA, null);
}

/// A fraction between two fractions; without [b], between [a] and 1.
String _midpoint(String a, String? b) {
  if (b != null && !(a < b)) throw InvalidKeyException('$a >= $b');
  if (a.endsWith('0') || (b?.endsWith('0') ?? false)) {
    throw const InvalidKeyException('trailing zero');
  }
  if (b != null) {
    // `a` counts as followed by zeros.
    var common = 0;
    while (common < b.length &&
        (common < a.length ? a[common] : '0') == b[common]) {
      common++;
    }
    if (common > 0) {
      final rest = common < a.length ? a.substring(common) : '';
      return b.substring(0, common) + _midpoint(rest, b.substring(common));
    }
  }
  final digitA = a.isEmpty ? 0 : _digits.indexOf(a[0]);
  final digitB = b == null ? _digits.length : _digits.indexOf(b[0]);
  // Half is rounded up.
  if (digitB - digitA > 1) return _digits[(digitA + digitB + 1) ~/ 2];
  if (b != null && b.length > 1) return b[0];
  return _digits[digitA] + _midpoint(a.isEmpty ? '' : a.substring(1), null);
}

const _smallA = 0x61;
const _smallZ = 0x7a;
const _capitalA = 0x41;
const _capitalZ = 0x5a;

int _integerLength(String key) => switch (key.codeUnitAt(0)) {
  final head && >= _smallA && <= _smallZ => head - _smallA + 2,
  final head && >= _capitalA && <= _capitalZ => _capitalZ - head + 2,
  _ => throw InvalidKeyException('invalid order key head: ${key[0]}'),
};

/// The integer part and the fraction.
(String, String) _split(String key) {
  final length = _integerLength(key);
  if (length > key.length) {
    throw InvalidKeyException('invalid order key: $key');
  }
  return (key.substring(0, length), key.substring(length));
}

void _validate(String key) {
  final (_, fraction) = _split(key);
  if (key == _smallestInteger || fraction.endsWith('0')) {
    throw InvalidKeyException('invalid order key: $key');
  }
}

/// Adds [by] to the number in [text]; null when all digits are [last] and wrap
/// around.
String? _step(String text, String last, int by) {
  final wrapped = by > 0 ? _digits[0] : _digits[_digits.length - 1];
  for (var i = text.length - 1; i >= 0; i--) {
    if (text[i] != last) {
      final digit = _digits[_digits.indexOf(text[i]) + by];
      return text.substring(0, i) + digit + wrapped * (text.length - i - 1);
    }
  }
  return null;
}

String? _increment(String integer) {
  final rest = integer.substring(1);
  if (_step(rest, 'z', 1) case final next?) return integer[0] + next;
  final head = integer.codeUnitAt(0);
  if (head == _capitalZ) return 'a0';
  if (head == _smallZ) return null;
  // A longer number after "a", a shorter one before.
  final length = head >= _smallA ? rest.length + 1 : rest.length - 1;
  return String.fromCharCode(head + 1) + '0' * length;
}

String? _decrement(String integer) {
  final rest = integer.substring(1);
  if (_step(rest, '0', -1) case final next?) return integer[0] + next;
  final head = integer.codeUnitAt(0);
  if (head == _smallA) return 'Zz';
  if (head == _capitalA) return null;
  final length = head < _smallA ? rest.length + 1 : rest.length - 1;
  return String.fromCharCode(head - 1) + 'z' * length;
}
