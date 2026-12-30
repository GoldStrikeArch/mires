import 'dart:js_interop';

@JS('Math.imul')
external int _imul(int a, int b);

/// mulberry32
final class Random {
  Random(this._state);
  int _state;

  /// A number from 0 until `max`.
  int below(int max) {
    _state = (_state + 0x6d2b79f5).toUnsigned(32);
    var t = _imul(_state ^ (_state >>> 15), 1 | _state);
    t = (t + _imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) / 4294967296 * max).floor();
  }
}

/// The hash of the UTF-16 code units of `text`, continued from `hash`.
int hashText(int hash, String text) =>
    text.codeUnits.fold(hash, (value, unit) => (_imul(value, 31) + unit).toSigned(32));
