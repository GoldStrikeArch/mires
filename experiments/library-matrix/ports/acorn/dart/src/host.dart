// The JavaScript built-ins the port uses beside dart:js_interop's own types.

import 'dart:js_interop';

/// The product of two 32-bit integers modulo 2^32, signed. Dart's web integers are doubles, which
/// would round it.
@JS('Math.imul')
external int imul(int a, int b);

@JS('RegExp')
extension type _NativeRegExp._(JSObject _) implements JSObject {
  external factory _NativeRegExp(String pattern, String flags);
}

/// Whether the host accepts a literal that the validator accepted: it may know fewer flags and
/// properties. Dart's own [RegExp] takes no flags as text.
bool isHostRegExp(String pattern, String flags) {
  try {
    _NativeRegExp(pattern, flags);
    return true;
  } catch (_) {
    return false;
  }
}
