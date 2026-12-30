import 'dart:js_interop';

import 'value.dart';

/// The values that Dart's collections cannot tell apart or do not need to: `undefined` equals `null` in them, and an
/// object is in no set here.
enum _Special { undefined, nothing, object }

/// A primitive that an enum, a literal or a discriminator can hold, compared as `Set` compares.
extension type const Literal._(Object key) {
  factory Literal(JSAny? value) {
    if (value.isUndefined) return undefinedLiteral;
    if (value == null) return const Literal._(_Special.nothing);
    if (value.typeofEquals('string')) return Literal._((value as JSString).toDart);
    if (value.typeofEquals('number')) return Literal._((value as JSNumber).toDartDouble);
    if (value.typeofEquals('boolean')) return Literal._((value as JSBoolean).toDart);
    return const Literal._(_Special.object);
  }

  static const undefinedLiteral = Literal._(_Special.undefined);

  JSAny? get value => switch (key) {
    final String text => text.toJS,
    final double number => number.toJS,
    final bool flag => flag.toJS,
    _Special.undefined => undefined,
    _ => null,
  };
}

/// Dart's sets and maps keep the order in which their keys were added.
typedef Values = Set<Literal>;
typedef PropValues = Map<String, Values>;
