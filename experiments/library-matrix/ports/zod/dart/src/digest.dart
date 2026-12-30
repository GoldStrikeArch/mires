// The hashes of the output.

import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'issue.dart';
import 'value.dart';

/// Dart's own product of two integers is a double here, which would round it.
@JS('Math.imul')
external int _imul(int a, int b);

int mix(int hash, int word) => _imul(hash ^ word, 16777619);

int _mixText(int hash, String text) {
  final length = text.length;
  final sized = mix(hash, length);
  if (length == 0) return sized;
  final started = mix(mix(sized, text.codeUnitAt(0)), text.codeUnitAt(length >> 1));
  return mix(started, text.codeUnitAt(length - 1));
}

/// A double as two words: the integer part modulo 2^31, and the first ten fraction bits. Both are 0 for an infinity.
int _mixNumber(int hash, double number) {
  if (!number.isFinite) return mix(mix(hash, 0), 0);
  final low = number - (number / 2147483648).floorToDouble() * 2147483648;
  final whole = low.floorToDouble();
  return mix(mix(hash, whole.toInt()), ((low - whole) * 1024).toInt());
}

int mixValue(int hash, JSAny? value) {
  if (value.isUndefined) return mix(hash, 1);
  if (value == null) return mix(hash, 2);
  if (value.typeofEquals('boolean')) return mix(hash, (value as JSBoolean).toDart ? 4 : 3);
  if (doubleOf(value) case final number?) return _mixNumber(mix(hash, 5), number);
  if (stringOf(value) case final text?) return _mixText(mix(hash, 6), text);
  if (itemsOf(value) case final items?) {
    var mixed = mix(mix(hash, 7), items.length);
    for (var index = 0; index < items.length; index++) {
      mixed = mixValue(mixed, items[index]);
    }
    return mixed;
  }
  final fields = value as JSObject;
  final keys = fields.keys;
  return keys.fold(
    mix(mix(hash, 8), keys.length),
    (mixed, key) => mixValue(_mixText(mixed, key), fields[key]),
  );
}

int mixIssues(int hash, List<ZodIssue> issues) => issues.fold(mix(hash, issues.length), _mixIssue);

int _mixIssue(int hash, ZodIssue issue) {
  var mixed = mix(_mixText(hash, codeOf(issue.details)), issue.path.length);
  for (final key in issue.path) {
    mixed = switch (key) {
      Index(:final index) => mix(mixed, index.toInt()),
      Name(:final name) => _mixText(mixed, name),
    };
  }
  mixed = _mixText(mixed, issue.message);
  return switch (issue.details) {
    InvalidUnion(:final errors) => errors.fold(mixed, mixIssues),
    InvalidKey(:final issues) => mixIssues(mixed, issues),
    _ => mixed,
  };
}

String codeOf(Details details) => switch (details) {
  InvalidType() => 'invalid_type',
  InvalidValue() => 'invalid_value',
  TooBig() => 'too_big',
  TooSmall() => 'too_small',
  InvalidFormat() => 'invalid_format',
  NotMultipleOf() => 'not_multiple_of',
  UnrecognizedKeys() => 'unrecognized_keys',
  InvalidKey() => 'invalid_key',
  InvalidUnion() || NoMatchingDiscriminator() => 'invalid_union',
  Custom() => 'custom',
};
