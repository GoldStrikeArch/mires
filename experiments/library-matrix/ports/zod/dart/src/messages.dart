// Zod's English locale.

import 'dart:js_interop';

import 'issue.dart';
import 'literal.dart';
import 'value.dart';

String describe(Issue issue) => switch (issue.details) {
  InvalidType(:final expected) => 'Invalid input: expected $expected, received ${_received(issue.input)}',
  InvalidValue(values: [final only]) => 'Invalid input: expected ${_quoted(only)}',
  InvalidValue(:final values) => 'Invalid option: expected one of ${values.map(_quoted).join('|')}',
  TooBig(:final bound) => 'Too big: expected ${_size(bound, '<')}',
  TooSmall(:final bound) => 'Too small: expected ${_size(bound, '>')}',
  InvalidFormat(:final format) => switch (format) {
    NamedPattern(:final label) => 'Invalid $label',
    Pattern(:final pattern) => 'Invalid string: must match pattern $pattern',
    Part(:final part) => 'Invalid string: must include "$part"',
    Prefix(:final prefix) => 'Invalid string: must start with "$prefix"',
    Suffix(:final suffix) => 'Invalid string: must end with "$suffix"',
  },
  NotMultipleOf(:final divisor) => 'Invalid number: must be a multiple of ${textOf(divisor.toJS)}',
  UnrecognizedKeys(:final keys) =>
    'Unrecognized key${keys.length > 1 ? 's' : ''}: ${keys.map((key) => '"$key"').join(', ')}',
  InvalidKey() => 'Invalid key in record',
  NoMatchingDiscriminator(:final options) when options.isNotEmpty =>
    'Invalid discriminator value. Expected ${options.map((option) => "'${textOf(option.value)}'").join(' | ')}',
  NoMatchingDiscriminator() || InvalidUnion() || Custom() => 'Invalid input',
};

/// Zod's `stringifyPrimitive`.
String _quoted(Literal literal) {
  final text = textOf(literal.value);
  return literal.key is String ? '"$text"' : text;
}

/// Zod's `parsedType`, with the locale's names for the numbers that are not finite.
String _received(JSAny? input) {
  if (input.isUndefined) return 'undefined';
  if (input == null) return 'null';
  final number = doubleOf(input);
  if (number != null) return number.isFinite ? 'number' : textOf(input);
  if (input.typeofEquals('string')) return 'string';
  if (input.typeofEquals('boolean')) return 'boolean';
  if (input.typeofEquals('function')) return 'function';
  return fieldsOf(input) == null ? 'array' : fieldsOf(input)?.className ?? 'object';
}

String _size(Bound bound, String sign) {
  final prefix = bound.exact ? 'exactly ' : (bound.inclusive ? '$sign=' : sign);
  final amount = '$prefix${textOf(bound.limit.toJS)}';
  return switch (bound.origin) {
    'string' => 'string to have $amount characters',
    'array' => 'array to have $amount items',
    final origin => '$origin to be $amount',
  };
}
