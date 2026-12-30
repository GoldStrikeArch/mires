// Unions, plain and discriminated.

import 'dart:js_interop_unsafe';

import 'issue.dart';
import 'literal.dart';
import 'memo.dart';
import 'object_schema.dart';
import 'schema.dart';
import 'value.dart';

abstract class Alternatives extends Schema {
  Alternatives(this.options, super.params, super.checks);

  final List<Schema> options;

  @override
  Iterable<Schema> get parts => options;

  @override
  OptIn findOptin() {
    if (options.any((option) => option.optin == OptIn.defaulted)) return OptIn.defaulted;
    return options.any((option) => option.optin != OptIn.required) ? OptIn.optional : OptIn.required;
  }

  @override
  bool findOptionalOut() => options.any((option) => option.isOptionalOut);

  @override
  Values? findValues() {
    final sets = [for (final option in options) ?option.values];
    return sets.length == options.length ? {for (final set in sets) ...set} : null;
  }
}

class UnionSchema extends Alternatives {
  UnionSchema(super.options, super.params, super.checks);

  @override
  Payload parse(Payload payload, Context context) {
    if (options case [final only]) return only.run(payload, context);
    final results = <Payload>[];
    for (final option in options) {
      final result = option.run(Payload(payload.value), context);
      if (result.issues.isEmpty) return result;
      results.add(result);
    }
    return _handleResults(payload, results);
  }

  /// No option matched. One that only failed checks which do not abort still gives the result.
  Payload _handleResults(Payload payload, List<Payload> results) {
    final usable = results.where((result) => !result.isAborted()).toList();
    if (usable case [final only]) return only;
    return fail(payload, InvalidUnion([for (final result in results) result.finish()]));
  }
}

class DiscriminatedUnion extends Alternatives {
  DiscriminatedUnion(this.discriminator, super.options, super.params, super.checks) {
    for (final (index, option) in options.indexed) {
      if (option is ObjectSchema && !option.shape.containsKey(discriminator)) _invalidOption(index);
    }
  }

  final String discriminator;

  /// Zod's `discriminatorMap`. `null` marks a value that more than one option claims.
  late final Map<Literal, Schema?> _optionsByValue = _mapOptions();

  Map<Literal, Schema?> _mapOptions() {
    final map = <Literal, Schema?>{};
    for (final (index, option) in options.indexed) {
      final values = option.propValues?[discriminator];
      if (values == null || values.isEmpty) _invalidOption(index);
      for (final value in values) {
        if (!map.containsKey(value)) {
          map[value] = option;
        } else if (value == Literal.undefinedLiteral) {
          map[value] = null;
        } else {
          throw StateError('Duplicate discriminator value "${textOf(value.value)}"');
        }
      }
    }
    return map;
  }

  @override
  PropValues findPropValues() {
    final props = <String, Values>{};
    var omittable = 0;
    for (final (index, option) in options.indexed) {
      final own = option.propValues;
      if (own == null || own.isEmpty) _invalidOption(index);
      if (own[discriminator]?.contains(Literal.undefinedLiteral) ?? false) omittable++;
      for (final MapEntry(:key, value: values) in own.entries) {
        (props[key] ??= {}).addAll(values);
      }
    }
    if (omittable > 1) props[discriminator]?.remove(Literal.undefinedLiteral);
    return props;
  }

  @override
  Payload parse(Payload payload, Context context) {
    final input = fieldsOf(payload.value);
    if (input == null) return invalidType(payload, 'object');
    final option = _optionsByValue[Literal(input[discriminator])];
    if (option != null) return option.run(payload, context);
    final known = [
      for (final MapEntry(key: value, value: option) in _optionsByValue.entries)
        if (option != null) value,
    ];
    return fail(payload, NoMatchingDiscriminator(discriminator, known), path: [Name(discriminator)]);
  }

  Never _invalidOption(int index) => throw StateError('Invalid discriminated union option at index "$index"');
}
