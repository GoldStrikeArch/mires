// Schemas without parts.

import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'check.dart';
import 'issue.dart';
import 'literal.dart';
import 'memo.dart';
import 'schema.dart';
import 'value.dart';

/// An object without a primitive value makes [convert] throw, and stays as it is.
JSAny? _coerced(JSAny? value, JSAny Function(JSAny? value) convert) {
  try {
    return convert(value);
  } catch (_) {
    return value;
  }
}

class StringSchema extends Schema {
  StringSchema(super.params, super.checks, {this.coerce = false});

  final bool coerce;

  @override
  Payload parse(Payload payload, Context context) {
    if (coerce) payload.value = _coerced(payload.value, (value) => textOf(value).toJS);
    return payload.value.typeofEquals('string') ? payload : invalidType(payload, 'string');
  }
}

class NumberSchema extends Schema {
  NumberSchema(super.params, super.checks, {this.coerce = false});

  final bool coerce;

  @override
  Payload parse(Payload payload, Context context) {
    if (coerce) payload.value = _coerced(payload.value, (value) => numberOf(value).toJS);
    final number = doubleOf(payload.value);
    if (number == null) return invalidType(payload, 'number');
    return number.isFinite ? payload : fail(payload, InvalidType('number', received: textOf(payload.value)));
  }
}

class BooleanSchema extends Schema {
  BooleanSchema(super.params, super.checks, {this.coerce = false});

  final bool coerce;

  @override
  Payload parse(Payload payload, Context context) {
    if (coerce) payload.value = booleanOf(payload.value).toJS;
    return payload.value.typeofEquals('boolean') ? payload : invalidType(payload, 'boolean');
  }
}

const _email = r"^(?:[A-Za-z0-9_'+\-]+\.)*[A-Za-z0-9_'+\-]*[A-Za-z0-9_+-]@(?:[A-Za-z0-9][A-Za-z0-9\-]*\.)+[A-Za-z]{2,}$";
const _uuid =
    '^([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-8][0-9a-fA-F]{3}-[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}'
    r'|00000000-0000-0000-0000-000000000000|ffffffff-ffff-ffff-ffff-ffffffffffff)$';

// A format is a schema and a check at once: its own check runs before the others.

Schema intSchema(Params params, List<Check> checks) => NumberSchema(params, [SafeInteger(params), ...checks]);

Schema emailSchema(Params params, List<Check> checks) =>
    StringSchema(params, [NamedFormat('email', 'email address', NativeRegExp(_email), params), ...checks]);

Schema uuidSchema(Params params, List<Check> checks) =>
    StringSchema(params, [NamedFormat('uuid', 'UUID', NativeRegExp(_uuid), params), ...checks]);

Schema urlSchema(Params params, List<Check> checks) => StringSchema(params, [UrlFormat(params), ...checks]);

/// `null` or `undefined`.
class NothingSchema extends Schema {
  NothingSchema.ofNull(super.params, super.checks) : _isUndefined = false;
  NothingSchema.ofUndefined(super.params, super.checks) : _isUndefined = true;

  final bool _isUndefined;

  @override
  Values findValues() => {Literal(_isUndefined ? undefined : null)};

  @override
  Payload parse(Payload payload, Context context) {
    final value = payload.value;
    if (_isUndefined ? value.isUndefined : value.isNull) return payload;
    return invalidType(payload, _isUndefined ? 'undefined' : 'null');
  }
}

/// Both `any` and `unknown`.
class AnySchema extends Schema {
  AnySchema([List<Check> checks = const []]) : super(const Params(), checks);

  @override
  Payload parse(Payload payload, Context context) => payload;
}

class NeverSchema extends Schema {
  NeverSchema([super.params, super.checks]);

  @override
  Payload parse(Payload payload, Context context) => invalidType(payload, 'never');
}

class LiteralSchema extends Schema {
  LiteralSchema(this.literals, super.params, super.checks);

  /// `z.enum` makes an object from the list, whose order puts integer names first.
  factory LiteralSchema.enumeration(Iterable<JSAny?> names, Params params, List<Check> checks) {
    final entries = JSObject();
    for (final name in names) {
      entries[textOf(name)] = name;
    }
    return LiteralSchema([for (final key in entries.keys) Literal(entries[key])], params, checks);
  }

  final List<Literal> literals;
  late final Values _set = literals.toSet();

  @override
  Values findValues() => _set;

  @override
  Payload parse(Payload payload, Context context) =>
      _set.contains(Literal(payload.value)) ? payload : fail(payload, InvalidValue(literals));
}
