// Schemas around another schema.

import 'dart:js_interop';

import 'check.dart';
import 'issue.dart';
import 'literal.dart';
import 'memo.dart';
import 'schema.dart';
import 'value.dart';

/// A schema around [inner] that has the facts of it, unless it says otherwise.
abstract class _Wrapper extends Schema {
  _Wrapper(this.inner, List<Check> checks) : super(const Params(), checks);

  final Schema inner;

  @override
  Iterable<Schema> get parts => [inner];

  @override
  OptIn findOptin() => inner.optin;

  @override
  bool findOptionalOut() => inner.isOptionalOut;

  @override
  Values? findValues() => inner.values;

  OptIn get _atLeastOptional => inner.optin == OptIn.defaulted ? OptIn.defaulted : OptIn.optional;

  Values? _withValue(JSAny? extra) {
    final values = inner.values;
    return values == null ? null : {...values, Literal(extra)};
  }
}

class OptionalSchema extends _Wrapper {
  OptionalSchema(super.inner, super.checks);

  @override
  OptIn findOptin() => _atLeastOptional;

  @override
  bool findOptionalOut() => true;

  @override
  Values? findValues() => _withValue(undefined);

  @override
  Payload parse(Payload payload, Context context) {
    if (!payload.value.isUndefined) return inner.run(payload, context);
    if (inner.optin == OptIn.defaulted) {
      final result = inner.run(Payload(payload.value), context);
      payload.value = result.issues.isNotEmpty ? undefined : result.value;
    }
    return payload;
  }
}

class NullableSchema extends _Wrapper {
  NullableSchema(super.inner, super.checks);

  @override
  Values? findValues() => _withValue(null);

  @override
  Payload parse(Payload payload, Context context) =>
      payload.value.isNull ? payload : inner.run(payload, context);
}

class DefaultSchema extends _Wrapper {
  DefaultSchema(super.inner, this.value, super.checks);

  final JSAny? value;

  @override
  OptIn findOptin() => OptIn.defaulted;

  @override
  bool findOptionalOut() => false;

  @override
  Payload parse(Payload payload, Context context) {
    final result = payload.value.isUndefined ? payload : inner.run(payload, context);
    if (result.value.isUndefined) result.value = shallowClone(value);
    return result;
  }
}

/// [catchValue] gets the finished issues, as in Zod.
class CatchSchema extends _Wrapper {
  CatchSchema(super.inner, this.catchValue, super.checks);

  final JSAny? Function(List<ZodIssue> issues) catchValue;

  @override
  OptIn findOptin() => _atLeastOptional;

  @override
  Payload parse(Payload payload, Context context) {
    final result = inner.run(Payload(payload.value), context);
    if (result.issues.isNotEmpty) {
      payload.value = catchValue(result.finish());
    } else {
      payload.value = result.value;
      if (result.memo) payload.memo = true;
    }
    return payload;
  }
}

class TransformSchema extends Schema {
  TransformSchema(this.change, List<Check> checks) : super(const Params(), checks);

  final JSAny? Function(JSAny? value, Payload payload) change;

  @override
  OptIn findOptin() => OptIn.optional;

  @override
  Payload parse(Payload payload, Context context) {
    context.guard(payload.value);
    payload.value = change(payload.value, payload);
    return payload;
  }
}

class PipeSchema extends Schema {
  PipeSchema(this.from, this.to, List<Check> checks) : super(const Params(), checks);

  final Schema from;
  final Schema to;

  @override
  Iterable<Schema> get parts => [from, to];

  @override
  OptIn findOptin() => from.optin;

  @override
  bool findOptionalOut() => to.isOptionalOut;

  @override
  Values? findValues() => from.values;

  @override
  PropValues? findPropValues() => from.propValues;

  @override
  Payload parse(Payload payload, Context context) {
    final left = from.run(payload, context);
    if (left.issues.any((issue) => issue.details is! UnrecognizedKeys)) return left..aborted = true;
    return to.run(Payload(left.value, left.issues), context);
  }
}

class LazySchema extends Schema {
  LazySchema(this._getter, List<Check> checks) : super(const Params(), checks);

  final Schema Function() _getter;
  Schema? _cached;

  Schema get _inner => _cached ??= _getter();

  @override
  Iterable<Schema>? get parts => _cached == null ? null : [_inner];

  @override
  OptIn findOptin() => _inner.optin;

  @override
  bool findOptionalOut() => _inner.isOptionalOut;

  @override
  PropValues? findPropValues() => _inner.propValues;

  @override
  Payload parse(Payload payload, Context context) => _inner.run(payload, context);
}
