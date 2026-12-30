// Builds the described schema with the combinators, as libraries/zod/program.mjs does.

import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'check.dart';
import 'containers.dart';
import 'functions.dart';
import 'intersection_schema.dart';
import 'issue.dart';
import 'literal.dart';
import 'object_schema.dart';
import 'primitives.dart';
import 'record_schema.dart';
import 'schema.dart';
import 'union_schema.dart';
import 'value.dart';
import 'wrappers.dart';

extension type CheckDescription._(JSObject _) implements JSObject {
  external String get check;
  external JSAny? get value;
  external String? get message;
  external bool? get abort;
  external JSArray<JSAny>? get path;
  external String? get pattern;
  external String? get flags;
  external String? get name;
}

extension type Description._(JSObject _) implements JSObject {
  external String get type;
  external String? get message;
  external bool? get abort;
  external JSArray<CheckDescription>? get checks;
  external bool? get coerce;
  external JSArray<JSAny?>? get values;
  external Description? get element;
  external JSArray<Description>? get items;
  external Description? get rest;
  external JSObject? get shape;
  external String? get mode;
  external Description? get catchall;
  external Description? get key;
  external JSArray<Description>? get options;
  external String? get discriminator;
  external Description? get left;
  external Description? get right;
  external Description? get inner;

  /// A description for a record, any value for a default or a catch.
  external JSAny? get value;
  external String? get name;
  @JS('in')
  external Description? get from;
  @JS('out')
  external Description? get to;
}

class Builder {
  Builder(JSObject descriptions) {
    _definitions.addAll(_buildFields(descriptions));
  }

  final Map<String, Schema> _definitions = {};

  Schema build(Description? description) {
    final d = description!;
    final params = Params(error: d.message, abort: d.abort ?? false);
    final checks = [for (final check in d.checks?.toDart ?? const <CheckDescription>[]) _buildCheck(check)];
    final coerce = d.coerce ?? false;
    return switch (d.type) {
      'string' => StringSchema(params, checks, coerce: coerce),
      'number' => NumberSchema(params, checks, coerce: coerce),
      'boolean' => BooleanSchema(params, checks, coerce: coerce),
      'int' => intSchema(params, checks),
      'email' => emailSchema(params, checks),
      'url' => urlSchema(params, checks),
      'uuid' => uuidSchema(params, checks),
      'null' => NothingSchema.ofNull(params, checks),
      'undefined' => NothingSchema.ofUndefined(params, checks),
      'any' || 'unknown' => AnySchema(checks),
      'never' => NeverSchema(params, checks),
      'literal' => LiteralSchema([for (final value in d.values!.toDart) Literal(value)], params, checks),
      'enum' => LiteralSchema.enumeration(d.values!.toDart, params, checks),
      'array' => ArraySchema(build(d.element), params, checks),
      'tuple' => TupleSchema(_buildAll(d.items), d.rest == null ? null : build(d.rest), params, checks),
      'object' => ObjectSchema(_buildFields(d.shape!), _buildCatchall(d), params, checks),
      'record' => RecordSchema(build(d.key), build(d.value as Description), params, checks),
      'union' => UnionSchema(_buildAll(d.options), params, checks),
      'discriminatedUnion' => DiscriminatedUnion(d.discriminator!, _buildAll(d.options), params, checks),
      'intersection' => IntersectionSchema(build(d.left), build(d.right), checks),
      'optional' => OptionalSchema(build(d.inner), checks),
      'nullable' => NullableSchema(build(d.inner), checks),
      'default' => DefaultSchema(build(d.inner), d.value, checks),
      'catch' => _buildCatch(d, checks),
      'transform' => TransformSchema(transform(d.name!), checks),
      'pipe' => PipeSchema(build(d.from), build(d.to), checks),
      'ref' => LazySchema(() => _definitions[d.name]!, checks),
      final type => unknown('schema type', type),
    };
  }

  List<Schema> _buildAll(JSArray<Description>? descriptions) => descriptions!.toDart.map(build).toList();

  Map<String, Schema> _buildFields(JSObject descriptions) => {
    for (final key in descriptions.keys) key: build(descriptions[key] as Description),
  };

  Schema? _buildCatchall(Description d) {
    if (d.catchall case final catchall?) return build(catchall);
    return switch (d.mode) {
      'strict' => NeverSchema(),
      'loose' => AnySchema(),
      _ => null,
    };
  }

  Schema _buildCatch(Description d, List<Check> checks) {
    final caught = d.value;
    return CatchSchema(build(d.inner), (_) => caught, checks);
  }

  static Check _buildCheck(CheckDescription d) {
    final params = Params(error: d.message, abort: d.abort ?? false);
    double number() => (d.value as JSNumber).toDartDouble;
    String text() => (d.value as JSString).toDart;
    return switch (d.check) {
      'minLength' => MinLength(number(), params),
      'maxLength' => MaxLength(number(), params),
      'length' => ExactLength(number(), params),
      'regex' => RegexFormat(NativeRegExp(d.pattern!, d.flags ?? ''), params),
      'startsWith' => StartsWith(text(), params),
      'endsWith' => EndsWith(text(), params),
      'includes' => Includes(text(), params),
      'trim' => Overwrite((text) => text.jsTrim()),
      'toLowerCase' => Overwrite((text) => text.toLowerCase()),
      'gt' => GreaterThan(number(), params, inclusive: false),
      'gte' => GreaterThan(number(), params, inclusive: true),
      'lt' => LessThan(number(), params, inclusive: false),
      'lte' => LessThan(number(), params, inclusive: true),
      'multipleOf' => MultipleOf(number(), params),
      'refine' => Refine(refinement(d.name!), [...?d.path?.toDart.map(_pathKey)], params),
      'superRefine' => SuperRefine(superRefinement(d.name!)),
      final check => unknown('check', check),
    };
  }

  static PathKey _pathKey(JSAny key) {
    final number = doubleOf(key);
    return number == null ? Name(textOf(key)) : Index(number);
  }
}
