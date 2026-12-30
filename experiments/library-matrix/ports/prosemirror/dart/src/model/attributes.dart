import 'errors.dart';
import 'json.dart';

/// Attribute values by name, in the order of the schema.
typedef Attrs = Map<String, Json>;

Attrs? attrsFromJson(Json? json) => switch (json) {
  JsonObject(:final fields) => fields,
  _ => null,
};

final class AttributeSpec {
  /// The value to use when none is given. An attribute without it is required.
  final Json? defaultValue;

  /// The allowed type names, separated by `|`.
  final String? validate;

  const AttributeSpec({this.defaultValue, this.validate});
}

final class _Attribute {
  final Json? defaultValue;
  final List<String>? types;

  _Attribute(AttributeSpec spec)
    : defaultValue = spec.defaultValue,
      types = spec.validate?.split('|');
}

/// The attributes that a node or mark type declares.
final class Attributes {
  final String _typeName;
  final Map<String, _Attribute> _attributes;

  Attributes(this._typeName, Map<String, AttributeSpec> specs)
    : _attributes = specs.map((name, spec) => MapEntry(name, _Attribute(spec)));

  bool get hasRequired =>
      _attributes.values.any((attribute) => attribute.defaultValue == null);

  /// The values that all nodes without attributes of their own share, or null
  /// if one is required.
  Attrs? get defaults => hasRequired
      ? null
      : _attributes.map((name, attr) => MapEntry(name, attr.defaultValue!));

  Attrs compute(Attrs? values) => _attributes.map(
    (name, attribute) => MapEntry(name, _valueOf(name, attribute, values)),
  );

  Json _valueOf(String name, _Attribute attribute, Attrs? values) {
    final given = values == null ? const JsonNull() : values[name];
    if (given == null) {
      return attribute.defaultValue ??
          (throw ProseMirrorException('No value supplied for attribute $name'));
    }
    _validate(name, attribute, given);
    return given;
  }

  void _validate(String name, _Attribute attribute, Json value) {
    final types = attribute.types;
    if (types != null && !types.contains(value.typeName)) {
      throw ValidationException(
        'Expected value of type ${types.join(',')} for attribute $name on '
        'type $_typeName, got ${value.typeName}',
      );
    }
  }

  /// Throws when `values` has other attributes, or values of the wrong type.
  void check(Attrs values, String kind, String name) {
    for (final attr in values.keys) {
      if (!_attributes.containsKey(attr)) {
        throw ProseMirrorException(
          'Unsupported attribute $attr for $kind of type $name',
        );
      }
    }
    _attributes.forEach((attr, attribute) {
      _validate(attr, attribute, values[attr] ?? const JsonNull());
    });
  }
}
