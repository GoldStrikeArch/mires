/// An attribute value, and what documents and steps are serialized to. All
/// numbers are integers.
sealed class Json {
  const Json();

  /// The name that `validate` specifications use for the type of the value.
  String get typeName;
}

final class JsonNull extends Json {
  const JsonNull();

  @override
  String get typeName => 'null';

  @override
  bool operator ==(Object other) => other is JsonNull;

  @override
  int get hashCode => 0;
}

final class JsonBool extends Json {
  final bool value;

  const JsonBool(this.value);

  @override
  String get typeName => 'boolean';

  @override
  bool operator ==(Object other) => other is JsonBool && other.value == value;

  @override
  int get hashCode => value.hashCode;
}

final class JsonNumber extends Json {
  final int value;

  const JsonNumber(this.value);

  @override
  String get typeName => 'number';

  @override
  bool operator ==(Object other) => other is JsonNumber && other.value == value;

  @override
  int get hashCode => value.hashCode;
}

final class JsonString extends Json {
  final String value;

  const JsonString(this.value);

  @override
  String get typeName => 'string';

  @override
  bool operator ==(Object other) => other is JsonString && other.value == value;

  @override
  int get hashCode => value.hashCode;
}

final class JsonArray extends Json {
  final List<Json> items;

  const JsonArray(this.items);

  @override
  String get typeName => 'object';

  @override
  bool operator ==(Object other) {
    if (other is! JsonArray || other.items.length != items.length) return false;
    for (var i = 0; i < items.length; i++) {
      if (items[i] != other.items[i]) return false;
    }
    return true;
  }

  @override
  int get hashCode => Object.hashAll(items);
}

final class JsonObject extends Json {
  final Map<String, Json> fields;

  const JsonObject(this.fields);

  @override
  String get typeName => 'object';

  Json? operator [](String name) => fields[name];

  String? string(String name) => switch (fields[name]) {
    JsonString(:final value) => value,
    _ => null,
  };

  int? integer(String name) => switch (fields[name]) {
    JsonNumber(:final value) => value,
    _ => null,
  };

  @override
  bool operator ==(Object other) =>
      other is JsonObject && sameFields(fields, other.fields);

  @override
  int get hashCode => Object.hashAllUnordered(fields.keys);
}

bool sameFields(Map<String, Json> a, Map<String, Json> b) {
  if (identical(a, b)) return true;
  if (a.length != b.length) return false;
  for (final MapEntry(:key, :value) in a.entries) {
    if (b[key] != value) return false;
  }
  return true;
}
