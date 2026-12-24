// What a shared type holds: the plain data of ContentAny, or another shared type (AbstractType
// extends Value in types.dart).

abstract class Value {
  const Value();
}

final class UndefinedValue extends Value {
  const UndefinedValue();
}

final class NullValue extends Value {
  const NullValue();
}

final class BoolValue extends Value {
  final bool value;
  const BoolValue(this.value);
}

final class NumberValue extends Value {
  final double value;
  const NumberValue(this.value);
}

final class StringValue extends Value {
  final String value;
  const StringValue(this.value);
}

final class ArrayValue extends Value {
  final List<Value> items;
  const ArrayValue(this.items);
}

/// A plain object. The keys are unique and keep their insertion order.
final class ObjectValue extends Value {
  final List<String> keys;
  final List<Value> values;
  const ObjectValue(this.keys, this.values);
}
