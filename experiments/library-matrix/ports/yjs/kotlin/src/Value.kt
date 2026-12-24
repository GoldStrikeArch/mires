// What a shared type holds: the plain data of ContentAny, or another shared type (AbstractType
// extends Value in Types.kt).

package yjs

abstract class Value

object UndefinedValue : Value()

object NullValue : Value()

class BoolValue(val value: Boolean) : Value()

class NumberValue(val value: Double) : Value()

class StringValue(val value: String) : Value()

class ArrayValue(val items: ArrayList<Value>) : Value()

/** A plain object. The keys are unique and keep their insertion order. */
class ObjectValue(val keys: ArrayList<String>, val values: ArrayList<Value>) : Value()
