// What a shared type holds: the plain data of ContentAny, or another shared type (AbstractType
// extends Value in Types.scala).
package yjs

import scala.scalajs.js

abstract class Value

object UndefinedValue extends Value

object NullValue extends Value

final class BoolValue(val value: Boolean) extends Value

final class NumberValue(val value: Double) extends Value

final class StringValue(val value: String) extends Value

final class ArrayValue(val items: js.Array[Value]) extends Value

/** A plain object. The keys are unique and keep their insertion order. */
final class ObjectValue(val keys: js.Array[String], val values: js.Array[Value]) extends Value
