// Schemas without parts.

package zod

import scala.collection.mutable
import scala.scalajs.js

/** An object without a primitive value makes `convert` throw, and stays as it is. */
private def coerced(value: js.Any, convert: js.Any => js.Any): js.Any =
  try convert(value)
  catch case _: js.JavaScriptException => value

final class StringSchema(coerce: Boolean, params: Params, checks: IndexedSeq[Check]) extends Schema(params, checks):
  def parse(payload: Payload, context: Context): Payload =
    if coerce then payload.value = coerced(payload.value, asText(_))
    (payload.value: Any) match
      case _: String => payload
      case _ => invalidType(payload, "string")

final class NumberSchema(coerce: Boolean, params: Params, checks: IndexedSeq[Check]) extends Schema(params, checks):
  def parse(payload: Payload, context: Context): Payload =
    if coerce then payload.value = coerced(payload.value, asNumber(_))
    (payload.value: Any) match
      case number: Double if !number.isNaN && !number.isInfinite => payload
      case number: Double => fail(payload, Details.InvalidType("number", received = Some(number.toString)))
      case _ => invalidType(payload, "number")

final class BooleanSchema(coerce: Boolean, params: Params, checks: IndexedSeq[Check]) extends Schema(params, checks):
  def parse(payload: Payload, context: Context): Payload =
    if coerce then payload.value = asBoolean(payload.value)
    (payload.value: Any) match
      case _: Boolean => payload
      case _ => invalidType(payload, "boolean")

/** A format is a schema and a check at once: its own check runs before the others. */
object Formats:
  private val email =
    "^(?:[A-Za-z0-9_'+\\-]+\\.)*[A-Za-z0-9_'+\\-]*[A-Za-z0-9_+-]@(?:[A-Za-z0-9][A-Za-z0-9\\-]*\\.)+[A-Za-z]{2,}$"
  private val uuid =
    "^([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-8][0-9a-fA-F]{3}-[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}" +
      "|00000000-0000-0000-0000-000000000000|ffffffff-ffff-ffff-ffff-ffffffffffff)$"

  def int(params: Params, checks: IndexedSeq[Check]): Schema =
    NumberSchema(false, params, SafeInteger(params) +: checks)

  def email(params: Params, checks: IndexedSeq[Check]): Schema =
    StringSchema(false, params, NamedFormat("email", "email address", js.RegExp(email), params) +: checks)

  def uuid(params: Params, checks: IndexedSeq[Check]): Schema =
    StringSchema(false, params, NamedFormat("uuid", "UUID", js.RegExp(uuid), params) +: checks)

  def url(params: Params, checks: IndexedSeq[Check]): Schema =
    StringSchema(false, params, UrlFormat(params) +: checks)

/** `null` or `undefined`. */
final class NothingSchema(expected: js.Any, name: String, params: Params, checks: IndexedSeq[Check])
    extends Schema(params, checks):
  override protected def findValues: Option[Values] = Some(mutable.LinkedHashSet(expected))

  def parse(payload: Payload, context: Context): Payload =
    if js.special.strictEquals(payload.value, expected) then payload else invalidType(payload, name)

/** Both `any` and `unknown`. */
final class AnySchema(checks: IndexedSeq[Check] = IndexedSeq.empty) extends Schema(checks = checks):
  def parse(payload: Payload, context: Context): Payload = payload

final class NeverSchema(params: Params = Params(), checks: IndexedSeq[Check] = IndexedSeq.empty)
    extends Schema(params, checks):
  def parse(payload: Payload, context: Context): Payload = invalidType(payload, "never")

final class LiteralSchema(literals: IndexedSeq[js.Any], params: Params, checks: IndexedSeq[Check])
    extends Schema(params, checks):
  private val set: Values = mutable.LinkedHashSet.from(literals)

  override protected def findValues: Option[Values] = Some(set)

  def parse(payload: Payload, context: Context): Payload =
    if set.contains(payload.value) then payload else fail(payload, Details.InvalidValue(literals))

object LiteralSchema:
  /** `z.enum` makes an object from the list, whose order puts integer names first. */
  def enumeration(names: Iterable[String], params: Params, checks: IndexedSeq[Check]): LiteralSchema =
    val entries = newFields()
    for name <- names do entries(name) = name
    LiteralSchema(entries.fieldNames.map(entries(_)).toIndexedSeq, params, checks)
