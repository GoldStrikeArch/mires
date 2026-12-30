// Schemas around another schema.

package zod

import scala.scalajs.js

private def atLeastOptional(inner: Schema): OptIn =
  if inner.optin == OptIn.Defaulted then OptIn.Defaulted else OptIn.Optional

final class OptionalSchema(inner: Schema, checks: IndexedSeq[Check]) extends Schema(checks = checks):
  override def parts: Option[Iterable[Schema]] = Some(Seq(inner))
  override protected def findOptin: OptIn = atLeastOptional(inner)
  override protected def findOptionalOut: Boolean = true
  override protected def findValues: Option[Values] = inner.values.map(_.clone() += undefined)

  def parse(payload: Payload, context: Context): Payload =
    if !js.isUndefined(payload.value) then inner.run(payload, context)
    else
      if inner.optin == OptIn.Defaulted then
        val result = inner.run(Payload(payload.value), context)
        payload.value = if result.issues.nonEmpty then undefined else result.value
      payload

final class NullableSchema(inner: Schema, checks: IndexedSeq[Check]) extends Schema(checks = checks):
  override def parts: Option[Iterable[Schema]] = Some(Seq(inner))
  override protected def findOptin: OptIn = inner.optin
  override protected def findOptionalOut: Boolean = inner.isOptionalOut
  override protected def findValues: Option[Values] = inner.values.map(_.clone() += null)

  def parse(payload: Payload, context: Context): Payload =
    if payload.value == null then payload else inner.run(payload, context)

final class DefaultSchema(inner: Schema, value: js.Any, checks: IndexedSeq[Check]) extends Schema(checks = checks):
  override def parts: Option[Iterable[Schema]] = Some(Seq(inner))
  override protected def findOptin: OptIn = OptIn.Defaulted
  override protected def findValues: Option[Values] = inner.values

  def parse(payload: Payload, context: Context): Payload =
    val result = if js.isUndefined(payload.value) then payload else inner.run(payload, context)
    if js.isUndefined(result.value) then result.value = shallowClone(value)
    result

/** `catchValue` gets the finished issues, as in Zod. */
final class CatchSchema(inner: Schema, catchValue: IndexedSeq[ZodIssue] => js.Any, checks: IndexedSeq[Check])
    extends Schema(checks = checks):
  override def parts: Option[Iterable[Schema]] = Some(Seq(inner))
  override protected def findOptin: OptIn = atLeastOptional(inner)
  override protected def findOptionalOut: Boolean = inner.isOptionalOut
  override protected def findValues: Option[Values] = inner.values

  def parse(payload: Payload, context: Context): Payload =
    val result = inner.run(Payload(payload.value), context)
    if result.issues.nonEmpty then payload.value = catchValue(result.finished)
    else
      payload.value = result.value
      if result.memo then payload.memo = true
    payload

final class TransformSchema(change: (js.Any, Payload) => js.Any, checks: IndexedSeq[Check])
    extends Schema(checks = checks):
  override protected def findOptin: OptIn = OptIn.Optional

  def parse(payload: Payload, context: Context): Payload =
    context.guard(payload.value)
    payload.value = change(payload.value, payload)
    payload

final class PipeSchema(from: Schema, to: Schema, checks: IndexedSeq[Check]) extends Schema(checks = checks):
  override def parts: Option[Iterable[Schema]] = Some(Seq(from, to))
  override protected def findOptin: OptIn = from.optin
  override protected def findOptionalOut: Boolean = to.isOptionalOut
  override protected def findValues: Option[Values] = from.values
  override protected def findPropValues: Option[PropValues] = from.propValues

  def parse(payload: Payload, context: Context): Payload =
    val left = from.run(payload, context)
    val stops = left.issues.exists: issue =>
      issue.details match
        case Details.UnrecognizedKeys(_) => false
        case _ => true
    if stops then
      left.aborted = true
      left
    else to.run(Payload(left.value, left.issues), context)

final class LazySchema(getter: () => Schema, checks: IndexedSeq[Check]) extends Schema(checks = checks):
  private var cached: Option[Schema] = None

  private def inner: Schema = cached.getOrElse:
    val schema = getter()
    cached = Some(schema)
    schema

  override def parts: Option[Iterable[Schema]] = cached.map(Seq(_))
  override protected def findOptin: OptIn = inner.optin
  override protected def findOptionalOut: Boolean = inner.isOptionalOut
  override protected def findPropValues: Option[PropValues] = inner.propValues

  def parse(payload: Payload, context: Context): Payload = inner.run(payload, context)
