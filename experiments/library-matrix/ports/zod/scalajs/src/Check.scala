// Zod's checks: refinements that run on a value after its schema accepted the type.

package zod

import scala.collection.mutable.ArrayBuffer
import scala.scalajs.js
import scala.scalajs.js.JSStringOps.*

abstract class Check(val params: Params):
  def run(payload: Payload): Unit

  protected def push(payload: Payload, details: Details, resume: Boolean = !params.abort): Unit =
    payload.fail(Issue(details, payload.value, Some(params), resume = Some(resume)))

/** A check is only attached to schemas whose values it accepts, so other values never arrive. */
abstract class NumberCheck(params: Params) extends Check(params):
  protected def test(payload: Payload, number: Double): Unit

  final def run(payload: Payload): Unit = (payload.value: Any) match
    case number: Double => test(payload, number)
    case _ => ()

abstract class TextCheck(params: Params) extends Check(params):
  protected def test(payload: Payload, text: String): Unit

  final def run(payload: Payload): Unit = (payload.value: Any) match
    case text: String => test(payload, text)
    case _ => ()

final class LessThan(limit: Double, inclusive: Boolean, params: Params) extends NumberCheck(params):
  protected def test(payload: Payload, number: Double): Unit =
    if !(if inclusive then number <= limit else number < limit) then
      push(payload, Details.TooBig(Bound("number", limit, inclusive)))

final class GreaterThan(limit: Double, inclusive: Boolean, params: Params) extends NumberCheck(params):
  protected def test(payload: Payload, number: Double): Unit =
    if !(if inclusive then number >= limit else number > limit) then
      push(payload, Details.TooSmall(Bound("number", limit, inclusive)))

final class MultipleOf(divisor: Double, params: Params) extends NumberCheck(params):
  protected def test(payload: Payload, number: Double): Unit =
    if floatSafeRemainder(number, divisor) != 0 then push(payload, Details.NotMultipleOf(divisor))

  private def floatSafeRemainder(value: Double, step: Double): Double =
    val ratio = value / step
    val rounded = js.Math.round(ratio)
    val tolerance = 4 * math.ulp(1.0) * math.max(math.abs(ratio), 1)
    if math.abs(ratio - rounded) < tolerance then 0 else ratio - rounded

final class SafeInteger(params: Params) extends NumberCheck(params):
  private val maxSafeInteger = 9007199254740991.0

  private def bound(limit: Double) =
    Bound("int", limit, note = Some("Integers must be within the safe integer range."))

  protected def test(payload: Payload, number: Double): Unit =
    if number.isNaN || number.isInfinite || math.floor(number) != number then
      push(payload, Details.InvalidType("int", format = Some("safeint")), resume = false)
    else if number > maxSafeInteger then
      push(payload, Details.TooBig(bound(maxSafeInteger)))
    else if number < -maxSafeInteger then
      push(payload, Details.TooSmall(bound(-maxSafeInteger)))

private val highSurrogate = js.RegExp("[\\uD800-\\uDBFF]")
private val lineBreaks = js.RegExp("[\\t\\n\\r]", "g")

/** The length checks run even after an issue, on any value that has a length. */
abstract class LengthCheck(params: Params) extends Check(params):
  /** The length a container may have at most, if this check says so. */
  def cap: Option[Double] = None

  /** Whether the code points of a text with this many UTF-16 units have to be counted. */
  protected def mustCount(units: Int): Boolean
  protected def test(payload: Payload, origin: String, length: Double): Unit

  final def applies(payload: Payload): Boolean = lengthOf(payload.value).isDefined

  final def run(payload: Payload): Unit = (payload.value: Any) match
    case text: String =>
      test(payload, "string", if mustCount(text.length) then codePointLength(text) else text.length)
    case Items(items) => test(payload, "array", items.length)
    case _ => for length <- lengthOf(payload.value) do test(payload, "unknown", asNumber(length))

  /** Zod's `codePointLength`: UTF-16 units, with each surrogate pair counted once. */
  private def codePointLength(text: String): Int =
    if !highSurrogate.test(text) then text.length
    else
      var count = text.length
      var index = 0
      while index < text.length - 1 do
        if text(index).isHighSurrogate && text(index + 1).isLowSurrogate then
          count -= 1
          index += 1
        index += 1
      count

final class MaxLength(limit: Double, params: Params) extends LengthCheck(params):
  override def cap: Option[Double] = Some(limit)
  protected def mustCount(units: Int): Boolean = units > limit
  protected def test(payload: Payload, origin: String, length: Double): Unit =
    if !(length <= limit) then push(payload, Details.TooBig(Bound(origin, limit)))

final class MinLength(limit: Double, params: Params) extends LengthCheck(params):
  protected def mustCount(units: Int): Boolean = units >= limit && units < limit * 2
  protected def test(payload: Payload, origin: String, length: Double): Unit =
    if !(length >= limit) then push(payload, Details.TooSmall(Bound(origin, limit)))

final class ExactLength(limit: Double, params: Params) extends LengthCheck(params):
  override def cap: Option[Double] = Some(limit)
  protected def mustCount(units: Int): Boolean = units >= limit && units <= limit * 2
  protected def test(payload: Payload, origin: String, length: Double): Unit =
    val bound = Bound(origin, limit, exact = true)
    val isNumber = lengthOf(payload.value).exists(js.typeOf(_) == "number")
    if length > limit then push(payload, Details.TooBig(bound))
    else if length != limit || !isNumber then push(payload, Details.TooSmall(bound))

private def matches(pattern: js.RegExp, text: String): Boolean =
  pattern.lastIndex = 0
  pattern.test(text)

final class NamedFormat(format: String, label: String, pattern: js.RegExp, params: Params) extends TextCheck(params):
  protected def test(payload: Payload, text: String): Unit =
    if !matches(pattern, text) then
      push(payload, Details.InvalidFormat(Format.Named(format, label, Some(pattern.toString))))

final class UrlFormat(params: Params) extends TextCheck(params):
  protected def test(payload: Payload, text: String): Unit =
    val trimmed = text.jsTrim
    if HostUrl.canParse(trimmed) then payload.value = trimmed.jsReplace(lineBreaks, "")
    else push(payload, Details.InvalidFormat(Format.Named("url", "URL", None)))

final class RegexFormat(pattern: js.RegExp, params: Params) extends TextCheck(params):
  protected def test(payload: Payload, text: String): Unit =
    if !matches(pattern, text) then push(payload, Details.InvalidFormat(Format.Regex(pattern.toString)))

final class Includes(part: String, params: Params) extends TextCheck(params):
  protected def test(payload: Payload, text: String): Unit =
    if !text.contains(part) then push(payload, Details.InvalidFormat(Format.Includes(part)))

final class StartsWith(prefix: String, params: Params) extends TextCheck(params):
  protected def test(payload: Payload, text: String): Unit =
    if !text.startsWith(prefix) then push(payload, Details.InvalidFormat(Format.StartsWith(prefix)))

final class EndsWith(suffix: String, params: Params) extends TextCheck(params):
  protected def test(payload: Payload, text: String): Unit =
    if !text.endsWith(suffix) then push(payload, Details.InvalidFormat(Format.EndsWith(suffix)))

final class Overwrite(change: String => String) extends TextCheck(Params()):
  protected def test(payload: Payload, text: String): Unit = payload.value = change(text)

final class Refine(holds: js.Any => Boolean, path: Seq[PathKey], params: Params) extends Check(params):
  def run(payload: Payload): Unit =
    if !holds(payload.value) then
      val own = Some(ArrayBuffer.from(path))
      payload.fail(Issue(Details.Custom, payload.value, Some(params), own, resume = Some(!params.abort)))

type AddIssue = (PathKey, String) => Unit

final class SuperRefine(refinement: (js.Any, AddIssue) => Unit) extends Check(Params()):
  def run(payload: Payload): Unit = refinement(
    payload.value,
    (key, message) =>
      payload.fail(Issue(Details.Custom, payload.value, None, Some(ArrayBuffer(key)), Some(message), Some(true))),
  )
