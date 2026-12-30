package zod

import scala.scalajs.js
import scala.scalajs.js.JSConverters.*

private type Shown = js.Dictionary[js.Any]

/** The full results for `detail`. */
object Report:
  def success(value: js.Any): js.Any = js.Dictionary[js.Any]("success" -> true, "data" -> value)

  def failure(issues: IndexedSeq[ZodIssue]): js.Any =
    js.Dictionary[js.Any]("success" -> false, "issues" -> issues.map(show).toJSArray, "flat" -> flatten(issues))

  /** An issue with its fields in the order of libraries/zod/program.mjs. */
  private def show(issue: ZodIssue): js.Any =
    val shown = js.Dictionary[js.Any]("code" -> Digest.code(issue.details))
    issue.details match
      case Details.InvalidType(expected, received, format) =>
        shown("expected") = expected
        received.foreach(shown("received") = _)
        format.foreach(shown("format") = _)
      case Details.InvalidValue(values) => shown("values") = values.toJSArray
      case Details.TooBig(bound) => showBound(shown, "maximum", bound)
      case Details.TooSmall(bound) => showBound(shown, "minimum", bound)
      case Details.InvalidFormat(format) => showFormat(shown, format)
      case Details.NotMultipleOf(divisor) =>
        shown("origin") = "number"
        shown("divisor") = divisor
      case Details.UnrecognizedKeys(keys) => shown("keys") = keys.toJSArray
      case Details.InvalidKey(issues) =>
        shown("origin") = "record"
        shown("issues") = issues.map(show).toJSArray
      case Details.InvalidUnion(errors) => shown("errors") = errors.map(_.map(show).toJSArray).toJSArray
      case Details.NoMatchingDiscriminator(discriminator, options) =>
        shown("discriminator") = discriminator
        shown("options") = options.toJSArray
        shown("note") = "No matching discriminator"
        shown("errors") = js.Array[js.Any]()
      case Details.Custom => ()
    shown("path") = issue.path.map(_.asInstanceOf[js.Any]).toJSArray
    shown("message") = issue.message
    shown

  private def showBound(shown: Shown, limitKey: String, bound: Bound): Unit =
    shown("origin") = bound.origin
    shown(limitKey) = bound.limit
    shown("inclusive") = bound.inclusive
    if bound.exact then shown("exact") = true
    bound.note.foreach(shown("note") = _)

  private def showFormat(shown: Shown, format: Format): Unit =
    val (name, detail) = format match
      case Format.Named(name, _, pattern) => (name, pattern.map("pattern" -> _))
      case Format.Regex(pattern) => ("regex", Some("pattern" -> pattern))
      case Format.Includes(part) => ("includes", Some("includes" -> part))
      case Format.StartsWith(prefix) => ("starts_with", Some("prefix" -> prefix))
      case Format.EndsWith(suffix) => ("ends_with", Some("suffix" -> suffix))
    shown("format") = name
    for (key, text) <- detail do
      shown("origin") = "string"
      shown(key) = text

  /** Zod's `flattenError`. */
  private def flatten(issues: IndexedSeq[ZodIssue]): js.Any =
    val formErrors = js.Array[String]()
    val fieldErrors = js.Dictionary[js.Array[String]]()
    for issue <- issues do
      val messages = issue.path.headOption.fold(formErrors)(key => fieldErrors.getOrElseUpdate(key.toString, js.Array()))
      messages.push(issue.message)
    js.Dictionary[js.Any]("formErrors" -> formErrors, "fieldErrors" -> fieldErrors)
