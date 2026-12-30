// Issues and payloads.

package zod

import scala.collection.mutable.ArrayBuffer
import scala.scalajs.js

type PathKey = String | Double

final case class Bound(origin: String, limit: Double, inclusive: Boolean = true, exact: Boolean = false, note: Option[String] = None)

enum Format:
  /** A format with a name in the messages; `url` has no pattern. */
  case Named(format: String, label: String, pattern: Option[String])
  case Regex(pattern: String)
  case Includes(part: String)
  case StartsWith(prefix: String)
  case EndsWith(suffix: String)

enum Details:
  case InvalidType(expected: String, received: Option[String] = None, format: Option[String] = None)
  case InvalidValue(values: IndexedSeq[js.Any])
  case TooBig(bound: Bound)
  case TooSmall(bound: Bound)
  case InvalidFormat(format: Format)
  case NotMultipleOf(divisor: Double)
  case UnrecognizedKeys(keys: IndexedSeq[String])
  case InvalidKey(issues: IndexedSeq[ZodIssue])
  case InvalidUnion(errors: IndexedSeq[IndexedSeq[ZodIssue]])
  case NoMatchingDiscriminator(discriminator: String, options: IndexedSeq[js.Any])
  case Custom

/** An issue as `safeParse` reports it. */
final case class ZodIssue(details: Details, path: IndexedSeq[PathKey], message: String)

/** What the user passed to a schema or a check. */
final case class Params(error: Option[String] = None, abort: Boolean = false)

/** An issue on its way out of the parsers.
  *
  * @param inst the schema or check that raised it
  * @param resume Zod's `continue`: a missing one aborts too, but only `false` stops the length checks
  */
final class Issue(
    val details: Details,
    val input: js.Any,
    val inst: Option[Params] = None,
    var path: Option[ArrayBuffer[PathKey]] = None,
    val message: Option[String] = None,
    var resume: Option[Boolean] = None,
):
  /** The schema that the check in `inst` belongs to. */
  var schema: Option[Params] = None

  def copy(details: Details = details): Issue =
    val issue = Issue(details, input, inst, path.map(_.clone()), message, resume)
    issue.schema = schema
    issue

  /** Zod's `finalizeIssue`. */
  def finished: ZodIssue =
    val given_ = message.filter(_.nonEmpty).orElse(inst.flatMap(_.error)).orElse(schema.flatMap(_.error))
    ZodIssue(details, path.fold(IndexedSeq.empty)(_.toIndexedSeq), given_.getOrElse(Messages.english(this)))

final class Payload(var value: js.Any, val issues: ArrayBuffer[Issue] = ArrayBuffer.empty):
  var aborted = false

  /** The value is a container that is still being parsed further up. */
  var memo = false

  def isAborted(start: Int = 0): Boolean =
    aborted || (start until issues.length).exists(index => !issues(index).resume.contains(true))

  def isExplicitlyAborted: Boolean = aborted || issues.exists(_.resume.contains(false))

  def fail(issue: Issue): Payload =
    issues += issue
    this

  /** Takes over the issues of a child at `key`: `push(...prefixIssues(key, issues))`. */
  def adopt(key: PathKey, others: ArrayBuffer[Issue]): Unit =
    for issue <- others do
      issue.path match
        case Some(path) => path.prepend(key)
        case None => issue.path = Some(ArrayBuffer(key))
      issues += issue

  def attachSchema(start: Int, params: Params): Unit =
    for index <- start until issues.length do
      val issue = issues(index)
      if issue.schema.isEmpty then issue.schema = Some(params)

  def finished: IndexedSeq[ZodIssue] = issues.view.map(_.finished).toIndexedSeq
