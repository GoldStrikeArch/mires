// Zod's intersection, with `mergeValues`.

package zod

import scala.collection.mutable
import scala.scalajs.js
import scala.scalajs.js.JSConverters.*

/** The merged value, or the path at which the two sides differ. */
private def mergeValues(a: js.Any, b: js.Any): Either[List[PathKey], js.Any] =
  if js.special.strictEquals(a, b) then Right(a)
  else
    (a, b) match
      case (Fields(x), Fields(y)) if x.isPlain && y.isPlain => mergeFields(x, y)
      case (Items(x), Items(y)) if x.length == y.length => mergeItems(x, y)
      case _ => Left(Nil)

private def mergeFields(a: Fields, b: Fields): Either[List[PathKey], js.Any] =
  def keys(fields: Fields) = fields.fieldNames.filter(_ != "__proto__")
  val bKeys = keys(b)
  val shared = keys(a).filter(bKeys.contains(_))
  val merged = newFields()
  for key <- keys(a) do merged(key) = a(key)
  for key <- bKeys do merged(key) = b(key)
  for key <- shared do
    mergeValues(a(key), b(key)) match
      case Right(value) => merged(key) = value
      case Left(path) => return Left(key :: path)
  Right(merged)

private def mergeItems(a: Items, b: Items): Either[List[PathKey], js.Any] =
  val merged = js.Array[js.Any]()
  for index <- 0 until a.length do
    mergeValues(a(index), b(index)) match
      case Right(value) => merged.push(value)
      case Left(path) => return Left(index.toDouble :: path)
  Right(merged)

/** Which sides rejected a key. It counts as rejected only when both did. */
private final class Rejected:
  var left = false
  var right = false

final class IntersectionSchema(left: Schema, right: Schema, checks: IndexedSeq[Check]) extends Schema(checks = checks):
  override def parts: Option[Iterable[Schema]] = Some(Seq(left, right))

  def parse(payload: Payload, context: Context): Payload =
    val leftResult = left.run(Payload(payload.value), context)
    val rightResult = right.run(Payload(payload.value), context)
    handleResults(payload, leftResult, rightResult)

  private def handleResults(payload: Payload, left: Payload, right: Payload): Payload =
    val rejections = mutable.LinkedHashMap.empty[String, Rejected]
    val keyIssues = mutable.HashMap.empty[String, Issue]
    var unrecognized: Option[(Issue, IndexedSeq[String])] = None

    def collect(issue: Issue, reject: Rejected => Unit): Unit =
      (issue.details, issue.path.fold(Nil)(_.toList)) match
        case (Details.UnrecognizedKeys(keys), Nil) =>
          if unrecognized.isEmpty then unrecognized = Some((issue, keys))
          for key <- keys do reject(rejections.getOrElseUpdate(key, Rejected()))
        case (Details.InvalidKey(_), List(key)) =>
          keyIssues.getOrElseUpdate(key.toString, issue)
          reject(rejections.getOrElseUpdate(key.toString, Rejected()))
        case _ => payload.fail(issue)
    left.issues.foreach(collect(_, _.left = true))
    right.issues.foreach(collect(_, _.right = true))

    val both = rejections.collect { case (key, rejected) if rejected.left && rejected.right => key }.toIndexedSeq
    val aggregated = unrecognized.fold(IndexedSeq.empty): (issue, known) =>
      val keys = both.filter(known.contains)
      if keys.nonEmpty then payload.fail(issue.copy(Details.UnrecognizedKeys(keys)))
      keys
    for key <- both if !aggregated.contains(key) do keyIssues.get(key).foreach(payload.fail)

    mergeValues(left.value, right.value) match
      case Right(value) => payload.value = value
      case Left(_) if payload.isAborted() => ()
      case Left(path) =>
        val text = js.JSON.stringify(path.map(_.asInstanceOf[js.Any]).toJSArray)
        throw IllegalStateException(s"Unmergable intersection. Error path: $text")
    payload
