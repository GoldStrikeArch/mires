package zod

import scala.collection.mutable
import scala.scalajs.js

/** What a schema makes of an absent key. */
enum OptIn:
  case Required, Optional, Defaulted

/** Values as `Set` holds them, and the lists of values of an object's fields. */
type Values = mutable.LinkedHashSet[Any]
type PropValues = mutable.LinkedHashMap[String, Values]

/** What all schemas share: facts about them, `run` with its checks, and `safeParse`. */
abstract class Schema(val params: Params = Params(), val checks: IndexedSeq[Check] = IndexedSeq.empty):
  private val optinProp = LazyProp(OptIn.Required, findOptin)
  private val optionalOutProp = LazyProp(false, findOptionalOut)
  private val valuesProp = LazyProp(None, findValues)
  private val propValuesProp = LazyProp(None, findPropValues)
  private var isRecursive: Option[Boolean] = None

  protected def findOptin: OptIn = OptIn.Required
  protected def findOptionalOut: Boolean = false
  protected def findValues: Option[Values] = None
  protected def findPropValues: Option[PropValues] = None

  final def optin: OptIn = optinProp.value

  /** `optout === "optional"`: the output may lack the key. */
  final def isOptionalOut: Boolean = optionalOutProp.value

  /** Every value the schema accepts, when that is a finite list. */
  final def values: Option[Values] = valuesProp.value

  /** The finite lists of values of an object's fields, for discriminators. */
  final def propValues: Option[PropValues] = propValuesProp.value

  /** The schemas inside this one; `None` when it is not resolved yet. */
  def parts: Option[Iterable[Schema]] = Some(Nil)

  def parse(payload: Payload, context: Context): Payload

  final def run(payload: Payload, context: Context): Payload =
    val result = parse(payload, context)
    if checks.isEmpty || result.memo then result else runChecks(result)

  private def runChecks(payload: Payload): Payload =
    var aborted = payload.isAborted()
    for check <- checks do
      val runs = check match
        case length: LengthCheck => !payload.isExplicitlyAborted && length.applies(payload)
        case _ => !aborted
      if runs then
        val start = payload.issues.length
        check.run(payload)
        if payload.issues.length != start then
          payload.attachSchema(start, params)
          aborted ||= payload.isAborted(start)
    payload

  protected final def invalidType(payload: Payload, expected: String): Payload =
    fail(payload, Details.InvalidType(expected))

  protected final def fail(payload: Payload, details: Details): Payload =
    payload.fail(Issue(details, payload.value, Some(params)))

  /** Zod's `isRecursive`: whether the schema's parts lead back to it. */
  final def recursion(stack: mutable.HashSet[Schema]): Recursion = isRecursive match
    case Some(answer) => if answer then Recursion.Proven else Recursion.Not
    case None if !stack.add(this) => Recursion.Proven
    case None =>
      val result = parts match
        case None => Recursion.Assumed
        case Some(parts) =>
          var surest = Recursion.Not
          for part <- parts if surest != Recursion.Proven do
            val answer = part.recursion(stack)
            if answer.ordinal > surest.ordinal then surest = answer
          surest
      stack -= this
      // An assumed answer must not outlive the resolution that settles it.
      if result != Recursion.Assumed then isRecursive = Some(result == Recursion.Proven)
      result

  final def safeParse(value: js.Any): Either[IndexedSeq[ZodIssue], js.Any] =
    val result = run(Payload(value), Context())
    if result.issues.nonEmpty then Left(result.finished) else Right(result.value)
