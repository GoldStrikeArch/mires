// Unions, plain and discriminated.

package zod

import scala.collection.mutable
import scala.scalajs.js

sealed abstract class Alternatives(options: IndexedSeq[Schema], params: Params, checks: IndexedSeq[Check])
    extends Schema(params, checks):
  override def parts: Option[Iterable[Schema]] = Some(options)

  override protected def findOptin: OptIn =
    if options.exists(_.optin == OptIn.Defaulted) then OptIn.Defaulted
    else if options.exists(_.optin != OptIn.Required) then OptIn.Optional
    else OptIn.Required

  override protected def findOptionalOut: Boolean = options.exists(_.isOptionalOut)

  override protected def findValues: Option[Values] =
    Option.when(options.forall(_.values.nonEmpty))(mutable.LinkedHashSet.from(options.flatMap(_.values).flatten))

final class UnionSchema(options: IndexedSeq[Schema], params: Params, checks: IndexedSeq[Check])
    extends Alternatives(options, params, checks):
  def parse(payload: Payload, context: Context): Payload =
    if options.length == 1 then options.head.run(payload, context)
    else
      val results = mutable.ArrayBuffer.empty[Payload]
      val matched = options.iterator
        .map(_.run(Payload(payload.value), context))
        .find: result =>
          val matches = result.issues.isEmpty
          if !matches then results += result
          matches
      matched.getOrElse(handleResults(payload, results))

  /** No option matched. One that only failed checks which do not abort still gives the result. */
  private def handleResults(payload: Payload, results: mutable.ArrayBuffer[Payload]): Payload =
    results.filterNot(_.isAborted()) match
      case mutable.ArrayBuffer(only) => only
      case _ => fail(payload, Details.InvalidUnion(results.view.map(_.finished).toIndexedSeq))

final class DiscriminatedUnion(
    discriminator: String,
    options: IndexedSeq[Schema],
    params: Params,
    checks: IndexedSeq[Check],
) extends Alternatives(options, params, checks):
  for (option, index) <- options.zipWithIndex do
    option match
      case schema: ObjectSchema if !schema.shape.contains(discriminator) => invalidOption(index)
      case _ => ()

  /** Zod's `discriminatorMap`. `None` marks a value that more than one option claims. */
  private lazy val optionsByValue: mutable.LinkedHashMap[Any, Option[Schema]] =
    val map = mutable.LinkedHashMap.empty[Any, Option[Schema]]
    for (option, index) <- options.zipWithIndex do
      option.propValues.flatMap(_.get(discriminator)) match
        case Some(values) if values.nonEmpty =>
          for value <- values do
            if !map.contains(value) then map(value) = Some(option)
            else if js.isUndefined(value) then map(value) = None
            else throw IllegalStateException(s"Duplicate discriminator value \"$value\"")
        case _ => invalidOption(index)
    map

  override protected def findPropValues: Option[PropValues] =
    val props: PropValues = mutable.LinkedHashMap.empty
    var omittable = 0
    for (option, index) <- options.zipWithIndex do
      option.propValues match
        case Some(own) if own.nonEmpty =>
          if own.get(discriminator).exists(_.contains(undefined)) then omittable += 1
          for (key, values) <- own do props.getOrElseUpdate(key, mutable.LinkedHashSet.empty) ++= values
        case _ => invalidOption(index)
    if omittable > 1 then props.get(discriminator).foreach(_ -= undefined)
    Some(props)

  def parse(payload: Payload, context: Context): Payload = payload.value match
    case Fields(input) =>
      optionsByValue.get(input(discriminator)).flatten match
        case Some(option) => option.run(payload, context)
        case None =>
          val known = optionsByValue.collect { case (value, Some(_)) => value.asInstanceOf[js.Any] }
          val details = Details.NoMatchingDiscriminator(discriminator, known.toIndexedSeq)
          payload.fail(Issue(details, payload.value, Some(params), Some(mutable.ArrayBuffer(discriminator))))
    case _ => invalidType(payload, "object")

  private def invalidOption(index: Int): Nothing =
    throw IllegalStateException(s"Invalid discriminated union option at index \"$index\"")
