package zod

import scala.collection.mutable
import scala.scalajs.js

/** Zod's record parser. */
final class RecordSchema(keySchema: Schema, valueSchema: Schema, params: Params, checks: IndexedSeq[Check])
    extends Container(params, checks):
  override def parts: Option[Iterable[Schema]] = Some(Seq(keySchema, valueSchema))

  protected def parseParts(payload: Payload, context: Context): Payload = payload.value match
    case Fields(input) if input.isPlain =>
      val values = keySchema.values
      val output = newFields()
      payload.value = context.alloc(payload.value, output)
      values match
        case Some(values) => parseListed(payload, output, input, context, values)
        case None => parseOpen(payload, output, input, context)
    case _ => invalidType(payload, "record")

  /** The key schema lists its keys, so each must be there and no other may. */
  private def parseListed(payload: Payload, output: Fields, input: Fields, context: Context, values: Values): Payload =
    val known = mutable.HashSet.empty[String]
    def parseKey(key: js.Any, name: String, path: PathKey): Unit =
      known += name
      if name != "__proto__" then
        val result = keySchema.run(Payload(key), context)
        if result.issues.nonEmpty then invalidKey(payload, result, path, key)
        else store(payload, output, input, context, result.value, name, path)
    values.foreach:
      case name: String => parseKey(name, name, name)
      case number: Double => parseKey(number, number.toString, number)
      case _ => ()
    val unrecognized = input.fieldNames.filterNot(known)
    if unrecognized.nonEmpty then
      payload.fail(Issue(Details.UnrecognizedKeys(unrecognized.toIndexedSeq), input, Some(params), resume = Some(true)))
    payload

  private def parseOpen(payload: Payload, output: Fields, input: Fields, context: Context): Payload =
    for key <- input.ownKeys if key != "__proto__" && input.isEnumerable(key) do
      val first = keySchema.run(Payload(key), context)
      val result =
        if RecordSchema.numeric.test(key) && first.issues.nonEmpty then
          val retry = keySchema.run(Payload(asNumber(key)), context)
          if retry.issues.isEmpty then retry else first
        else first
      if result.issues.nonEmpty then invalidKey(payload, result, key, key)
      else store(payload, output, input, context, result.value, key, key)
    payload

  private def invalidKey(payload: Payload, result: Payload, key: PathKey, input: js.Any): Unit =
    payload.fail(Issue(Details.InvalidKey(result.finished), input, Some(params), Some(mutable.ArrayBuffer(key))))

  /** Parses the value of `name` and stores it under the key the key schema gave. */
  private def store(
      payload: Payload,
      output: Fields,
      input: Fields,
      context: Context,
      outputKey: js.Any,
      name: String,
      path: PathKey,
  ): Unit =
    val key = asText(outputKey)
    if key != "__proto__" then
      val result = valueSchema.run(Payload(input(name)), context)
      if result.issues.nonEmpty then payload.adopt(path, result.issues)
      output(key) = result.value

object RecordSchema:
  private val numeric = js.RegExp("^-?\\d+(?:\\.\\d+)?$")
