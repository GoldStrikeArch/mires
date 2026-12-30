package zod

import scala.collection.mutable
import scala.scalajs.js

/** Zod's interpreted object parser. */
final class ObjectSchema(
    val shape: mutable.LinkedHashMap[String, Schema],
    catchall: Option[Schema],
    params: Params,
    checks: IndexedSeq[Check],
) extends Container(params, checks):
  private lazy val fields = shape.toArray
  private lazy val keySet = mutable.HashSet.from(shape.keys)

  override def parts: Option[Iterable[Schema]] = Some(shape.values ++ catchall)

  override protected def findPropValues: Option[PropValues] =
    val props: PropValues = mutable.LinkedHashMap.empty
    for
      (key, field) <- shape
      values <- field.values
    do
      val known = values.clone()
      if field.optin != OptIn.Required then known += undefined
      props(key) = known
    Some(props)

  protected def parseParts(payload: Payload, context: Context): Payload = payload.value match
    case Fields(input) =>
      val output = newFields()
      payload.value = context.alloc(payload.value, output)
      for (key, field) <- fields if key != "__proto__" do
        val optin = field.optin
        val isOptionalOut = field.isOptionalOut
        val result = field.run(Payload(input(key)), context)
        handleProperty(payload, output, key, input, optin, isOptionalOut, result)
      catchall.fold(payload)(handleCatchall(payload, output, input, context, _))
    case _ => invalidType(payload, "object")

  private def handleProperty(
      payload: Payload,
      output: Fields,
      key: String,
      input: Fields,
      optin: OptIn,
      isOptionalOut: Boolean,
      result: Payload,
  ): Unit =
    val present = input.has(key)
    val failed = result.issues.nonEmpty
    val ignored = !present && isOptionalOut && (optin == OptIn.Optional || (failed && optin != OptIn.Required))
    if !ignored then
      if failed then payload.adopt(key, result.issues)
      if !present && optin == OptIn.Required then
        if !failed then
          payload.fail(Issue(Details.InvalidType("nonoptional"), undefined, path = Some(mutable.ArrayBuffer(key))))
      else if !js.isUndefined(result.value) || present || (optin == OptIn.Defaulted && !isOptionalOut) then
        output(key) = result.value

  private def handleCatchall(payload: Payload, output: Fields, input: Fields, context: Context, catchall: Schema): Payload =
    val unrecognized = mutable.ArrayBuffer.empty[String]
    val optin = catchall.optin
    val isOptionalOut = catchall.isOptionalOut
    val isStrict = catchall.isInstanceOf[NeverSchema]
    for key <- input.fieldNames if !keySet(key) do
      if isStrict then unrecognized += key
      else if key != "__proto__" then
        val result = catchall.run(Payload(input(key)), context)
        handleProperty(payload, output, key, input, optin, isOptionalOut, result)
    if unrecognized.nonEmpty then
      payload.fail(Issue(Details.UnrecognizedKeys(unrecognized.toIndexedSeq), input, Some(params), resume = Some(true)))
    payload
