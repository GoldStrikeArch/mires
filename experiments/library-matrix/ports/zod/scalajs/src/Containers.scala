// Arrays and tuples.

package zod

import scala.scalajs.js

private def storeItem(payload: Payload, output: Items, index: Int, result: Payload): Unit =
  if result.issues.nonEmpty then payload.adopt(index.toDouble, result.issues)
  output(index) = result.value

final class ArraySchema(element: Schema, params: Params, checks: IndexedSeq[Check]) extends Container(params, checks):
  /** Zod's `sizeCaps`: the leading length checks. A later check may rewrite the value. */
  private def sizeCaps: IndexedSeq[(Double, Check)] =
    checks.view
      .map:
        case check: LengthCheck => Some(check)
        case _ => None
      .takeWhile(_.nonEmpty)
      .flatMap(check => check.flatMap(check => check.cap.map(_ -> check)))
      .toIndexedSeq

  private val cap = sizeCaps.map(_._1).minOption.getOrElse(Double.PositiveInfinity)

  override def parts: Option[Iterable[Schema]] = Some(Seq(element))

  /** Zod's `capSize`: an oversized array fails its size check before any element is parsed. */
  protected def parseParts(payload: Payload, context: Context): Payload = payload.value match
    case Items(items) =>
      val failed = if items.length > cap then sizeCaps.find((cap, _) => items.length > cap) else None
      failed match
        case Some((_, check)) => failSize(payload, check)
        case None => parseItems(payload, items, context)
    case _ => invalidType(payload, "array")

  private def failSize(payload: Payload, check: Check): Payload =
    val start = payload.issues.length
    check.run(payload)
    if payload.issues.length > start then payload.issues(start).resume = Some(false)
    payload.attachSchema(start, params)
    payload

  private def parseItems(payload: Payload, items: Items, context: Context): Payload =
    val output = new js.Array[js.Any](items.length)
    payload.value = context.alloc(items, output)
    for index <- 0 until items.length do
      storeItem(payload, output, index, element.run(Payload(items(index)), context))
    payload

final class TupleSchema(items: IndexedSeq[Schema], rest: Option[Schema], params: Params, checks: IndexedSeq[Check])
    extends Container(params, checks):
  override def parts: Option[Iterable[Schema]] = Some(items ++ rest)

  /** The first index from which every item may be absent. */
  private def optionalStart(omittable: Schema => Boolean): Int = items.lastIndexWhere(!omittable(_)) + 1

  protected def parseParts(payload: Payload, context: Context): Payload = payload.value match
    case Items(input) =>
      val output = js.Array[js.Any]()
      payload.value = context.alloc(input, output)
      val optinStart = optionalStart(_.optin != OptIn.Required)
      val optoutStart = optionalStart(_.isOptionalOut)
      if rest.isEmpty && input.length < optinStart then
        payload.fail(Issue(Details.TooSmall(Bound("array", optinStart)), input, Some(params)))
      else
        if rest.isEmpty && input.length > items.length then
          payload.fail(Issue(Details.TooBig(Bound("array", items.length)), input, Some(params)))
        val results = items.zipWithIndex.map((item, index) => item.run(Payload(input(index)), context))
        for
          rest <- rest
          index <- items.length until input.length
        do storeItem(payload, output, index, rest.run(Payload(input(index)), context))
        finish(payload, output, results, input.length, optoutStart)
    case _ => invalidType(payload, "tuple")

  /** Zod's `handleTupleResults`: an absent optional tail is cut off instead of filled. */
  private def finish(payload: Payload, output: Items, results: IndexedSeq[Payload], length: Int, optoutStart: Int): Payload =
    def isCut(index: Int): Boolean =
      index >= length && index >= optoutStart &&
        (items(index).optin == OptIn.Optional || results(index).issues.nonEmpty)
    val end = items.indices.find(isCut)
    for index <- 0 until end.getOrElse(items.length) do storeItem(payload, output, index, results(index))
    end.foreach(output.length = _)
    var last = output.length - 1
    while last >= length && items(last).isOptionalOut && js.isUndefined(output(last)) do
      output.length = last
      last -= 1
    payload
