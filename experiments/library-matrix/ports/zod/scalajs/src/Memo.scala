// Zod's memoizer: a recursive container parses each input object once per call, which is what lets cyclic input end.
// A container that is not recursive takes its memo out on the first parse.

package zod

import scala.collection.mutable
import scala.collection.mutable.ArrayBuffer
import scala.scalajs.js

/** The output of an input object. `issues` is `None` until the container is finished. */
final class MemoEntry(val output: js.Any):
  var issues: Option[ArrayBuffer[Issue]] = None

type Bucket = WeakMap[js.Object, MemoEntry]

/** What one `safeParse` call shares: Zod's `ctx` with the memoizer's state on it. */
final class Context:
  private lazy val buckets = mutable.HashMap.empty[Schema, Bucket]
  private var backEdges: Option[WeakSet[js.Any]] = None

  /** Set right before a container parses and cleared right after, so that `alloc` registers only for the visit in
    * progress.
    */
  private var handoff: Option[Bucket] = None
  private val open = ArrayBuffer.empty[MemoEntry]

  /** Registers the empty output of the container that is being parsed. */
  def alloc(input: js.Any, output: js.Any): js.Any =
    for bucket <- handoff do
      handoff = None
      val entry = MemoEntry(output)
      bucket.set(input.asInstanceOf[js.Object], entry)
      open += entry
    output

  def bucket(schema: Schema): Bucket = buckets.getOrElseUpdate(schema, WeakMap())

  def visit(bucket: Bucket, payload: Payload, parse: (Payload, Context) => Payload): Payload =
    bucket.get(payload.value.asInstanceOf[js.Object]).toOption match
      case Some(entry) => recall(payload, entry)
      case None =>
        handoff = Some(bucket)
        val depth = open.length
        val result = parse(payload, this)
        handoff = None
        // A container that rejected its input outright allocated nothing.
        if open.length > depth then open.remove(open.length - 1).issues = Some(result.issues.map(_.copy()))
        result

  private def recall(payload: Payload, entry: MemoEntry): Payload =
    payload.value = entry.output
    entry.issues match
      case Some(issues) => payload.issues ++= issues.view.map(_.copy())
      case None =>
        payload.memo = true
        val edges = backEdges.getOrElse(WeakSet[js.Any]())
        backEdges = Some(edges.add(entry.output))
    payload

  /** Stops a transform that would read a container before it is finished. */
  def guard(value: js.Any): Unit =
    if backEdges.exists(_.has(value)) then
      throw IllegalStateException("Cannot parse a reference cycle that closes through a transform")

/** How sure the walk is that a schema contains itself; the surest answer of the parts wins. */
enum Recursion:
  case Not, Assumed, Proven

/** A schema whose values have parts. */
abstract class Container(params: Params, checks: IndexedSeq[Check]) extends Schema(params, checks):
  private enum State:
    case Unknown, Rechecked, Recursive, Detached

  private var state = State.Unknown
  private var last: Option[(Context, Bucket)] = None

  protected def parseParts(payload: Payload, context: Context): Payload

  final def parse(payload: Payload, context: Context): Payload =
    state match
      case State.Detached => return parseParts(payload, context)
      case State.Recursive => ()
      case _ =>
        recursion(mutable.HashSet.empty) match
          case Recursion.Not =>
            state = State.Detached
            return parseParts(payload, context)
          case Recursion.Assumed if state == State.Unknown => state = State.Rechecked
          case _ => state = State.Recursive
    if js.typeOf(payload.value) != "object" || payload.value == null then parseParts(payload, context)
    else context.visit(bucket(context), payload, parseParts)

  private def bucket(context: Context): Bucket = last match
    case Some((known, bucket)) if known eq context => bucket
    case _ =>
      val bucket = context.bucket(this)
      last = Some((context, bucket))
      bucket
