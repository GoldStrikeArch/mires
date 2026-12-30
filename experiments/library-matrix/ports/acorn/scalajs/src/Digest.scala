// The digest: node counts by type and a hash over everything the walk reports.

package acorn

import scala.collection.IndexedSeq as Seq

final class Digest extends Sink:
  import Digest.*

  private var state = 0x811c9dc5
  private var count = 0
  private val counts = Array.fill(NodeType.values.length)(0)

  def hash: Int = state
  def nodes: Int = count

  /** The counts of the node types that occur. */
  def types: Seq[(NodeType, Int)] = NodeType.values.toIndexedSeq.zip(counts).filter(_._2 > 0)

  private def mix(value: Int): Unit = state = (state ^ value) * Prime

  /** Mixes a whole number below 2^32. */
  private def mixWhole(value: Double): Unit = mix(value.toLong.toInt)

  private def units(text: String): Unit =
    for index <- 0 until text.length do mix(text.charAt(index))
    mix(text.length + 1)

  private def span(start: Int, end: Int, loc: Option[SourceLocation], range: Option[Range]): Unit =
    mix(start)
    mix(end)
    for SourceLocation(start, end) <- loc do
      mix(start.line)
      mix(start.column)
      mix(end.line)
      mix(end.column)
    for Range(start, end) <- range do
      mix(start)
      mix(end)

  def node(node: Node): Unit =
    val ordinal = node.nodeType.ordinal
    count += 1
    counts(ordinal) += 1
    mix(ordinal + 1)
    span(node.start, node.end, node.loc, node.range)
    node.fields(this)

  def comment(comment: Comment): Unit =
    flag("block", comment.isBlock)
    span(comment.start, comment.end, comment.loc, comment.range)
    units(comment.text)

  def text(name: String, text: String): Unit = units(text)

  def optionalText(name: String, text: Option[String]): Unit = text match
    case Some(text) => units(text)
    case None => mix(0)

  def flag(name: String, value: Boolean): Unit = mix(if value then 1 else 0)

  def child(name: String, child: Node): Unit = node(child)

  def optionalChild(name: String, child: Option[Node]): Unit = child match
    case Some(child) => node(child)
    case None => mix(0)

  def list(name: String, nodes: Seq[Node]): Unit =
    mix(nodes.length)
    nodes.foreach(node)

  def optionalList(name: String, nodes: Seq[Option[Node]]): Unit =
    mix(nodes.length)
    nodes.foreach(optionalChild("", _))

  def value(value: LiteralValue): Unit = value match
    case LiteralValue.Null => mix(0)
    case LiteralValue.Bool(value) =>
      mix(1)
      flag("value", value)
    case LiteralValue.Number(value) =>
      mix(2)
      number(value)
    case LiteralValue.Text(value) =>
      mix(3)
      units(value)
    case LiteralValue.BigInteger(digits) =>
      mix(4)
      units(digits)
    case LiteralValue.Pattern(pattern, flags, isValid) =>
      mix(5)
      units(pattern)
      units(flags)
      flag("value", isValid)

  /** Mixes a power-of-two scale, then 32-bit pieces: exact for every number a literal can be. */
  private def number(value: Double): Unit =
    if value.isPosInfinity then mix(-1)
    else
      var scaled = value
      var scale = 0
      while scaled >= Two53 do
        scaled /= Two32
        scale += 1
      while scaled != 0 && scaled < 1 do
        scaled *= Two32
        scale -= 1
      val whole = math.floor(scaled)
      mix(scale)
      mixWhole(math.floor(whole / Two32))
      mixWhole(whole % Two32)
      if scaled != whole then
        val high = (scaled - whole) * Two32
        mixWhole(math.floor(high))
        mixWhole((high - math.floor(high)) * Two32)

object Digest:
  private final val Prime = 0x01000193
  private final val Two32 = 4294967296.0
  private final val Two53 = 9007199254740992.0
