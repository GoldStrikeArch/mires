package prosemirror

import scala.collection.immutable.ArraySeq

/** Called with a node, its position and its parent; `false` skips the node's children. */
type NodeVisitor = (Node, Int, Option[Node]) => Boolean

final case class ChildPosition(index: Int, offset: Int)

/** The persistent list of a node's children. */
final class Fragment(val nodes: ArraySeq[Node], val size: Int):
  def firstChild: Option[Node] = nodes.headOption
  def lastChild: Option[Node] = nodes.lastOption
  def childCount: Int = nodes.length
  def child(index: Int): Node = nodes(index)
  def maybeChild(index: Int): Option[Node] = nodes.lift(index)

  def nodesBetween(from: Int, to: Int, nodeStart: Int, parent: Option[Node])(visit: NodeVisitor): Unit =
    var i = 0
    var pos = 0
    while pos < to do
      val child = nodes(i)
      val end = pos + child.nodeSize
      if end > from && visit(child, nodeStart + pos, parent) && child.content.size > 0 then
        val start = pos + 1
        val innerEnd = child.content.size.min(to - start)
        child.nodesBetween((from - start).max(0), innerEnd, nodeStart + start)(visit)
      pos = end
      i += 1

  def textBetween(from: Int, to: Int, blockSeparator: String, leafText: String): String =
    val text = StringBuilder()
    var first = true
    nodesBetween(from, to, 0, None) { (node, pos, _) =>
      val nodeText = node match
        case node: TextNode => node.text.substring(from.max(pos) - pos, node.text.length.min(to - pos))
        case _ => if node.isLeaf then leafText else ""
      val startsBlock = node.isTextblock || (node.isLeaf && nodeText.nonEmpty)
      if node.isBlock && startsBlock && blockSeparator.nonEmpty then
        if first then first = false else text.append(blockSeparator)
      text.append(nodeText)
      true
    }
    text.toString

  def append(other: Fragment): Fragment =
    if other.size == 0 then this
    else if size == 0 then other
    else
      val joined = (nodes.last, other.nodes.head) match
        case (last: TextNode, first: TextNode) if last.sameMarkup(first) =>
          (nodes.init :+ last.withText(last.text + first.text)) ++ other.nodes.tail
        case _ => nodes ++ other.nodes
      Fragment(joined, size + other.size)

  def cut(from: Int, to: Int = size): Fragment =
    if from == 0 && to == size then this
    else
      val result = ArraySeq.newBuilder[Node]
      var newSize = 0
      if to > from then
        var i = 0
        var pos = 0
        while pos < to do
          val child = nodes(i)
          val end = pos + child.nodeSize
          if end > from then
            val kept = child match
              case _ if pos >= from && end <= to => child
              case text: TextNode => text.cut((from - pos).max(0), text.text.length.min(to - pos))
              case _ => child.cut((from - pos - 1).max(0), child.content.size.min(to - pos - 1))
            result += kept
            newSize += kept.nodeSize
          pos = end
          i += 1
      Fragment(result.result(), newSize)

  def cutByIndex(from: Int, to: Int): Fragment =
    if from == to then Fragment.empty
    else if from == 0 && to == nodes.length then this
    else Fragment(nodes.slice(from, to))

  def replaceChild(index: Int, node: Node): Fragment =
    val current = nodes(index)
    if current eq node then this
    else Fragment(nodes.updated(index, node), size + node.nodeSize - current.nodeSize)

  def sameAs(other: Fragment): Boolean = nodes.corresponds(other.nodes)(_.sameAs(_))

  /** The child at or after `pos`, and where it starts. */
  def findIndex(pos: Int): ChildPosition =
    if pos == 0 then ChildPosition(0, pos)
    else if pos == size then ChildPosition(nodes.length, pos)
    else if pos > size || pos < 0 then fail(s"Position $pos outside of fragment ($this)")
    else
      var i = 0
      var start = 0
      var end = nodes(0).nodeSize
      while end < pos do
        i += 1
        start = end
        end += nodes(i).nodeSize
      if end == pos then ChildPosition(i + 1, end) else ChildPosition(i, start)

  override def toString: String = nodes.mkString("<", ", ", ">")

  def toJson: Json = if nodes.isEmpty then Json.Null else Json.Arr(nodes.map(_.toJson))

object Fragment:
  val empty: Fragment = new Fragment(ArraySeq.empty[Node], 0)

  def apply(nodes: ArraySeq[Node], size: Int): Fragment = new Fragment(nodes, size)

  def apply(nodes: ArraySeq[Node]): Fragment = new Fragment(nodes, nodes.foldLeft(0)(_ + _.nodeSize))

  def of(node: Node): Fragment = new Fragment(ArraySeq(node), node.nodeSize)

  /** Joins adjacent text nodes with the same marks. */
  def from(nodes: Iterable[Node]): Fragment =
    val joined = ArraySeq.newBuilder[Node]
    var pending: Option[Node] = None
    for node <- nodes do
      pending = (pending, node) match
        case (Some(last: TextNode), node: TextNode) if last.sameMarkup(node) =>
          Some(node.withText(last.text + node.text))
        case _ =>
          joined ++= pending
          Some(node)
    joined ++= pending
    Fragment(joined.result())

  def fromJson(schema: Schema, value: Option[Json]): Fragment = value match
    case None | Some(Json.Null) => empty
    case Some(Json.Arr(items)) => from(items.map(Node.fromJson(schema, _)))
    case _ => fail("Invalid input for Fragment.fromJSON")
