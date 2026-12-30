package prosemirror

import scala.collection.immutable.ArraySeq
import scala.collection.mutable

/** The document around `from` with everything up to `to` replaced by the slice. */
def replace(from: ResolvedPos, to: ResolvedPos, slice: Slice): Node =
  if slice.openStart > from.depth then throw ReplaceException("Inserted content deeper than insertion position")
  if from.depth - slice.openStart != to.depth - slice.openEnd then throw ReplaceException("Inconsistent open depths")
  replaceOuter(from, to, slice, 0)

private def replaceOuter(from: ResolvedPos, to: ResolvedPos, slice: Slice, depth: Int): Node =
  val index = from.index(depth)
  val node = from.node(depth)
  if index == to.index(depth) && depth < from.depth - slice.openStart then
    node.copy(node.content.replaceChild(index, replaceOuter(from, to, slice, depth + 1)))
  else if slice.content.size == 0 then close(node, replaceTwoWay(from, to, depth))
  else if slice.openStart == 0 && slice.openEnd == 0 && from.depth == depth && to.depth == depth then
    val content = from.parent.content
    val before = content.cut(0, from.parentOffset)
    close(from.parent, before.append(slice.content).append(content.cut(to.parentOffset)))
  else
    val (start, end) = prepareSliceForReplace(slice, from)
    close(node, replaceThreeWay(from, start, end, to, depth))

private def checkJoin(main: Node, sub: Node): Unit =
  if !sub.nodeType.compatibleContent(main.nodeType) then
    throw ReplaceException(s"Cannot join ${sub.nodeType.name} onto ${main.nodeType.name}")

private def joinable(before: ResolvedPos, after: ResolvedPos, depth: Int): Node =
  val node = before.node(depth)
  checkJoin(node, after.node(depth))
  node

/** The content of a node while it is put together. */
private final class NodeBuffer:
  private val nodes = mutable.ArrayBuffer.empty[Node]

  def add(child: Node): Unit = (nodes.lastOption, child) match
    case (Some(last: TextNode), child: TextNode) if child.sameMarkup(last) =>
      nodes(nodes.length - 1) = child.withText(last.text + child.text)
    case _ => nodes += child

  /** Adds the content at `depth` from `start`, or the first child, up to `end`, or the last child. */
  def addRange(start: Option[ResolvedPos], end: Option[ResolvedPos], depth: Int): Unit =
    val node = end.orElse(start).get.node(depth)
    val startIndex = start.fold(0) { start =>
      if start.depth > depth then start.index(depth) + 1
      else if start.textOffset > 0 then
        start.nodeAfter.foreach(add)
        start.index(depth) + 1
      else start.index(depth)
    }
    for i <- startIndex until end.fold(node.childCount)(_.index(depth)) do add(node.child(i))
    for end <- end if end.depth == depth && end.textOffset > 0 do end.nodeBefore.foreach(add)

  def result: Fragment = Fragment(ArraySeq.from(nodes))

private def close(node: Node, content: Fragment): Node =
  if !node.nodeType.validContent(content) then
    throw ReplaceException(s"Invalid content for node ${node.nodeType.name}")
  node.copy(content)

private def replaceThreeWay(
    from: ResolvedPos,
    start: ResolvedPos,
    end: ResolvedPos,
    to: ResolvedPos,
    depth: Int
): Fragment =
  val openStart = Option.when(from.depth > depth)(joinable(from, start, depth + 1))
  val openEnd = Option.when(to.depth > depth)(joinable(end, to, depth + 1))
  val content = NodeBuffer()
  content.addRange(None, Some(from), depth)
  (openStart, openEnd) match
    case (Some(first), Some(last)) if start.index(depth) == end.index(depth) =>
      checkJoin(first, last)
      content.add(close(first, replaceThreeWay(from, start, end, to, depth + 1)))
    case _ =>
      for node <- openStart do content.add(close(node, replaceTwoWay(from, start, depth + 1)))
      content.addRange(Some(start), Some(end), depth)
      for node <- openEnd do content.add(close(node, replaceTwoWay(end, to, depth + 1)))
  content.addRange(Some(to), None, depth)
  content.result

private def replaceTwoWay(from: ResolvedPos, to: ResolvedPos, depth: Int): Fragment =
  val content = NodeBuffer()
  content.addRange(None, Some(from), depth)
  if from.depth > depth then
    val node = joinable(from, to, depth + 1)
    content.add(close(node, replaceTwoWay(from, to, depth + 1)))
  content.addRange(Some(to), None, depth)
  content.result

/** Wraps the slice in the ancestors it goes into, so that its ends resolve to the same depths. */
private def prepareSliceForReplace(slice: Slice, along: ResolvedPos): (ResolvedPos, ResolvedPos) =
  val extra = along.depth - slice.openStart
  val innermost = along.node(extra).copy(slice.content)
  val node = (0 until extra).reverse.foldLeft(innermost)((inner, depth) => along.node(depth).copy(Fragment.of(inner)))
  val start = ResolvedPos.resolve(node, slice.openStart + extra)
  val end = ResolvedPos.resolve(node, node.content.size - slice.openEnd - extra)
  (start, end)
