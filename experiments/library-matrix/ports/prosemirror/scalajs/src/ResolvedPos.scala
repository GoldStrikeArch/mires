package prosemirror

import scala.collection.immutable.ArraySeq
import scala.collection.mutable
import scala.scalajs.js
import scala.scalajs.js.annotation.JSGlobal

/** An ancestor of a position, the index of the child it points at, and where that child starts. */
final case class PathStep(node: Node, index: Int, offset: Int)

/** A position with the nodes around it. */
final class ResolvedPos(val pos: Int, path: ArraySeq[PathStep], val parentOffset: Int):
  val depth: Int = path.length - 1

  def parent: Node = path(depth).node
  def doc: Node = path(0).node
  def node(depth: Int): Node = path(depth).node
  def index: Int = index(depth)
  def index(depth: Int): Int = path(depth).index
  def indexAfter(depth: Int): Int = index(depth) + (if depth == this.depth && textOffset == 0 then 0 else 1)
  def start: Int = start(depth)
  def start(depth: Int): Int = if depth == 0 then 0 else path(depth - 1).offset + 1
  def end: Int = end(depth)
  def end(depth: Int): Int = start(depth) + node(depth).content.size

  def before: Int = before(depth)
  def before(depth: Int): Int =
    if depth == 0 then fail("There is no position before the top-level node")
    else if depth == this.depth + 1 then pos
    else path(depth - 1).offset

  def after: Int = after(depth)
  def after(depth: Int): Int =
    if depth == 0 then fail("There is no position after the top-level node")
    else if depth == this.depth + 1 then pos
    else path(depth - 1).offset + path(depth).node.nodeSize

  def textOffset: Int = pos - path(depth).offset

  def nodeAfter: Option[Node] =
    parent.maybeChild(index).map(child => if textOffset > 0 then child.cut(textOffset, child.nodeSize) else child)

  def nodeBefore: Option[Node] =
    if textOffset > 0 then Some(parent.child(index).cut(0, textOffset)) else parent.maybeChild(index - 1)

  /** The marks that text typed here gets. */
  def marks: ArraySeq[Mark] =
    if parent.content.size == 0 then Mark.none
    else if textOffset > 0 then parent.child(index).marks
    else
      val after = parent.maybeChild(index)
      val (main, other) = parent.maybeChild(index - 1) match
        case Some(before) => (before, after)
        case None => (after.get, None)
      main.marks.filter(mark => mark.markType.spec.inclusive || other.exists(node => mark.isInSet(node.marks)))

  def sharedDepth(pos: Int): Int =
    (1 to depth).reverse.find(depth => start(depth) <= pos && end(depth) >= pos).getOrElse(0)

  /** The range of whole blocks around two positions, at the deepest level whose parent is accepted. As
    * upstream, `accept` is ignored when `other` comes first.
    */
  def blockRange(other: ResolvedPos, accept: Node => Boolean = _ => true): Option[NodeRange] =
    if other.pos < pos then other.blockRange(this)
    else
      val deepest = if parent.inlineContent || pos == other.pos then depth - 1 else depth
      (0 to deepest).reverse
        .find(depth => other.pos <= end(depth) && accept(node(depth)))
        .map(NodeRange(this, other, _))

  override def toString: String =
    val steps = for depth <- 1 to depth yield s"${node(depth).nodeType.name}_${index(depth - 1)}"
    s"${steps.mkString("/")}:$parentOffset"

object ResolvedPos:
  /** Resolves a position without looking at the cache. */
  def resolve(doc: Node, pos: Int): ResolvedPos =
    if pos < 0 || pos > doc.content.size then fail(s"Position $pos out of range")
    val path = ArraySeq.newBuilder[PathStep]
    var node = doc
    var start = 0
    var parentOffset = pos
    var inside = true
    while inside do
      val ChildPosition(index, offset) = node.content.findIndex(parentOffset)
      val rest = parentOffset - offset
      path += PathStep(node, index, start + offset)
      inside = rest > 0 && !node.child(index).isInstanceOf[TextNode]
      if inside then
        node = node.child(index)
        parentOffset = rest - 1
        start += offset + 1
    ResolvedPos(pos, path.result(), parentOffset)

  def resolveCached(doc: Node, pos: Int): ResolvedPos =
    val cache = caches.get(doc).getOrElse {
      val cache = ResolveCache()
      caches.set(doc, cache)
      cache
    }
    cache.find(pos).getOrElse {
      val resolved = resolve(doc, pos)
      cache.add(resolved)
      resolved
    }

  private val caches = WeakMap[Node, ResolveCache]()

@js.native
@JSGlobal
private class WeakMap[K, V] extends js.Object:
  def get(key: K): js.UndefOr[V] = js.native
  def set(key: K, value: V): this.type = js.native

/** The last positions that were resolved in a document. */
private final class ResolveCache:
  private val entries = mutable.ArrayBuffer.empty[ResolvedPos]
  private var oldest = 0

  def find(pos: Int): Option[ResolvedPos] = entries.find(_.pos == pos)

  def add(entry: ResolvedPos): Unit =
    if entries.length < ResolveCache.Capacity then entries += entry else entries(oldest) = entry
    oldest = (oldest + 1) % ResolveCache.Capacity

private object ResolveCache:
  val Capacity = 12

/** A flat range of siblings between two positions, at a depth that both share. */
final class NodeRange(val from: ResolvedPos, val to: ResolvedPos, val depth: Int):
  def start: Int = from.before(depth + 1)
  def end: Int = to.after(depth + 1)
  def parent: Node = from.node(depth)
  def startIndex: Int = from.index(depth)
  def endIndex: Int = to.indexAfter(depth)
