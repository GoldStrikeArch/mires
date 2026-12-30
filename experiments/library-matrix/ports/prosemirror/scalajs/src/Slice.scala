package prosemirror

import scala.annotation.tailrec

/** A piece cut out of a document. The nodes on its edges are open to the given depths. */
final class Slice(val content: Fragment, val openStart: Int = 0, val openEnd: Int = 0):
  def size: Int = content.size - openStart - openEnd

  def insertAt(pos: Int, fragment: Fragment): Option[Slice] =
    insertInto(content, pos + openStart, fragment, openStart + 1, openEnd + 1, None).map(Slice(_, openStart, openEnd))

  def removeBetween(from: Int, to: Int): Slice =
    Slice(removeRange(content, from + openStart, to + openStart), openStart, openEnd)

  def sameAs(other: Slice): Boolean =
    content.sameAs(other.content) && openStart == other.openStart && openEnd == other.openEnd

  override def toString: String = s"$content($openStart,$openEnd)"

  def toJson: Json =
    if content.size == 0 then Json.Null
    else
      val opens = List("openStart" -> openStart, "openEnd" -> openEnd)
      val fields = for (name, depth) <- opens if depth > 0 yield name -> Json.Num(depth)
      Json.obj(("content" -> content.toJson) :: fields*)

object Slice:
  val empty: Slice = new Slice(Fragment.empty)

  def fromJson(schema: Schema, json: Option[Json]): Slice = json match
    case None | Some(Json.Null) => empty
    case Some(json) =>
      def open(name: String) = json.get(name) match
        case None => 0
        case Some(Json.Num(depth)) => depth
        case _ => fail("Invalid input for Slice.fromJSON")
      val (openStart, openEnd) = (open("openStart"), open("openEnd"))
      Slice(Fragment.fromJson(schema, json.get("content")), openStart, openEnd)

  /** The slice of `fragment` that is as open as possible on both sides. */
  def maxOpen(fragment: Fragment): Slice =
    @tailrec def depth(node: Option[Node], inner: Node => Option[Node], count: Int = 0): Int = node match
      case Some(node) if !node.isLeaf => depth(inner(node), inner, count + 1)
      case _ => count
    Slice(fragment, depth(fragment.firstChild, _.firstChild), depth(fragment.lastChild, _.lastChild))

private def removeRange(content: Fragment, from: Int, to: Int): Fragment =
  val ChildPosition(index, offset) = content.findIndex(from)
  val ChildPosition(indexTo, offsetTo) = content.findIndex(to)
  content.maybeChild(index) match
    case Some(child) if offset != from && !child.isInstanceOf[TextNode] =>
      if index != indexTo then fail("Removing non-flat range")
      val inner = removeRange(child.content, from - offset - 1, to - offset - 1)
      content.replaceChild(index, child.copy(inner))
    case _ =>
      if offsetTo != to && !content.child(indexTo).isInstanceOf[TextNode] then fail("Removing non-flat range")
      content.cut(0, from).append(content.cut(to))

/** Inserts a fragment, or returns nothing if it does not fit in a node that is not open. */
private def insertInto(
    content: Fragment,
    distance: Int,
    insert: Fragment,
    openStart: Int,
    openEnd: Int,
    parent: Option[Node]
): Option[Fragment] =
  val ChildPosition(index, offset) = content.findIndex(distance)
  content.maybeChild(index) match
    case Some(child) if offset != distance && !child.isInstanceOf[TextNode] =>
      val innerStart = if index == 0 then openStart - 1 else 0
      val innerEnd = if index == content.childCount - 1 then openEnd - 1 else 0
      insertInto(child.content, distance - offset - 1, insert, innerStart, innerEnd, Some(child))
        .map(inner => content.replaceChild(index, child.copy(inner)))
    case _ =>
      val closed = openStart <= 0 && openEnd <= 0
      if closed && parent.exists(!_.canReplace(index, index, insert)) then None
      else Some(content.cut(0, distance).append(insert).append(content.cut(distance)))
