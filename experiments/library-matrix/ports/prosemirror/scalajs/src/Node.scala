package prosemirror

import scala.annotation.tailrec
import scala.collection.immutable.ArraySeq
import scala.scalajs.js

/** A node of the persistent document tree. */
class Node(val nodeType: NodeType, val attrs: Attrs, val content: Fragment, val marks: ArraySeq[Mark]):
  def nodeSize: Int = if isLeaf then 1 else 2 + content.size
  def childCount: Int = content.childCount
  def firstChild: Option[Node] = content.firstChild
  def lastChild: Option[Node] = content.lastChild
  def isBlock: Boolean = nodeType.isBlock
  def isTextblock: Boolean = nodeType.isTextblock
  def inlineContent: Boolean = nodeType.inlineContent
  def isInline: Boolean = nodeType.isInline
  def isLeaf: Boolean = nodeType.isLeaf
  def isAtom: Boolean = nodeType.isAtom

  def child(index: Int): Node = content.child(index)
  def maybeChild(index: Int): Option[Node] = content.maybeChild(index)

  /** The children with the offsets they start at. */
  def childOffsets: Iterator[(Node, Int)] = content.nodes.iterator.zip(content.nodes.iterator.scanLeft(0)(_ + _.nodeSize))

  def nodesBetween(from: Int, to: Int, start: Int = 0)(visit: NodeVisitor): Unit =
    content.nodesBetween(from, to, start, Some(this))(visit)

  def textBetween(from: Int, to: Int, blockSeparator: String, leafText: String): String =
    content.textBetween(from, to, blockSeparator, leafText)

  def sameAs(other: Node): Boolean = (this eq other) || (sameMarkup(other) && content.sameAs(other.content))

  def sameMarkup(other: Node): Boolean =
    (nodeType eq other.nodeType) && attrs == other.attrs && Mark.sameSet(marks, other.marks)

  /** Whether this node has a type and attributes, and no marks. */
  def hasMarkup(nodeType: NodeType, attrs: Option[Attrs]): Boolean =
    (this.nodeType eq nodeType) && this.attrs == attrs.orElse(nodeType.defaultAttrs).getOrElse(Map.empty) &&
      marks.isEmpty

  def copy(content: Fragment): Node = if content eq this.content then this else Node(nodeType, attrs, content, marks)

  def withMarks(marks: ArraySeq[Mark]): Node = if marks eq this.marks then this else Node(nodeType, attrs, content, marks)

  def cut(from: Int, to: Int): Node = if from == 0 && to == content.size then this else copy(content.cut(from, to))

  def slice(from: Int, to: Int, includeParents: Boolean = false): Slice =
    if from == to then Slice.empty
    else
      val start = resolve(from)
      val end = resolve(to)
      val depth = if includeParents then 0 else start.sharedDepth(to)
      val offset = start.start(depth)
      val content = start.node(depth).content.cut(start.pos - offset, end.pos - offset)
      Slice(content, start.depth - depth, end.depth - depth)

  def replace(from: Int, to: Int, slice: Slice): Node = prosemirror.replace(resolve(from), resolve(to), slice)

  @tailrec final def nodeAt(pos: Int): Option[Node] =
    val ChildPosition(index, offset) = content.findIndex(pos)
    maybeChild(index) match
      case Some(node) if offset != pos && !node.isInstanceOf[TextNode] => node.nodeAt(pos - offset - 1)
      case found => found

  def resolve(pos: Int): ResolvedPos = ResolvedPos.resolveCached(this, pos)

  def rangeHasMark(from: Int, to: Int, markType: MarkType): Boolean =
    var found = false
    if to > from then
      nodesBetween(from, to) { (node, _, _) =>
        if markType.isInSet(node.marks) then found = true
        !found
      }
    found

  def contentMatchAt(index: Int): ContentMatch =
    nodeType.contentMatch.matchFragment(content, 0, index).getOrElse {
      throw IllegalStateException("Called contentMatchAt on a node with invalid content")
    }

  def canReplace(from: Int, to: Int, replacement: Fragment = Fragment.empty): Boolean =
    contentMatchAt(from).matchFragment(replacement).flatMap(_.matchFragment(content, to)).exists(_.validEnd) &&
      replacement.nodes.forall(node => nodeType.allowsMarks(node.marks))

  def canReplaceWith(from: Int, to: Int, nodeType: NodeType, marks: ArraySeq[Mark] = Mark.none): Boolean =
    this.nodeType.allowsMarks(marks) &&
      contentMatchAt(from).matchType(nodeType).flatMap(_.matchFragment(content, to)).exists(_.validEnd)

  /** Throws when this node or one below it breaks the schema. */
  def check(): Unit =
    nodeType.checkContent(content)
    nodeType.attrs.check("node", attrs)
    for mark <- marks do mark.markType.attrs.check("mark", mark.attrs)
    if !Mark.sameSet(marks.foldLeft(Mark.none)((set, mark) => mark.addToSet(set)), marks) then
      val names = marks.map(_.markType.name).mkString(",")
      fail(s"Invalid collection of marks for node ${nodeType.name}: $names")
    content.nodes.foreach(_.check())

  protected def label: String =
    if content.size > 0 then content.nodes.mkString(s"${nodeType.name}(", ", ", ")") else nodeType.name

  override def toString: String = marks.foldRight(label)((mark, inner) => s"${mark.markType.name}($inner)")

  def toJson: Json =
    val fields = List.newBuilder[(String, Json)]
    fields += "type" -> Json.Str(nodeType.name)
    if attrs.nonEmpty then fields += "attrs" -> Json.Obj(attrs)
    if content.size > 0 then fields += "content" -> content.toJson
    if marks.nonEmpty then fields += "marks" -> Json.Arr(marks.map(_.toJson))
    this match
      case node: TextNode => fields += "text" -> Json.Str(node.text)
      case _ =>
    Json.obj(fields.result()*)

object Node:
  def fromJson(schema: Schema, json: Json): Node =
    if !json.isInstanceOf[Json.Obj] then fail("Invalid input for Node.fromJSON")
    val marks = json.get("marks") match
      case None | Some(Json.Null) => Mark.none
      case Some(Json.Arr(items)) => items.map(item => Mark.fromJson(schema, Some(item))).to(ArraySeq)
      case _ => fail("Invalid mark data for Node.fromJSON")
    json.string("type") match
      case Some("text") => schema.text(json.string("text").getOrElse(fail("Invalid text node in JSON")), marks)
      case name =>
        val content = Fragment.fromJson(schema, json.get("content"))
        schema.nodeType(name.getOrElse("undefined")).create(json.attrs, content, marks)

final class TextNode(nodeType: NodeType, attrs: Attrs, val text: String, marks: ArraySeq[Mark])
    extends Node(nodeType, attrs, Fragment.empty, marks):
  if text.isEmpty then fail("Empty text nodes are not allowed")

  override def nodeSize: Int = text.length

  override def withMarks(marks: ArraySeq[Mark]): Node =
    if marks eq this.marks then this else TextNode(nodeType, attrs, text, marks)

  def withText(text: String): TextNode = if text == this.text then this else TextNode(nodeType, attrs, text, marks)

  override def cut(from: Int, to: Int): Node =
    if from == 0 && to == text.length then this else withText(text.substring(from, to))

  override def sameAs(other: Node): Boolean = other match
    case other: TextNode => sameMarkup(other) && text == other.text
    case _ => false

  override protected def label: String = js.JSON.stringify(text)
