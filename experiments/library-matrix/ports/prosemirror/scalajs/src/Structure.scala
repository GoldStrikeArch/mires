package prosemirror

import scala.annotation.tailrec
import scala.collection.immutable.ArraySeq

final case class NodeSpecifier(nodeType: NodeType, attrs: Option[Attrs] = None)

private def canCut(node: Node, start: Int, end: Int): Boolean =
  (start == 0 || node.canReplace(start, node.childCount)) && (end == node.childCount || node.canReplace(0, end))

/** The depth that the content of a range can be lifted to. */
def liftTarget(range: NodeRange): Option[Int] =
  val content = range.parent.content.cutByIndex(range.startIndex, range.endIndex)
  @tailrec def search(depth: Int, contentBefore: Int, contentAfter: Int): Option[Int] =
    val node = range.from.node(depth)
    val index = range.from.index(depth) + contentBefore
    val endIndex = range.to.indexAfter(depth) - contentAfter
    if depth < range.depth && node.canReplace(index, endIndex, content) then Some(depth)
    else if depth == 0 || node.nodeType.spec.isolating || !canCut(node, index, endIndex) then None
    else
      search(depth - 1, if index > 0 then 1 else contentBefore, if endIndex < node.childCount then 1 else contentAfter)
  search(range.depth, 0, 0)

/** The wrappers that let a node of `nodeType` be put around a range, including that node. */
def findWrapping(range: NodeRange, nodeType: NodeType, attrs: Option[Attrs] = None): Option[ArraySeq[NodeSpecifier]] =
  for
    around <- findWrappingOutside(range, nodeType)
    inner <- findWrappingInside(range, nodeType)
  yield (around.map(NodeSpecifier(_)) :+ NodeSpecifier(nodeType, attrs)) ++ inner.map(NodeSpecifier(_))

private def findWrappingOutside(range: NodeRange, nodeType: NodeType): Option[ArraySeq[NodeType]] =
  range.parent.contentMatchAt(range.startIndex).findWrapping(nodeType).filter { around =>
    range.parent.canReplaceWith(range.startIndex, range.endIndex, around.headOption.getOrElse(nodeType))
  }

private def findWrappingInside(range: NodeRange, nodeType: NodeType): Option[ArraySeq[NodeType]] =
  val inner = range.parent.child(range.startIndex)
  nodeType.contentMatch.findWrapping(inner.nodeType).filter { inside =>
    val last = inside.lastOption.getOrElse(nodeType)
    last.contentMatch.matchFragment(range.parent.content, range.startIndex, range.endIndex).exists(_.validEnd)
  }

/** What happens to line breaks when content moves between nodes that treat them differently. */
private enum LinebreakConversion:
  case Unchanged, ToNewlines, ToNodes

private object LinebreakConversion:
  def into(nodeType: NodeType): LinebreakConversion = nodeType.schema.linebreakReplacement match
    case None => Unchanged
    case Some(replacement) =>
      val supported = nodeType.contentMatch.matchType(replacement).isDefined
      nodeType.whitespace match
        case Whitespace.Pre if !supported => ToNewlines
        case Whitespace.Normal if supported => ToNodes
        case _ => Unchanged

private def canChangeType(doc: Node, pos: Int, nodeType: NodeType): Boolean =
  val at = doc.resolve(pos)
  at.parent.canReplaceWith(at.index, at.index + 1, nodeType)

/** Whether the node at `pos` can be split `depth` levels up. `typesAfter` overrides the types after the split,
  * the outermost first.
  */
def canSplit(doc: Node, pos: Int, depth: Int = 1, typesAfter: ArraySeq[Option[NodeSpecifier]] = ArraySeq.empty): Boolean =
  val at = doc.resolve(pos)
  val base = at.depth - depth
  def typeAfter(level: Int) = typesAfter.lift(level).flatten
  def splitsInner =
    val parent = at.parent
    val innerType = typesAfter.lastOption.flatten.fold(parent.nodeType)(_.nodeType)
    !parent.nodeType.spec.isolating && parent.canReplace(at.index, parent.childCount) &&
    innerType.validContent(parent.content.cutByIndex(at.index, parent.childCount))
  def splitsAt(depth: Int) =
    val node = at.node(depth)
    val index = at.index(depth)
    val level = depth - base - 1
    val rest = node.content.cutByIndex(index, node.childCount)
    val replaced = typeAfter(level + 1).fold(rest)(after => rest.replaceChild(0, after.nodeType.create(after.attrs)))
    val after = typeAfter(level).fold(node.nodeType)(_.nodeType)
    node.canReplace(index + 1, node.childCount) && after.validContent(replaced)
  def splitsBase =
    val index = at.indexAfter(base)
    val baseType = typeAfter(0).fold(at.node(base + 1).nodeType)(_.nodeType)
    at.node(base).canReplaceWith(index, index, baseType)
  base >= 0 && splitsInner &&
  (base + 1 until at.depth).reverse.forall(d => !at.node(d).nodeType.spec.isolating && splitsAt(d)) && splitsBase

def canJoin(doc: Node, pos: Int): Boolean =
  val at = doc.resolve(pos)
  isJoinable(at.nodeBefore, at.nodeAfter) && at.parent.canReplace(at.index, at.index + 1)

private def canAppendWithSubstitutedLinebreaks(a: Node, b: Node): Boolean =
  val schema = a.nodeType.schema
  val end = b.content.nodes.foldLeft(Option(a.contentMatchAt(a.childCount))) { (state, child) =>
    val nodeType = if schema.linebreakReplacement.contains(child.nodeType) then schema.textType else child.nodeType
    state.flatMap(_.matchType(nodeType)).filter(_ => a.nodeType.allowsMarks(child.marks))
  }
  end.exists(_.validEnd)

private def isJoinable(before: Option[Node], after: Option[Node]): Boolean = (before, after) match
  case (Some(a), Some(b)) => !a.isLeaf && canAppendWithSubstitutedLinebreaks(a, b)
  case _ => false

/** The nearest position at or above `pos` where two blocks that are not textblocks can be joined. With `dir`
  * below zero it looks before the ancestors, else after them.
  */
def joinPoint(doc: Node, pos: Int, dir: Int = -1): Option[Int] =
  val at = doc.resolve(pos)
  @tailrec def search(depth: Int, point: Int): Option[Int] =
    val node = at.node(depth)
    val index = at.index(depth) + (if depth < at.depth && dir > 0 then 1 else 0)
    val (before, after) =
      if depth == at.depth then (at.nodeBefore, at.nodeAfter)
      else if dir > 0 then (Some(at.node(depth + 1)), node.maybeChild(index))
      else (node.maybeChild(index - 1), Some(at.node(depth + 1)))
    if before.exists(!_.isTextblock) && isJoinable(before, after) && node.canReplace(index, index + 1) then Some(point)
    else if depth == 0 then None
    else search(depth - 1, if dir < 0 then at.before(depth) else at.after(depth))
  search(at.depth, pos)

/** A position near `pos` where a node of `nodeType` can be inserted, searching upwards at the edge of parents. */
def insertPoint(doc: Node, pos: Int, nodeType: NodeType): Option[Int] =
  val at = doc.resolve(pos)
  val ancestors = (0 until at.depth).reverse
  // Both searches end at a sibling, and return nothing if there is none up to the top.
  def before: Option[Option[Int]] = ancestors.iterator.flatMap { depth =>
    val index = at.index(depth)
    if at.node(depth).canReplaceWith(index, index, nodeType) then Some(Some(at.before(depth + 1)))
    else Option.when(index > 0)(None)
  }.nextOption()
  def after: Option[Option[Int]] = ancestors.iterator.flatMap { depth =>
    val index = at.indexAfter(depth)
    if at.node(depth).canReplaceWith(index, index, nodeType) then Some(Some(at.after(depth + 1)))
    else Option.when(index < at.node(depth).childCount)(None)
  }.nextOption()
  if at.parent.canReplaceWith(at.index, at.index, nodeType) then Some(pos)
  else
    val atStart = if at.parentOffset == 0 then before else None
    atStart.orElse(if at.parentOffset == at.parent.content.size then after else None).flatten

/** Where a dropped slice goes: the closest position around `pos` that accepts it, if necessary wrapped. */
def dropPoint(doc: Node, pos: Int, slice: Slice): Option[Int] =
  val at = doc.resolve(pos)
  val content = (0 until slice.openStart).foldLeft(slice.content)((inner, _) => inner.child(0).content)
  def fits(parent: Node, index: Int, wrapping: Boolean) =
    if wrapping then
      val wrappers = parent.contentMatchAt(index).findWrapping(content.child(0).nodeType)
      wrappers.flatMap(_.headOption).exists(parent.canReplaceWith(index, index, _))
    else parent.canReplace(index, index, content)
  if slice.content.size == 0 then Some(pos)
  else
    val points =
      for
        wrapping <- (if slice.openStart == 0 && slice.size > 0 then List(false, true) else List(false)).iterator
        depth <- (0 to at.depth).reverse.iterator
        nearest =
          if depth == at.depth then 0
          else if at.pos * 2 <= at.start(depth + 1) + at.end(depth + 1) then -1
          else 1
        bias <- (if nearest == 0 then List(0) else List(nearest, -nearest)).iterator
        if fits(at.node(depth), at.index(depth) + (if bias > 0 then 1 else 0), wrapping)
      yield if bias == 0 then at.pos else if bias < 0 then at.before(depth + 1) else at.after(depth + 1)
    points.nextOption()

extension (tr: Transform)
  /** Moves the content of a range out of its parents up to depth `target`, splitting them where needed. */
  def lift(range: NodeRange, target: Int): Unit =
    import range.{from, to}
    val gapStart = range.start
    val gapEnd = range.end
    var start = gapStart
    var end = gapEnd
    var before = Fragment.empty
    var openStart = 0
    for depth <- (target + 1 to range.depth).reverse do
      if openStart > 0 || from.index(depth) > 0 then
        before = Fragment.of(from.node(depth).copy(before))
        openStart += 1
      else start -= 1
    var after = Fragment.empty
    var openEnd = 0
    for depth <- (target + 1 to range.depth).reverse do
      if openEnd > 0 || to.after(depth + 1) < to.end(depth) then
        after = Fragment.of(to.node(depth).copy(after))
        openEnd += 1
      else end += 1
    val slice = Slice(before.append(after), openStart, openEnd)
    tr.step(ReplaceAroundStep(start, end, gapStart, gapEnd, slice, before.size - openStart, structure = true))

  def wrap(range: NodeRange, wrappers: ArraySeq[NodeSpecifier]): Unit =
    val content = wrappers.foldRight(Fragment.empty) { (wrapper, inner) =>
      if inner.size > 0 && !wrapper.nodeType.contentMatch.matchFragment(inner).exists(_.validEnd) then
        fail("Wrapper type given to Transform.wrap does not form valid content of its parent wrapper")
      Fragment.of(wrapper.nodeType.create(wrapper.attrs, inner))
    }
    val start = range.start
    val end = range.end
    tr.step(ReplaceAroundStep(start, end, start, end, Slice(content), wrappers.length, structure = true))

  /** Changes the textblocks in a range to another type of textblock. */
  def setBlockType(from: Int, to: Int, nodeType: NodeType, attrs: Option[Attrs] = None): Unit =
    if !nodeType.isTextblock then fail("Type given to setBlockType should be a textblock")
    val mapFrom = tr.steps.length
    tr.doc.nodesBetween(from, to) { (node, pos, _) =>
      val changes = node.isTextblock && !node.hasMarkup(nodeType, attrs) &&
        canChangeType(tr.doc, tr.mapping.slice(mapFrom).map(pos), nodeType)
      if changes then changeBlockType(node, pos, nodeType, attrs, mapFrom)
      !changes
    }

  private def changeBlockType(
      node: Node,
      pos: Int,
      nodeType: NodeType,
      attrs: Option[Attrs],
      mapFrom: Int
  ): Unit =
    val conversion = LinebreakConversion.into(nodeType)
    if conversion == LinebreakConversion.ToNewlines then replaceLinebreaks(node, pos, mapFrom)
    tr.clearIncompatible(
      tr.mapping.slice(mapFrom).map(pos),
      nodeType,
      nodeType.contentMatch,
      clearNewlines = conversion == LinebreakConversion.Unchanged
    )
    val current = tr.mapping.slice(mapFrom)
    replaceMarkup(current.map(pos), current.map(pos + node.nodeSize), nodeType.create(attrs, marks = node.marks))
    if conversion == LinebreakConversion.ToNodes then replaceNewlines(node, pos, mapFrom)

  /** Puts the content between two positions in `updated`, instead of in the node that it is in. */
  private def replaceMarkup(from: Int, to: Int, updated: Node): Unit =
    tr.step(ReplaceAroundStep(from, to, from + 1, to - 1, Slice(Fragment.of(updated)), 1, structure = true))

  private def replaceNewlines(node: Node, pos: Int, mapFrom: Int): Unit =
    for
      case (child: TextNode, offset) <- node.childOffsets
      (char, i) <- child.text.iterator.zipWithIndex
      if char == '\n' || char == '\r'
      replacement <- node.nodeType.schema.linebreakReplacement
    do
      val start = tr.mapping.slice(mapFrom).map(pos + 1 + offset + i)
      tr.replaceWith(start, start + 1, replacement.create())

  private def replaceLinebreaks(node: Node, pos: Int, mapFrom: Int): Unit =
    val schema = node.nodeType.schema
    for (child, offset) <- node.childOffsets if schema.linebreakReplacement.contains(child.nodeType) do
      val start = tr.mapping.slice(mapFrom).map(pos + 1 + offset)
      tr.replaceWith(start, start + 1, schema.text("\n"))

  /** Changes the type, attributes and marks of the node at `pos`. */
  def setNodeMarkup(pos: Int, nodeType: NodeType, attrs: Option[Attrs] = None, marks: Option[ArraySeq[Mark]] = None): Unit =
    val node = tr.doc.nodeAt(pos).getOrElse(fail("No node at given position"))
    val updated = nodeType.create(attrs, marks = marks.getOrElse(node.marks))
    val end = pos + node.nodeSize
    if node.isLeaf then tr.replaceWith(pos, end, updated)
    else if !nodeType.validContent(node.content) then fail(s"Invalid content for node type ${nodeType.name}")
    else replaceMarkup(pos, end, updated)

  def split(pos: Int, depth: Int = 1, typesAfter: ArraySeq[Option[NodeSpecifier]] = ArraySeq.empty): Unit =
    val at = tr.doc.resolve(pos)
    var before = Fragment.empty
    var after = Fragment.empty
    for level <- (0 until depth).reverse do
      val node = at.node(at.depth - depth + 1 + level)
      before = Fragment.of(node.copy(before))
      after = Fragment.of(typesAfter.lift(level).flatten match
        case Some(specifier) => specifier.nodeType.create(specifier.attrs, after)
        case None => node.copy(after)
      )
    tr.step(ReplaceStep(pos, pos, Slice(before.append(after), depth, depth), structure = true))

  /** Joins the blocks around `pos`, `depth` levels deep. */
  def join(pos: Int, depth: Int = 1): Unit =
    val before = tr.doc.resolve(pos - depth)
    val beforeType = before.parent.nodeType
    val conversion =
      if beforeType.inlineContent then LinebreakConversion.into(beforeType) else LinebreakConversion.Unchanged
    val mapFrom = tr.steps.length
    if conversion == LinebreakConversion.ToNewlines then
      val after = tr.doc.resolve(pos + depth)
      replaceLinebreaks(after.parent, after.before, mapFrom)
    if beforeType.inlineContent then
      tr.clearIncompatible(
        pos + depth - 1,
        beforeType,
        before.parent.contentMatchAt(before.index),
        clearNewlines = conversion == LinebreakConversion.Unchanged
      )
    val current = tr.mapping.slice(mapFrom)
    val start = current.map(pos - depth)
    tr.step(ReplaceStep(start, current.map(pos + depth, -1), Slice.empty, structure = true))
    if conversion == LinebreakConversion.ToNodes then
      val full = tr.doc.resolve(start)
      replaceNewlines(full.parent, full.before, tr.steps.length)
