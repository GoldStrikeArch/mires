package prosemirror

import scala.annotation.tailrec
import scala.collection.immutable.ArraySeq
import scala.collection.mutable

/** The step that replaces a range by the parts of `slice` that fit there, or nothing if nothing changes. */
def replaceStep(doc: Node, from: Int, to: Int, slice: Slice): Option[Step] =
  if from == to && slice.size == 0 then None
  else
    val start = doc.resolve(from)
    val end = doc.resolve(to)
    if fitsTrivially(start, end, slice) then Some(ReplaceStep(from, to, slice)) else Fitter(start, end, slice).fit()

def fitsTrivially(from: ResolvedPos, to: ResolvedPos, slice: Slice): Boolean =
  slice.openStart == 0 && slice.openEnd == 0 && from.start == to.start &&
    from.parent.canReplace(from.index, to.index, slice.content)

/** An open node on the edge that content is placed at, and what it accepts next. */
private final class FrontierNode(val nodeType: NodeType, var state: ContentMatch)

/** What makes content fit in a frontier node. */
private enum Adjustment:
  case Nothing
  case Inject(content: Fragment)
  case Wrap(types: ArraySeq[NodeType])

/** A place in the frontier for the content at `sliceDepth`. */
private final case class Fittable(sliceDepth: Int, frontierDepth: Int, parent: Option[Node], adjustment: Adjustment)

private final case class CloseLevel(depth: Int, fit: Fragment, move: ResolvedPos)

/** Places the content of a slice into the gap between two positions. The content of each node that is open on
  * the left can be placed on its own: `frontier` holds the open nodes at the end of what has been `placed`,
  * starting with the ancestors of `from`, and is at last joined to `to`. What does not fit yet stays in
  * `unplaced`; there, more nodes are opened, or dropped if that does not help.
  */
private final class Fitter(from: ResolvedPos, to: ResolvedPos, private var unplaced: Slice):
  private val frontier = mutable.ArrayBuffer.from(for depth <- 0 to from.depth yield
    val node = from.node(depth)
    FrontierNode(node.nodeType, node.contentMatchAt(from.indexAfter(depth)))
  )
  private var placed = (1 to from.depth).reverse.foldLeft(Fragment.empty) { (inner, depth) =>
    Fragment.of(from.node(depth).copy(inner))
  }

  private def depth: Int = frontier.length - 1

  def fit(): Option[Step] =
    while unplaced.size > 0 do
      findFittable() match
        case Some(fit) => placeNodes(fit)
        case None => if !openMore() then dropNode()
    // Inline content after both the frontier and `to` has to move into the frontier's textblock. The step is
    // then a ReplaceAroundStep, and the fitting goes on to the end of the textblock around `to`.
    val moveInline = mustMoveInline
    val placedSize = placed.size - depth - from.depth
    close(moveInline.fold(to)(from.doc.resolve)).flatMap { end =>
      val slice = closeSides(placed, from.depth, end.depth)
      moveInline match
        case Some(moved) => Some(ReplaceAroundStep(from.pos, moved, to.pos, to.end, slice, placedSize))
        case None =>
          Option.when(slice.size > 0 || from.pos != to.pos)(ReplaceStep(from.pos, end.pos, slice))
    }

  /** Drops the nodes around the content that are open on both sides. */
  @tailrec private def closeSides(content: Fragment, openStart: Int, openEnd: Int): Slice =
    if openStart > 0 && openEnd > 0 && content.childCount == 1 then
      closeSides(content.child(0).content, openStart - 1, openEnd - 1)
    else Slice(content, openStart, openEnd)

  private def findFittable(): Option[Fittable] =
    @tailrec def isolatedDepth(depth: Int, content: Fragment, openEnd: Int): Int =
      if depth == unplaced.openStart then depth
      else
        val node = content.child(0)
        val end = if content.childCount > 1 then 0 else openEnd
        if node.nodeType.spec.isolating && end <= depth then depth else isolatedDepth(depth + 1, node.content, end)
    // Wrapping is only tried when there is no place without it.
    findPlace(isolatedDepth(0, unplaced.content, unplaced.openEnd), wrapping = false)
      .orElse(findPlace(unplaced.openStart, wrapping = true))

  private def findPlace(startDepth: Int, wrapping: Boolean): Option[Fittable] =
    (0 to startDepth).reverse.iterator.flatMap { sliceDepth =>
      val parent = if sliceDepth > 0 then contentAt(unplaced.content, sliceDepth - 1).firstChild else None
      val first = parent.fold(unplaced.content)(_.content).firstChild
      @tailrec def search(frontierDepth: Int): Option[Fittable] =
        if frontierDepth < 0 then None
        else
          val open = frontier(frontierDepth)
          fitAt(open, first, parent, wrapping) match
            case Some(adjustment) => Some(Fittable(sliceDepth, frontierDepth, parent, adjustment))
            // The parent itself would fit here, so its content does not belong further up.
            case None if parent.exists(parent => open.state.matchType(parent.nodeType).isDefined) => None
            case None => search(frontierDepth - 1)
      search(depth)
    }.nextOption()

  private def fitAt(
      open: FrontierNode,
      first: Option[Node],
      parent: Option[Node],
      wrapping: Boolean
  ): Option[Adjustment] = first match
    case Some(first) if wrapping => open.state.findWrapping(first.nodeType).map(Adjustment.Wrap(_))
    case Some(first) if open.state.matchType(first.nodeType).isDefined => Some(Adjustment.Nothing)
    case Some(first) => open.state.fillBefore(Fragment.of(first)).map(Adjustment.Inject(_))
    case None =>
      Option.when(!wrapping && parent.exists(parent => open.nodeType.compatibleContent(parent.nodeType)))(
        Adjustment.Nothing
      )

  private def openMore(): Boolean =
    val slice = unplaced
    import slice.{content, openEnd, openStart}
    val opens = openDepth(content, _.firstChild) > openStart
    if opens then
      val opensEnd = unplaced.size > 1 && openDepth(content, _.lastChild) > openEnd
      unplaced = Slice(content, openStart + 1, if opensEnd then openEnd + 1 else openEnd)
    opens

  private def dropNode(): Unit =
    val slice = unplaced
    import slice.{content, openEnd, openStart}
    val inner = contentAt(content, openStart)
    unplaced =
      if inner.childCount <= 1 && openStart > 0 then
        val openAtEnd = content.size - openStart <= openStart + inner.size
        val depth = openStart - 1
        Slice(dropFromFragment(content, depth, 1), depth, if openAtEnd then depth else openEnd)
      else Slice(dropFromFragment(content, openStart, 1), openStart, openEnd)

  private def placeNodes(fit: Fittable): Unit =
    while depth > fit.frontierDepth do closeFrontierNode()
    fit.adjustment match
      case Adjustment.Wrap(types) => types.foreach(openFrontierNode(_))
      case _ =>

    val slice = unplaced
    val sliceDepth = fit.sliceDepth
    val fragment = fit.parent.fold(slice.content)(_.content)
    val openStart = slice.openStart - sliceDepth
    val target = frontier(fit.frontierDepth)
    val added = mutable.ArrayBuffer.empty[Node]
    fit.adjustment match
      case Adjustment.Inject(content) =>
        added ++= content.nodes
        target.state = target.state.matchFragment(content).get
      case _ =>
    // How many nodes stay open at the end of the fragment: zero for the parent only, less for nothing.
    val openAtEnd = fragment.size + sliceDepth - (slice.content.size - slice.openEnd)
    @tailrec def take(taken: Int): Int =
      val next = fragment.maybeChild(taken).flatMap(node => target.state.matchType(node.nodeType).map(node -> _))
      next match
        case None => taken
        case Some((node, state)) =>
          if taken > 0 || openStart == 0 || node.content.size > 0 then // Drop empty open nodes
            target.state = state
            added += closeNodeStart(
              node.withMarks(target.nodeType.allowedMarks(node.marks)),
              if taken == 0 then openStart else 0,
              if taken == fragment.childCount - 1 then openAtEnd else -1
            )
          take(taken + 1)
    val taken = take(0)
    val toEnd = taken == fragment.childCount
    val openEndCount = if toEnd then openAtEnd else -1
    placed = addToFragment(placed, fit.frontierDepth, Fragment.from(added))

    // A node that was moved as a whole and is not open closes its frontier node.
    val sameParent = fit.parent.exists(_.nodeType eq frontier(depth).nodeType)
    if toEnd && openEndCount < 0 && sameParent && frontier.length > 1 then closeFrontierNode()
    var current = added.lastOption
    for
      _ <- 0 until openEndCount
      node <- current
    do
      frontier += FrontierNode(node.nodeType, node.contentMatchAt(node.childCount))
      current = node.lastChild

    unplaced =
      if !toEnd then Slice(dropFromFragment(slice.content, sliceDepth, taken), sliceDepth, slice.openEnd)
      else if sliceDepth == 0 then Slice.empty
      else
        val depth = sliceDepth - 1
        Slice(dropFromFragment(slice.content, depth, 1), depth, if openEndCount < 0 then slice.openEnd else depth)

  /** Where the inline content after `to` ends, if it has to move into the frontier's textblock. */
  private def mustMoveInline: Option[Int] =
    val top = frontier(depth)
    val moves = to.parent.isTextblock && top.nodeType.isTextblock &&
      contentAfterFits(to, to.depth, top, after = false).isDefined &&
      !(to.depth == depth && findCloseLevel(to).exists(_.depth == depth))
    Option.when(moves) {
      @tailrec def leave(depth: Int, after: Int): Int =
        if depth > 1 && after == to.end(depth - 1) then leave(depth - 1, after + 1) else after
      leave(to.depth, to.after)
    }

  private def findCloseLevel(to: ResolvedPos): Option[CloseLevel] =
    (0 to depth.min(to.depth)).reverse.iterator.flatMap { level =>
      val dropInner = level < to.depth && to.end(level + 1) == to.pos + (to.depth - (level + 1))
      for
        fit <- contentAfterFits(to, level, frontier(level), after = dropInner)
        if (0 until level).forall { depth =>
          contentAfterFits(to, depth, frontier(depth), after = true).exists(_.childCount == 0)
        }
      yield CloseLevel(level, fit, if dropInner then to.doc.resolve(to.after(level + 1)) else to)
    }.nextOption()

  private def close(to: ResolvedPos): Option[ResolvedPos] = findCloseLevel(to).map { level =>
    while depth > level.depth do closeFrontierNode()
    if level.fit.childCount > 0 then placed = addToFragment(placed, level.depth, level.fit)
    val end = level.move
    for depth <- level.depth + 1 to end.depth do
      val node = end.node(depth)
      val added = node.nodeType.contentMatch.fillBefore(node.content, toEnd = true, end.index(depth)).get
      openFrontierNode(node.nodeType, Some(node.attrs), added)
    end
  }

  private def openFrontierNode(
      nodeType: NodeType,
      attrs: Option[Attrs] = None,
      content: Fragment = Fragment.empty
  ): Unit =
    val top = frontier(depth)
    // While closing there may be no match, as the fitted content was not counted; nothing reads it then.
    top.state = top.state.matchType(nodeType).getOrElse(top.state)
    placed = addToFragment(placed, depth, Fragment.of(nodeType.create(attrs, content)))
    frontier += FrontierNode(nodeType, nodeType.contentMatch)

  private def closeFrontierNode(): Unit =
    val open = frontier.remove(depth)
    val added = open.state.fillBefore(Fragment.empty, toEnd = true).get
    if added.childCount > 0 then placed = addToFragment(placed, frontier.length, added)

private def dropFromFragment(fragment: Fragment, depth: Int, count: Int): Fragment =
  if depth == 0 then fragment.cutByIndex(count, fragment.childCount)
  else
    val first = fragment.child(0)
    fragment.replaceChild(0, first.copy(dropFromFragment(first.content, depth - 1, count)))

private def addToFragment(fragment: Fragment, depth: Int, content: Fragment): Fragment =
  if depth == 0 then fragment.append(content)
  else
    val index = fragment.childCount - 1
    val last = fragment.child(index)
    fragment.replaceChild(index, last.copy(addToFragment(last.content, depth - 1, content)))

@tailrec private def contentAt(fragment: Fragment, depth: Int): Fragment =
  if depth == 0 then fragment else contentAt(fragment.child(0).content, depth - 1)

/** Fills in what is missing before the content of the nodes that are open at the start. */
private def closeNodeStart(node: Node, openStart: Int, openEnd: Int): Node =
  if openStart <= 0 then node
  else
    val content = node.content
    val inner =
      if openStart == 1 then content
      else
        val end = if content.childCount == 1 then openEnd - 1 else 0
        content.replaceChild(0, closeNodeStart(content.child(0), openStart - 1, end))
    val start = node.nodeType.contentMatch
    val filled = start.fillBefore(inner).get.append(inner)
    node.copy(
      if openEnd > 0 then filled
      else filled.append(start.matchFragment(filled).get.fillBefore(Fragment.empty, toEnd = true).get)
    )

/** What to add to an open node so that the content after `to` can follow at `depth`. */
private def contentAfterFits(to: ResolvedPos, depth: Int, open: FrontierNode, after: Boolean): Option[Fragment] =
  val node = to.node(depth)
  val index = if after then to.indexAfter(depth) else to.index(depth)
  if index == node.childCount && !open.nodeType.compatibleContent(node.nodeType) then None
  else
    open.state
      .fillBefore(node.content, toEnd = true, index)
      .filter(_ => (index until node.childCount).forall(i => open.nodeType.allowsMarks(node.child(i).marks)))

/** How many nodes can be opened along one side of a fragment. */
@tailrec private def openDepth(fragment: Fragment, side: Fragment => Option[Node], count: Int = 0): Int =
  side(fragment) match
    case Some(child) if !child.isAtom => openDepth(child.content, side, count + 1)
    case _ => count
