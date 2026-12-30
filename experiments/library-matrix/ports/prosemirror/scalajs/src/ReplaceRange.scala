package prosemirror

import scala.annotation.tailrec
import scala.collection.immutable.ArraySeq
import scala.collection.mutable

/** How far a replacement can reach out from the given range. */
private enum Target(val depth: Int):
  /** The whole nodes at a depth. */
  case Covering(at: Int) extends Target(at)

  /** From before the node at a depth to the end of the range. */
  case From(at: Int) extends Target(at)

private def definesContent(nodeType: NodeType) = nodeType.spec.defining || nodeType.spec.definingForContent

extension (tr: Transform)
  /** Replaces a range the way a user expects from a paste, which may cover more than the given range. */
  def replaceRange(from: Int, to: Int, slice: Slice): Unit =
    lazy val start = tr.doc.resolve(from)
    lazy val end = tr.doc.resolve(to)
    if slice.size == 0 then tr.deleteRange(from, to)
    else if fitsTrivially(start, end, slice) then tr.step(ReplaceStep(from, to, slice))
    else replaceTargets(start, end, slice)

  private def replaceTargets(start: ResolvedPos, end: ResolvedPos, slice: Slice): Unit =
    val covered = coveredDepths(start, end)
    val targets = mutable.ArrayBuffer[Target](Target.From(start.depth + 1))
    // The whole document cannot be replaced.
    targets ++= (if covered.lastOption.contains(0) then covered.init else covered).map(Target.Covering(_))
    // Prefer a covering depth that is not outside of a defining node, and add the depths that `from` is at the
    // start of.
    var preferredTarget = targets.head
    val inner = (1 to start.depth).reverse.takeWhile { depth =>
      val spec = start.node(depth).nodeType.spec
      !(spec.defining || spec.definingAsContext || spec.isolating)
    }
    for (depth, above) <- inner.zipWithIndex do
      if targets.contains(Target.Covering(depth)) then preferredTarget = Target.Covering(depth)
      else if start.before(depth) == start.pos - 1 - above then targets.insert(1, Target.From(depth))
    val preferredTargetIndex = targets.indexOf(preferredTarget)

    val leftNodes = ArraySeq.unfold((slice.content, 0)) { (content, depth) =>
      val node = content.firstChild
      Option.when(depth <= slice.openStart)((node, (node.fold(content)(_.content), depth + 1)))
    }
    // Cover the defining textblocks directly above, possibly past a textblock that is not defining.
    @tailrec def findPreferredDepth(depth: Int, preferred: Int): Int =
      if depth < 0 then preferred
      else
        val leftNode = leftNodes(depth).get
        val defines = definesContent(leftNode.nodeType)
        if defines && !leftNode.sameMarkup(start.node(preferredTarget.depth - 1)) then findPreferredDepth(depth - 1, depth)
        else if defines || !leftNode.isTextblock then preferred
        else findPreferredDepth(depth - 1, preferred)
    val preferredDepth = findPreferredDepth(slice.openStart - 1, slice.openStart)

    // Try each depth of the slice at each target, starting with the preferred ones.
    val places =
      for
        j <- (0 to slice.openStart).reverse.iterator
        openDepth = (j + preferredDepth + 1) % (slice.openStart + 1)
        insert <- leftNodes(openDepth).iterator
        i <- targets.indices.iterator
        target = targets((i + preferredTargetIndex) % targets.length)
        parent = start.node(target.depth - 1)
        index = start.index(target.depth - 1)
        if parent.canReplaceWith(index, index, insert.nodeType, insert.marks)
      yield (openDepth, target)
    places.nextOption() match
      case Some((openDepth, target)) =>
        val closed = closeFragment(slice.content, 0, slice.openStart, openDepth, None)
        val to = target match
          case Target.Covering(depth) => end.after(depth)
          case Target.From(_) => end.pos
        tr.replace(start.before(target.depth), to, Slice(closed, openDepth, slice.openEnd))
      case None => replaceGrowing(start, end, slice, targets)

  /** Replaces larger and larger ranges, until something changes. */
  private def replaceGrowing(start: ResolvedPos, end: ResolvedPos, slice: Slice, targets: collection.IndexedSeq[Target]): Unit =
    val startSteps = tr.steps.length
    @tailrec def attempt(from: Int, to: Int, i: Int): Unit =
      if i >= 0 then
        tr.replace(from, to, slice)
        if tr.steps.length == startSteps then
          targets(i) match
            case Target.Covering(depth) => attempt(start.before(depth), end.after(depth), i - 1)
            case Target.From(_) => attempt(from, to, i - 1)
    attempt(start.pos, end.pos, targets.length - 1)

  /** Replaces a range by a node, which goes next to its parent when `from` is at the edge of it. */
  def replaceRangeWith(from: Int, to: Int, node: Node): Unit =
    val point =
      if !node.isInline && from == to && tr.doc.resolve(from).parent.content.size > 0 then
        insertPoint(tr.doc, from, node.nodeType)
      else None
    tr.replaceRange(point.getOrElse(from), point.getOrElse(to), Slice(Fragment.of(node)))

  /** Deletes a range, and the nodes around it that it covers. */
  def deleteRange(from: Int, to: Int): Unit =
    val start = tr.doc.resolve(from)
    val end = tr.doc.resolve(to)
    // From the start of one textblock to the start of another: move out of the start of both.
    val betweenStarts = start.parent.isTextblock && end.parent.isTextblock && start.start != end.start &&
      start.parentOffset == 0 && end.parentOffset == 0
    if betweenStarts && !isIsolated(start, start.sharedDepth(to)) && !isIsolated(end, start.sharedDepth(to)) then
      deleteCovered(tr.doc.resolve(leaveStarts(start)), tr.doc.resolve(leaveStarts(end)))
    else deleteCovered(start, end)

  private def deleteCovered(start: ResolvedPos, end: ResolvedPos): Unit =
    val covered = coveredDepths(start, end)
    val ranges = covered.iterator.flatMap { depth =>
      val last = depth == covered.last
      if (last && depth == 0) || start.node(depth).nodeType.contentMatch.validEnd then
        Some((start.start(depth), end.end(depth)))
      else
        val removable = depth > 0 &&
          (last || start.node(depth - 1).canReplace(start.index(depth - 1), end.indexAfter(depth - 1)))
        Option.when(removable)((start.before(depth), end.after(depth)))
    }
    def openedAt(depth: Int) =
      start.pos - start.start(depth) == start.depth - depth && end.pos > start.end(depth) &&
        end.end(depth) - end.pos != end.depth - depth && start.start(depth - 1) == end.start(depth - 1) &&
        start.node(depth - 1).canReplace(start.index(depth - 1), end.index(depth - 1))
    val opened = (1 to start.depth.min(end.depth)).iterator.filter(openedAt).map(depth => (start.before(depth), end.pos))
    val (from, to) = (ranges ++ opened).nextOption().getOrElse((start.pos, end.pos))
    tr.delete(from, to)

private def isIsolated(pos: ResolvedPos, below: Int): Boolean =
  (below + 1 to pos.depth).exists(pos.node(_).nodeType.spec.isolating)

/** The position before all nodes that a position is at the start of. */
private def leaveStarts(at: ResolvedPos): Int =
  @tailrec def leave(depth: Int, pos: Int): Int =
    if depth > 0 && pos == at.start(depth) then leave(depth - 1, at.before(depth)) else pos
  leave(at.depth, at.pos)

private def closeFragment(fragment: Fragment, depth: Int, oldOpen: Int, newOpen: Int, parent: Option[Node]): Fragment =
  val inner = fragment.firstChild match
    case Some(first) if depth < oldOpen =>
      fragment.replaceChild(0, first.copy(closeFragment(first.content, depth + 1, oldOpen, newOpen, Some(first))))
    case _ => fragment
  parent match
    case Some(parent) if depth > newOpen =>
      val state = parent.contentMatchAt(0)
      val start = state.fillBefore(inner).get.append(inner)
      start.append(state.matchFragment(start).get.fillBefore(Fragment.empty, toEnd = true).get)
    case _ => inner

/** The depths at which the range covers the whole content of the nodes, the deepest first. */
private def coveredDepths(from: ResolvedPos, to: ResolvedPos): IndexedSeq[Int] =
  def isEdge(depth: Int) =
    from.start(depth) < from.pos - (from.depth - depth) || to.end(depth) > to.pos + (to.depth - depth) ||
      from.node(depth).nodeType.spec.isolating || to.node(depth).nodeType.spec.isolating
  def siblings(depth: Int) =
    depth == from.depth && depth == to.depth && from.parent.inlineContent && to.parent.inlineContent &&
      depth > 0 && to.start(depth - 1) == from.start(depth) - 1
  (0 to from.depth.min(to.depth)).reverse
    .takeWhile(!isEdge(_))
    .filter(depth => from.start(depth) == to.start(depth) || siblings(depth))
