// element/zindex.ts: moves the selected elements through the z-order.

package excalidraw

import scala.collection.immutable.ArraySeq
import scala.collection.mutable

enum Direction:
  /** `Left` is towards the back. */
  case Left, Right

object Zindex:
  def moveByOne(all: ArraySeq[Element], ids: collection.Set[String], direction: Direction): ArraySeq[Element] =
    val positions = positionsToMove(all, Selection.elements(all, ids))
    val targets = toMap(positions.map(all))
    val runs = contiguousRuns(positions)
    val ordered = if direction == Direction.Right then runs.reverse else runs
    val moved = ordered.foldLeft(all)(moveRun(_, _, direction))
    Order.syncMoved(moved, targets)
    moved

  def moveToEnd(elements: ArraySeq[Element], ids: collection.Set[String], direction: Direction): ArraySeq[Element] =
    val selected = toMap(Selection.elements(elements, ids))
    val positions = positionsToMove(elements, elements.filter(element => selected.contains(element.id)))
    val targets = toMap(positions.map(elements))
    val range = direction match
      case Direction.Left => 0 to positions.lastOption.getOrElse(-1)
      case Direction.Right => positions.headOption.getOrElse(0) until elements.length
    val displaced = range.filterNot(positions.contains).map(elements)
    val before = elements.take(range.start)
    val after = elements.drop(range.start + range.length)
    val moved = direction match
      case Direction.Left => before ++ targets.values ++ displaced ++ after
      case Direction.Right => before ++ displaced ++ targets.values ++ after
    Order.syncMoved(moved, targets)
    moved

  private def moveRun(elements: ArraySeq[Element], run: Range, direction: Direction): ArraySeq[Element] =
    val boundary = if direction == Direction.Left then run.start else run.last
    val moving = elements.slice(run.start, run.last + 1)
    targetPosition(elements, boundary, direction).filter(_ != boundary) match
      case None => elements
      case Some(target) if direction == Direction.Left =>
        elements.take(target) ++ moving ++ elements.slice(target, run.start) ++ elements.drop(run.last + 1)
      case Some(target) =>
        elements.take(run.start) ++ elements.slice(run.last + 1, target + 1) ++ moving ++ elements.drop(target + 1)

  /** The positions of the elements to move, and of deleted elements between two of them. */
  private def positionsToMove(elements: ArraySeq[Element], toMove: ArraySeq[Element]): ArraySeq[Int] =
    val ids = toMap(toMove)
    val positions = mutable.ArrayBuffer.empty[Int]
    val deleted = mutable.ArrayBuffer.empty[Int]
    var deletedFrom = -1
    for (element, position) <- elements.iterator.zipWithIndex do
      if ids.contains(element.id) then
        positions ++= deleted += position
        deleted.clear()
        deletedFrom = position + 1
      else if element.isDeleted && deletedFrom == position then
        deleted += position
        deletedFrom = position + 1
      else deleted.clear()
    positions.to(ArraySeq)

  private def contiguousRuns(positions: ArraySeq[Int]): Seq[Range] =
    val runs = mutable.ArrayBuffer.empty[Range]
    for position <- positions do
      runs.lastOption match
        case Some(run) if run.last == position - 1 => runs(runs.length - 1) = run.start to position
        case _ => runs += position to position
    runs.toSeq

  /** The position that a run moves to: past the next visible element, or past its whole group. */
  private def targetPosition(elements: ArraySeq[Element], boundary: Int, direction: Direction): Option[Int] =
    val candidates = direction match
      case Direction.Left => math.max(0, boundary - 1).to(0, -1)
      case Direction.Right => boundary + 1 until elements.length
    candidates.find(!elements(_).isDeleted).map: candidate =>
      elements(candidate).groupIds.lastOption match
        case None => candidate
        case Some(groupId) =>
          val siblings = Selection.elementsInGroup(elements, groupId)
          val sibling = if direction == Direction.Left then siblings.head else siblings.last
          elements.indexWhere(_ eq sibling)
