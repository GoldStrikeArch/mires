// The element half of element/delta.ts: what changed between two states of the scene, in both
// directions, and how to apply it to a later state.

package excalidraw

import scala.collection.immutable.ArraySeq
import scala.collection.mutable

/** One side of a delta: some properties of an element. The package loops over the keys of an object. */
private object Side:
  /** All properties of an element. */
  def everything(element: Element): Update =
    Update(
      x = Some(element.x),
      y = Some(element.y),
      width = Some(element.width),
      height = Some(element.height),
      angle = Some(element.angle),
      points = Some(element.points),
      backgroundColor = Some(element.backgroundColor),
      strokeWidth = Some(element.strokeWidth),
      roundness = Some(element.roundness),
      groupIds = Some(element.groupIds),
      index = element.index,
      isDeleted = Some(element.isDeleted),
      version = Some(element.version),
      versionNonce = Some(element.versionNonce),
    )

  /** The properties of `element` that are different in `other`. */
  def differences(element: Element, other: Element): Update =
    Update(
      x = Option.when(element.x != other.x)(element.x),
      y = Option.when(element.y != other.y)(element.y),
      width = Option.when(element.width != other.width)(element.width),
      height = Option.when(element.height != other.height)(element.height),
      angle = Option.when(element.angle != other.angle)(element.angle),
      points = Option.when(element.points != other.points)(element.points),
      backgroundColor = Option.when(element.backgroundColor != other.backgroundColor)(element.backgroundColor),
      strokeWidth = Option.when(element.strokeWidth != other.strokeWidth)(element.strokeWidth),
      roundness = Option.when(element.roundness != other.roundness)(element.roundness),
      groupIds = Option.when(element.groupIds != other.groupIds)(element.groupIds),
      index = if element.index != other.index then element.index else None,
      isDeleted = Option.when(element.isDeleted != other.isDeleted)(element.isDeleted),
      version = Option.when(element.version != other.version)(element.version),
      versionNonce = Option.when(element.versionNonce != other.versionNonce)(element.versionNonce),
    )

  /** The same properties as `side` has, with the values of `element`. */
  def refresh(side: Update, element: Element): Update =
    Update(
      x = side.x.map(_ => element.x),
      y = side.y.map(_ => element.y),
      width = side.width.map(_ => element.width),
      height = side.height.map(_ => element.height),
      angle = side.angle.map(_ => element.angle),
      points = side.points.map(_ => element.points),
      backgroundColor = side.backgroundColor.map(_ => element.backgroundColor),
      strokeWidth = side.strokeWidth.map(_ => element.strokeWidth),
      roundness = side.roundness.map(_ => element.roundness),
      groupIds = side.groupIds.map(_ => element.groupIds),
      index = side.index.flatMap(_ => element.index),
      isDeleted = side.isDeleted.map(_ => element.isDeleted),
      version = side.version.map(_ => element.version),
      versionNonce = side.versionNonce.map(_ => element.versionNonce),
    )

  /** Does any property that both sides have differ? */
  def isInnerDifferent(a: Update, b: Update): Boolean =
    def differs[A](a: Option[A], b: Option[A]) = a.isDefined && b.isDefined && a != b
    differs(a.x, b.x) ||
    differs(a.y, b.y) ||
    differs(a.width, b.width) ||
    differs(a.height, b.height) ||
    differs(a.angle, b.angle) ||
    differs(a.points, b.points) ||
    differs(a.backgroundColor, b.backgroundColor) ||
    differs(a.strokeWidth, b.strokeWidth) ||
    differs(a.roundness, b.roundness) ||
    differs(a.groupIds, b.groupIds) ||
    differs(a.index, b.index) ||
    differs(a.isDeleted, b.isDeleted) ||
    differs(a.version, b.version) ||
    differs(a.versionNonce, b.versionNonce)

/** The properties before and after a change. */
final case class Delta(deleted: Update, inserted: Update):
  def inverse: Delta = Delta(deleted = inserted, inserted = deleted)

/** Deltas by element. Which map an element is in depends on what happens to `isDeleted`. */
final class Changes:
  private type Deltas = mutable.LinkedHashMap[String, Delta]
  private var added: Deltas = mutable.LinkedHashMap.empty
  private var removed: Deltas = mutable.LinkedHashMap.empty
  private var updated: Deltas = mutable.LinkedHashMap.empty

  def isEmpty: Boolean = added.isEmpty && removed.isEmpty && updated.isEmpty

  /** The changes that lead back. */
  def inverse: Changes =
    def inverted(deltas: Deltas) = deltas.map((id, delta) => id -> delta.inverse)
    val changes = Changes()
    changes.added = inverted(removed)
    changes.removed = inverted(added)
    changes.updated = inverted(updated)
    changes

  /** Updates both sides of each delta to the elements before and after it was applied. */
  def applyLatest(previous: ElementMap, next: ElementMap): Changes =
    val changes = Changes()
    for (id, Delta(deleted, inserted)) <- deltas do
      val delta = Delta(
        deleted = previous.get(id).fold(deleted)(Side.refresh(deleted, _)),
        inserted = next.get(id).fold(inserted)(Side.refresh(inserted, _)),
      )
      if Side.isInnerDifferent(delta.deleted, delta.inserted) then
        val wasDeleted = delta.deleted.isDeleted.contains(true)
        val isDeleted = delta.inserted.isDeleted.contains(true)
        changes.kind(wasDeleted, isDeleted)(id) = delta
    changes

  /** Applies the changes to new versions of the elements. Also tells whether anything shows. The scene
    * keeps its deleted elements, so every element of a delta is there.
    */
  def applyTo(elements: ElementMap): (ElementMap, Boolean) =
    val next = elements.clone()
    val application = Application()
    for
      (id, delta) <- deltas
      element <- next.get(id)
    do next(id) = application.apply(element, delta)
    val ordered = application.reorder(next)
    // The package makes a scene here to update bindings with. There are none, but it also checks all
    // indices and takes a random number for its nonce.
    Scene(ordered.values.to(ArraySeq))
    (ordered, application.isVisible)

  private def deltas: Iterator[(String, Delta)] = added.iterator ++ removed.iterator ++ updated.iterator

  private def kind(wasDeleted: Boolean, isDeleted: Boolean): Deltas =
    (wasDeleted, isDeleted) match
      case (true, false) => added
      case (false, true) => removed
      case _ => updated

object Changes:
  def between(previous: ElementMap, next: ElementMap): Changes =
    val changes = Changes()
    for element <- previous.values if !next.contains(element.id) do
      changes.removed(element.id) = Delta(present(element), gone(element.version + 1))
    for element <- next.values do
      previous.get(element.id) match
        case None => changes.added(element.id) = Delta(gone(element.version - 1), present(element))
        case Some(before) if before.versionNonce != element.versionNonce =>
          changes.kind(before.isDeleted, element.isDeleted)(element.id) =
            Delta(Side.differences(before, element), Side.differences(element, before))
        case _ =>
    changes

  private def present(element: Element): Update = Side.everything(element).copy(isDeleted = Some(false))

  /** The other side of a delta that creates or removes an element. */
  private def gone(version: Int): Update =
    Update(isDeleted = Some(true), version = Some(version), versionNonce = Some(Nonces.next()))

/** What is known while changes are applied. */
private final class Application:
  var isVisible = false
  private var isReordered = false
  private val changed = mutable.Set.empty[String]

  def apply(element: Element, delta: Delta): Element =
    // A change that is undone is a new change, so it gets a version of its own.
    val side = delta.inserted.copy(version = None, versionNonce = None)
    if !isVisible then isVisible = isVisibleChange(element, side)
    if !isReordered then isReordered = delta.deleted.index != delta.inserted.index
    changed += element.id
    element.updated(side)

  /** Would the change show? A new index alone does not. */
  private def isVisibleChange(element: Element, side: Update): Boolean =
    (element.isDeleted, side.isDeleted) match
      case (true, isDeleted) => isDeleted.contains(false)
      case (false, Some(true)) => true
      case _ => Side.isInnerDifferent(Side.everything(element), side.copy(index = None))

  /** Sorts the elements by their index and repairs the indices of the changed ones that moved. */
  def reorder(elements: ElementMap): ElementMap =
    if !isReordered then elements
    else
      val unordered = elements.values.to(ArraySeq)
      val ordered = unordered.sorted(using Order.byIndex)
      val moved = toMap(
        unordered.lazyZip(ordered).collect:
          case (element, other) if (element ne other) && changed.contains(element.id) => element
      )
      if moved.nonEmpty then isVisible = true
      Order.syncMoved(ordered, moved)
      toMap(ordered)
