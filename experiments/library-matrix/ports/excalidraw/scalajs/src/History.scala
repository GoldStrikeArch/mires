// Undo and redo over the element deltas, as in history.mjs of the reference, and the snapshots of
// element/store.ts that the deltas are made from.

package excalidraw

import scala.annotation.tailrec
import scala.collection.immutable.ArraySeq
import scala.collection.mutable

final class History(scene: Scene):
  private var snapshot = capture(mutable.LinkedHashMap.empty, scene.byId)
  private val undoStack = mutable.Stack.empty[Changes]
  private val redoStack = mutable.Stack.empty[Changes]

  def undo(): Boolean = travel(undoStack, redoStack)
  def redo(): Boolean = travel(redoStack, undoStack)

  /** The lengths of the undo and the redo stack. */
  def depth: (Int, Int) = (undoStack.length, redoStack.length)

  def record(): Unit =
    val next = capture(snapshot, scene.byId)
    if next ne snapshot then
      val changes = Changes.between(snapshot, next)
      snapshot = next
      if !changes.isEmpty then
        undoStack.push(changes.inverse)
        redoStack.clear()

  /** Goes through the entries of one stack until something shows, and puts their inverse on the other
    * stack.
    */
  private def travel(from: mutable.Stack[Changes], to: mutable.Stack[Changes]): Boolean =
    @tailrec
    def go(elements: ElementMap): ElementMap =
      if from.isEmpty then elements
      else
        val changes = from.pop()
        val (next, isVisible) = changes.applyTo(elements)
        val nextSnapshot = capture(snapshot, next)
        val latest = changes.applyLatest(snapshot, nextSnapshot)
        to.push((if latest.isEmpty then changes else latest).inverse)
        snapshot = nextSnapshot
        if isVisible then next else go(next)
    from.nonEmpty && {
      scene.replaceAll(go(scene.byId).values.to(ArraySeq))
      true
    }

/** A snapshot of the elements that shares the copies of unchanged ones with the previous snapshot; the
  * previous snapshot itself if nothing changed.
  */
private def capture(previous: ElementMap, elements: ElementMap): ElementMap =
  val changed: ElementMap = mutable.LinkedHashMap.empty
  for element <- previous.values if !elements.contains(element.id) do
    changed(element.id) = element.updated(Update(isDeleted = Some(true)))
  for element <- elements.values if !previous.get(element.id).exists(_.version >= element.version) do
    changed(element.id) = element
  if changed.isEmpty then previous
  else
    val snapshot = toMap(previous.values)
    for element <- changed.values do snapshot(element.id) = element.deepCopy
    snapshot
