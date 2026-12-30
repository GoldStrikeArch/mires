// element/Scene.ts: the elements in their z-order, deleted ones included, and the maps over them.

package excalidraw

import scala.collection.immutable.ArraySeq
import scala.collection.mutable

final class Scene(initial: ArraySeq[Element]):
  private var all = ArraySeq.empty[Element]
  private var allById: ElementMap = mutable.LinkedHashMap.empty
  private var notDeleted = ArraySeq.empty[Element]
  private var notDeletedById: ElementMap = mutable.LinkedHashMap.empty

  /** A new number after every change. */
  private var nonce = 0

  replaceAll(initial)

  /** All elements, deleted ones included. */
  def elements: ArraySeq[Element] = all
  def byId: ElementMap = allById
  def visible: ArraySeq[Element] = notDeleted

  def triggerUpdate(): Unit = nonce = Nonces.next()

  def replaceAll(elements: ArraySeq[Element]): Unit =
    Order.syncInvalid(elements)
    all = elements
    allById = toMap(elements)
    notDeleted = elements.filterNot(_.isDeleted)
    notDeletedById = toMap(notDeleted)
    triggerUpdate()

  def insertAt(element: Element, position: Int): Unit =
    val (before, after) = all.splitAt(position)
    val elements = (before :+ element) ++ after
    Order.syncMoved(elements, toMap(Seq(element)))
    replaceAll(elements)

  def insert(element: Element): Unit = insertAt(element, all.length)

  def positionOf(id: String): Int = all.indexWhere(_.id == id)

  def mutate(element: Element, update: Update): Unit =
    val version = element.version
    element.mutate(update)
    if allById.contains(element.id) && element.version != version then triggerUpdate()
