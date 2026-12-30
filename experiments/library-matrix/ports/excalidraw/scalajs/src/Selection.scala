// element/selection.ts and element/groups.ts: which elements and groups are selected.

package excalidraw

import scala.collection.immutable.ArraySeq
import scala.collection.mutable

/** A group is `false` when only one element of it is left. */
final case class Selection(elementIds: mutable.Set[String], groupIds: mutable.LinkedHashMap[String, Boolean]):
  def selectedGroups: Seq[String] = groupIds.iterator.collect { case (id, true) => id }.toSeq
  def hasGroup(groupId: String): Boolean = groupIds.getOrElse(groupId, false)

  /** `selectGroup`: selects a whole group and nothing else as a group. */
  def withGroup(groupId: String, visible: ArraySeq[Element]): Selection =
    val members = Selection.elementsInGroup(visible, groupId).map(_.id)
    if members.length < 2 then Selection(elementIds, mutable.LinkedHashMap.empty)
    else Selection(elementIds | members.toSet, mutable.LinkedHashMap(groupId -> true))

object Selection:
  def empty: Selection = Selection(mutable.Set.empty, mutable.LinkedHashMap.empty)

  /** The selected ones of `elements`, in their order. */
  def elements(elements: ArraySeq[Element], ids: collection.Set[String]): ArraySeq[Element] =
    elements.filter(element => ids.contains(element.id))

  def elementsInGroup(elements: ArraySeq[Element], groupId: String): ArraySeq[Element] =
    elements.filter(_.groupIds.contains(groupId))

  /** The elements that are completely in the box. */
  def inBox(elements: ArraySeq[Element], box: Element): ArraySeq[Element] =
    val outer = ElementBounds.coords(box)
    elements.filter: element =>
      val inner = ElementBounds.of(element)
      outer.minX <= inner.minX && outer.minY <= inner.minY && outer.maxX >= inner.maxX && outer.maxY >= inner.maxY

  /** Selects these elements, and everything in the outermost groups that they are in. */
  def ofElements(ids: mutable.Set[String], visible: ArraySeq[Element], previous: Selection): Selection =
    def keep(next: mutable.Set[String]) = if previous.elementIds == next then previous.elementIds else next
    val groupIds = mutable.LinkedHashMap.empty[String, Boolean]
    val selected = elements(visible, ids)
    if selected.isEmpty then Selection(keep(ids), groupIds)
    else
      for
        element <- selected
        groupId <- element.groupIds.lastOption
      do groupIds(groupId) = true
      val inGroups = mutable.Set.empty[String]
      val members = mutable.LinkedHashMap.empty[String, mutable.ArrayBuffer[String]]
      for
        element <- visible
        groupId <- element.groupIds.find(groupIds.contains)
      do
        inGroups += element.id
        members.getOrElseUpdate(groupId, mutable.ArrayBuffer.empty) += element.id
      // One element is not a group.
      for (groupId, ids) <- members if ids.length < 2 do groupIds(groupId) = false
      Selection(keep(ids | inGroups), groupIds)
