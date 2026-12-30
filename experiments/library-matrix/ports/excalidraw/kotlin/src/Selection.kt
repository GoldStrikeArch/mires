// element/selection.ts and element/groups.ts: which elements and groups are selected.

package excalidraw

/** A group is `false` when only one element of it is left. */
class Selection(val elementIds: Set<String> = emptySet(), private val groupIds: Map<String, Boolean> = emptyMap()) {
    val selectedGroups get() = groupIds.filterValues { it }.keys.toList()

    fun hasGroup(groupId: String) = groupIds[groupId] == true

    /** `selectGroup`: selects a whole group and nothing else as a group. */
    fun withGroup(groupId: String, visible: List<Element>): Selection {
        val members = elementsInGroup(visible, groupId)
        if (members.size < 2) return Selection(elementIds)
        return Selection(elementIds + members.map { it.id }, mapOf(groupId to true))
    }
}

/** The selected ones of [elements], in their order. */
fun selectedElements(elements: List<Element>, ids: Set<String>) = elements.filter { it.id in ids }

fun elementsInGroup(elements: List<Element>, groupId: String) = elements.filter { groupId in it.groupIds }

/** The elements that are completely in the box. */
fun elementsInBox(elements: List<Element>, box: Element): List<Element> {
    val outer = coordsOf(box)
    return elements.filter {
        val inner = boundsOf(it)
        outer.minX <= inner.minX && outer.minY <= inner.minY && outer.maxX >= inner.maxX && outer.maxY >= inner.maxY
    }
}

/** Selects these elements, and everything in the outermost groups that they are in. */
fun selectElements(ids: Set<String>, visible: List<Element>, previous: Selection): Selection {
    fun keep(next: Set<String>) = if (previous.elementIds == next) previous.elementIds else next
    val selected = selectedElements(visible, ids)
    if (selected.isEmpty()) return Selection(keep(ids))
    val groupIds = mutableMapOf<String, Boolean>()
    for (element in selected) element.groupIds.lastOrNull()?.let { groupIds[it] = true }
    val inGroups = mutableSetOf<String>()
    val members = mutableMapOf<String, MutableList<String>>()
    for (element in visible) {
        val groupId = element.groupIds.find { it in groupIds } ?: continue
        inGroups += element.id
        members.getOrPut(groupId) { mutableListOf() } += element.id
    }
    // One element is not a group.
    for ((groupId, elementIds) in members) if (elementIds.size < 2) groupIds[groupId] = false
    return Selection(keep(ids + inGroups), groupIds)
}
