// element/zindex.ts: moves the selected elements through the z-order.

package excalidraw

import kotlin.math.max

/** [LEFT] is towards the back. */
enum class Direction { LEFT, RIGHT }

fun moveByOne(all: List<Element>, ids: Set<String>, direction: Direction): List<Element> {
    val positions = positionsToMove(all, selectedElements(all, ids))
    val targets = toMap(positions.map(all::get))
    val runs = contiguousRuns(positions)
    val ordered = if (direction == Direction.RIGHT) runs.reversed() else runs
    val moved = ordered.fold(all) { elements, run -> moveRun(elements, run, direction) }
    syncMovedIndices(moved, targets)
    return moved
}

fun moveToEnd(elements: List<Element>, ids: Set<String>, direction: Direction): List<Element> {
    val selected = toMap(selectedElements(elements, ids))
    val positions = positionsToMove(elements, elements.filter { it.id in selected })
    val targets = toMap(positions.map(elements::get))
    val range = when (direction) {
        Direction.LEFT -> 0..(positions.lastOrNull() ?: -1)
        Direction.RIGHT -> (positions.firstOrNull() ?: 0)..elements.lastIndex
    }
    val displaced = range.filterNot { it in positions }.map(elements::get)
    val before = elements.take(range.first)
    val after = elements.drop(range.last + 1)
    val moved = when (direction) {
        Direction.LEFT -> before + targets.values + displaced + after
        Direction.RIGHT -> before + displaced + targets.values + after
    }
    syncMovedIndices(moved, targets)
    return moved
}

private fun moveRun(elements: List<Element>, run: IntRange, direction: Direction): List<Element> {
    val boundary = if (direction == Direction.LEFT) run.first else run.last
    val target = targetPosition(elements, boundary, direction)
    if (target == null || target == boundary) return elements
    val moving = elements.slice(run)
    return when (direction) {
        Direction.LEFT ->
            elements.take(target) + moving + elements.slice(target..<run.first) + elements.drop(run.last + 1)
        Direction.RIGHT ->
            elements.take(run.first) + elements.slice(run.last + 1..target) + moving + elements.drop(target + 1)
    }
}

/** The positions of the elements to move, and of deleted elements between two of them. */
private fun positionsToMove(elements: List<Element>, toMove: List<Element>): List<Int> = buildList {
    val ids = toMap(toMove)
    val deleted = mutableListOf<Int>()
    var deletedFrom = -1
    elements.forEachIndexed { position, element ->
        if (element.id in ids) {
            addAll(deleted)
            add(position)
            deleted.clear()
            deletedFrom = position + 1
        } else if (element.isDeleted && deletedFrom == position) {
            deleted += position
            deletedFrom = position + 1
        } else {
            deleted.clear()
        }
    }
}

private fun contiguousRuns(positions: List<Int>): List<IntRange> {
    val runs = mutableListOf<IntRange>()
    for (position in positions) {
        val run = runs.lastOrNull()
        if (run?.last == position - 1) runs[runs.lastIndex] = run.first..position else runs += position..position
    }
    return runs
}

/** The position that a run moves to: past the next visible element, or past its whole group. */
private fun targetPosition(elements: List<Element>, boundary: Int, direction: Direction): Int? {
    val candidates = when (direction) {
        Direction.LEFT -> max(0, boundary - 1) downTo 0
        Direction.RIGHT -> boundary + 1..elements.lastIndex
    }
    val candidate = candidates.firstOrNull { !elements[it].isDeleted } ?: return null
    val groupId = elements[candidate].groupIds.lastOrNull() ?: return candidate
    val siblings = elementsInGroup(elements, groupId)
    val sibling = if (direction == Direction.LEFT) siblings.first() else siblings.last()
    return elements.indexOfFirst { it === sibling }
}
