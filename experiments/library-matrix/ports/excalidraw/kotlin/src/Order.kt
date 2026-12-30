// element/fractionalIndex.ts: keeps the index of every element in line with the array order.

package excalidraw

/** Elements without a valid index, and the positions of the elements that bound them. */
private class Gap(val lower: Int, val positions: List<Int>, val upper: Int)

/** An index that bounds a gap, and where it is. */
private class Bound(val index: String?, val position: Int)

private class NewIndex(val element: Element, val index: String)

val byIndex = Comparator<Element> { a, b ->
    val x = a.index
    val y = b.index
    if (x != null && y != null && x != y) x.compareTo(y) else a.id.compareTo(b.id)
}

/** Gives a new index to every element whose index does not fit its position. */
fun syncInvalidIndices(elements: List<Element>) = assign(generateIndices(elements, invalidGaps(elements)))

/** Gives new indices to the moved elements only; to every wrong one if that is not enough. */
fun syncMovedIndices(elements: List<Element>, moved: ElementMap) {
    val indices = try {
        generateIndices(elements, movedGaps(elements, moved))
    } catch (_: InvalidKeyException) {
        null
    }
    if (indices != null && areValid(elements.map { indices[it.id]?.run { it.copy(index = index) } ?: it })) {
        assign(indices)
    } else {
        syncInvalidIndices(elements)
    }
}

private fun isValid(index: String?, predecessor: String?, successor: String?): Boolean =
    index != null && (predecessor == null || predecessor < index) && (successor == null || index < successor)

/** Is [candidate] a tighter lower bound, or a later upper bound? */
private fun isBeyond(candidate: String?, bound: String?) = candidate != null && (bound == null || candidate > bound)

private fun List<Element>.indexAt(position: Int): String? = getOrNull(position)?.index

private fun areValid(elements: List<Element>) =
    elements.indices.all { i -> isValid(elements[i].index, elements.indexAt(i - 1), elements.indexAt(i + 1)) }

private fun movedGaps(elements: List<Element>, moved: ElementMap): List<Gap> = buildList {
    fun isMoved(position: Int) = position < elements.size && elements[position].id in moved
    var position = 0
    while (position < elements.size) {
        if (isMoved(position)) {
            val start = position
            while (isMoved(position)) position++
            add(Gap(start - 1, (start..<position).toList(), position))
        } else {
            position++
        }
    }
}

// The bounds are searched from the last ones that were found.
private fun lowerBound(elements: List<Element>, last: Int, position: Int): Bound {
    val bound = elements.indexAt(last)
    val candidate = elements.indexAt(position - 1)
    return if (isBeyond(candidate, bound)) Bound(candidate, position - 1) else Bound(bound, last)
}

private fun upperBound(elements: List<Element>, last: Int, position: Int): Bound {
    val bound = elements.indexAt(last)
    if (bound != null && position < last) return Bound(bound, last)
    var next = last + 1
    while (next < elements.size) {
        val candidate = elements.indexAt(next)
        if (isBeyond(candidate, bound)) return Bound(candidate, next)
        next++
    }
    return Bound(null, next)
}

private fun invalidGaps(elements: List<Element>): List<Gap> = buildList {
    var lower = Bound(null, -1)
    var upper = Bound(null, 0)
    var position = 0
    fun fits(lower: Bound, upper: Bound) = isValid(elements[position].index, lower.index, upper.index)
    while (position < elements.size) {
        lower = lowerBound(elements, lower.position, position)
        upper = upperBound(elements, upper.position, position)
        if (fits(lower, upper)) {
            position++
            continue
        }
        val start = position++
        val first = lower.position
        while (position < elements.size) {
            val nextLower = lowerBound(elements, lower.position, position)
            val nextUpper = upperBound(elements, upper.position, position)
            if (fits(nextLower, nextUpper)) break
            lower = nextLower
            upper = nextUpper
            position++
        }
        add(Gap(first, (start..<position).toList(), upper.position))
    }
}

/** New indices for the elements in the gaps, by id and in the order of the gaps. */
private fun generateIndices(elements: List<Element>, gaps: List<Gap>): Map<String, NewIndex> = buildMap {
    for (gap in gaps) {
        val keys = keysBetween(elements.indexAt(gap.lower), elements.indexAt(gap.upper), gap.positions.size)
        for ((position, key) in gap.positions.zip(keys)) {
            val element = elements[position]
            put(element.id, NewIndex(element, key))
        }
    }
}

private fun assign(indices: Map<String, NewIndex>) =
    indices.values.forEach { it.element.mutate(Update(index = it.index)) }
