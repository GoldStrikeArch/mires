package prosemirror

import kotlin.math.abs
import kotlin.math.min

private val NodeType.definesContent get() = spec.defining || spec.definingForContent

/** Replaces a range the way a user expects from a paste, which may cover more than the given range. */
fun Transform.replaceRange(from: Int, to: Int, slice: Slice) {
    if (slice.size == 0) return deleteRange(from, to)
    val start = doc.resolve(from)
    val end = doc.resolve(to)
    if (fitsTrivially(start, end, slice)) {
        step(ReplaceStep(from, to, slice))
        return
    }
    val targetDepths = coveredDepths(start, end).toMutableList()
    if (targetDepths.lastOrNull() == 0) targetDepths.removeLast()
    // A negative depth stands for replacing from before that depth to `to`, not for the whole node.
    var preferredTarget = -(start.depth + 1)
    targetDepths.add(0, preferredTarget)
    // Prefer a covering depth that is not outside of a defining node, and add the negative depths that
    // `from` is at the start of.
    var pos = start.pos - 1
    for (d in start.depth downTo 1) {
        val spec = start.node(d).type.spec
        if (spec.defining || spec.definingAsContext || spec.isolating) break
        if (d in targetDepths) preferredTarget = d
        else if (start.before(d) == pos) targetDepths.add(1, -d)
        pos--
    }
    val preferredTargetIndex = targetDepths.indexOf(preferredTarget)

    val leftNodes = mutableListOf<Node?>()
    var content = slice.content
    for (i in 0..slice.openStart) {
        val node = content.firstChild
        leftNodes.add(node)
        if (node != null) content = node.content
    }
    // Cover the defining textblocks directly above, possibly past a textblock that is not defining.
    var preferredDepth = slice.openStart
    for (d in preferredDepth - 1 downTo 0) {
        val leftNode = leftNodes[d]!!
        val defines = leftNode.type.definesContent
        if (defines && !leftNode.sameMarkup(start.node(abs(preferredTarget) - 1))) preferredDepth = d
        else if (defines || !leftNode.type.isTextblock) break
    }

    // Try each depth of the slice at each target depth, starting with the preferred ones.
    for (j in slice.openStart downTo 0) {
        val openDepth = (j + preferredDepth + 1) % (slice.openStart + 1)
        val insert = leftNodes[openDepth] ?: continue
        for (i in targetDepths.indices) {
            val target = targetDepths[(i + preferredTargetIndex) % targetDepths.size]
            val depth = abs(target)
            val parent = start.node(depth - 1)
            val index = start.index(depth - 1)
            if (parent.canReplaceWith(index, index, insert.type, insert.marks)) {
                val closed = closeFragment(slice.content, 0, slice.openStart, openDepth, null)
                replace(
                    start.before(depth), if (target < 0) to else end.after(depth),
                    Slice(closed, openDepth, slice.openEnd),
                )
                return
            }
        }
    }

    val startSteps = steps.size
    var currentFrom = from
    var currentTo = to
    for (depth in targetDepths.asReversed()) {
        replace(currentFrom, currentTo, slice)
        if (steps.size > startSteps) break
        if (depth < 0) continue
        currentFrom = start.before(depth)
        currentTo = end.after(depth)
    }
}

private fun closeFragment(fragment: Fragment, depth: Int, oldOpen: Int, newOpen: Int, parent: Node?): Fragment {
    var result = fragment
    if (depth < oldOpen) {
        val first = result.firstChild!!
        result = result.replaceChild(0, first.copy(closeFragment(first.content, depth + 1, oldOpen, newOpen, first)))
    }
    if (depth > newOpen) {
        val match = parent!!.contentMatchAt(0)
        val start = match.fillBefore(result)!!.append(result)
        result = start.append(match.matchFragment(start)!!.fillBefore(Fragment.empty, true)!!)
    }
    return result
}

/** Replaces a range by a node, which goes next to its parent when `from` is at the edge of it. */
fun Transform.replaceRangeWith(from: Int, to: Int, node: Node) {
    var point: Int? = null
    if (!node.isInline && from == to && doc.resolve(from).parent.content.size > 0) {
        point = insertPoint(doc, from, node.type)
    }
    replaceRange(point ?: from, point ?: to, Slice(Fragment.from(node), 0, 0))
}

/** Deletes a range, and the nodes around it that it covers. */
fun Transform.deleteRange(rangeFrom: Int, rangeTo: Int) {
    var from = rangeFrom
    var to = rangeTo
    var start = doc.resolve(from)
    var end = doc.resolve(to)

    // From the start of one textblock to the start of another: move out of the start of both.
    if (start.parent.isTextblock && end.parent.isTextblock && start.start() != end.start() &&
        start.parentOffset == 0 && end.parentOffset == 0
    ) {
        val shared = start.sharedDepth(to)
        val isolated = (start.depth downTo shared + 1).any { start.node(it).type.spec.isolating } ||
            (end.depth downTo shared + 1).any { end.node(it).type.spec.isolating }
        if (!isolated) {
            var d = start.depth
            while (d > 0 && from == start.start(d)) from = start.before(d--)
            d = end.depth
            while (d > 0 && to == end.start(d)) to = end.before(d--)
            start = doc.resolve(from)
            end = doc.resolve(to)
        }
    }

    val covered = coveredDepths(start, end)
    for ((i, depth) in covered.withIndex()) {
        val last = i == covered.lastIndex
        if ((last && depth == 0) || start.node(depth).type.contentMatch.validEnd) {
            delete(start.start(depth), end.end(depth))
            return
        }
        if (depth > 0 &&
            (last || start.node(depth - 1).canReplace(start.index(depth - 1), end.indexAfter(depth - 1)))
        ) {
            delete(start.before(depth), end.after(depth))
            return
        }
    }
    for (d in 1..min(start.depth, end.depth)) {
        if (from - start.start(d) == start.depth - d && to > start.end(d) && end.end(d) - to != end.depth - d &&
            start.start(d - 1) == end.start(d - 1) &&
            start.node(d - 1).canReplace(start.index(d - 1), end.index(d - 1))
        ) {
            delete(start.before(d), to)
            return
        }
    }
    delete(from, to)
}

/** The depths at which the range covers the whole content of the nodes. */
private fun coveredDepths(from: ResolvedPos, to: ResolvedPos): List<Int> {
    val result = mutableListOf<Int>()
    for (d in min(from.depth, to.depth) downTo 0) {
        val start = from.start(d)
        if (start < from.pos - (from.depth - d) || to.end(d) > to.pos + (to.depth - d) ||
            from.node(d).type.spec.isolating || to.node(d).type.spec.isolating
        ) {
            break
        }
        if (start == to.start(d) ||
            (d == from.depth && d == to.depth && from.parent.inlineContent && to.parent.inlineContent &&
                d > 0 && to.start(d - 1) == start - 1)
        ) {
            result.add(d)
        }
    }
    return result
}
