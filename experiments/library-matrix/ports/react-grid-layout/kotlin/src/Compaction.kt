// core/compaction/classic and core/compactors.
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/** One pass over a layout, sorted along the axis; the items are placed one after another. */
private class CompactionPass(
    fixed: Layout, private val sorted: Layout, private val axis: Axis, private val cols: Double,
) {
    /** The items placed so far, after the static ones in the order of the layout. */
    private val compareWith = fixed.toMutableList()
    private val hasStatics = compareWith.isNotEmpty()
    private val firstIndices = HashMap<String, Int>()
    private val isIndexed = LaneIndex.covers(sorted, cols) && LaneIndex.isWorthwhile(sorted, axis)
    private val placed = if (isIndexed) LaneIndex(compareWith, axis, sorted.size) else null
    private val pending = if (isIndexed && hasStatics) LaneIndex(sorted, axis, sorted.size) else null

    init {
        sorted.forEachIndexed { index, item -> firstIndices.getOrPut(item.i) { index } }
        if (placed != null) for (index in compareWith.indices) placed.add(index)
        if (pending != null) sorted.forEachIndexed { index, item -> if (!item.isStatic) pending.add(index) }
    }

    private fun indexOf(item: LayoutItem): Int = firstIndices[item.i] ?: -1

    fun place(item: LayoutItem, maxY: Double) {
        compactItem(item, maxY)
        compareWith.add(item)
        placed?.add(compareWith.lastIndex)
    }

    private fun compactItem(item: LayoutItem, maxY: Double) {
        item.x = max(item.x, 0.0)
        item.y = max(item.y, 0.0)
        if (axis === Axis.Vertical) item.y = min(maxY, item.y)
        moveTowardOrigin(item, axis)
        while (true) {
            val hit = blockerOf(item) ?: break
            resolveCollision(item, axis.end(hit), indexOf(item))
            if (axis === Axis.Horizontal) wrapOverflow(item)
        }
        axis.setPos(item, max(axis.pos(item), 0.0))
    }

    private fun blockerOf(item: LayoutItem): LayoutItem? =
        if (placed != null) placed.firstCollision(item) else compareWith.find { collides(it, item) }

    /**
     * Puts `item` at `moveTo` after pushing the later items it would hit out of the way. Those are
     * items of the input layout, which are compacted after this one.
     */
    private fun resolveCollision(item: LayoutItem, moveTo: Double, itemIndex: Int) {
        val tracked = pending?.takeIf { sorted.getOrNull(itemIndex) === item }
        tracked?.remove(itemIndex)
        axis.setPos(item, axis.pos(item) + 1)
        fun visit(other: LayoutItem) {
            if (!other.isStatic && collides(item, other)) {
                resolveCollision(other, moveTo + axis.size(item), indexOf(other))
            }
        }
        if (pending != null) {
            for (index in pending.collisionsAfter(item, itemIndex)) visit(sorted[index])
        } else {
            for (k in itemIndex + 1 until sorted.size) {
                val other = sorted[k]
                if (!other.isStatic && !hasStatics && other.y > item.y + item.h) break
                visit(other)
            }
        }
        axis.setPos(item, moveTo)
        tracked?.add(itemIndex)
    }

    /** Moves the item one unit at a time towards 0 until it collides. */
    private fun moveTowardOrigin(item: LayoutItem, along: Axis) {
        val start = along.pos(item)
        if (!(start > 0) || blockerOf(item) != null) return
        if (placed != null) {
            along.setPos(item, placed.stopPosition(item))
            return
        }
        var steps = ceil(start)
        for (other in compareWith) steps = reachSteps(item, other, along, start, steps)
        along.setPos(item, start - steps)
    }

    private fun reachSteps(item: LayoutItem, other: LayoutItem, along: Axis, start: Double, steps: Double): Double {
        if (other.i == item.i) return steps
        if (along.cross(item) + along.crossSize(item) <= along.cross(other)) return steps
        if (along.cross(item) >= along.cross(other) + along.crossSize(other)) return steps
        val distance = max(1.0, floor(start - along.end(other)) + 1)
        if (distance >= steps) return steps
        val position = start - distance
        val misses = position + along.size(item) <= along.pos(other) || position >= along.end(other)
        return if (misses) steps else distance
    }

    /** Wraps an item that no longer fits its row to a later one. */
    private fun wrapOverflow(item: LayoutItem) {
        if (!(item.x + item.w > cols)) return
        item.x = cols - item.w
        val previous = item.y
        item.y += 1
        var blocker = blockerOf(item)
        if (blocker != null) {
            val rawStop = pushRow(item)
            val stop = if (rawStop + 1 > rawStop) rawStop else Double.POSITIVE_INFINITY
            while (item.y < stop && blocker != null && blocker.x + blocker.w + item.w > cols) {
                val next = min(stop, rowPast(item.y, blocker))
                if (!(next > item.y)) break
                item.y = next
                blocker = blockerOf(item)
            }
        }
        if (item.y == previous && blocker != null) {
            val past = rowPast(item.y, blocker)
            if (past > item.y) item.y = past
        }
        moveTowardOrigin(item, Axis.Horizontal)
    }

    /** The last row the item can go to before it pushes a later one. */
    private fun pushRow(item: LayoutItem): Double {
        val left = item.x + 1
        val right = left + item.w
        var stop = Double.POSITIVE_INFINITY
        var barrier = Double.NEGATIVE_INFINITY
        for (i in indexOf(item) + 1 until sorted.size) {
            val other = sorted[i]
            if (other.isStatic) continue
            val from = max(other.y, barrier) - item.h
            if (!hasStatics) barrier = max(barrier, other.y)
            if (other.i == item.i || other.x >= right || other.x + other.w <= left) continue
            if (other.y + other.h > max(from, item.y)) stop = min(stop, from)
        }
        if (stop == Double.POSITIVE_INFINITY) return stop
        if (!(stop > item.y)) return item.y
        return advanceRows(item.y, max(0.0, floor(stop - item.y) - 1))
    }

    private fun rowPast(y: Double, blocker: LayoutItem): Double {
        val end = blocker.y + blocker.h
        var steps = max(1.0, ceil(end - y))
        while (steps > 1 && steps - 1 < steps && advanceRows(y, steps - 1) >= end) steps -= 1
        val next = advanceRows(y, steps)
        return if (next > y) next else end
    }
}

private fun compactAlong(axis: Axis, input: Layout, cols: Double): Layout {
    val layout = normalize(input)
    val fixed = statics(layout)
    var maxY = if (axis === Axis.Vertical) bottom(fixed) else 0.0
    val sorted = layout.sortedWith(axis)
    val originalIndices = HashMap<LayoutItem, Int>()
    layout.forEachIndexed { index, item -> originalIndices.getOrPut(item) { index } }
    val pass = CompactionPass(fixed, sorted, axis, cols)
    val out = layout.toMutableList()
    for (original in sorted) {
        val item = original.copy()
        if (!item.isStatic) {
            pass.place(item, maxY)
            maxY = max(maxY, item.y + item.h)
        }
        originalIndices[original]?.let { out[it] = item }
        item.moved = false
    }
    return out
}

private val compactVertical = { layout: Layout, cols: Double -> compactAlong(Axis.Vertical, layout, cols) }
private val compactHorizontal = { layout: Layout, cols: Double -> compactAlong(Axis.Horizontal, layout, cols) }
private val keepPlaces = { layout: Layout, _: Double -> clone(normalize(layout)) }

internal fun compactorOf(
    type: CompactType, allowOverlap: Boolean = false, preventCollision: Boolean = false,
): Compactor {
    val compact = when {
        allowOverlap || type == CompactType.Free -> keepPlaces
        type == CompactType.Vertical -> compactVertical
        else -> compactHorizontal
    }
    return Compactor(type, allowOverlap, preventCollision, compact)
}

internal val DefaultCompactor = compactorOf(CompactType.Vertical)
