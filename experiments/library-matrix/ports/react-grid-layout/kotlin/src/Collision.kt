// core/collision, core/geometry and core/layout.
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.log2
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow

internal fun collides(a: LayoutItem, b: LayoutItem): Boolean = a.i != b.i &&
    !(a.x + a.w <= b.x) && !(a.x >= b.x + b.w) && !(a.y + a.h <= b.y) && !(a.y >= b.y + b.h)

/** The direction in which a layout is compacted, and the one across it. Sorts items along it. */
internal sealed class Axis : Comparator<LayoutItem> {
    abstract fun pos(item: LayoutItem): Double
    abstract fun setPos(item: LayoutItem, value: Double)
    abstract fun size(item: LayoutItem): Double
    abstract fun cross(item: LayoutItem): Double
    abstract fun crossSize(item: LayoutItem): Double
    fun end(item: LayoutItem): Double = pos(item) + size(item)

    override fun compare(a: LayoutItem, b: LayoutItem): Int {
        val order = pos(a).compareTo(pos(b))
        return if (order != 0) order else cross(a).compareTo(cross(b))
    }

    object Vertical : Axis() {
        override fun pos(item: LayoutItem) = item.y
        override fun setPos(item: LayoutItem, value: Double) { item.y = value }
        override fun size(item: LayoutItem) = item.h
        override fun cross(item: LayoutItem) = item.x
        override fun crossSize(item: LayoutItem) = item.w
    }

    object Horizontal : Axis() {
        override fun pos(item: LayoutItem) = item.x
        override fun setPos(item: LayoutItem, value: Double) { item.x = value }
        override fun size(item: LayoutItem) = item.w
        override fun cross(item: LayoutItem) = item.y
        override fun crossSize(item: LayoutItem) = item.h
    }
}

internal fun bottom(layout: Layout): Double {
    var max = 0.0
    for (item in layout) if (item.y + item.h > max) max = item.y + item.h
    return max
}

internal fun statics(layout: Layout): Layout = layout.filter { it.isStatic }
internal fun clone(layout: Layout): Layout = layout.map { it.copy() }
internal fun Layout.byId(id: String): LayoutItem? = find { it.i == id }
internal fun allCollisions(layout: Layout, item: LayoutItem): Layout = layout.filter { collides(it, item) }

/** The layout with a changed copy of an item, and that copy. */
internal fun withLayoutItem(layout: Layout, id: String, change: (LayoutItem) -> LayoutItem): Pair<Layout, LayoutItem>? {
    val item = change(layout.byId(id) ?: return null)
    return layout.map { if (it.i == item.i) item else it } to item
}

internal fun Layout.indexOfSame(item: LayoutItem): Int = indexOfFirst { it === item }

/**
 * Replaces geometry that is not a number, and `y: Infinity` by the rows below the layout. Returns
 * the layout itself when there is nothing to replace.
 */
internal fun normalize(layout: Layout, appendAtBottom: Boolean = true): Layout {
    var output: MutableList<LayoutItem>? = null
    fun edited() = output ?: layout.toMutableList().also { output = it }
    fun finite(value: Double, fallback: Double) = if (value.isFinite()) value else fallback
    var bottom = 0.0
    var append = false
    layout.forEachIndexed { index, item ->
        val x = finite(item.x, 0.0)
        val y = if (item.y.isFinite() || item.y == Double.POSITIVE_INFINITY) item.y else 0.0
        val w = finite(item.w, 1.0)
        val h = finite(item.h, 1.0)
        if (y == Double.POSITIVE_INFINITY) append = true else bottom = max(bottom, y + h)
        if (!(x == item.x && y == item.y && w == item.w && h == item.h)) edited()[index] = item.copy(x, y, w, h)
    }
    if (append && appendAtBottom) {
        val copy = edited()
        for (index in copy.indices) {
            val item = copy[index]
            if (item.y == Double.POSITIVE_INFINITY) {
                copy[index] = item.copy(y = bottom)
                bottom += item.h
            }
        }
    }
    return output ?: layout
}

private fun normalizeInPlace(layout: Layout, appendAtBottom: Boolean) {
    val normalized = normalize(layout, appendAtBottom)
    if (normalized === layout) return
    layout.forEachIndexed { index, item ->
        val from = normalized[index]
        if (from !== item) {
            item.x = from.x
            item.y = from.y
            item.w = from.w
            item.h = from.h
        }
    }
}

internal fun isInteger(value: Double): Boolean = value.isFinite() && floor(value) == value

/** `y + steps`, rounded as if the rows had been added one at a time. */
internal fun advanceRows(from: Double, count: Double): Double {
    if (isInteger(from) || !count.isFinite()) return from + count
    var y = from
    var steps = count
    if (y < 0) {
        val advance = min(steps, ceil(-y))
        y += advance
        steps -= advance
    }
    while (steps > 0) {
        if (isInteger(y)) return y + steps
        val boundary = if (y < 1) 1.0 else 2.0.pow(floor(log2(y)) + 1)
        val withinRange = min(steps, ceil(boundary - y) - 1)
        if (withinRange > 0) {
            y += withinRange
            steps -= withinRange
        }
        if (steps > 0) {
            y += 1
            steps -= 1
        }
    }
    return y
}

/** The first index below `end` for which `isBefore` is false. */
internal inline fun partitionPoint(end: Int, isBefore: (Int) -> Boolean): Int {
    var low = 0
    var high = end
    while (low < high) {
        val mid = (low + high) ushr 1
        if (isBefore(mid)) low = mid + 1 else high = mid
    }
    return low
}

private class Blocker(val item: LayoutItem, val order: Int)

/** Moves a static item down until it is free of the items before it. */
private fun correctStatic(item: LayoutItem, colliders: Layout) {
    val blockers = ArrayList<Blocker>()
    colliders.forEachIndexed { order, other ->
        if (other.i != item.i && !(other.x + other.w <= item.x || other.x >= item.x + item.w)) {
            blockers.add(Blocker(other, order))
        }
    }
    blockers.sortWith { a, b -> a.item.y.compareTo(b.item.y) }
    val active = ArrayList<Blocker>()
    var next = 0
    while (true) {
        while (next < blockers.size && !(item.y + item.h <= blockers[next].item.y)) {
            val blocker = blockers[next++]
            active.add(partitionPoint(active.size) { active[it].order < blocker.order }, blocker)
        }
        while (active.isNotEmpty() && item.y >= active[0].item.y + active[0].item.h) active.removeAt(0)
        val first = active.firstOrNull()?.item ?: return
        item.y = advanceRows(item.y, max(1.0, ceil(first.y + first.h - item.y)))
    }
}

internal fun correctBounds(layout: Layout, cols: Double): Layout {
    normalizeInPlace(layout, appendAtBottom = false)
    val collidesWith = statics(layout).toMutableList()
    for (item in layout) {
        if (item.x + item.w > cols) item.x = cols - item.w
        if (item.x < 0) {
            item.x = 0.0
            item.w = cols
        }
        if (item.y == Double.POSITIVE_INFINITY) item.y = bottom(collidesWith.filter { it.y.isFinite() })
        if (item.isStatic) correctStatic(item, collidesWith) else collidesWith.add(item)
    }
    return layout
}
