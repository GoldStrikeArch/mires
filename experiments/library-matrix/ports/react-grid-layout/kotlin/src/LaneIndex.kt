// core/compaction/cellIndex: the items of each column (or row), sorted by position.
import kotlin.math.abs
import kotlin.math.max

private const val MAX_COLUMNS = 48.0
private const val MIN_INDEXED_ITEMS = 32
private const val MAX_LANES_PER_ITEM = 32
private const val MAX_SAFE_INTEGER = 9007199254740991.0

private fun isSafeInteger(value: Double): Boolean = isInteger(value) && abs(value) <= MAX_SAFE_INTEGER

/** Items by position in the lanes they cross. Items are numbered by their place in `items`. */
internal class LaneIndex(private val items: Layout, private val axis: Axis, capacity: Int) {
    private val lanes = HashMap<Int, MutableList<Int>>()

    /** The longest item added: how far before a query an overlap can start. */
    private var longest = 0.0
    private var stamp = 0
    private val stamps = IntArray(capacity)

    private inline fun forEachUnit(item: LayoutItem, visit: (Int) -> Unit) {
        val first = axis.cross(item).toInt()
        for (unit in first until first + axis.crossSize(item).toInt()) visit(unit)
    }

    private inline fun forEachLane(item: LayoutItem, visit: (MutableList<Int>) -> Unit) =
        forEachUnit(item) { unit -> lanes[unit]?.let(visit) }

    /** The first slot of the lane whose item starts at or after `from`. */
    private fun lowerBound(lane: List<Int>, from: Double): Int =
        partitionPoint(lane.size) { axis.pos(items[lane[it]]) < from }

    fun add(index: Int) {
        val item = items[index]
        longest = max(longest, axis.size(item))
        forEachUnit(item) { unit ->
            val lane = lanes.getOrPut(unit) { ArrayList() }
            lane.add(lowerBound(lane, axis.pos(item) + 1), index)
        }
    }

    fun remove(index: Int) {
        val item = items[index]
        forEachLane(item) { lane ->
            var k = lowerBound(lane, axis.pos(item))
            while (k < lane.size && lane[k] != index) k++
            if (k < lane.size) lane.removeAt(k)
        }
    }

    private inline fun forEachOverlap(query: LayoutItem, visit: (Int) -> Unit) {
        val from = axis.pos(query)
        val to = axis.end(query)
        forEachLane(query) { lane ->
            for (k in lowerBound(lane, from - longest + 1) until lane.size) {
                val index = lane[k]
                val item = items[index]
                if (axis.pos(item) >= to) break
                if (axis.end(item) > from) visit(index)
            }
        }
    }

    /** The colliding item with the lowest index. */
    fun firstCollision(query: LayoutItem): LayoutItem? {
        var first = -1
        forEachOverlap(query) { index -> if (first < 0 || index < first) first = index }
        return items.getOrNull(first)
    }

    /** The indices after `after` of the items that collide with `query`, in order. */
    fun collisionsAfter(query: LayoutItem, after: Int): List<Int> {
        stamp++
        val found = ArrayList<Int>()
        forEachOverlap(query) { index ->
            if (index > after && stamps[index] != stamp) {
                stamps[index] = stamp
                found.add(index)
            }
        }
        found.sort()
        return found
    }

    /**
     * Where `query`, which collides with nothing, stops on its way to 0: the first position that
     * collides, so that the caller resolves it and pushes later items.
     */
    fun stopPosition(query: LayoutItem): Double {
        var best = 0.0
        forEachLane(query) { lane ->
            for (k in lowerBound(lane, axis.pos(query)) - 1 downTo 0) {
                val item = items[lane[k]]
                if (axis.pos(item) + longest <= best) break
                best = max(best, axis.end(item))
            }
        }
        return if (best > 0) best - 1 else 0.0
    }

    companion object {
        /** Whether an index covers this layout: whole, unique and not too wide. */
        fun covers(layout: Layout, cols: Double): Boolean {
            if (layout.size < MIN_INDEXED_ITEMS || !isInteger(cols) || cols < 1 || cols > MAX_COLUMNS) return false
            val ids = HashSet<String>()
            var maxBottom = 0.0
            var totalH = 0.0
            for (item in layout) {
                if (!ids.add(item.i)) return false
                if (!isInteger(item.x) || !isInteger(item.y) || !isInteger(item.w) || !isInteger(item.h)) return false
                if (item.x < 0 || item.y < 0 || item.w < 1 || item.h < 1) return false
                if (item.w > cols || item.x + item.w > MAX_COLUMNS) return false
                val itemBottom = item.y + item.h
                if (!isSafeInteger(itemBottom)) return false
                maxBottom = max(maxBottom, itemBottom)
                totalH += item.h
                if (!isSafeInteger(maxBottom + 2 * totalH)) return false
            }
            return true
        }

        fun isWorthwhile(layout: Layout, axis: Axis): Boolean {
            var lanes = 0.0
            var movable = 0
            for (item in layout) {
                if (!item.isStatic) movable++
                lanes += axis.crossSize(item)
            }
            return lanes <= MAX_LANES_PER_ITEM * movable
        }
    }
}
