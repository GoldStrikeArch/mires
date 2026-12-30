// core/interaction/DragCollisionIndex.
import kotlin.math.max
import kotlin.math.min

/** An item's place in the index; `order` is the one in the layout. */
internal class IndexEntry(var item: LayoutItem, val order: Int) {
    var index = order
    var maxEnd = 0.0
}

/**
 * The items sorted along the compaction axis, with the largest end up to each of them, so that a
 * search can start behind the items that end too early.
 */
internal class CollisionIndex(layout: Layout, type: CompactType) {
    private val axis: Axis = if (type == CompactType.Horizontal) Axis.Horizontal else Axis.Vertical
    private val isSorted = type != CompactType.Free
    private val entries = ArrayList<IndexEntry>(layout.size)
    private val byItem = HashMap<LayoutItem, MutableList<IndexEntry>>()
    private var isSearchable = isSorted

    init {
        layout.forEachIndexed { order, item ->
            val entry = IndexEntry(item, order)
            entries.add(entry)
            byItem.getOrPut(item) { ArrayList() }.add(entry)
            checkCoordinates(item)
        }
        if (isSorted) sortAlongAxis()
        refresh(0, entries.size)
    }

    private fun sortAlongAxis() = entries.sortWith { a, b -> axis.compare(a.item, b.item) }

    /** A coordinate that is not finite breaks the order binary search needs. */
    private fun checkCoordinates(item: LayoutItem) {
        if (!item.x.isFinite() || !item.y.isFinite()) isSearchable = false
    }

    /** Recomputes from `start`; past `shifted`, stops once the maxima agree. */
    private fun refresh(start: Int, shifted: Int) {
        var maxEnd = if (start > 0) entries[start - 1].maxEnd else Double.NEGATIVE_INFINITY
        for (i in start until entries.size) {
            val entry = entries[i]
            val end = axis.end(entry.item)
            if (!(end <= maxEnd)) maxEnd = if (end.isNaN()) Double.POSITIVE_INFINITY else end
            if (i > shifted && entry.maxEnd == maxEnd) return
            entry.maxEnd = maxEnd
            entry.index = i
        }
    }

    fun replace(item: LayoutItem, copy: LayoutItem, slots: MutableList<LayoutItem>) {
        val occurrences = byItem.remove(item) ?: return
        for (entry in occurrences) {
            entry.item = copy
            slots[entry.order] = copy
        }
        byItem[copy] = occurrences
    }

    fun update(item: LayoutItem) {
        checkCoordinates(item)
        val occurrences = byItem[item]
        if (occurrences == null || !isSorted) return
        if (!isSearchable) {
            entries.sortWith { a, b -> a.order - b.order }
            sortAlongAxis()
            refresh(0, entries.size)
            return
        }
        var start = entries.size
        var end = 0
        for (entry in occurrences.asReversed()) {
            start = min(start, entry.index)
            end = max(end, entry.index)
            entries.removeAt(entry.index)
        }
        for (entry in occurrences) {
            val slot = partitionPoint(entries.size) {
                val other = entries[it]
                val order = axis.compare(other.item, item)
                (if (order != 0) order else other.order - entry.order) < 0
            }
            entries.add(slot, entry)
            start = min(start, slot)
            end = max(end, slot)
        }
        refresh(start, end + occurrences.size)
    }

    private inline fun scan(item: LayoutItem, visit: (IndexEntry) -> Unit) {
        val start = axis.pos(item)
        val end = axis.end(item)
        val first = if (isSearchable && start.isFinite() && !end.isNaN()) {
            partitionPoint(entries.size) { entries[it].maxEnd <= start }
        } else {
            0
        }
        for (i in first until entries.size) {
            val entry = entries[i]
            if (isSearchable && axis.pos(entry.item) >= end) break
            if (collides(entry.item, item)) visit(entry)
        }
    }

    /** A snapshot in sorted order; later moves only repair the index. */
    fun collisions(item: LayoutItem): MutableList<LayoutItem> {
        val found = ArrayList<LayoutItem>()
        scan(item) { found.add(it.item) }
        return found
    }

    /** The first collision in the order of the layout. */
    fun first(item: LayoutItem): LayoutItem? {
        var first: IndexEntry? = null
        scan(item) { entry ->
            val lowest = first
            if (lowest == null || entry.order < lowest.order) first = entry
        }
        return first?.item
    }
}
