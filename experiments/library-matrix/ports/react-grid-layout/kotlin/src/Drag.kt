// core/interaction: moving an item and pushing the ones it hits.
import kotlin.math.max

private enum class Outcome { Moved, Overlapped, Rejected }

/** Moves items of a working layout. Writes go to private copies, made on the first write. */
private class DragResolver(private val type: CompactType, private val slots: MutableList<LayoutItem>) {
    /** The item each copy was made from. */
    val originals = HashMap<LayoutItem, LayoutItem>()
    private val copies = HashMap<LayoutItem, LayoutItem>()
    private var builtIndex: CollisionIndex? = null

    private fun latest(item: LayoutItem): LayoutItem = copies[item] ?: item

    private fun writable(item: LayoutItem): LayoutItem {
        if (item in originals) return item
        copies[item]?.let { return it }
        val copy = item.copy()
        copies[item] = copy
        originals[copy] = item
        val index = builtIndex
        if (index != null) {
            index.replace(item, copy, slots)
        } else {
            for (n in slots.indices) if (slots[n] === item) slots[n] = copy
        }
        return copy
    }

    private fun index(): CollisionIndex = builtIndex ?: CollisionIndex(slots, type).also { builtIndex = it }

    fun move(
        target: LayoutItem, x: Double?, y: Double?, isUserAction: Boolean, preventCollision: Boolean,
        allowOverlap: Boolean = false,
    ): Outcome {
        val current = latest(target)
        if (current.isFixed || current.y == y && current.x == x) return Outcome.Moved
        val item = writable(current)
        val oldX = item.x
        val oldY = item.y
        if (x != null) item.x = x
        if (y != null) item.y = y
        item.moved = true
        val isBuilt = builtIndex != null
        val index = index()
        if (isBuilt) index.update(item)

        val collisions = index.collisions(item)
        val movesBack = when (type) {
            CompactType.Vertical -> y != null && oldY >= y
            CompactType.Horizontal -> x != null && oldX >= x
            CompactType.Free -> false
        }
        if (movesBack) collisions.reverse()
        if (collisions.isNotEmpty() && allowOverlap) return Outcome.Overlapped
        if (collisions.isNotEmpty() && preventCollision) {
            item.x = oldX
            item.y = oldY
            item.moved = false
            index.update(item)
            return Outcome.Rejected
        }
        for (hit in collisions) {
            val collision = latest(hit)
            if (collision.moved) continue
            if (collision.isStatic) pushAway(collision, item, isUserAction) else pushAway(item, collision, isUserAction)
        }
        return Outcome.Moved
    }

    private fun pushAway(collidesWith: LayoutItem, item: LayoutItem, isUserAction: Boolean) {
        val isHorizontal = type == CompactType.Horizontal
        val isVertical = type == CompactType.Vertical
        val preventCollision = collidesWith.isStatic
        if (isUserAction) {
            // Is there room on the other side?
            val probe = LayoutItem(
                "-1",
                if (isHorizontal) max(collidesWith.x - item.w, 0.0) else item.x,
                if (isVertical) max(collidesWith.y - item.h, 0.0) else item.y,
                item.w,
                item.h,
            )
            val first = index().first(probe)
            if (first == null) {
                move(item, probe.x.takeIf { isHorizontal }, probe.y.takeIf { isVertical }, false, preventCollision)
                return
            }
            if (type == CompactType.Free && first.y + first.h > collidesWith.y) {
                val above = writable(collidesWith)
                val below = writable(item)
                above.y = below.y
                below.y = below.y + above.h
                return
            }
            if (isHorizontal && collidesWith.x + collidesWith.w > first.x) {
                move(collidesWith, item.x, null, false, preventCollision)
                return
            }
        }
        if (isHorizontal) move(item, item.x + 1, null, false, preventCollision)
        if (isVertical) move(item, null, item.y + 1, false, preventCollision)
    }
}

// `equals` compares doubles as JavaScript's Object.is does.
private fun isShallowEqual(a: LayoutItem, b: LayoutItem): Boolean = a.i == b.i &&
    a.x.equals(b.x) && a.y.equals(b.y) && a.w.equals(b.w) && a.h.equals(b.h) && a.limits === b.limits &&
    a.moved == b.moved && a.isStatic == b.isStatic && a.isDraggable == b.isDraggable && a.isResizable == b.isResizable &&
    a.resizeHandles === b.resizeHandles && a.constraints === b.constraints && a.isBounded == b.isBounded

/** How a user's moves treat other items. */
internal class MoveRules(val type: CompactType, val preventCollision: Boolean, val allowOverlap: Boolean)

/**
 * Moves an item as the user does. Shares unchanged items with `layout`, which stays as it is, and
 * returns `layout` itself when nothing changed.
 */
internal fun moveWithoutMutation(layout: Layout, item: LayoutItem, x: Double, y: Double, rules: MoveRules): Layout {
    val entry = if (layout.indexOfSame(item) >= 0) item else layout.byId(item.i) ?: item
    if (entry.isFixed || entry.y == y && entry.x == x) return layout.toList()
    val working = layout.toMutableList()
    val resolver = DragResolver(rules.type, working)
    val outcome = resolver.move(entry, x, y, true, rules.preventCollision, rules.allowOverlap)
    val result = when (outcome) {
        Outcome.Rejected -> working
        Outcome.Overlapped -> clone(working).toMutableList()
        Outcome.Moved -> working.toMutableList()
    }
    var isUnchanged = outcome == Outcome.Rejected
    for (n in result.indices) {
        val original = resolver.originals[result[n]] ?: continue
        if (isShallowEqual(result[n], original)) result[n] = original else isUnchanged = false
    }
    return if (isUnchanged) layout else result
}

internal class ResolvedDrag(val newLayout: Layout, val compacted: Layout, val moved: LayoutItem)

internal external class WeakSet<T : Any> {
    fun add(value: T)
    fun has(value: T): Boolean
}

/** A horizontal drag resolves every step against the layout it started from, without the item. */
internal class HorizontalDragBase private constructor(
    private val oldLayout: Layout,
    private val oldItem: LayoutItem,
    private val slot: Int,
    private val cols: Double,
    private val compactor: Compactor,
) {
    private val restCompacted = compactor.compact(clone(oldLayout.filterIndexed { n, _ -> n != slot }), cols)
    private val owned = WeakSet<Layout>().apply { add(oldLayout) }

    fun covers(layout: Layout, item: LayoutItem, compactor: Compactor, cols: Double): Boolean =
        oldItem.i == item.i && this.cols == cols && owned.has(layout) && this.compactor.isSame(compactor)

    fun resolve(x: Double, y: Double, compactor: Compactor, cols: Double): ResolvedDrag {
        if (x == oldItem.x && y == oldItem.y) return ResolvedDrag(oldLayout, oldLayout, oldLayout[slot])
        val placed = oldItem.copy(x = max(cols, x) + 100, y = y)
        val working = restCompacted.subList(0, slot) + placed + restCompacted.subList(slot, restCompacted.size)
        val rules = MoveRules(compactor.type, preventCollision = false, allowOverlap = false)
        val newLayout = moveWithoutMutation(working, placed, x, y, rules)
        val compacted = compactor.compact(clone(newLayout), cols)
        owned.add(compacted)
        return ResolvedDrag(newLayout, compacted, newLayout[slot])
    }

    companion object {
        fun of(layout: Layout, item: LayoutItem, compactor: Compactor, cols: Double): HorizontalDragBase? {
            val isPlain = compactor.type == CompactType.Horizontal && !compactor.allowOverlap && !compactor.preventCollision
            if (!isPlain || item.isFixed) return null
            val slot = layout.indexOfSame(item)
            return if (slot < 0) null else HorizontalDragBase(layout, item.copy(), slot, cols, compactor)
        }
    }
}
