// The Virtualizer of @tanstack/virtual-core for one vertical lane anchored at the start.
import kotlin.math.abs
import kotlin.math.floor

internal enum class Direction { IDLE, FORWARD, BACKWARD }

internal enum class Align(val label: String) { START("start"), CENTER("center"), END("end"), AUTO("auto") }

private enum class ScrollEventKind { SPURIOUS, READ_BACK, EXTERNAL }

private class Resize(val index: Int, val delta: Double, val lane: Int)

private class PendingWrite(var target: Double)

internal class MeasurementOptions(
    val count: Int,
    val paddingStart: Double,
    val scrollMargin: Double,
    val getItemKey: (Int) -> Int,
    val enabled: Boolean,
    val lanes: Int,
    val laneAssignmentMode: LaneAssignmentMode,
    val gap: Double,
)

private class MeasurementDeps(val options: MeasurementOptions, val version: Int)

private class RangeDeps(
    val measurements: Measurements,
    val outerSize: Double,
    val scrollOffset: Double,
    val lanes: Int,
    val listEnd: Double,
    val trailing: Double,
)

/** Without a range both indices are -1. */
private class NotifyDeps(val isScrolling: Boolean, val startIndex: Int, val endIndex: Int)

private class IndexDeps(
    val rangeExtractor: (Extent) -> IntArray,
    val overscan: Int,
    val count: Int,
    val startIndex: Int,
    val endIndex: Int,
    val lanes: Int,
)

private class ItemDeps(val indexes: IntArray, val measurements: Measurements, val hold: Double)

/**
 * `flat` holds start and size of every row, `items` its key or, once it was read, its [VirtualItem],
 * and `built` the indices of the rows with an item.
 */
internal class Measurements(val flat: DoubleArray, val items: Array<Any?>, val built: ArrayList<Int>) {
    val size: Int get() = items.size

    /** Reads the item of a row and builds it on the first read. */
    fun itemAt(index: Int): VirtualItem {
        val slot = items[index]
        if (slot is VirtualItem) return slot
        val start = flat[index * 2]
        val size = flat[index * 2 + 1]
        val item = VirtualItem(index, slot.unsafeCast<Int>(), start, size, start + size, 0)
        items[index] = item
        built.add(index)
        return item
    }

    fun keyAt(index: Int): Int {
        val slot = items[index]
        return if (slot is VirtualItem) slot.key else slot.unsafeCast<Int>()
    }
}

private fun noMeasurements() = Measurements(DoubleArray(0), arrayOfNulls(0), ArrayList())

internal class Virtualizer(config: Config) {
    var options = Options(config)
        private set
    private var ownInitialOffset = config.initialOffset != null
    private var detachedFrom: Node? = null
    private var lastSeenOffset: Double? = null
    var scrollElement: Node? = null
        private set
    var targetWindow: Window? = null
        private set
    private var unsubs = ArrayList<() -> Unit>()
    var isScrolling = false
        private set
    var scrollDirection = Direction.IDLE
        private set
    private var scrollRect: Rect? = null
    var scrollOffset: Double? = null
        private set
    private var measurementsCache = noMeasurements()
    private val itemSizeCache = HashMap<Int, Double>()
    private var itemSizeCacheVersion = 0
    private var builtMeasurementOptions: MeasurementOptions? = null
    private var builtItemSizeCacheVersion = -1
    private var pendingResizes = ArrayList<Resize>()
    private var pendingMin: Int? = null
    private var holdOffset = 0.0
    private var reportedOverscroll = false
    private var trailing = 0.0
    private var drawnListEnd = Double.POSITIVE_INFINITY
    private var pendingWrite: PendingWrite? = null
    var isTouching = false
        private set
    var range: Range? = null
        private set
    var shouldAdjustScrollPositionOnItemSizeChange: ((VirtualItem, Double, Virtualizer) -> Boolean)? = null

    private val notifyMemo = Memo<NotifyDeps, Unit>(
        { a, b -> a.isScrolling == b.isScrolling && a.startIndex == b.startIndex && a.endIndex == b.endIndex },
        Unit,
        NotifyDeps(false, -1, -1),
    )
    private val measurementOptionsMemo = Memo<MeasurementOptions, MeasurementOptions?>({ a, b ->
        a.count == b.count && a.paddingStart == b.paddingStart && a.scrollMargin == b.scrollMargin &&
            a.getItemKey === b.getItemKey && a.enabled == b.enabled && a.lanes == b.lanes &&
            a.laneAssignmentMode === b.laneAssignmentMode && a.gap == b.gap
    }, null)
    private val measurementsMemo = Memo<MeasurementDeps, Measurements>(
        { a, b -> a.options === b.options && a.version == b.version },
        measurementsCache,
    )
    private val rangeMemo = Memo<RangeDeps, Range?>({ a, b ->
        a.measurements === b.measurements && a.outerSize == b.outerSize && a.scrollOffset == b.scrollOffset &&
            a.lanes == b.lanes && a.listEnd == b.listEnd && a.trailing == b.trailing
    }, null)
    private val indexesMemo = Memo<IndexDeps, IntArray>({ a, b ->
        a.rangeExtractor === b.rangeExtractor && a.overscan == b.overscan && a.count == b.count &&
            a.startIndex == b.startIndex && a.endIndex == b.endIndex && a.lanes == b.lanes
    }, IntArray(0))
    private val itemsMemo = Memo<ItemDeps, Array<VirtualItem>>(
        { a, b -> a.indexes === b.indexes && a.measurements === b.measurements && a.hold == b.hold },
        emptyArray(),
    )

    fun setOptions(config: Config) {
        ownInitialOffset = config.initialOffset != null
        options = Options(config)
    }

    private fun notify(sync: Boolean) = options.onChange(this, sync)

    private fun notifyDeps(range: Range?) =
        if (range == null) NotifyDeps(isScrolling, -1, -1)
        else NotifyDeps(isScrolling, range.startIndex, range.endIndex)

    private fun maybeNotify() {
        calculateRange()
        val deps = notifyDeps(range)
        if (notifyMemo.changed(deps)) notify(deps.isScrolling)
    }

    private fun isIndexInRange(index: Int) = index >= 0 && index < options.count

    private fun getSize(): Double {
        if (!options.enabled) {
            scrollRect = null
            return 0.0
        }
        val rect = scrollRect ?: options.initialRect
        scrollRect = rect
        return rect.height
    }

    private fun getScrollOffset(): Double {
        if (!options.enabled) {
            scrollOffset = null
            return 0.0
        }
        val offset = scrollOffset ?: options.initialOffset
        scrollOffset = offset
        return offset
    }

    private fun getMeasurementOptions(): MeasurementOptions {
        val options = options
        val deps = MeasurementOptions(
            options.count, options.paddingStart, options.scrollMargin, options.getItemKey, options.enabled,
            options.lanes, options.laneAssignmentMode, options.gap,
        )
        if (measurementOptionsMemo.changed(deps)) {
            pendingMin = null
            measurementOptionsMemo.result = MeasurementOptions(
                deps.count, deps.paddingStart, deps.scrollMargin, deps.getItemKey, deps.enabled, deps.lanes,
                deps.laneAssignmentMode, deps.gap,
            )
        }
        return measurementOptionsMemo.result!!
    }

    private fun onlyPendingResizesSinceBuild() =
        itemSizeCacheVersion == builtItemSizeCacheVersion + pendingResizes.size

    private fun isBuiltWithCurrentOptions() = getMeasurementOptions() === builtMeasurementOptions

    private fun canShiftFromPendingResizes() =
        options.lanes == 1 && isBuiltWithCurrentOptions() && onlyPendingResizesSinceBuild()

    private fun getMeasurements(): Measurements {
        val deps = MeasurementDeps(getMeasurementOptions(), itemSizeCacheVersion)
        if (!measurementsMemo.changed(deps)) return measurementsMemo.result
        val options = deps.options
        val resizes = pendingResizes
        val shift = resizes.isNotEmpty() && canShiftFromPendingResizes() &&
            resizes.all { measurementsCache.keyAt(it.index) == options.getItemKey(it.index) }
        builtMeasurementOptions = options
        builtItemSizeCacheVersion = deps.version
        pendingResizes = ArrayList()
        if (options.enabled) {
            val min = pendingMin ?: 0
            pendingMin = null
            measurementsCache = if (shift) shiftMeasurements(resizes, options.count) else rebuildMeasurements(options, min)
        } else {
            measurementsCache = noMeasurements()
            itemSizeCache.clear()
        }
        measurementsMemo.result = measurementsCache
        return measurementsCache
    }

    private fun sizeOf(index: Int, key: Int): Double = itemSizeCache[key] ?: options.estimateSize(index)

    /** Only sizes changed: every later row moves by the resizes before it. */
    private fun shiftMeasurements(resizes: ArrayList<Resize>, count: Int): Measurements {
        val measurements = measurementsCache
        val flat = measurements.flat
        val built = measurements.built
        val rows = HashSet<Int>()
        for (resize in resizes) rows.add(resize.index)
        val indices = rows.toIntArray()
        indices.sort()
        val deltas = DoubleArray(indices.size) { k ->
            val index = indices[k]
            val size = sizeOf(index, measurements.keyAt(index))
            val delta = size - flat[index * 2 + 1]
            flat[index * 2 + 1] = size
            delta
        }
        var shift = 0.0
        for (k in indices.indices) {
            shift += deltas[k]
            if (shift == 0.0) continue
            val end = if (k + 1 < indices.size) indices[k + 1] + 1 else count
            for (i in indices[k] + 1 until end) flat[i * 2] += shift
        }
        val first = indices[0]
        var kept = 0
        for (b in 0 until built.size) {
            val index = built[b]
            if (index < first) built[kept++] = index else measurements.items[index] = measurements.keyAt(index)
        }
        built.subList(kept, built.size).clear()
        return Measurements(flat, measurements.items, built)
    }

    private fun rebuildMeasurements(measured: MeasurementOptions, min: Int): Measurements {
        val count = measured.count
        val gap = measured.gap
        val getItemKey = measured.getItemKey
        val previous = measurementsCache
        var flat = previous.flat
        if (flat.size < count * 2) {
            val next = DoubleArray(count * 2)
            if (min > 0) previous.flat.copyInto(next, 0, 0, min * 2)
            flat = next
        }
        val items = if (min == 0) arrayOfNulls(count) else previous.items.copyOf()
        var runningStart =
            if (min == 0) measured.paddingStart + measured.scrollMargin
            else flat[(min - 1) * 2] + flat[(min - 1) * 2 + 1] + gap
        for (i in min until count) {
            val key = getItemKey(i)
            items[i] = key
            val size = sizeOf(i, key)
            flat[i * 2] = runningStart
            flat[i * 2 + 1] = size
            runningStart += size + gap
        }
        val built = ArrayList<Int>()
        if (min > 0) previous.built.filterTo(built) { it < min }
        return Measurements(flat, items, built)
    }

    private fun calculateRange(): Range? {
        val measurements = getMeasurements()
        val outerSize = getSize()
        val offset = getScrollOffset()
        val lanes = options.lanes
        val listEnd = getLayoutTotalSize() + options.scrollMargin
        val trailing = trailing
        if (rangeMemo.changed(RangeDeps(measurements, outerSize, offset, lanes, listEnd, trailing))) {
            range = if (measurements.size == 0 || outerSize == 0.0) {
                null
            } else {
                val maxScrollOffset = maxOf(listEnd + trailing - outerSize, 0.0)
                findRange(measurements, outerSize, minOf(offset, maxScrollOffset), lanes)
            }
            rangeMemo.result = range
        }
        return rangeMemo.result
    }

    private fun getVirtualIndexes(): IntArray {
        val rendered = notifyDeps(calculateRange())
        notifyMemo.deps = rendered
        val options = options
        val startIndex = rendered.startIndex
        val endIndex = rendered.endIndex
        val deps =
            IndexDeps(options.rangeExtractor, options.overscan, options.count, startIndex, endIndex, options.lanes)
        if (indexesMemo.changed(deps)) {
            indexesMemo.result =
                if (startIndex < 0) IntArray(0)
                else options.rangeExtractor(
                    Extent(startIndex, endIndex, options.overscan, options.count, options.lanes)
                )
        }
        return indexesMemo.result
    }

    fun getVirtualItems(): Array<VirtualItem> {
        val indexes = getVirtualIndexes()
        val measurements = getMeasurements()
        val hold = holdOffset
        if (itemsMemo.changed(ItemDeps(indexes, measurements, hold))) {
            itemsMemo.result = Array(indexes.size) { k ->
                val item = measurements.itemAt(indexes[k])
                if (hold == 0.0) item
                else VirtualItem(item.index, item.key, item.start - hold, item.size, item.end - hold, item.lane)
            }
        }
        return itemsMemo.result
    }

    private fun getLayoutTotalSize(): Double {
        val measurements = getMeasurements()
        val options = options
        val last = measurements.size - 1
        val end =
            if (last < 0) options.scrollMargin + options.paddingStart
            else measurements.flat[last * 2] + measurements.flat[last * 2 + 1]
        return maxOf(end - options.scrollMargin + options.paddingEnd, 0.0)
    }

    fun getTotalSize(): Double {
        val total = maxOf(getLayoutTotalSize() - holdOffset, 0.0)
        drawnListEnd = total + options.scrollMargin
        return total
    }

    private fun elementMaxScrollOffset(): Double? = scrollElement?.let { it.scrollHeight - it.clientHeight }

    private fun getMaxScrollOffset(): Double = (elementMaxScrollOffset() ?: 0.0) + holdOffset

    /** Space the element scrolls past the drawn list, such as its padding. */
    private fun readTrailing(elementMax: Double?) {
        if (elementMax == null) return
        trailing = maxOf(elementMax + getSize() - drawnListEnd, 0.0)
    }

    private fun scrollToOffset(offset: Double) {
        pendingWrite = PendingWrite(offset)
        val element = scrollElement ?: return
        element.scrollTo(props {
            top = offset - holdOffset
            behavior = undefined
        })
        lastSeenOffset = element.scrollTop
    }

    private fun isUnscrollable(): Boolean {
        if (getLayoutTotalSize() + options.scrollMargin - getSize() > 0) return false
        if (drawnListEnd != maxOf(getLayoutTotalSize() - holdOffset, 0.0) + options.scrollMargin) return false
        val elementMax = elementMaxScrollOffset()
        return elementMax != null && elementMax <= 0.5
    }

    /** A list that no longer fills its element is back at the top, without a scroll event. */
    private fun resetUnscrollableOffset() {
        if (scrollElement == null || !options.enabled || reportedOverscroll) return
        val target = scrollOffset ?: return
        if (target <= 0 || holdOffset != 0.0 || !isUnscrollable()) return
        scrollOffset = 0.0
        val write = pendingWrite
        if (write != null && abs(write.target - target) < 1.01) write.target = 0.0
        notify(false)
    }

    private fun classifyScrollEvent(offset: Double, isScrolling: Boolean): ScrollEventKind {
        val write = pendingWrite
        return when {
            write == null ->
                if (isScrolling && scrollOffset == offset) ScrollEventKind.SPURIOUS else ScrollEventKind.EXTERNAL
            abs(offset - write.target) < 1.5 -> ScrollEventKind.READ_BACK
            else -> ScrollEventKind.EXTERNAL
        }
    }

    private fun onElementOffset(elementOffset: Double, isScrolling: Boolean) {
        val elementMax = if (isScrolling) elementMaxScrollOffset() else null
        readTrailing(elementMax)
        reportedOverscroll = elementOffset < 0 || elementMax != null && elementOffset > elementMax + 1
        lastSeenOffset = elementOffset
        val layoutOffset = elementOffset + holdOffset
        val offset = when (classifyScrollEvent(layoutOffset, isScrolling)) {
            ScrollEventKind.SPURIOUS -> return
            ScrollEventKind.READ_BACK -> pendingWrite!!.target
            ScrollEventKind.EXTERNAL -> layoutOffset
        }
        pendingWrite = null
        val prevOffset = getScrollOffset()
        scrollDirection = when {
            !isScrolling -> Direction.IDLE
            prevOffset == offset -> scrollDirection
            prevOffset < offset -> Direction.FORWARD
            else -> Direction.BACKWARD
        }
        scrollOffset = offset
        this.isScrolling = isScrolling
        maybeNotify()
    }

    private fun observeTouch(element: Node): () -> Unit {
        val options = props<ListenerOptions> {
            capture = true
            passive = true
        }
        val onTouchStart = { isTouching = true }
        val onTouchEnd = { isTouching = false }
        element.addEventListener("touchstart", onTouchStart, options)
        element.addEventListener("touchend", onTouchEnd, options)
        element.addEventListener("touchcancel", onTouchEnd, options)
        return {
            element.removeEventListener("touchstart", onTouchStart, options)
            element.removeEventListener("touchend", onTouchEnd, options)
            element.removeEventListener("touchcancel", onTouchEnd, options)
            isTouching = false
        }
    }

    private fun cleanup() {
        for (unsubscribe in unsubs) unsubscribe()
        unsubs = ArrayList()
        isScrolling = false
        scrollDirection = Direction.IDLE
        holdOffset = 0.0
        reportedOverscroll = false
        trailing = 0.0
        pendingWrite = null
        if (scrollElement != null) detachedFrom = scrollElement
        scrollElement = null
        targetWindow = null
    }

    private fun attach(element: Node) {
        val window = element.ownerDocument.defaultView
        scrollElement = element
        targetWindow = window
        if (!ownInitialOffset) {
            scrollOffset = element.scrollTop
        } else if (element === detachedFrom && scrollOffset != null) {
            val offset = element.scrollTop
            val seen = lastSeenOffset
            if (seen != null && abs(offset - seen) > 1) scrollOffset = offset
        }
        detachedFrom = null
        unsubs.add(observeElementRect(element) { rect ->
            scrollRect = rect
            maybeNotify()
        })
        unsubs.add(observeElementOffset(element, window, options.isScrollingResetDelay, ::onElementOffset))
        unsubs.add(observeTouch(element))
        scrollToOffset(getScrollOffset())
        readTrailing(elementMaxScrollOffset())
        maybeNotify()
    }

    fun didMount(): () -> Unit = { cleanup() }

    fun willUpdate() {
        val element = if (options.enabled) options.getScrollElement() else null
        if (scrollElement !== element) {
            cleanup()
            if (element == null) {
                maybeNotify()
                return
            }
            attach(element)
        }
        resetUnscrollableOffset()
    }

    /** The item as the caller of the predicate may see it: pending resizes make the cached one stale. */
    private fun callbackItem(index: Int, key: Int, start: Double, size: Double): VirtualItem {
        val cached = measurementsCache.itemAt(index)
        return if (cached.start == start && cached.size == size) cached
        else VirtualItem(index, key, start, size, start + size, cached.lane)
    }

    fun resizeItem(index: Int, size: Double) {
        if (!isIndexInRange(index)) return
        if (!isBuiltWithCurrentOptions() || !onlyPendingResizesSinceBuild()) getMeasurements()
        val flat = measurementsCache.flat
        val key = options.getItemKey(index)
        val itemStart = flat[index * 2]
        val itemSize = itemSizeCache[key] ?: flat[index * 2 + 1]
        val delta = size - itemSize
        if (delta != 0.0) {
            val offset = getScrollOffset()
            val shouldAdjustByDefault =
                if (itemSizeCache.containsKey(key))
                    itemStart + itemSize <= offset && scrollDirection !== Direction.BACKWARD
                else itemStart < offset
            val predicate = shouldAdjustScrollPositionOnItemSizeChange
            val shouldAdjust =
                if (predicate == null) shouldAdjustByDefault
                else predicate(callbackItem(index, key, itemStart, itemSize), delta, this)
            val min = pendingMin
            if (min == null || index < min) pendingMin = index
            itemSizeCache[key] = size
            itemSizeCacheVersion++
            pendingResizes.add(Resize(index, delta, 0))
            check(!shouldAdjust) { "moving the scroll position with a resized row is outside this port" }
            notify(false)
        } else if (!itemSizeCache.containsKey(key)) {
            itemSizeCache[key] = size
        }
    }

    private fun getOffsetForAlignment(toOffset: Double, align: Align, itemSize: Double): Double {
        if (scrollElement == null) return 0.0
        val size = getSize()
        val offset = getScrollOffset()
        val edge =
            if (align !== Align.AUTO) align else if (toOffset >= offset + size) Align.END else Align.START
        val target = when (edge) {
            Align.CENTER -> toOffset + (itemSize - size) / 2
            Align.END -> toOffset - size
            else -> toOffset
        }
        return maxOf(minOf(getMaxScrollOffset(), target), 0.0)
    }

    private fun clampIndex(index: Int) = maxOf(0, minOf(index, options.count - 1))

    /** The edge of the viewport an item is past; none for an item in view or one that fills it. */
    private fun getAutoEdge(index: Int): Align? {
        val measurements = getMeasurements()
        if (measurements.size == 0) return null
        val item = measurements.itemAt(clampIndex(index))
        val size = getSize()
        val offset = getScrollOffset()
        val viewStart = offset + options.scrollPaddingStart
        val viewEnd = offset + size - options.scrollPaddingEnd
        val isLarger = size > 0 && item.size > viewEnd - viewStart
        return when {
            isLarger && item.start <= viewStart && item.end >= viewEnd -> null
            item.end >= viewEnd -> Align.END
            item.start <= viewStart -> Align.START
            else -> null
        }
    }

    fun getOffsetForIndex(requested: Int, align: Align): Pair<Double, Align>? {
        val autoEdge = if (align === Align.AUTO) getAutoEdge(requested) else null
        val index = clampIndex(requested)
        val size = getSize()
        val offset = getScrollOffset()
        val measurements = getMeasurements()
        if (measurements.size == 0) return null
        val item = measurements.itemAt(index)
        val options = options
        val edge = if (align === Align.AUTO) {
            if (autoEdge == null) return Pair(offset, align)
            val fits = size <= 0 || item.size <= size - options.scrollPaddingStart - options.scrollPaddingEnd
            if (autoEdge === Align.END && fits) Align.END else Align.START
        } else {
            align
        }
        if (edge === Align.END && index == options.count - 1) {
            val maxOffset = getMaxScrollOffset()
            val ownEnd = item.end + options.scrollPaddingEnd - size
            val end = minOf(maxOffset - options.paddingEnd + options.scrollPaddingEnd, maxOffset)
            val toOffset = if (end + options.scrollPaddingStart >= item.end) ownEnd else end
            return Pair(maxOf(minOf(toOffset, maxOffset), 0.0), edge)
        }
        val toOffset =
            if (edge === Align.END) item.end + options.scrollPaddingEnd else item.start - options.scrollPaddingStart
        return Pair(getOffsetForAlignment(toOffset, edge, item.size), edge)
    }

    fun measure() {
        pendingMin = null
        itemSizeCache.clear()
        itemSizeCacheVersion++
        notify(false)
    }
}

/** The last row that starts at or before [value]. */
private fun findNearestBinarySearch(flat: DoubleArray, last: Int, value: Double): Int {
    var low = 0
    var high = last
    while (low <= high) {
        val middle = (low + high) / 2
        val current = flat[middle * 2]
        if (current < value) low = middle + 1
        else if (current > value) high = middle - 1
        else return middle
    }
    return if (low > 0) low - 1 else 0
}

private fun findRange(measurements: Measurements, outerSize: Double, scrollOffset: Double, lanes: Int): Range {
    val lastIndex = measurements.size - 1
    if (measurements.size <= lanes) return Range(0, lastIndex)
    val flat = measurements.flat
    val startIndex = findNearestBinarySearch(flat, lastIndex, scrollOffset)
    var endIndex = startIndex
    val limit = scrollOffset + outerSize
    while (endIndex < lastIndex && flat[endIndex * 2] + flat[endIndex * 2 + 1] < limit) endIndex++
    return Range(startIndex, endIndex)
}

private fun observeElementRect(element: Node, onRect: (Rect) -> Unit): () -> Unit {
    val read = { onRect(Rect(floor(element.clientWidth + 0.5), floor(element.clientHeight + 0.5))) }
    read()
    val observer = ResizeObserver(read)
    observer.observe(element, props { box = "content-box" })
    return { observer.unobserve(element) }
}

private fun observeElementOffset(
    element: Node, window: Window, resetDelay: Int, onOffset: (Double, Boolean) -> Unit,
): () -> Unit {
    var timer: Int? = undefined
    val reset = { onOffset(element.scrollTop, false) }
    val handler = {
        val offset = element.scrollTop
        window.clearTimeout(timer)
        timer = window.setTimeout(reset, resetDelay)
        onOffset(offset, true)
    }
    element.addEventListener("scroll", handler, props { passive = true })
    return {
        element.removeEventListener("scroll", handler)
        window.clearTimeout(timer)
    }
}
