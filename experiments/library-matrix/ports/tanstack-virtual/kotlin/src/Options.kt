internal class VirtualItem(
    val index: Int, val key: Int, val start: Double, val size: Double, val end: Double, val lane: Int,
)

internal class Range(val startIndex: Int, val endIndex: Int)

internal class Extent(val startIndex: Int, val endIndex: Int, val overscan: Int, val count: Int, val lanes: Int)

internal class Rect(val width: Double, val height: Double)

internal enum class LaneAssignmentMode { ESTIMATE, MEASURED }

/** What the caller passes on every render. */
internal class Config(
    val count: Int,
    val getScrollElement: () -> Node?,
    val estimateSize: (Int) -> Double,
    val overscan: Int? = null,
    val initialOffset: Double? = null,
    val onChange: ((Virtualizer, Boolean) -> Unit)? = null,
)

/** The defaults of virtual-core with the caller's options. */
internal class Options(config: Config) {
    val count = config.count
    val getScrollElement = config.getScrollElement
    val estimateSize = config.estimateSize
    val initialOffset = config.initialOffset ?: 0.0
    val overscan = config.overscan ?: 1
    val onChange = config.onChange ?: { _, _ -> }
    val paddingStart = 0.0
    val paddingEnd = 0.0
    val scrollPaddingStart = 0.0
    val scrollPaddingEnd = 0.0
    val getItemKey = defaultKeyExtractor
    val rangeExtractor = defaultRangeExtractor
    val initialRect = Rect(0.0, 0.0)
    val scrollMargin = 0.0
    val gap = 0.0
    val lanes = 1
    val isScrollingResetDelay = 150
    val enabled = true
    val laneAssignmentMode = LaneAssignmentMode.ESTIMATE
}

// Values, not functions: the memo chain compares them by identity.
private val defaultKeyExtractor: (Int) -> Int = { index -> index }

private val defaultRangeExtractor: (Extent) -> IntArray = { range ->
    val overscan = range.overscan * maxOf(range.lanes, 1)
    val start = maxOf(range.startIndex - overscan, 0)
    val end = minOf(range.endIndex + overscan, range.count - 1)
    IntArray(end - start + 1) { k -> start + k }
}
