// core/calculate and core/position: between grid units and pixels.
import kotlin.math.max
import kotlin.math.min

/** Rounds halves up; Kotlin's own `round` takes them to the even neighbour. */
@JsName("Math")
internal external object JsMath {
    fun round(value: Double): Double
}

internal fun clamp(value: Double, lower: Double, upper: Double): Double = max(min(value, upper), lower)

internal fun columnWidth(cols: Double, containerWidth: Double, margin: Double, padding: Double): Double =
    (containerWidth - margin * (cols - 1) - padding * 2) / cols

internal val Geometry.columnWidth get() = columnWidth(cols, containerWidth, margin.x, containerPadding.x)

internal fun unitsToPixels(units: Double, unitSize: Double, margin: Double): Double =
    if (units.isFinite()) JsMath.round(unitSize * units + max(0.0, units - 1) * margin) else units

/**
 * Where an item is while nothing moves it. A gap between neighbours is always one margin wide,
 * whatever the rounding.
 */
internal fun Geometry.restingRect(x: Double, y: Double, w: Double, h: Double): Rect {
    fun span(units: Double, start: Double, length: Double, unitSize: Double, margin: Double, padding: Double): Double {
        val size = unitsToPixels(length, unitSize, margin)
        if (!length.isFinite()) return size
        val gap = JsMath.round((unitSize + margin) * (units + length) + padding) - start - size
        return if (gap != margin) size + (gap - margin) else size
    }
    val colWidth = columnWidth
    val top = JsMath.round((rowHeight + margin.y) * y + containerPadding.y)
    val left = JsMath.round((colWidth + margin.x) * x + containerPadding.x)
    val width = span(x, left, w, colWidth, margin.x, containerPadding.x)
    val height = span(y, top, h, rowHeight, margin.y, containerPadding.y)
    return Rect(if (direction == Direction.Rtl) JsMath.round(containerWidth) - left - width else left, top, width, height)
}

/** The rect of an item that follows the pointer. */
internal fun Geometry.draggedRect(at: Point, w: Double, h: Double) = Rect(
    JsMath.round(at.left), JsMath.round(at.top), unitsToPixels(w, columnWidth, margin.x), unitsToPixels(h, rowHeight, margin.y),
)

internal fun roundedRect(rect: Rect) = Rect(
    JsMath.round(rect.left), JsMath.round(rect.top), JsMath.round(rect.width), JsMath.round(rect.height),
)

internal fun Geometry.cellAt(at: Point, w: Double): Cell {
    val colWidth = columnWidth
    val logicalLeft = when (direction) {
        Direction.Rtl -> containerWidth - at.left - unitsToPixels(w, colWidth, margin.x)
        Direction.Ltr -> at.left
    }
    return Cell(
        JsMath.round((logicalLeft - containerPadding.x) / (colWidth + margin.x)),
        JsMath.round((at.top - containerPadding.y) / (rowHeight + margin.y)),
    )
}

internal fun Geometry.sizeOf(rect: Rect) = GridSize(
    max(1.0, JsMath.round((rect.width + margin.x) / (columnWidth + margin.x))),
    max(1.0, JsMath.round((rect.height + margin.y) / (rowHeight + margin.y))),
)

internal fun resizeInDirection(handle: Handle, current: Rect, size: Extent, containerWidth: Double): Rect {
    var left = current.left
    var top = current.top
    var width = size.width
    var height = size.height
    if (handle.isEast) {
        if (current.left + width > containerWidth) width = current.width
        left = max(0.0, left)
    } else if (handle.isWest) {
        val right = current.left + current.width
        left = right - width
        if (left < 0) {
            left = 0.0
            width = right
        }
        top = max(0.0, top)
    }
    if (handle.isNorth) top = current.top - (height - current.height)
    if (handle.isNorth || handle.isSouth) {
        if (top < 0) height = current.height
        top = max(0.0, top)
    }
    return Rect(left, top, width, height)
}

internal enum class StrategyType { Transform, Absolute }

internal class PositionStrategy(
    val type: StrategyType,
    val scale: Double = 1.0,
    val calcDragPosition: ((client: Point, offset: Point) -> Point)? = null,
    val calcStyle: (Rect) -> Style,
)

private fun transformStyle(rect: Rect): Style = props {
    val translate = "translate(${rect.left}px,${rect.top}px)"
    transform = translate
    WebkitTransform = translate
    MozTransform = translate
    msTransform = translate
    OTransform = translate
    width = "${rect.width}px"
    height = "${rect.height}px"
    position = "absolute"
}

private fun topLeftStyle(rect: Rect): Style = props {
    top = "${rect.top}px"
    left = "${rect.left}px"
    width = "${rect.width}px"
    height = "${rect.height}px"
    position = "absolute"
}

internal val TransformStrategy = PositionStrategy(StrategyType.Transform, calcStyle = ::transformStyle)
internal val AbsoluteStrategy = PositionStrategy(StrategyType.Absolute, calcStyle = ::topLeftStyle)

internal fun scaledStrategy(scale: Double) = PositionStrategy(
    StrategyType.Transform,
    scale,
    { client, offset -> Point((client.left - offset.left) / scale, (client.top - offset.top) / scale) },
    ::transformStyle,
)
