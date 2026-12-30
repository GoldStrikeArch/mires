// core/constraints and core/validation.
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

internal class ConstraintContext(val geometry: Geometry, val containerHeight: () -> Double)

/** Limits where an item can be or how large it can become; by default it changes nothing. */
internal interface Constraint {
    fun constrainPosition(item: LayoutItem, cell: Cell, context: ConstraintContext): Cell = cell
    fun constrainSize(item: LayoutItem, size: GridSize, handle: Handle, context: ConstraintContext): GridSize = size
}

private fun clampPosition(item: LayoutItem, cell: Cell, cols: Double, rows: Double) =
    Cell(clamp(cell.x, 0.0, max(0.0, cols - item.w)), clamp(cell.y, 0.0, max(0.0, rows - item.h)))

private fun clampSize(item: LayoutItem, size: GridSize, handle: Handle, cols: Double, rows: Double): GridSize {
    val maxW = if (handle.isWest) item.x + item.w else cols - item.x
    val maxH = if (handle.isNorth) item.y + item.h else rows - item.y
    return GridSize(clamp(size.w, 1.0, max(1.0, maxW)), clamp(size.h, 1.0, max(1.0, maxH)))
}

internal object GridBounds : Constraint {
    override fun constrainPosition(item: LayoutItem, cell: Cell, context: ConstraintContext) =
        clampPosition(item, cell, context.geometry.cols, context.geometry.maxRows)

    override fun constrainSize(item: LayoutItem, size: GridSize, handle: Handle, context: ConstraintContext) =
        clampSize(item, size, handle, context.geometry.cols, context.geometry.maxRows)
}

internal object MinMaxSize : Constraint {
    override fun constrainSize(item: LayoutItem, size: GridSize, handle: Handle, context: ConstraintContext) = GridSize(
        clamp(size.w, item.limits.minW ?: 1.0, item.limits.maxW ?: Double.POSITIVE_INFINITY),
        clamp(size.h, item.limits.minH ?: 1.0, item.limits.maxH ?: Double.POSITIVE_INFINITY),
    )
}

internal object ContainerBounds : Constraint {
    private fun visibleRows(context: ConstraintContext): Double {
        val geometry = context.geometry
        val height = context.containerHeight()
        return if (height > 0) floor((height + geometry.margin.y) / (geometry.rowHeight + geometry.margin.y)) else geometry.maxRows
    }

    override fun constrainPosition(item: LayoutItem, cell: Cell, context: ConstraintContext) =
        clampPosition(item, cell, context.geometry.cols, visibleRows(context))

    override fun constrainSize(item: LayoutItem, size: GridSize, handle: Handle, context: ConstraintContext) =
        clampSize(item, size, handle, context.geometry.cols, visibleRows(context))
}

internal class AspectRatio(private val ratio: Double) : Constraint {
    override fun constrainSize(item: LayoutItem, size: GridSize, handle: Handle, context: ConstraintContext): GridSize {
        val geometry = context.geometry
        val margin = geometry.margin
        val colWidth = columnWidth(geometry.cols, geometry.containerWidth, margin.x, 0.0)
        val pixelHeight = (colWidth * size.w + margin.x * max(0.0, size.w - 1)) / ratio
        return GridSize(size.w, max(1.0, JsMath.round((pixelHeight + margin.y) / (geometry.rowHeight + margin.y))))
    }
}

internal class SnapToGrid(private val stepX: Double, private val stepY: Double = stepX) : Constraint {
    init {
        require(stepX > 0 && stepY > 0) { "snapToGrid: step values must be positive (got stepX=$stepX, stepY=$stepY)" }
    }

    override fun constrainPosition(item: LayoutItem, cell: Cell, context: ConstraintContext) =
        Cell(JsMath.round(cell.x / stepX) * stepX, JsMath.round(cell.y / stepY) * stepY)
}

internal val DefaultConstraints: List<Constraint> = listOf(GridBounds, MinMaxSize)

/** Applies the constraints of the grid, then those of the item. */
internal fun List<Constraint>.applyPosition(item: LayoutItem, cell: Cell, context: ConstraintContext): Cell {
    val constrained = fold(cell) { at, constraint -> constraint.constrainPosition(item, at, context) }
    return item.constraints?.fold(constrained) { at, constraint -> constraint.constrainPosition(item, at, context) } ?: constrained
}

internal fun List<Constraint>.applySize(
    item: LayoutItem, size: GridSize, handle: Handle, context: ConstraintContext,
): GridSize {
    val constrained = fold(size) { at, constraint -> constraint.constrainSize(item, at, handle, context) }
    return item.constraints?.fold(constrained) { at, constraint -> constraint.constrainSize(item, at, handle, context) } ?: constrained
}

private const val MAX_GRID_ROWS = 10000.0

private fun bounded(value: Double, lower: Double, upper: Double): Double = when {
    value == Double.POSITIVE_INFINITY -> upper
    !value.isFinite() -> lower
    else -> max(lower, min(value, upper))
}

private fun length(value: Double, upper: Double): Double = when {
    value == Double.POSITIVE_INFINITY -> upper
    !value.isFinite() || value <= 0 -> 1.0
    else -> min(value, upper)
}

private fun minimum(value: Double, upper: Double): Double = when {
    value == Double.POSITIVE_INFINITY -> upper
    value.isFinite() -> min(value, upper)
    else -> 1.0
}

private fun maximum(value: Double, min: Double?): Double {
    val lower = min ?: 0.0
    val raised = if (value.isNaN() || value < lower) lower else value
    return if (raised > 0) raised else max(1.0, min ?: 1.0)
}

private fun Limits.within(widthLimit: Double, rowLimit: Double): Limits {
    val minW = minW?.let { minimum(it, widthLimit) }
    val minH = minH?.let { minimum(it, rowLimit) }
    val bounded = Limits(minW, maxW?.let { maximum(it, minW) }, minH, maxH?.let { maximum(it, minH) })
    return if (bounded == this) this else bounded
}

/** The layout within the bounds of the grid, or the layout itself when it is already. */
internal fun boundLayout(layout: Layout, cols: Double, maxRows: Double): Layout {
    val widthLimit = if (cols.isFinite()) max(1.0, cols) else 1.0
    val rowLimit = if (maxRows.isFinite()) max(1.0, min(MAX_GRID_ROWS, maxRows)) else MAX_GRID_ROWS
    var output: MutableList<LayoutItem>? = null
    layout.forEachIndexed { index, item ->
        val w = length(item.w, widthLimit)
        val h = length(item.h, rowLimit)
        val x = bounded(item.x, 0.0, widthLimit - w)
        val y = if (item.y == Double.POSITIVE_INFINITY) item.y else bounded(item.y, 0.0, rowLimit)
        val limits = item.limits.within(widthLimit, rowLimit)
        val isWithin = x == item.x && y == item.y && w == item.w && h == item.h && limits === item.limits
        if (!isWithin) {
            val copy = output ?: layout.toMutableList().also { output = it }
            copy[index] = item.copy(x, y, w, h, limits)
        }
    }
    return output ?: layout
}
