// The types of react-grid-layout. Grid units are doubles: `y` may be infinite and authored geometry
// may be fractional.

internal enum class Handle(val code: String, val label: String) {
    N("n", "Resize north"),
    S("s", "Resize south"),
    E("e", "Resize east"),
    W("w", "Resize west"),
    NE("ne", "Resize northeast"),
    NW("nw", "Resize northwest"),
    SE("se", "Resize southeast"),
    SW("sw", "Resize southwest");

    val isNorth get() = this == N || this == NE || this == NW
    val isSouth get() = this == S || this == SE || this == SW
    val isEast get() = this == E || this == NE || this == SE
    val isWest get() = this == W || this == NW || this == SW

    fun mirrored(): Handle = when (this) {
        N -> N
        S -> S
        E -> W
        W -> E
        NE -> NW
        NW -> NE
        SE -> SW
        SW -> SE
    }
}

internal data class Cell(val x: Double, val y: Double)
internal data class GridSize(val w: Double, val h: Double)

/** The size limits of an item, in grid units. */
internal data class Limits(
    val minW: Double? = null, val maxW: Double? = null, val minH: Double? = null, val maxH: Double? = null,
)

/**
 * An item of a layout. Shared and mutable, as in the original: compaction moves the items of its
 * input. Not a data class, because collections tell items apart by identity.
 */
internal class LayoutItem(
    val i: String,
    var x: Double,
    var y: Double,
    var w: Double,
    var h: Double,
    val limits: Limits = Limits(),
    var moved: Boolean = false,
    val isStatic: Boolean = false,
    val isDraggable: Boolean? = null,
    val isResizable: Boolean? = null,
    val resizeHandles: List<Handle>? = null,
    val constraints: List<Constraint>? = null,
    val isBounded: Boolean? = null,
) {
    fun copy(
        x: Double = this.x, y: Double = this.y, w: Double = this.w, h: Double = this.h, limits: Limits = this.limits,
        isStatic: Boolean = this.isStatic, isDraggable: Boolean? = this.isDraggable, isResizable: Boolean? = this.isResizable,
        resizeHandles: List<Handle>? = this.resizeHandles, constraints: List<Constraint>? = this.constraints,
        isBounded: Boolean? = this.isBounded,
    ) = LayoutItem(
        i, x, y, w, h, limits, moved, isStatic, isDraggable, isResizable, resizeHandles, constraints, isBounded,
    )

    /** Whether nothing can move it: a static item may be draggable all the same. */
    val isFixed get() = isStatic && isDraggable != true
}

/** Layouts are compared by identity, too. */
internal typealias Layout = List<LayoutItem>

/** The `data-grid` prop of a child. */
internal class DataGrid(val x: Double, val y: Double, val w: Double, val h: Double, val limits: Limits)

internal enum class CompactType { Vertical, Horizontal, Free }

internal class Compactor(
    val type: CompactType,
    val allowOverlap: Boolean,
    val preventCollision: Boolean,
    val compact: (layout: Layout, cols: Double) -> Layout,
) {
    fun isSame(other: Compactor): Boolean = this === other ||
        type == other.type && allowOverlap == other.allowOverlap && preventCollision == other.preventCollision &&
        compact === other.compact
}

internal enum class Direction { Ltr, Rtl }

/** Horizontal and vertical pixels. */
internal class Spacing(val x: Double, val y: Double)

internal class Geometry(
    val cols: Double,
    val margin: Spacing,
    val maxRows: Double,
    val rowHeight: Double,
    val containerWidth: Double,
    val containerPadding: Spacing,
    val direction: Direction,
) {
    fun isSame(other: Geometry): Boolean = cols == other.cols && rowHeight == other.rowHeight &&
        containerWidth == other.containerWidth && maxRows == other.maxRows && margin === other.margin &&
        containerPadding === other.containerPadding && direction == other.direction
}

// Pixels.
internal class Point(val left: Double, val top: Double)
internal class Extent(val width: Double, val height: Double)
internal class Rect(val left: Double, val top: Double, val width: Double, val height: Double)

internal data class Placeholder(val i: String, val x: Double, val y: Double, val w: Double, val h: Double)
