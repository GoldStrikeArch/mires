// The single-element half of element/resizeElements.ts.

package excalidraw

import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sign
import kotlin.math.sin

private enum class Anchor {
    TOP_LEFT, TOP_RIGHT, BOTTOM_LEFT, BOTTOM_RIGHT, CENTER, EAST_SIDE, WEST_SIDE, NORTH_SIDE, SOUTH_SIDE
}

private inline fun rescale(
    points: List<Point>,
    size: Double,
    normalize: Boolean,
    get: (Point) -> Double,
    set: (Point, Double) -> Point,
): List<Point> {
    val coordinates = points.map(get)
    val least = coordinates.min()
    val extent = coordinates.max() - least
    val scale = if (extent == 0.0) 1.0 else size / extent
    var nextLeast = Double.POSITIVE_INFINITY
    val scaled = points.map { point ->
        val value = get(point) * scale
        if (value < nextLeast) nextLeast = value
        set(point, value)
    }
    // Lines of two points stay where they are.
    if (!normalize || scaled.size == 2) return scaled
    val translation = least - nextLeast
    return scaled.map { set(it, get(it) + translation) }
}

fun rescaledPoints(element: Element, width: Double, height: Double, normalize: Boolean): List<Point> {
    val points = rescale(element.points, height, normalize, { it.y }, { point, y -> point.copy(y = y) })
    return rescale(points, width, normalize, { it.x }, { point, x -> point.copy(x = x) })
}

/** The bounds that an element would have with another size, without its rotation. */
private fun resizedCoords(element: Element, width: Double, height: Double): Bounds {
    val (x, y) = element.position
    if (!element.hasPoints) return Bounds(x, y, x + width, y + height)
    val points = rescaledPoints(element, width, height, normalize = true)
    if (element.kind == Kind.FREEDRAW) return Bounds.of(points).translate(x, y)
    val rough = Rough(roughOptions(element))
    val drawing = if (element.roundness == Roundness.SHARP) rough.linearPath(points) else rough.curve(points)
    return curveBounds(pathOps(drawing)) { it }.translate(x, y)
}

private fun anchorOf(handle: Handle, modifiers: Modifiers): Anchor {
    val keepRatio = modifiers.keepRatio
    if (modifiers.fromCenter) return Anchor.CENTER
    return when (handle) {
        Handle.N -> if (keepRatio) Anchor.SOUTH_SIDE else Anchor.BOTTOM_RIGHT
        Handle.E -> if (keepRatio) Anchor.WEST_SIDE else Anchor.TOP_LEFT
        Handle.S -> if (keepRatio) Anchor.NORTH_SIDE else Anchor.TOP_LEFT
        Handle.W -> if (keepRatio) Anchor.EAST_SIDE else Anchor.BOTTOM_RIGHT
        Handle.NE -> Anchor.BOTTOM_LEFT
        Handle.NW -> Anchor.BOTTOM_RIGHT
        Handle.SE -> Anchor.TOP_LEFT
        Handle.SW -> Anchor.TOP_RIGHT
    }
}

/** Where the [corner] of a rotated element goes, so that the anchor stays in place. */
private fun resizedOrigin(anchor: Anchor, corner: Point, original: Element, newW: Double, newH: Double): Point {
    val (x, y) = corner
    val oldW = original.width
    val oldH = original.height
    val s = sin(original.angle)
    val c = cos(original.angle)
    return when (anchor) {
        Anchor.TOP_LEFT -> Point(
            x + (oldW - newW) / 2 + (newW - oldW) / 2 * c + (oldH - newH) / 2 * s,
            y + (oldH - newH) / 2 + (newW - oldW) / 2 * s + (newH - oldH) / 2 * c,
        )
        Anchor.TOP_RIGHT -> Point(
            x + (oldW - newW) / 2 * (c + 1) + (oldH - newH) / 2 * s,
            y + (oldH - newH) / 2 + (oldW - newW) / 2 * s + (newH - oldH) / 2 * c,
        )
        Anchor.BOTTOM_LEFT -> Point(
            x + (oldW - newW) / 2 * (1 - c) + (newH - oldH) / 2 * s,
            y + (oldH - newH) / 2 * (c + 1) + (newW - oldW) / 2 * s,
        )
        Anchor.BOTTOM_RIGHT -> Point(
            x + (oldW - newW) / 2 * (c + 1) + (newH - oldH) / 2 * s,
            y + (oldH - newH) / 2 * (c + 1) + (oldW - newW) / 2 * s,
        )
        Anchor.CENTER -> Point(x - (newW - oldW) / 2, y - (newH - oldH) / 2)
        Anchor.EAST_SIDE -> Point(x + (oldW - newW) / 2 * (c + 1), y + (oldW - newW) / 2 * s + (oldH - newH) / 2)
        Anchor.WEST_SIDE -> Point(x + (oldW - newW) / 2 * (1 - c), y + (newW - oldW) / 2 * s + (oldH - newH) / 2)
        Anchor.NORTH_SIDE -> Point(x + (oldW - newW) / 2 + (oldH - newH) / 2 * s, y + (newH - oldH) / 2 * (c - 1))
        Anchor.SOUTH_SIDE -> Point(x + (oldW - newW) / 2 + (newH - oldH) / 2 * s, y + (oldH - newH) / 2 * (c + 1))
    }
}

/** The width and the height that put the dragged edge under the pointer. */
private fun sizeAtPointer(target: Target, handle: Handle, pointer: Point, modifiers: Modifiers): Pair<Double, Double> {
    val latest = target.latest
    val original = target.original
    val start = resizedCoords(original, original.width, original.height)
    val (x, y) = pointer.rotate(start.middle, -original.angle)
    val current = resizedCoords(latest, latest.width, latest.height)
    val nextWidth = when {
        handle.movesWest -> start.maxX - x
        handle.movesEast -> x - start.minX
        else -> start.width
    }
    val nextHeight = when {
        handle.movesNorth -> start.maxY - y
        handle.movesSouth -> y - start.minY
        else -> start.height
    }
    var width = latest.width * (nextWidth / current.width)
    var height = latest.height * (nextHeight / current.height)
    if (modifiers.fromCenter) {
        width = 2 * width - original.width
        height = 2 * height - original.height
    }
    if (!modifiers.keepRatio) return Pair(width, height)
    val widthRatio = abs(width) / original.width
    val heightRatio = abs(height) / original.height
    if (!handle.isCorner) return Pair(width * heightRatio, height * widthRatio)
    val ratio = max(widthRatio, heightRatio)
    return Pair(original.width * ratio * sign(width), original.height * ratio * sign(height))
}

fun resizeOne(scene: Scene, target: Target, handle: Handle, pointer: Point, modifiers: Modifiers) {
    val original = target.original
    val (width, height) = sizeAtPointer(target, handle, pointer, modifiers)
    val position = original.position
    val corner = if (original.isLinear) boundsOf(original).topLeft else position
    var origin = resizedOrigin(anchorOf(handle, modifiers), corner, original, width, height)
    var points = if (original.hasPoints) rescaledPoints(original, width, height, normalize = true) else null
    if (original.isLinear && points != null) {
        // Lines keep their first point at the position.
        val first = points.first()
        origin = origin + (position - corner) + first
        points = points.map { it - first }
    }
    val x = if (width < 0) origin.x + width else origin.x
    val y = if (height < 0) origin.y + height else origin.y
    if (width != 0.0 && height != 0.0 && x.isFinite() && y.isFinite()) {
        scene.mutate(target.latest, Update(x = x, y = y, width = abs(width), height = abs(height), points = points))
    }
}
