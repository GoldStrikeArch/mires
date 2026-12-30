// element/bounds.ts: where an element is, with and without its rotation.

package excalidraw

import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

private val rotatedCache = VersionCache<Bounds>()
private val unrotatedCache = VersionCache<Bounds>()

fun boundsOf(element: Element): Bounds = rotatedCache.getOrCompute(element) { calculate(element, element.angle) }

fun unrotatedBoundsOf(element: Element): Bounds =
    if (element.angle == 0.0) boundsOf(element) else unrotatedCache.getOrCompute(element) { calculate(element, 0.0) }

fun commonBounds(elements: List<Element>): Bounds =
    if (elements.isEmpty()) Bounds(0.0, 0.0, 0.0, 0.0)
    else elements.fold(Bounds.EMPTY) { bounds, element -> bounds.union(boundsOf(element)) }

/** `getElementAbsoluteCoords`: the box before rotation. */
fun coordsOf(element: Element): Bounds {
    val (x, y) = element.position
    return if (element.hasPoints) Bounds.of(element.points).translate(x, y)
    else Bounds(x, y, x + element.width, y + element.height)
}

/** The point that the element rotates around. */
private fun pivotOf(element: Element, coords: Bounds): Point =
    if (element.hasPoints) coords.middle
    else Point(element.x + element.width / 2, element.y + element.height / 2)

fun roughOptions(element: Element): RoughOptions {
    val maxSize = max(element.width, element.height)
    val minSize = min(element.width, element.height)
    val roughness = element.roughness.toDouble()
    // Small elements get less roughness.
    val keeps = (minSize >= 20 && maxSize >= 50) ||
        (minSize >= 15 && element.roundness != Roundness.SHARP && element.kind == Kind.LINE) ||
        maxSize >= 50
    return RoughOptions(
        seed = element.seed,
        roughness = if (keeps) roughness else min(roughness / (if (maxSize < 10) 3 else 2), 2.5),
        multiStroke = element.strokeStyle == StrokeStyle.SOLID,
        preserveVertices = element.roughness < 2,
        fill = element.kind == Kind.LINE && isLoop(element.points) && element.backgroundColor != "transparent",
    )
}

/** The bounds of the curves in a path. */
fun curveBounds(ops: List<PathOp>, transform: (Point) -> Point): Bounds {
    var current = Point.ORIGIN
    var bounds = Bounds.EMPTY
    for (op in ops) {
        when (op) {
            is PathOp.Move -> current = op.point
            is PathOp.LineTo -> {}
            is PathOp.CurveTo -> {
                val curve = Curve(transform(current), transform(op.control1), transform(op.control2), transform(op.end))
                current = op.end
                bounds = bounds.union(curve.bounds())
            }
        }
    }
    return bounds
}

private fun linearBounds(element: Element, pivot: Point, angle: Double): Bounds {
    val options = roughOptions(element)
    val rough = Rough(options)
    val drawing = when {
        element.roundness != Roundness.SHARP -> rough.curve(element.points)
        options.fill -> rough.polygon(element.points)
        else -> rough.linearPath(element.points)
    }
    val position = element.position
    return curveBounds(pathOps(drawing)) { point -> (position + point).rotate(pivot, angle) }
}

private fun calculate(element: Element, angle: Double): Bounds {
    val coords = coordsOf(element)
    val (minX, minY, maxX, maxY) = coords
    val pivot = pivotOf(element, coords)
    fun rotated(x: Double, y: Double) = Point(x, y).rotate(pivot, angle)
    return when (element.kind) {
        Kind.FREEDRAW -> {
            val relative = pivot - element.position
            Bounds.of(element.points.map { it.rotate(relative, angle) }).translate(element.x, element.y)
        }
        Kind.LINE, Kind.ARROW -> linearBounds(element, pivot, angle)
        Kind.DIAMOND -> Bounds.of(
            listOf(rotated(pivot.x, minY), rotated(pivot.x, maxY), rotated(minX, pivot.y), rotated(maxX, pivot.y)),
        )
        Kind.ELLIPSE -> {
            val w = (maxX - minX) / 2
            val h = (maxY - minY) / 2
            val halfWidth = hypot(w * cos(angle), h * sin(angle))
            val halfHeight = hypot(h * cos(angle), w * sin(angle))
            Bounds(pivot.x - halfWidth, pivot.y - halfHeight, pivot.x + halfWidth, pivot.y + halfHeight)
        }
        Kind.RECTANGLE, Kind.SELECTION -> Bounds.of(
            listOf(rotated(minX, minY), rotated(minX, maxY), rotated(maxX, maxY), rotated(maxX, minY)),
        )
    }
}
