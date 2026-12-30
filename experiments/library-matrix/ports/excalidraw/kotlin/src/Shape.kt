// An element as line segments and curves, for hit tests: element/utils.ts and the collision part of
// element/shape.ts.

package excalidraw

import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt

private const val PROPORTIONAL_RADIUS = 0.25
private const val ADAPTIVE_RADIUS = 32.0

/** Boxes are in their unrotated position, and elements with points in their rotated one. */
class Shape(val lines: List<Segment>, val curves: List<Curve>)

private val cache = VersionCache<Shape>()

/** The outline of an element, computed once for each version. An ellipse has none. */
fun shapeOf(element: Element): Shape = cache.getOrCompute(element) {
    when (element.kind) {
        Kind.LINE, Kind.ARROW, Kind.FREEDRAW -> pathShape(element)
        Kind.DIAMOND -> diamondShape(element)
        Kind.RECTANGLE, Kind.SELECTION -> rectangleShape(element)
        Kind.ELLIPSE -> Shape(emptyList(), emptyList())
    }
}

/** Are the first and the last point close enough to close the path? */
fun isLoop(points: List<Point>) = points.size >= 3 && points.first().distance(points.last()) <= 8

private fun distanceSquared(a: Point, b: Point) = (a.x - b.x).pow(2) + (a.y - b.y).pow(2)

private fun distanceToSegmentSquared(p: Point, v: Point, w: Point): Double {
    val length = distanceSquared(v, w)
    if (length == 0.0) return distanceSquared(p, v)
    val t = ((p.x - v.x) * (w.x - v.x) + (p.y - v.y) * (w.y - v.y)) / length
    return distanceSquared(p, v + (w - v) * max(0.0, min(1.0, t)))
}

/** Ramer–Douglas–Peucker, from points-on-curve. */
private fun simplify(points: List<Point>, epsilon: Double): List<Point> = buildList {
    add(points.first())
    fun go(start: Int, end: Int) {
        val first = points[start]
        val last = points[end - 1]
        var most = 0.0
        var farthest = 1
        for (i in start + 1..<end - 1) {
            val distance = distanceToSegmentSquared(points[i], first, last)
            if (distance > most) {
                most = distance
                farthest = i
            }
        }
        if (sqrt(most) > epsilon) {
            go(start, farthest + 1)
            go(farthest, end)
        } else {
            add(last)
        }
    }
    go(0, points.size)
}

private fun cornerRadius(size: Double, element: Element) = when (element.roundness) {
    Roundness.SHARP -> 0.0
    Roundness.PROPORTIONAL -> size * PROPORTIONAL_RADIUS
    Roundness.ADAPTIVE ->
        if (size <= ADAPTIVE_RADIUS / PROPORTIONAL_RADIUS) size * PROPORTIONAL_RADIUS else ADAPTIVE_RADIUS
}

/** The path of an element with points, rotated but still relative to its position. */
private fun collisionOps(element: Element): List<PathOp> {
    val points = element.points
    val position = element.position
    val center = Bounds.of(points.map { position + it }).center
    fun rotated(point: Point) = (position + point).rotate(center, element.angle) - position
    fun curve(through: List<Point>): List<PathOp> {
        val options = RoughOptions(
            seed = element.seed,
            roughness = 0.0,
            multiStroke = false,
            preserveVertices = true,
            fill = false,
        )
        return pathOps(Rough(options).curve(through)).take(points.size).map { it.map(::rotated) }
    }
    return when {
        element.kind == Kind.FREEDRAW -> curve(simplify(points, 0.75))
        element.roundness != Roundness.SHARP -> curve(points)
        else -> points.mapIndexed { i, point ->
            if (i == 0) PathOp.Move(rotated(point)) else PathOp.LineTo(rotated(point))
        }
    }
}

private fun pathShape(element: Element): Shape {
    val position = element.position
    val lines = mutableListOf<Segment>()
    val curves = mutableListOf<Curve>()
    collisionOps(element).fold(Point.ORIGIN) { previous, op ->
        when (op) {
            is PathOp.Move -> op.point
            is PathOp.LineTo -> {
                lines += Segment(position + previous, position + op.point)
                op.point
            }
            is PathOp.CurveTo -> {
                curves += Curve(position + previous, position + op.control1, position + op.control2, position + op.end)
                op.end
            }
        }
    }
    return Shape(lines, curves)
}

/** The sides that join four corner curves, which are in order around the shape. */
private fun withSides(a: Curve, b: Curve, c: Curve, d: Curve) = Shape(
    listOf(Segment(a.end, b.start), Segment(b.end, c.start), Segment(c.end, d.start), Segment(d.end, a.start)),
    listOf(a, b, c, d),
)

private fun rectangleShape(element: Element): Shape {
    val rounded = cornerRadius(min(element.width, element.height), element)
    val radius = if (rounded == 0.0) 0.01 else rounded
    val (left, top) = element.position
    val right = left + element.width
    val bottom = top + element.height

    // From one end of a corner two thirds of the way to its vertex.
    fun corner(start: Point, vertex: Point, end: Point): Curve {
        fun towards(point: Point) =
            Point(point.x + 2.0 / 3 * (vertex.x - point.x), point.y + 2.0 / 3 * (vertex.y - point.y))
        return Curve(start, towards(start), towards(end), end)
    }
    return withSides(
        corner(Point(left, top + radius), Point(left, top), Point(left + radius, top)),
        corner(Point(right - radius, top), Point(right, top), Point(right, top + radius)),
        corner(Point(right, bottom - radius), Point(right, bottom), Point(right - radius, bottom)),
        corner(Point(left + radius, bottom), Point(left, bottom), Point(left, bottom - radius)),
    )
}

private fun diamondShape(element: Element): Shape {
    val (x, y) = element.position
    // One more, because roughjs could not draw a 0.
    val topX = floor(element.width / 2) + 1
    val rightY = floor(element.height / 2) + 1
    fun radius(side: Double) =
        if (element.roundness == Roundness.SHARP) side * 0.01 else cornerRadius(abs(side), element)
    val vertical = radius(topX)
    val horizontal = radius(rightY)
    fun corner(vertex: Point, from: Point, to: Point) = Curve(vertex + from, vertex, vertex, vertex + to)
    return withSides(
        corner(Point(x + element.width, y + rightY), Point(-vertical, -horizontal), Point(-vertical, horizontal)),
        corner(Point(x + topX, y + element.height), Point(vertical, -horizontal), Point(-vertical, -horizontal)),
        corner(Point(x + 0, y + rightY), Point(vertical, horizontal), Point(vertical, -horizontal)),
        corner(Point(x + topX, y + 0), Point(-vertical, horizontal), Point(vertical, horizontal)),
    )
}
