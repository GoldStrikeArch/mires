// Points, boxes and segments of @excalidraw/math.

package excalidraw

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

private const val PRECISION = 10e-5
private const val FULL_TURN = 2 * PI

/** A point, or a vector between two points. */
data class Point(val x: Double, val y: Double) {
    operator fun plus(other: Point) = Point(x + other.x, y + other.y)
    operator fun minus(other: Point) = Point(x - other.x, y - other.y)
    operator fun times(factor: Double) = Point(x * factor, y * factor)
    fun dot(other: Point) = x * other.x + y * other.y
    fun magnitudeSquared() = dot(this)
    fun center(other: Point) = Point((x + other.x) / 2, (y + other.y) / 2)
    fun distance(other: Point) = hypot(other.x - x, other.y - y)

    /** The equality of numbers. That of the data class tells 0 from -0. */
    fun isSame(other: Point) = x == other.x && y == other.y
    fun isNear(other: Point) = abs(x - other.x) < PRECISION && abs(y - other.y) < PRECISION

    fun normalize(): Point {
        val magnitude = sqrt(magnitudeSquared())
        return if (magnitude == 0.0) ORIGIN else Point(x / magnitude, y / magnitude)
    }

    fun rotate(center: Point, angle: Double): Point {
        val dx = x - center.x
        val dy = y - center.y
        return Point(
            dx * cos(angle) - dy * sin(angle) + center.x,
            dx * sin(angle) + dy * cos(angle) + center.y,
        )
    }

    companion object {
        val ORIGIN = Point(0.0, 0.0)
    }
}

fun normalizeAngle(angle: Double) = if (angle < 0) angle % FULL_TURN + FULL_TURN else angle % FULL_TURN

/** An axis-aligned box. */
data class Bounds(val minX: Double, val minY: Double, val maxX: Double, val maxY: Double) {
    val width get() = maxX - minX
    val height get() = maxY - minY
    val topLeft get() = Point(minX, minY)
    val bottomRight get() = Point(maxX, maxY)

    /** The center as the package computes it from bounds. */
    val center get() = Point(minX + width / 2, minY + height / 2)

    /** The center of two corners, which rounds differently. */
    val middle get() = topLeft.center(bottomRight)

    fun extend(point: Point) =
        Bounds(min(minX, point.x), min(minY, point.y), max(maxX, point.x), max(maxY, point.y))

    fun union(other: Bounds) =
        Bounds(min(minX, other.minX), min(minY, other.minY), max(maxX, other.maxX), max(maxY, other.maxY))

    fun translate(x: Double, y: Double) = Bounds(minX + x, minY + y, maxX + x, maxY + y)

    operator fun contains(point: Point) =
        point.x <= maxX && point.x >= minX && point.y <= maxY && point.y >= minY

    fun intersects(other: Bounds) =
        minX < other.maxX && maxX > other.minX && minY < other.maxY && maxY > other.minY

    companion object {
        val EMPTY = Bounds(
            Double.POSITIVE_INFINITY, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.NEGATIVE_INFINITY,
        )

        fun of(points: Iterable<Point>) = points.fold(EMPTY, Bounds::extend)
    }
}

class Segment(val start: Point, val end: Point) {
    fun bounds() = Bounds(min(start.x, end.x), min(start.y, end.y), max(start.x, end.x), max(start.y, end.y))

    fun distance(point: Point): Double {
        val direction = end - start
        val lengthSquared = direction.magnitudeSquared()
        val along = if (lengthSquared == 0.0) -1.0 else (point - start).dot(direction) / lengthSquared
        val nearest = when {
            along < 0 -> start
            along > 1 -> end
            else -> start + direction * along
        }
        return sqrt((point - nearest).magnitudeSquared())
    }

    fun intersection(other: Segment): Point? =
        lineIntersection(other)?.takeIf { point -> other.passes(point) && passes(point) }

    private fun passes(point: Point) = distance(point) < PRECISION

    /** Where the infinite lines through two segments meet. */
    private fun lineIntersection(other: Segment): Point? {
        val a1 = end.y - start.y
        val b1 = start.x - end.x
        val a2 = other.end.y - other.start.y
        val b2 = other.start.x - other.end.x
        val d = a1 * b2 - a2 * b1
        if (d == 0.0) return null
        val c1 = a1 * start.x + b1 * start.y
        val c2 = a2 * other.start.x + b2 * other.start.y
        return Point((c1 * b2 - c2 * b1) / d, (a1 * c2 - a2 * c1) / d)
    }
}
