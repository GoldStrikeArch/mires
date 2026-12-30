// Ellipses of @excalidraw/math.

package excalidraw

import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sign
import kotlin.math.sqrt

class Oval(private val center: Point, private val halfWidth: Double, private val halfHeight: Double) {
    fun distance(point: Point): Double {
        val a = halfWidth
        val b = halfHeight
        val translated = point + center * -1.0
        val px = abs(translated.x)
        val py = abs(translated.y)
        var tx = 0.707
        var ty = 0.707
        repeat(3) {
            val ex = (a * a - b * b) * tx.pow(3) / a
            val ey = (b * b - a * a) * ty.pow(3) / b
            val r = hypot(b * ty - ey, a * tx - ex)
            val qx = px - ex
            val qy = py - ey
            val q = hypot(qy, qx)
            val x = min(1.0, max(0.0, (qx * r / q + ex) / a))
            val y = min(1.0, max(0.0, (qy * r / q + ey) / b))
            val t = hypot(y, x)
            tx = x / t
            ty = y / t
        }
        return translated.distance(Point(a * tx * sign(translated.x), b * ty * sign(translated.y)))
    }

    fun intersections(segment: Segment): List<Point> {
        val direction = segment.end - segment.start
        val offset = segment.start - center
        fun scaled(v: Point) = Point(v.x / (halfWidth * halfWidth), v.y / (halfHeight * halfHeight))
        val a = direction.dot(scaled(direction))
        val b = direction.dot(scaled(offset))
        val c = offset.dot(scaled(offset)) - 1
        val d = b * b - a * c
        val hits = when {
            d > 0 -> listOf((-b - sqrt(d)) / a, (-b + sqrt(d)) / a)
            d == 0.0 -> listOf(-b / a)
            else -> emptyList()
        }
        return hits.filter { t -> t >= 0 && t <= 1 }.map { t -> segment.start + direction * t }
    }
}
