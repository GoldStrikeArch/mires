// Cubic Bézier curves of @excalidraw/math, and their bounds from element/bounds.ts.

package excalidraw

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt

private fun blend(t: Double, a: Double, b: Double, c: Double, d: Double) =
    (1 - t).pow(3) * a + 3 * (1 - t).pow(2) * t * b + 3 * (1 - t) * t.pow(2) * c + t.pow(3) * d

private fun isUnit(t: Double) = t >= 0 && t <= 1

class Curve(val start: Point, private val control1: Point, private val control2: Point, val end: Point) {
    private fun at(t: Double) = Point(
        blend(t, start.x, control1.x, control2.x, end.x),
        blend(t, start.y, control1.y, control2.y, end.y),
    )

    fun bounds(): Bounds {
        val (minX, maxX) = range(start.x, control1.x, control2.x, end.x)
        val (minY, maxY) = range(start.y, control1.y, control2.y, end.y)
        return Bounds(minX, minY, maxX, maxY)
    }

    fun distance(point: Point) = point.distance(closestPoint(point))

    /** The first point that the search finds, if any. */
    fun intersection(segment: Segment): Point? {
        val difference = { t: Double, s: Double -> at(t) - (segment.start + (segment.end - segment.start) * s) }
        return listOf(0.5, 0.2, 0.8).firstNotNullOfOrNull { guess ->
            solve(difference, guess, 0.0)?.let { (t, s) -> if (isUnit(t) && isUnit(s)) at(t) else null }
        }
    }

    private fun closestPoint(point: Point): Point {
        val tolerance = 1e-3
        val maxSteps = 30.0
        fun distanceAt(t: Double) = point.distance(at(t))

        var closest = 0
        var least = Double.POSITIVE_INFINITY
        for (step in 0..<30) {
            val distance = distanceAt(step / maxSteps)
            if (distance < least) {
                least = distance
                closest = step
            }
        }
        // A binary search for the minimum between the neighbors of the closest step.
        var low = max((closest - 1) / maxSteps, 0.0)
        var high = min((closest + 1) / maxSteps, 1.0)
        var middle = low
        while (high - low > tolerance) {
            middle = (high + low) / 2
            if (distanceAt(middle - tolerance) < distanceAt(middle + tolerance)) high = middle else low = middle
        }
        return at(middle)
    }
}

/** The partial derivatives of [f], by central differences. */
private inline fun gradient(f: (Double, Double) -> Double, t: Double, s: Double): Pair<Double, Double> {
    val delta = 1e-6
    return Pair(
        (f(t + delta, s) - f(t - delta, s)) / (2 * delta),
        (f(t, s + delta) - f(t, s - delta)) / (2 * delta),
    )
}

/** Newton's method for a zero of [f] near `(startT, startS)`. */
private fun solve(f: (Double, Double) -> Point, startT: Double, startS: Double): Pair<Double, Double>? {
    var t = startT
    var s = startS
    repeat(10) {
        val value = f(t, s)
        val (xt, xs) = gradient({ a, b -> f(a, b).x }, t, s)
        val (yt, ys) = gradient({ a, b -> f(a, b).y }, t, s)
        val determinant = xt * ys - xs * yt
        if (determinant == 0.0) return null
        t += ys / determinant * -value.x + -xs / determinant * -value.y
        s += -yt / determinant * -value.x + xt / determinant * -value.y
        val next = f(t, s)
        if (max(abs(next.x), abs(next.y)) < 1e-3) return Pair(t, s)
    }
    return null
}

/** The values of one coordinate at its turning points. */
private fun extremes(p0: Double, p1: Double, p2: Double, p3: Double): List<Double> {
    val i = p1 - p0
    val j = p2 - p1
    val k = p3 - p2
    val a = 3 * i - 6 * j + 3 * k
    val b = 6 * j - 6 * i
    val c = 3 * i
    val discriminant = b * b - 4 * a * c
    val turningPoints = when {
        discriminant < 0 -> emptyList()
        a == 0.0 -> listOf(-c / b)
        else -> listOf((-b + sqrt(discriminant)) / (2 * a), (-b - sqrt(discriminant)) / (2 * a))
    }
    return turningPoints.filter(::isUnit).map { t -> blend(t, p0, p1, p2, p3) }
}

private fun range(p0: Double, p1: Double, p2: Double, p3: Double): Pair<Double, Double> =
    extremes(p0, p1, p2, p3).fold(Pair(min(p0, p3), max(p0, p3))) { (low, high), value ->
        Pair(min(low, value), max(high, value))
    }
