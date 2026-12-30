// The parts of roughjs 4.6 that the package gets curve geometry from: the paths of lines, polygons and
// curves with their solid fill.

package excalidraw

import kotlin.math.pow
import kotlin.math.sqrt

sealed interface PathOp {
    data class Move(val point: Point) : PathOp
    data class LineTo(val point: Point) : PathOp
    data class CurveTo(val control1: Point, val control2: Point, val end: Point) : PathOp

    fun map(f: (Point) -> Point): PathOp = when (this) {
        is Move -> Move(f(point))
        is LineTo -> LineTo(f(point))
        is CurveTo -> CurveTo(f(control1), f(control2), f(end))
    }
}

sealed interface OpSet {
    class Path(val ops: List<PathOp>) : OpSet
    class FillPath(val ops: List<PathOp>) : OpSet
}

private const val MAX_RANDOMNESS_OFFSET = 2.0
private const val BOWING = 1.0
private const val CURVE_TIGHTNESS = 0.0
private const val FILL_SHAPE_ROUGHNESS_GAIN = 0.8

data class RoughOptions(
    val seed: Int,
    val roughness: Double,
    val multiStroke: Boolean,
    val preserveVertices: Boolean,
    val fill: Boolean,
    val random: SeededRandom = SeededRandom(seed),
) {
    fun offset(x: Double, gain: Double = 1.0) = roughness * gain * (random.next() * (x - -x) + -x)

    fun jitter(point: Point, reach: Double) = Point(point.x + offset(reach), point.y + offset(reach))
}

class Rough(private val o: RoughOptions) {
    fun linearPath(points: List<Point>): List<OpSet> = listOf(OpSet.Path(linearOps(points, close = false)))

    fun polygon(points: List<Point>): List<OpSet> {
        val outline = linearOps(points, close = true)
        return if (o.fill) listOf(OpSet.FillPath(solidFill(points)), OpSet.Path(outline)) else listOf(OpSet.Path(outline))
    }

    fun curve(points: List<Point>): List<OpSet> {
        val outline = curveOps(points)
        if (!o.fill || points.size < 3) return listOf(OpSet.Path(outline))
        val roughness = if (o.roughness == 0.0) 0.0 else o.roughness + FILL_SHAPE_ROUGHNESS_GAIN
        val smooth = Rough(o.copy(multiStroke = false, roughness = roughness))
        return listOf(OpSet.FillPath(mergeShape(smooth.curveOps(points))), OpSet.Path(outline))
    }

    private fun line(a: Point, b: Point, isOverlay: Boolean): List<PathOp> {
        val lengthSquared = (a.x - b.x).pow(2) + (a.y - b.y).pow(2)
        val length = sqrt(lengthSquared)
        val gain = when {
            length < 200 -> 1.0
            length > 500 -> 0.4
            else -> -0.0016668 * length + 1.233334
        }
        val full =
            if (MAX_RANDOMNESS_OFFSET * MAX_RANDOMNESS_OFFSET * 100 > lengthSquared) length / 10
            else MAX_RANDOMNESS_OFFSET
        val reach = if (isOverlay) full / 2 else full
        fun jitter() = o.offset(reach, gain)
        fun vertexJitter() = if (o.preserveVertices) 0.0 else jitter()
        val diverge = 0.2 + o.random.next() * 0.2
        val bendX = o.offset(BOWING * MAX_RANDOMNESS_OFFSET * (b.y - a.y) / 200, gain)
        val bendY = o.offset(BOWING * MAX_RANDOMNESS_OFFSET * (a.x - b.x) / 200, gain)
        val start = Point(a.x + vertexJitter(), a.y + vertexJitter())
        val control1 = Point(
            bendX + a.x + (b.x - a.x) * diverge + jitter(),
            bendY + a.y + (b.y - a.y) * diverge + jitter(),
        )
        val control2 = Point(
            bendX + a.x + 2 * (b.x - a.x) * diverge + jitter(),
            bendY + a.y + 2 * (b.y - a.y) * diverge + jitter(),
        )
        val end = Point(b.x + vertexJitter(), b.y + vertexJitter())
        return listOf(PathOp.Move(start), PathOp.CurveTo(control1, control2, end))
    }

    private fun doubleLine(a: Point, b: Point): List<PathOp> {
        val first = line(a, b, isOverlay = false)
        return if (o.multiStroke) first + line(a, b, isOverlay = true) else first
    }

    private fun linearOps(points: List<Point>, close: Boolean): List<PathOp> = buildList {
        for (i in 0..<points.lastIndex) addAll(doubleLine(points[i], points[i + 1]))
        if (close && points.size > 2) addAll(doubleLine(points.last(), points.first()))
    }

    private fun curveOps(points: List<Point>): List<PathOp> {
        val first = curveWithOffset(points, 1 * (1 + o.roughness * 0.2))
        if (!o.multiStroke) return first
        val seed = o.seed + 1
        val second = Rough(o.copy(seed = seed, random = SeededRandom(seed)))
        return first + second.curveWithOffset(points, 1.5 * (1 + o.roughness * 0.22))
    }

    private fun curveWithOffset(points: List<Point>, reach: Double): List<PathOp> {
        val spline = mutableListOf(o.jitter(points.first(), reach), o.jitter(points.first(), reach))
        for (i in 1..points.lastIndex) {
            spline += o.jitter(points[i], reach)
            if (i == points.lastIndex) spline += o.jitter(points[i], reach)
        }
        return splineOps(spline)
    }

    private fun solidFill(points: List<Point>): List<PathOp> = points.mapIndexed { i, point ->
        val corner = o.jitter(point, MAX_RANDOMNESS_OFFSET)
        if (i == 0) PathOp.Move(corner) else PathOp.LineTo(corner)
    }
}

/** A curve through all but the first and the last point. */
private fun splineOps(points: List<Point>): List<PathOp> = buildList {
    val s = 1 - CURVE_TIGHTNESS
    add(PathOp.Move(points[1]))
    for (i in 1..<points.size - 2) {
        val point = points[i]
        val previous = points[i - 1]
        val next = points[i + 1]
        val afterNext = points[i + 2]
        add(
            PathOp.CurveTo(
                Point(point.x + (s * next.x - s * previous.x) / 6, point.y + (s * next.y - s * previous.y) / 6),
                Point(next.x + (s * point.x - s * afterNext.x) / 6, next.y + (s * point.y - s * afterNext.y) / 6),
                next,
            ),
        )
    }
}

private fun mergeShape(ops: List<PathOp>): List<PathOp> = ops.filterIndexed { i, op -> i == 0 || op !is PathOp.Move }

/** The outline of a drawing. */
fun pathOps(sets: List<OpSet>): List<PathOp> = sets.firstNotNullOfOrNull { (it as? OpSet.Path)?.ops } ?: emptyList()
