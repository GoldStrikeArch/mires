package program

import excalidraw.Element
import excalidraw.Kind
import excalidraw.Point
import excalidraw.Roundness
import excalidraw.StrokeStyle
import excalidraw.sizeOf
import kotlin.math.PI

val BACKGROUND_COLORS = listOf("transparent", "#a5d8ff", "#ffec99", "#b2f2bb80", "#ffffff00")

private val KINDS = listOf(
    Kind.RECTANGLE, Kind.RECTANGLE, Kind.DIAMOND, Kind.ELLIPSE, Kind.LINE, Kind.LINE, Kind.ARROW, Kind.FREEDRAW,
)

fun roundnessOf(kind: Kind) = if (kind == Kind.RECTANGLE) Roundness.ADAPTIVE else Roundness.PROPORTIONAL

/** Makes the elements a person draws: boxes, closed and open lines, arrows and pencil strokes. */
class Generator(private val random: Mulberry32, private val prefix: String, private val spread: Double) {
    private var created = 0

    // The random numbers are drawn in this order, and the element takes its own seed last.
    fun element(): Element {
        val kind = random.pick(KINDS)
        val id = "$prefix${created++}"
        val x = random.next() * spread
        val y = random.next() * spread
        val angle = if (random.isOneIn(3)) random.next() * PI * 2 else 0.0
        val backgroundColor = random.pick(BACKGROUND_COLORS)
        val strokeWidth = 1 + random.below(3)
        val strokeStyle = random.pick(StrokeStyle.entries)
        val roughness = random.below(3)
        val roundness = if (random.isOneIn(2)) roundnessOf(kind) else Roundness.SHARP
        val points = when (kind) {
            Kind.LINE -> {
                val closed = random.isOneIn(2)
                path((if (closed) 3 else 2) + random.below(4), 160.0, closed)
            }
            Kind.ARROW -> path(2 + random.below(3), 240.0, closed = false)
            Kind.FREEDRAW -> path(8 + random.below(24), 24.0, random.isOneIn(2))
            else -> emptyList()
        }
        val (width, height) =
            if (points.isEmpty()) Pair(10 + random.next() * 190, 10 + random.next() * 190) else sizeOf(points)
        return Element(
            id = id,
            kind = kind,
            x = x,
            y = y,
            width = width,
            height = height,
            angle = angle,
            backgroundColor = backgroundColor,
            strokeWidth = strokeWidth,
            strokeStyle = strokeStyle,
            roughness = roughness,
            roundness = roundness,
            points = points,
        )
    }

    private fun path(count: Int, reach: Double, closed: Boolean): List<Point> = buildList {
        add(Point.ORIGIN)
        repeat(count - 1) { add(last() + Point((random.next() - 0.5) * reach, (random.next() - 0.5) * reach)) }
        if (closed) add(Point.ORIGIN)
    }
}
