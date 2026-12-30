// element/collision.ts and element/distance.ts: is a point on or in an element?

package excalidraw

import kotlin.math.max

fun isHit(element: Element, point: Point, threshold: Double): Boolean {
    // The box rules out almost every element before the exact test.
    val (minX, minY, maxX, maxY) = unrotatedBoundsOf(element)
    val margin = Bounds(minX - threshold, minY - threshold, maxX + threshold, maxY + threshold)
    val center = Bounds(minX, minY, maxX, maxY).center
    return point.rotate(center, -element.angle) in margin &&
        ((testsInside(element) && isInside(element, point)) || distance(element, point) <= threshold)
}

/** Is the element filled, so that a hit inside counts? */
private fun testsInside(element: Element) =
    element.kind != Kind.ARROW && !element.isTransparent && (!element.hasPoints || isLoop(element.points))

/** Counts how often a ray from the point crosses the outline: an odd number means inside. */
private fun isInside(element: Element, point: Point): Boolean {
    if (element.hasPoints && !isLoop(element.points)) return false
    val bounds = boundsOf(element)
    if (point !in bounds) return false
    val center = bounds.middle
    val fromCenter = point - center
    val direction = if (fromCenter.magnitudeSquared() < 0.1 * 0.1) Point(0.0, 1.0) else fromCenter
    val away = direction.normalize() * (max(element.width, element.height) * 2) + center
    val hits = intersections(element, Segment(point, away))
    val distinct = hits.filterIndexed { i, hit -> hits.indexOfFirst { it.isNear(hit) } == i }
    return distinct.size % 2 == 1
}

private fun ovalOf(element: Element) = Oval(boundsOf(element).center, element.width / 2, element.height / 2)

/** From the point to the outline. A box stays unrotated and the point turns the other way. */
private fun distance(element: Element, point: Point): Double {
    if (element.hasPoints) return distance(shapeOf(element), point)
    val unrotated = point.rotate(boundsOf(element).center, -element.angle)
    return if (element.kind == Kind.ELLIPSE) ovalOf(element).distance(unrotated)
    else distance(shapeOf(element), unrotated)
}

private fun distance(shape: Shape, point: Point): Double =
    (shape.lines.map { it.distance(point) } + shape.curves.map { it.distance(point) }).min()

private fun intersections(element: Element, segment: Segment): List<Point> {
    val bounds = boundsOf(element)
    if (!segment.bounds().intersects(bounds)) return emptyList()
    if (element.hasPoints) return intersections(shapeOf(element), segment)
    val center = bounds.center
    val angle = element.angle
    val unrotated = Segment(segment.start.rotate(center, -angle), segment.end.rotate(center, -angle))
    val hits = if (element.kind == Kind.ELLIPSE) ovalOf(element).intersections(unrotated)
    else intersections(shapeOf(element), unrotated)
    return hits.map { it.rotate(center, angle) }
}

private fun intersections(shape: Shape, segment: Segment): List<Point> {
    val bounds = segment.bounds()
    val onLines = shape.lines.mapNotNull { it.intersection(segment) }
    // The bounds are the cheap check.
    val onCurves = shape.curves.filter { it.bounds().intersects(bounds) }.mapNotNull { it.intersection(segment) }
    return onLines + onCurves
}
