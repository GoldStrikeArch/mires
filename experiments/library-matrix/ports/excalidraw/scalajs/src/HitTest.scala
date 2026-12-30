// element/collision.ts and element/distance.ts: is a point on or in an element?

package excalidraw

import scala.math.{max, min}

object HitTest:
  def hits(element: Element, point: Point, threshold: Double): Boolean =
    // The box rules out almost every element before the exact test.
    val box = ElementBounds.unrotated(element)
    val margin =
      Bounds(box.minX - threshold, box.minY - threshold, box.maxX + threshold, box.maxY + threshold)
    margin.contains(point.rotate(box.center, -element.angle)) &&
      ((testsInside(element) && isInside(element, point)) || distance(element, point) <= threshold)

  /** Is the element filled, so that a hit inside counts? */
  private def testsInside(element: Element): Boolean =
    element.kind != Kind.Arrow && !element.isTransparent && (!element.hasPoints || isLoop(element.points))

  /** Counts how often a ray from the point crosses the outline: an odd number means inside. */
  private def isInside(element: Element, point: Point): Boolean =
    val bounds = ElementBounds.of(element)
    if (element.hasPoints && !isLoop(element.points)) || !bounds.contains(point) then false
    else
      val center = bounds.middle
      val fromCenter = point - center
      val direction = if fromCenter.magnitudeSquared < 0.1 * 0.1 then Point(0, 1) else fromCenter
      val away = direction.normalize * (max(element.width, element.height) * 2) + center
      val hits = intersections(element, Segment(point, away))
      val distinct = hits.zipWithIndex.count((hit, i) => hits.indexWhere(_.isNear(hit)) == i)
      distinct % 2 == 1

  private def oval(element: Element): Oval =
    Oval(ElementBounds.of(element).center, element.width / 2, element.height / 2)

  /** From the point to the outline. A box stays unrotated and the point turns the other way. */
  private def distance(element: Element, point: Point): Double =
    if element.hasPoints then distance(Shape.of(element), point)
    else
      val unrotated = point.rotate(ElementBounds.of(element).center, -element.angle)
      if element.kind == Kind.Ellipse then oval(element).distance(unrotated)
      else distance(Shape.of(element), unrotated)

  private def distance(shape: Shape, point: Point): Double =
    (shape.lines.map(_.distance(point)) ++ shape.curves.map(_.distance(point))).foldLeft(Double.PositiveInfinity)(min)

  private def intersections(element: Element, segment: Segment): Seq[Point] =
    val bounds = ElementBounds.of(element)
    if !segment.bounds.intersects(bounds) then Seq.empty
    else if element.hasPoints then intersections(Shape.of(element), segment)
    else
      val center = bounds.center
      val angle = element.angle
      val unrotated = Segment(segment.start.rotate(center, -angle), segment.end.rotate(center, -angle))
      val hits =
        if element.kind == Kind.Ellipse then oval(element).intersections(unrotated)
        else intersections(Shape.of(element), unrotated)
      hits.map(_.rotate(center, angle))

  private def intersections(shape: Shape, segment: Segment): Seq[Point] =
    val bounds = segment.bounds
    val onLines = shape.lines.flatMap(_.intersection(segment))
    // The bounds are the cheap check.
    val onCurves = shape.curves.filter(_.bounds.intersects(bounds)).flatMap(_.intersection(segment))
    onLines ++ onCurves
