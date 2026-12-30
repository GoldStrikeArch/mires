// An element as line segments and curves, for hit tests: element/utils.ts and the collision part of
// element/shape.ts.

package excalidraw

import scala.collection.immutable.ArraySeq
import scala.collection.mutable
import scala.math.{abs, floor, max, min, pow, sqrt}

import PathOp.*

/** Boxes are in their unrotated position, and elements with points in their rotated one. */
final case class Shape(lines: ArraySeq[Segment], curves: ArraySeq[Curve])

/** Are the first and the last point close enough to close the path? */
def isLoop(points: ArraySeq[Point]): Boolean = points.length >= 3 && points.head.distance(points.last) <= 8

private def distanceSquared(a: Point, b: Point): Double = pow(a.x - b.x, 2) + pow(a.y - b.y, 2)

private def distanceToSegmentSquared(p: Point, v: Point, w: Point): Double =
  val length = distanceSquared(v, w)
  if length == 0 then distanceSquared(p, v)
  else
    val t = max(0, min(1, ((p.x - v.x) * (w.x - v.x) + (p.y - v.y) * (w.y - v.y)) / length))
    distanceSquared(p, v + (w - v) * t)

/** Ramer–Douglas–Peucker, from points-on-curve. */
private def simplify(points: ArraySeq[Point], epsilon: Double): ArraySeq[Point] =
  val kept = mutable.ArrayBuffer(points.head)
  def go(start: Int, end: Int): Unit =
    val first = points(start)
    val last = points(end - 1)
    var most = 0.0
    var farthest = 1
    for i <- start + 1 until end - 1 do
      val distance = distanceToSegmentSquared(points(i), first, last)
      if distance > most then
        most = distance
        farthest = i
    if sqrt(most) > epsilon then
      go(start, farthest + 1)
      go(farthest, end)
    else kept += last
  go(0, points.length)
  kept.to(ArraySeq)

object Shape:
  private val ProportionalRadius = 0.25
  private val AdaptiveRadius = 32.0
  private val cache = VersionCache[Shape]()

  /** The outline of an element, computed once for each version. An ellipse has none. */
  def of(element: Element): Shape =
    cache.getOrCompute(element):
      element.kind match
        case Kind.Line | Kind.Arrow | Kind.Freedraw => ofPath(element)
        case Kind.Diamond => ofDiamond(element)
        case Kind.Rectangle | Kind.Selection => ofRectangle(element)
        case Kind.Ellipse => Shape(ArraySeq.empty, ArraySeq.empty)

  private def cornerRadius(size: Double, element: Element): Double = element.roundness match
    case Roundness.Sharp => 0
    case Roundness.Adaptive if size > AdaptiveRadius / ProportionalRadius => AdaptiveRadius
    case _ => size * ProportionalRadius

  /** The path of an element with points, rotated but still relative to its position. */
  private def collisionOps(element: Element): ArraySeq[PathOp] =
    val points = element.points
    val position = element.position
    val center = Bounds.of(points.map(position + _)).center
    def rotated(point: Point) = (position + point).rotate(center, element.angle) - position
    def curve(through: ArraySeq[Point]) =
      val options = RoughOptions(
        seed = element.seed,
        roughness = 0,
        multiStroke = false,
        preserveVertices = true,
        fill = false,
        random = SeededRandom(element.seed),
      )
      pathOps(Rough(options).curve(through)).take(points.length).map(_.map(rotated))
    if element.kind == Kind.Freedraw then curve(simplify(points, 0.75))
    else if element.roundness != Roundness.Sharp then curve(points)
    else points.zipWithIndex.map((point, i) => if i == 0 then Move(rotated(point)) else LineTo(rotated(point)))

  private def ofPath(element: Element): Shape =
    val position = element.position
    val lines = mutable.ArrayBuffer.empty[Segment]
    val curves = mutable.ArrayBuffer.empty[Curve]
    collisionOps(element).foldLeft(Point.Origin): (previous, op) =>
      op match
        case Move(point) => point
        case LineTo(point) =>
          lines += Segment(position + previous, position + point)
          point
        case CurveTo(control1, control2, end) =>
          curves += Curve(position + previous, position + control1, position + control2, position + end)
          end
    Shape(lines.to(ArraySeq), curves.to(ArraySeq))

  /** The sides that join four corner curves, which are in order around the shape. */
  private def withSides(a: Curve, b: Curve, c: Curve, d: Curve): Shape =
    Shape(
      ArraySeq(Segment(a.end, b.start), Segment(b.end, c.start), Segment(c.end, d.start), Segment(d.end, a.start)),
      ArraySeq(a, b, c, d),
    )

  private def ofRectangle(element: Element): Shape =
    val rounded = cornerRadius(min(element.width, element.height), element)
    val radius = if rounded == 0 then 0.01 else rounded
    val Point(left, top) = element.position
    val right = left + element.width
    val bottom = top + element.height
    // From one end of a corner two thirds of the way to its vertex.
    def corner(start: Point, vertex: Point, end: Point) =
      def towards(point: Point) =
        Point(point.x + 2.0 / 3 * (vertex.x - point.x), point.y + 2.0 / 3 * (vertex.y - point.y))
      Curve(start, towards(start), towards(end), end)
    withSides(
      corner(Point(left, top + radius), Point(left, top), Point(left + radius, top)),
      corner(Point(right - radius, top), Point(right, top), Point(right, top + radius)),
      corner(Point(right, bottom - radius), Point(right, bottom), Point(right - radius, bottom)),
      corner(Point(left + radius, bottom), Point(left, bottom), Point(left, bottom - radius)),
    )

  private def ofDiamond(element: Element): Shape =
    import element.{height, width, x, y}
    // One more, because roughjs could not draw a 0.
    val topX = floor(width / 2) + 1
    val rightY = floor(height / 2) + 1
    def radius(side: Double) =
      if element.roundness == Roundness.Sharp then side * 0.01 else cornerRadius(abs(side), element)
    val vertical = radius(topX)
    val horizontal = radius(rightY)
    def corner(vertex: Point, from: Point, to: Point) = Curve(vertex + from, vertex, vertex, vertex + to)
    withSides(
      corner(Point(x + width, y + rightY), Point(-vertical, -horizontal), Point(-vertical, horizontal)),
      corner(Point(x + topX, y + height), Point(vertical, -horizontal), Point(-vertical, -horizontal)),
      corner(Point(x + 0, y + rightY), Point(vertical, horizontal), Point(vertical, -horizontal)),
      corner(Point(x + topX, y + 0), Point(-vertical, horizontal), Point(vertical, horizontal)),
    )
