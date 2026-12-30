// Points, boxes and segments of @excalidraw/math.

package excalidraw

import scala.math.{abs, cos, hypot, max, min, sin, sqrt, Pi}

val Precision = 10e-5
val FullTurn = 2 * Pi

/** A point, or a vector between two points. */
final case class Point(x: Double, y: Double):
  def +(other: Point): Point = Point(x + other.x, y + other.y)
  def -(other: Point): Point = Point(x - other.x, y - other.y)
  def *(factor: Double): Point = Point(x * factor, y * factor)
  def dot(other: Point): Double = x * other.x + y * other.y
  def magnitudeSquared: Double = dot(this)
  def center(other: Point): Point = Point((x + other.x) / 2, (y + other.y) / 2)
  def distance(other: Point): Double = hypot(other.x - x, other.y - y)
  def isNear(other: Point): Boolean = abs(x - other.x) < Precision && abs(y - other.y) < Precision

  def normalize: Point =
    val magnitude = sqrt(magnitudeSquared)
    if magnitude == 0 then Point.Origin else Point(x / magnitude, y / magnitude)

  def rotate(center: Point, angle: Double): Point =
    val dx = x - center.x
    val dy = y - center.y
    Point(dx * cos(angle) - dy * sin(angle) + center.x, dx * sin(angle) + dy * cos(angle) + center.y)

object Point:
  val Origin: Point = Point(0, 0)

def normalizeAngle(angle: Double): Double =
  if angle < 0 then angle % FullTurn + FullTurn else angle % FullTurn

/** An axis-aligned box. */
final case class Bounds(minX: Double, minY: Double, maxX: Double, maxY: Double):
  def extend(point: Point): Bounds =
    Bounds(min(minX, point.x), min(minY, point.y), max(maxX, point.x), max(maxY, point.y))
  def union(other: Bounds): Bounds =
    Bounds(min(minX, other.minX), min(minY, other.minY), max(maxX, other.maxX), max(maxY, other.maxY))
  def translate(x: Double, y: Double): Bounds = Bounds(minX + x, minY + y, maxX + x, maxY + y)
  def width: Double = maxX - minX
  def height: Double = maxY - minY
  def topLeft: Point = Point(minX, minY)
  def bottomRight: Point = Point(maxX, maxY)

  /** The center as the package computes it from bounds. */
  def center: Point = Point(minX + width / 2, minY + height / 2)

  /** The center of two corners, which rounds differently. */
  def middle: Point = topLeft.center(bottomRight)

  def contains(point: Point): Boolean =
    point.x <= maxX && point.x >= minX && point.y <= maxY && point.y >= minY
  def intersects(other: Bounds): Boolean =
    minX < other.maxX && maxX > other.minX && minY < other.maxY && maxY > other.minY

object Bounds:
  val Empty: Bounds =
    Bounds(Double.PositiveInfinity, Double.PositiveInfinity, Double.NegativeInfinity, Double.NegativeInfinity)
  def of(points: Iterable[Point]): Bounds = points.foldLeft(Empty)(_.extend(_))

final case class Segment(start: Point, end: Point):
  def bounds: Bounds =
    Bounds(min(start.x, end.x), min(start.y, end.y), max(start.x, end.x), max(start.y, end.y))

  def distance(point: Point): Double =
    val direction = end - start
    val lengthSquared = direction.magnitudeSquared
    val along = if lengthSquared == 0 then -1.0 else (point - start).dot(direction) / lengthSquared
    val nearest =
      if along < 0 then start
      else if along > 1 then end
      else start + direction * along
    sqrt((point - nearest).magnitudeSquared)

  def intersection(other: Segment): Option[Point] =
    lineIntersection(other).filter(point => other.passes(point) && passes(point))

  private def passes(point: Point): Boolean = distance(point) < Precision

  /** Where the infinite lines through two segments meet. */
  private def lineIntersection(other: Segment): Option[Point] =
    val a1 = end.y - start.y
    val b1 = start.x - end.x
    val a2 = other.end.y - other.start.y
    val b2 = other.start.x - other.end.x
    val d = a1 * b2 - a2 * b1
    Option.when(d != 0):
      val c1 = a1 * start.x + b1 * start.y
      val c2 = a2 * other.start.x + b2 * other.start.y
      Point((c1 * b2 - c2 * b1) / d, (a1 * c2 - a2 * c1) / d)
