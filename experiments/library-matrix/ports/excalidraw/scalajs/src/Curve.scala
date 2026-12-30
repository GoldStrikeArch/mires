// Cubic Bézier curves of @excalidraw/math, and their bounds from element/bounds.ts.

package excalidraw

import scala.annotation.tailrec
import scala.math.{abs, max, min, pow, sqrt}

private def blend(t: Double, a: Double, b: Double, c: Double, d: Double): Double =
  pow(1 - t, 3) * a + 3 * pow(1 - t, 2) * t * b + 3 * (1 - t) * pow(t, 2) * c + pow(t, 3) * d

private def isUnit(t: Double): Boolean = t >= 0 && t <= 1

final case class Curve(start: Point, control1: Point, control2: Point, end: Point):
  def at(t: Double): Point =
    Point(blend(t, start.x, control1.x, control2.x, end.x), blend(t, start.y, control1.y, control2.y, end.y))

  def bounds: Bounds =
    val (minX, maxX) = range(start.x, control1.x, control2.x, end.x)
    val (minY, maxY) = range(start.y, control1.y, control2.y, end.y)
    Bounds(minX, minY, maxX, maxY)

  def distance(point: Point): Double = point.distance(closestPoint(point))

  /** The first point that the search finds, if any. */
  def intersection(segment: Segment): Option[Point] =
    def difference(t: Double, s: Double) = at(t) - (segment.start + (segment.end - segment.start) * s)
    Iterator(0.5, 0.2, 0.8)
      .flatMap(guess => solve(difference, guess, 0))
      .collectFirst { case (t, s) if isUnit(t) && isUnit(s) => at(t) }

  private def closestPoint(point: Point): Point =
    val tolerance = 1e-3
    val maxSteps = 30.0
    def distanceAt(t: Double) = point.distance(at(t))

    var closest = 0
    var least = Double.PositiveInfinity
    for step <- 0 until 30 do
      val distance = distanceAt(step / maxSteps)
      if distance < least then
        least = distance
        closest = step

    // A binary search for the minimum between the neighbors of the closest step.
    @tailrec
    def search(low: Double, high: Double, middle: Double): Double =
      if high - low <= tolerance then middle
      else
        val middle = (high + low) / 2
        if distanceAt(middle - tolerance) < distanceAt(middle + tolerance) then search(low, middle, middle)
        else search(middle, high, middle)

    val low = max((closest - 1) / maxSteps, 0)
    at(search(low, min((closest + 1) / maxSteps, 1), low))

/** The partial derivatives of `f`, by central differences. */
private def gradient(f: (Double, Double) => Double, t: Double, s: Double): (Double, Double) =
  val delta = 1e-6
  ((f(t + delta, s) - f(t - delta, s)) / (2 * delta), (f(t, s + delta) - f(t, s - delta)) / (2 * delta))

/** Newton's method for a zero of `f` near `(t, s)`. */
@tailrec
private def solve(f: (Double, Double) => Point, t: Double, s: Double, steps: Int = 10): Option[(Double, Double)] =
  if steps == 0 then None
  else
    val value = f(t, s)
    val (xt, xs) = gradient((t, s) => f(t, s).x, t, s)
    val (yt, ys) = gradient((t, s) => f(t, s).y, t, s)
    val determinant = xt * ys - xs * yt
    if determinant == 0 then None
    else
      val nextT = t + (ys / determinant * -value.x + -xs / determinant * -value.y)
      val nextS = s + (-yt / determinant * -value.x + xt / determinant * -value.y)
      val next = f(nextT, nextS)
      if max(abs(next.x), abs(next.y)) < 1e-3 then Some((nextT, nextS)) else solve(f, nextT, nextS, steps - 1)

/** The values of one coordinate at its turning points. */
private def extremes(p0: Double, p1: Double, p2: Double, p3: Double): List[Double] =
  val i = p1 - p0
  val j = p2 - p1
  val k = p3 - p2
  val a = 3 * i - 6 * j + 3 * k
  val b = 6 * j - 6 * i
  val c = 3 * i
  val discriminant = b * b - 4 * a * c
  val turningPoints =
    if discriminant < 0 then Nil
    else if a == 0 then List(-c / b)
    else List((-b + sqrt(discriminant)) / (2 * a), (-b - sqrt(discriminant)) / (2 * a))
  turningPoints.filter(isUnit).map(blend(_, p0, p1, p2, p3))

private def range(p0: Double, p1: Double, p2: Double, p3: Double): (Double, Double) =
  extremes(p0, p1, p2, p3).foldLeft((min(p0, p3), max(p0, p3))):
    case ((low, high), value) => (min(low, value), max(high, value))
