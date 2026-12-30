// Ellipses of @excalidraw/math.

package excalidraw

import scala.math.{abs, hypot, max, min, pow, signum, sqrt}

final case class Oval(center: Point, halfWidth: Double, halfHeight: Double):
  def distance(point: Point): Double =
    val a = halfWidth
    val b = halfHeight
    val translated = point + center * -1
    val px = abs(translated.x)
    val py = abs(translated.y)
    var tx = 0.707
    var ty = 0.707
    for _ <- 0 until 3 do
      val ex = (a * a - b * b) * pow(tx, 3) / a
      val ey = (b * b - a * a) * pow(ty, 3) / b
      val r = hypot(b * ty - ey, a * tx - ex)
      val qx = px - ex
      val qy = py - ey
      val q = hypot(qy, qx)
      val x = min(1, max(0, (qx * r / q + ex) / a))
      val y = min(1, max(0, (qy * r / q + ey) / b))
      val t = hypot(y, x)
      tx = x / t
      ty = y / t
    translated.distance(Point(a * tx * signum(translated.x), b * ty * signum(translated.y)))

  def intersections(segment: Segment): Seq[Point] =
    val direction = segment.end - segment.start
    val offset = segment.start - center
    def scaled(v: Point) = Point(v.x / (halfWidth * halfWidth), v.y / (halfHeight * halfHeight))
    val a = direction.dot(scaled(direction))
    val b = direction.dot(scaled(offset))
    val c = offset.dot(scaled(offset)) - 1
    val d = b * b - a * c
    val hits =
      if d > 0 then Seq((-b - sqrt(d)) / a, (-b + sqrt(d)) / a)
      else if d == 0 then Seq(-b / a)
      else Seq.empty
    hits.filter(t => t >= 0 && t <= 1).map(t => segment.start + direction * t)
