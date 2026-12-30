package program

import excalidraw.*

import scala.collection.immutable.ArraySeq
import scala.collection.mutable
import scala.math.Pi

/** Makes the elements a person draws: boxes, closed and open lines, arrows and pencil strokes. */
final class Generator(random: Mulberry32, prefix: String, spread: Double):
  private var created = 0

  def element(): Element =
    val kind = random.pick(Generator.Kinds)
    val id = prefix + created
    created += 1
    // Arguments are evaluated in order, and the seed is made after them.
    val base = (width: Double, height: Double, points: ArraySeq[Point], style: Style) =>
      Element(
        id = id,
        kind = kind,
        x = style.x,
        y = style.y,
        width = width,
        height = height,
        angle = style.angle,
        backgroundColor = style.backgroundColor,
        strokeWidth = style.strokeWidth,
        strokeStyle = style.strokeStyle,
        roughness = style.roughness,
        roundness = style.roundness,
        points = points,
      )
    val style = Style(
      x = random.next() * spread,
      y = random.next() * spread,
      angle = if random.isOneIn(3) then random.next() * Pi * 2 else 0,
      backgroundColor = random.pick(Generator.Colors),
      strokeWidth = 1 + random.below(3),
      strokeStyle = random.pick(Generator.StrokeStyles),
      roughness = random.below(3),
      roundness = if random.isOneIn(2) then Generator.roundnessOf(kind) else Roundness.Sharp,
    )
    def ofPoints(points: ArraySeq[Point]) =
      val (width, height) = sizeOf(points)
      base(width, height, points, style)
    kind match
      case Kind.Line =>
        val closed = random.isOneIn(2)
        ofPoints(path((if closed then 3 else 2) + random.below(4), 160, closed))
      case Kind.Arrow => ofPoints(path(2 + random.below(3), 240, closed = false))
      case Kind.Freedraw => ofPoints(path(8 + random.below(24), 24, random.isOneIn(2)))
      case _ => base(10 + random.next() * 190, 10 + random.next() * 190, ArraySeq.empty, style)

  private final case class Style(
      x: Double,
      y: Double,
      angle: Double,
      backgroundColor: String,
      strokeWidth: Int,
      strokeStyle: StrokeStyle,
      roughness: Int,
      roundness: Roundness,
  )

  private def path(count: Int, reach: Double, closed: Boolean): ArraySeq[Point] =
    val points = mutable.ArrayBuffer(Point.Origin)
    for _ <- 1 until count do
      points += points.last + Point((random.next() - 0.5) * reach, (random.next() - 0.5) * reach)
    if closed then points += Point.Origin
    points.to(ArraySeq)

object Generator:
  import Kind.*

  val Colors: ArraySeq[String] = ArraySeq("transparent", "#a5d8ff", "#ffec99", "#b2f2bb80", "#ffffff00")
  private val Kinds = ArraySeq(Rectangle, Rectangle, Diamond, Ellipse, Line, Line, Arrow, Freedraw)
  private val StrokeStyles = ArraySeq(StrokeStyle.Solid, StrokeStyle.Dashed, StrokeStyle.Dotted)

  def roundnessOf(kind: Kind): Roundness =
    if kind == Rectangle then Roundness.Adaptive else Roundness.Proportional
