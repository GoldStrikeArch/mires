// The parts of roughjs 4.6 that the package gets curve geometry from: the paths of lines, polygons and
// curves with their solid fill.

package excalidraw

import scala.collection.immutable.ArraySeq
import scala.collection.mutable
import scala.math.{pow, sqrt}

enum PathOp:
  case Move(point: Point)
  case LineTo(point: Point)
  case CurveTo(control1: Point, control2: Point, end: Point)

  def map(f: Point => Point): PathOp = this match
    case Move(point) => Move(f(point))
    case LineTo(point) => LineTo(f(point))
    case CurveTo(control1, control2, end) => CurveTo(f(control1), f(control2), f(end))

import PathOp.*

enum OpSet:
  case Path(ops: ArraySeq[PathOp])
  case FillPath(ops: ArraySeq[PathOp])

private val MaxRandomnessOffset = 2.0
private val Bowing = 1.0
private val CurveTightness = 0.0
private val FillShapeRoughnessGain = 0.8

final case class RoughOptions(
    seed: Int,
    roughness: Double,
    multiStroke: Boolean,
    preserveVertices: Boolean,
    fill: Boolean,
    random: SeededRandom,
):
  def offset(x: Double, gain: Double = 1): Double = roughness * gain * (random.next() * (x - -x) + -x)

  def jitter(point: Point, reach: Double): Point =
    Point(point.x + offset(reach), point.y + offset(reach))

final class Rough(o: RoughOptions):
  import OpSet.*

  def linearPath(points: ArraySeq[Point]): List[OpSet] = List(Path(linearOps(points, close = false)))

  def polygon(points: ArraySeq[Point]): List[OpSet] =
    val outline = linearOps(points, close = true)
    if o.fill then List(FillPath(solidFill(points)), Path(outline)) else List(Path(outline))

  def curve(points: ArraySeq[Point]): List[OpSet] =
    val outline = curveOps(points)
    if !o.fill || points.length < 3 then List(Path(outline))
    else
      val roughness = if o.roughness == 0 then 0.0 else o.roughness + FillShapeRoughnessGain
      val smooth = Rough(o.copy(multiStroke = false, roughness = roughness))
      List(FillPath(mergeShape(smooth.curveOps(points))), Path(outline))

  private def line(a: Point, b: Point, isOverlay: Boolean): List[PathOp] =
    val lengthSquared = pow(a.x - b.x, 2) + pow(a.y - b.y, 2)
    val length = sqrt(lengthSquared)
    val gain =
      if length < 200 then 1.0
      else if length > 500 then 0.4
      else -0.0016668 * length + 1.233334
    val full =
      if MaxRandomnessOffset * MaxRandomnessOffset * 100 > lengthSquared then length / 10 else MaxRandomnessOffset
    val reach = if isOverlay then full / 2 else full
    def jitter() = o.offset(reach, gain)
    def vertexJitter() = if o.preserveVertices then 0.0 else jitter()
    val diverge = 0.2 + o.random.next() * 0.2
    val bendX = o.offset(Bowing * MaxRandomnessOffset * (b.y - a.y) / 200, gain)
    val bendY = o.offset(Bowing * MaxRandomnessOffset * (a.x - b.x) / 200, gain)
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
    List(Move(start), CurveTo(control1, control2, end))

  private def doubleLine(a: Point, b: Point): List[PathOp] =
    val first = line(a, b, isOverlay = false)
    if o.multiStroke then first ++ line(a, b, isOverlay = true) else first

  private def linearOps(points: ArraySeq[Point], close: Boolean): ArraySeq[PathOp] =
    val ops = mutable.ArrayBuffer.empty[PathOp]
    for i <- 0 until points.length - 1 do ops ++= doubleLine(points(i), points(i + 1))
    if close && points.length > 2 then ops ++= doubleLine(points.last, points.head)
    ops.to(ArraySeq)

  private def curveOps(points: ArraySeq[Point]): ArraySeq[PathOp] =
    val first = curveWithOffset(points, 1 * (1 + o.roughness * 0.2))
    if !o.multiStroke then first
    else
      val second = Rough(o.copy(seed = o.seed + 1, random = SeededRandom(o.seed + 1)))
      first ++ second.curveWithOffset(points, 1.5 * (1 + o.roughness * 0.22))

  private def curveWithOffset(points: ArraySeq[Point], reach: Double): ArraySeq[PathOp] =
    val spline = mutable.ArrayBuffer(o.jitter(points.head, reach), o.jitter(points.head, reach))
    for i <- 1 until points.length do
      spline += o.jitter(points(i), reach)
      if i == points.length - 1 then spline += o.jitter(points(i), reach)
    splineOps(spline.to(ArraySeq))

  private def solidFill(points: ArraySeq[Point]): ArraySeq[PathOp] =
    points.zipWithIndex.map: (point, i) =>
      val corner = o.jitter(point, MaxRandomnessOffset)
      if i == 0 then Move(corner) else LineTo(corner)

/** A curve through all but the first and the last point. */
private def splineOps(points: ArraySeq[Point]): ArraySeq[PathOp] =
  val s = 1 - CurveTightness
  val ops = mutable.ArrayBuffer[PathOp](Move(points(1)))
  for i <- 1 until points.length - 2 do
    val point = points(i)
    val previous = points(i - 1)
    val next = points(i + 1)
    val afterNext = points(i + 2)
    ops += CurveTo(
      Point(point.x + (s * next.x - s * previous.x) / 6, point.y + (s * next.y - s * previous.y) / 6),
      Point(next.x + (s * point.x - s * afterNext.x) / 6, next.y + (s * point.y - s * afterNext.y) / 6),
      next,
    )
  ops.to(ArraySeq)

private def mergeShape(ops: ArraySeq[PathOp]): ArraySeq[PathOp] =
  ops.zipWithIndex.collect:
    case (op, 0) => op
    case (op: (LineTo | CurveTo), _) => op

/** The outline of a drawing. */
def pathOps(sets: List[OpSet]): ArraySeq[PathOp] =
  sets.collectFirst { case OpSet.Path(ops) => ops }.getOrElse(ArraySeq.empty)
