// Elements, and the two ways to change one: in place, and as a new version.

package excalidraw

import scala.collection.immutable.ArraySeq
import scala.collection.mutable

/** The random generator of roughjs, which the package also takes its nonces from. A seed is never 0,
  * where roughjs would fall back to Math.random.
  */
final class SeededRandom(var seed: Int):
  def next(): Double =
    seed *= 48271
    (seed & Int.MaxValue) / 2147483648.0

object Nonces:
  private val random = SeededRandom(1)
  def reseed(seed: Int): Unit = random.seed = seed

  /** `randomInteger` of @excalidraw/common: a new seed or version nonce. */
  def next(): Int = (random.next() * 2147483648.0).toInt

enum Kind(val name: String):
  case Rectangle extends Kind("rectangle")
  case Diamond extends Kind("diamond")
  case Ellipse extends Kind("ellipse")
  case Line extends Kind("line")
  case Arrow extends Kind("arrow")
  case Freedraw extends Kind("freedraw")
  case Selection extends Kind("selection")

enum StrokeStyle(val name: String):
  case Solid extends StrokeStyle("solid")
  case Dashed extends StrokeStyle("dashed")
  case Dotted extends StrokeStyle("dotted")

/** The package's roundness types; `Sharp` is its null. */
enum Roundness(val code: Int):
  case Sharp extends Roundness(0)
  case Proportional extends Roundness(2)
  case Adaptive extends Roundness(3)

/** An element that the scene, its maps and a gesture share. A gesture changes geometry in place, and
  * a reordering the index; any other change makes a new element. Elements are compared with `eq`.
  */
final case class Element(
    id: String,
    kind: Kind,
    var x: Double,
    var y: Double,
    var width: Double,
    var height: Double,
    var angle: Double = 0,
    strokeColor: String = "#1e1e1e",
    backgroundColor: String = "transparent",
    fillStyle: String = "solid",
    strokeWidth: Int = 2,
    strokeStyle: StrokeStyle = StrokeStyle.Solid,
    roughness: Int = 1,
    opacity: Int = 100,
    roundness: Roundness = Roundness.Sharp,
    groupIds: ArraySeq[String] = ArraySeq.empty,
    var index: Option[String] = None,
    seed: Int = Nonces.next(),
    var version: Int = 1,
    var versionNonce: Int = 0,
    isDeleted: Boolean = false,
    /** Relative to the position; empty for boxes. */
    var points: ArraySeq[Point] = ArraySeq.empty,
):
  def position: Point = Point(x, y)
  def isLinear: Boolean = kind == Kind.Line || kind == Kind.Arrow
  def hasPoints: Boolean = isLinear || kind == Kind.Freedraw

  def isTransparent: Boolean =
    (backgroundColor.length == 5 && backgroundColor.endsWith("0")) ||
      (backgroundColor.length == 9 && backgroundColor.endsWith("00")) ||
      backgroundColor == "transparent"

  /** A copy that shares no list with the element. */
  def deepCopy: Element = copy(groupIds = groupIds.map(identity), points = points.map(_.copy()))

  /** `mutateElement`: changes the element itself, and its version if anything is different. Only
    * gestures and the order use it, and they change nothing but geometry and the index.
    */
  def mutate(update: Update): Unit =
    var isChanged = false
    def set(value: Option[Double], current: Double)(assign: Double => Unit): Unit =
      for next <- value if next != current do
        assign(next)
        isChanged = true
    val size = update.points.map(sizeOf)
    set(update.x, x)(x = _)
    set(update.y, y)(y = _)
    set(update.width.orElse(size.map(_._1)), width)(width = _)
    set(update.height.orElse(size.map(_._2)), height)(height = _)
    set(update.angle, angle)(angle = _)
    for next <- update.points if !samePoints(points, next) do
      points = next
      isChanged = true
    if update.index.isDefined && update.index != index then
      index = update.index
      isChanged = true
    if isChanged then
      version += 1
      versionNonce = Nonces.next()

  /** `newElementWith`: a new version of the element, or the element itself without a change. */
  def updated(update: Update): Element =
    if !update.changes(this) then this
    else
      copy(
        x = update.x.getOrElse(x),
        y = update.y.getOrElse(y),
        width = update.width.getOrElse(width),
        height = update.height.getOrElse(height),
        angle = update.angle.getOrElse(angle),
        points = update.points.getOrElse(points),
        backgroundColor = update.backgroundColor.getOrElse(backgroundColor),
        strokeWidth = update.strokeWidth.getOrElse(strokeWidth),
        roundness = update.roundness.getOrElse(roundness),
        groupIds = update.groupIds.getOrElse(groupIds),
        index = update.index.orElse(index),
        isDeleted = update.isDeleted.getOrElse(isDeleted),
        version = update.version.getOrElse(version + 1),
        versionNonce = update.versionNonce.getOrElse(Nonces.next()),
      )

/** Some properties of an element: a change to it, or one side of a delta. */
final case class Update(
    x: Option[Double] = None,
    y: Option[Double] = None,
    width: Option[Double] = None,
    height: Option[Double] = None,
    angle: Option[Double] = None,
    points: Option[ArraySeq[Point]] = None,
    backgroundColor: Option[String] = None,
    strokeWidth: Option[Int] = None,
    roundness: Option[Roundness] = None,
    groupIds: Option[ArraySeq[String]] = None,
    index: Option[String] = None,
    isDeleted: Option[Boolean] = None,
    version: Option[Int] = None,
    versionNonce: Option[Int] = None,
):
  /** Lists and a roundness count as a change even when they are equal, as objects do in the package. */
  def changes(element: Element): Boolean =
    x.exists(_ != element.x) ||
      y.exists(_ != element.y) ||
      width.exists(_ != element.width) ||
      height.exists(_ != element.height) ||
      angle.exists(_ != element.angle) ||
      points.isDefined ||
      backgroundColor.exists(_ != element.backgroundColor) ||
      strokeWidth.exists(_ != element.strokeWidth) ||
      roundness.exists(_ != Roundness.Sharp || element.roundness != Roundness.Sharp) ||
      groupIds.isDefined ||
      (index.isDefined && index != element.index) ||
      isDeleted.exists(_ != element.isDeleted) ||
      version.exists(_ != element.version) ||
      versionNonce.exists(_ != element.versionNonce)

/** Like the package, never looks at the first point. */
private def samePoints(a: ArraySeq[Point], b: ArraySeq[Point]): Boolean =
  a.length == b.length && (a.length - 1).to(1, -1).forall(i => a(i) == b(i))

/** The width and the height of the box around the points. */
def sizeOf(points: Iterable[Point]): (Double, Double) =
  val bounds = Bounds.of(points)
  (bounds.width, bounds.height)

/** Elements by id, in the order of insertion. */
type ElementMap = mutable.LinkedHashMap[String, Element]

def toMap(elements: Iterable[Element]): ElementMap =
  mutable.LinkedHashMap.from(elements.iterator.map(element => element.id -> element))
