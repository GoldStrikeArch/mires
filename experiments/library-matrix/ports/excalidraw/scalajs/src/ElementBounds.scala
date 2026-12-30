// element/bounds.ts: where an element is, with and without its rotation.

package excalidraw

import scala.collection.immutable.ArraySeq
import scala.math.{cos, hypot, max, min, sin}

import PathOp.*

object ElementBounds:
  private val rotatedCache = VersionCache[Bounds]()
  private val unrotatedCache = VersionCache[Bounds]()

  def of(element: Element): Bounds = rotatedCache.getOrCompute(element)(calculate(element, element.angle))

  def unrotated(element: Element): Bounds =
    if element.angle == 0 then of(element) else unrotatedCache.getOrCompute(element)(calculate(element, 0))

  def common(elements: Iterable[Element]): Bounds =
    if elements.isEmpty then Bounds(0, 0, 0, 0)
    else elements.foldLeft(Bounds.Empty)((bounds, element) => bounds.union(of(element)))

  /** `getElementAbsoluteCoords`: the box before rotation. */
  def coords(element: Element): Bounds =
    import element.{height, width, x, y}
    if element.hasPoints then Bounds.of(element.points).translate(x, y) else Bounds(x, y, x + width, y + height)

  /** The point that the element rotates around. */
  private def pivot(element: Element, coords: Bounds): Point =
    if element.hasPoints then coords.middle
    else Point(element.x + element.width / 2, element.y + element.height / 2)

  def roughOptions(element: Element): RoughOptions =
    val maxSize = max(element.width, element.height)
    val minSize = min(element.width, element.height)
    val roughness = element.roughness.toDouble
    // Small elements get less roughness.
    val keeps = (minSize >= 20 && maxSize >= 50) ||
      (minSize >= 15 && element.roundness != Roundness.Sharp && element.kind == Kind.Line) ||
      maxSize >= 50
    RoughOptions(
      seed = element.seed,
      roughness = if keeps then roughness else min(roughness / (if maxSize < 10 then 3 else 2), 2.5),
      multiStroke = element.strokeStyle == StrokeStyle.Solid,
      preserveVertices = element.roughness < 2,
      fill = element.kind == Kind.Line && isLoop(element.points) && element.backgroundColor != "transparent",
      random = SeededRandom(element.seed),
    )

  /** The bounds of the curves in a path. */
  def ofCurves(ops: ArraySeq[PathOp])(transform: Point => Point): Bounds =
    var current = Point.Origin
    ops.foldLeft(Bounds.Empty): (bounds, op) =>
      op match
        case Move(point) =>
          current = point
          bounds
        case LineTo(_) => bounds
        case CurveTo(control1, control2, end) =>
          val curve = Curve(transform(current), transform(control1), transform(control2), transform(end))
          current = end
          bounds.union(curve.bounds)

  private def ofLinear(element: Element, pivot: Point, angle: Double): Bounds =
    val options = roughOptions(element)
    val rough = Rough(options)
    val drawing =
      if element.roundness != Roundness.Sharp then rough.curve(element.points)
      else if options.fill then rough.polygon(element.points)
      else rough.linearPath(element.points)
    val position = element.position
    ofCurves(pathOps(drawing))(point => (position + point).rotate(pivot, angle))

  private def calculate(element: Element, angle: Double): Bounds =
    val box = coords(element)
    val center = pivot(element, box)
    def rotated(x: Double, y: Double) = Point(x, y).rotate(center, angle)
    element.kind match
      case Kind.Freedraw =>
        val pivot = center - element.position
        Bounds.of(element.points.map(_.rotate(pivot, angle))).translate(element.x, element.y)
      case Kind.Line | Kind.Arrow => ofLinear(element, center, angle)
      case Kind.Diamond =>
        Bounds.of(
          ArraySeq(
            rotated(center.x, box.minY),
            rotated(center.x, box.maxY),
            rotated(box.minX, center.y),
            rotated(box.maxX, center.y),
          )
        )
      case Kind.Ellipse =>
        val w = (box.maxX - box.minX) / 2
        val h = (box.maxY - box.minY) / 2
        val halfWidth = hypot(w * cos(angle), h * sin(angle))
        val halfHeight = hypot(h * cos(angle), w * sin(angle))
        Bounds(center.x - halfWidth, center.y - halfHeight, center.x + halfWidth, center.y + halfHeight)
      case Kind.Rectangle | Kind.Selection =>
        Bounds.of(
          ArraySeq(
            rotated(box.minX, box.minY),
            rotated(box.minX, box.maxY),
            rotated(box.maxX, box.maxY),
            rotated(box.maxX, box.minY),
          )
        )
