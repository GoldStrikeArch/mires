// core/calculate and core/position: between grid units and pixels.
package gridlayout

import scala.scalajs.js

def clamp(value: Double, lower: Double, upper: Double): Double = math.max(math.min(value, upper), lower)

/** JavaScript's rounding, for any double: Scala's `math.round` goes through Long. */
def round(value: Double): Double = js.Dynamic.global.Math.round(value).asInstanceOf[Double]

def columnWidth(cols: Double, containerWidth: Double, margin: Double, padding: Double): Double =
  (containerWidth - margin * (cols - 1) - padding * 2) / cols

def unitsToPixels(units: Double, unitSize: Double, margin: Double): Double =
  if units.isFinite then round(unitSize * units + math.max(0, units - 1) * margin) else units

extension (geometry: Geometry)
  def colWidth: Double =
    columnWidth(geometry.cols, geometry.containerWidth, geometry.margin.x, geometry.containerPadding.x)

  /** Where an item is while nothing moves it. A gap between neighbours is always one margin wide,
    * whatever the rounding.
    */
  def restingRect(x: Double, y: Double, w: Double, h: Double): Rect =
    import geometry.{containerPadding, margin, rowHeight}
    def span(units: Double, start: Double, length: Double, unitSize: Double, margin: Double, padding: Double): Double =
      val size = unitsToPixels(length, unitSize, margin)
      if !length.isFinite then size
      else
        val gap = round((unitSize + margin) * (units + length) + padding) - start - size
        if gap != margin then size + (gap - margin) else size
    val colWidth = geometry.colWidth
    val top = round((rowHeight + margin.y) * y + containerPadding.y)
    val left = round((colWidth + margin.x) * x + containerPadding.x)
    val width = span(x, left, w, colWidth, margin.x, containerPadding.x)
    val height = span(y, top, h, rowHeight, margin.y, containerPadding.y)
    val isRtl = geometry.direction == Direction.Rtl
    Rect(if isRtl then round(geometry.containerWidth) - left - width else left, top, width, height)

  /** The rect of an item that follows the pointer. */
  def draggedRect(at: Point, w: Double, h: Double): Rect = Rect(
    round(at.left),
    round(at.top),
    unitsToPixels(w, geometry.colWidth, geometry.margin.x),
    unitsToPixels(h, geometry.rowHeight, geometry.margin.y)
  )

  def cellAt(at: Point, w: Double): Cell =
    import geometry.{containerPadding, margin}
    val colWidth = geometry.colWidth
    val logicalLeft = geometry.direction match
      case Direction.Rtl => geometry.containerWidth - at.left - unitsToPixels(w, colWidth, margin.x)
      case Direction.Ltr => at.left
    Cell(
      round((logicalLeft - containerPadding.x) / (colWidth + margin.x)),
      round((at.top - containerPadding.y) / (geometry.rowHeight + margin.y))
    )

  def sizeOf(rect: Rect): GridSize =
    import geometry.margin
    GridSize(
      math.max(1, round((rect.width + margin.x) / (geometry.colWidth + margin.x))),
      math.max(1, round((rect.height + margin.y) / (geometry.rowHeight + margin.y)))
    )

def roundedRect(rect: Rect): Rect = Rect(round(rect.left), round(rect.top), round(rect.width), round(rect.height))

def resizeInDirection(handle: Handle, current: Rect, size: Extent, containerWidth: Double): Rect =
  var left = current.left
  var top = current.top
  var width = size.width
  var height = size.height
  if handle.isEast then
    if current.left + width > containerWidth then width = current.width
    left = math.max(0, left)
  else if handle.isWest then
    val right = current.left + current.width
    left = right - width
    if left < 0 then
      left = 0
      width = right
    top = math.max(0, top)
  if handle.isNorth then top = current.top - (height - current.height)
  if handle.isNorth || handle.isSouth then
    if top < 0 then height = current.height
    top = math.max(0, top)
  Rect(left, top, width, height)

/** Inline styles by property name. */
type Style = js.Dictionary[String]

enum StrategyKind:
  case Transform, Absolute

final class PositionStrategy(
    val kind: StrategyKind,
    val calcStyle: Rect => Style,
    val scale: Double = 1,
    val calcDragPosition: Option[(Point, Point) => Point] = None
)

object PositionStrategy:
  private def transformStyle(rect: Rect): Style =
    val translate = s"translate(${rect.left}px,${rect.top}px)"
    js.Dictionary(
      "transform" -> translate,
      "WebkitTransform" -> translate,
      "MozTransform" -> translate,
      "msTransform" -> translate,
      "OTransform" -> translate,
      "width" -> s"${rect.width}px",
      "height" -> s"${rect.height}px",
      "position" -> "absolute"
    )

  private def topLeftStyle(rect: Rect): Style = js.Dictionary(
    "top" -> s"${rect.top}px",
    "left" -> s"${rect.left}px",
    "width" -> s"${rect.width}px",
    "height" -> s"${rect.height}px",
    "position" -> "absolute"
  )

  val Transform = PositionStrategy(StrategyKind.Transform, transformStyle)
  val Absolute = PositionStrategy(StrategyKind.Absolute, topLeftStyle)

  def scaled(scale: Double): PositionStrategy =
    def dragPosition(client: Point, offset: Point) =
      Point((client.left - offset.left) / scale, (client.top - offset.top) / scale)
    PositionStrategy(StrategyKind.Transform, transformStyle, scale, Some(dragPosition))
