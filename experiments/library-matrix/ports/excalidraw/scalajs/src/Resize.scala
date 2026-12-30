// The single-element half of element/resizeElements.ts.

package excalidraw

import scala.collection.immutable.ArraySeq
import scala.math.{abs, cos, max, min, signum, sin}

object Resize:
  private enum Anchor:
    case TopLeft, TopRight, BottomLeft, BottomRight, Center, EastSide, WestSide, NorthSide, SouthSide

  private def rescale(points: ArraySeq[Point], size: Double, normalize: Boolean)(
      get: Point => Double,
      set: (Point, Double) => Point,
  ): ArraySeq[Point] =
    val coordinates = points.map(get)
    val least = coordinates.foldLeft(Double.PositiveInfinity)(min)
    val extent = coordinates.foldLeft(Double.NegativeInfinity)(max) - least
    val scale = if extent == 0 then 1.0 else size / extent
    var nextLeast = Double.PositiveInfinity
    val scaled = points.map: point =>
      val value = get(point) * scale
      if value < nextLeast then nextLeast = value
      set(point, value)
    // Lines of two points stay where they are.
    if !normalize || scaled.length == 2 then scaled
    else
      val translation = least - nextLeast
      scaled.map(point => set(point, get(point) + translation))

  def rescaledPoints(element: Element, width: Double, height: Double, normalize: Boolean): ArraySeq[Point] =
    val points = rescale(element.points, height, normalize)(_.y, (point, y) => point.copy(y = y))
    rescale(points, width, normalize)(_.x, (point, x) => point.copy(x = x))

  /** The bounds that an element would have with another size, without its rotation. */
  private def resizedCoords(element: Element, width: Double, height: Double): Bounds =
    val Point(x, y) = element.position
    if !element.hasPoints then Bounds(x, y, x + width, y + height)
    else
      val points = rescaledPoints(element, width, height, normalize = true)
      val bounds =
        if element.kind == Kind.Freedraw then Bounds.of(points)
        else
          val rough = Rough(ElementBounds.roughOptions(element))
          val drawing =
            if element.roundness == Roundness.Sharp then rough.linearPath(points) else rough.curve(points)
          ElementBounds.ofCurves(pathOps(drawing))(identity)
      bounds.translate(x, y)

  private def anchorOf(handle: Handle, modifiers: Modifiers): Anchor =
    import modifiers.keepRatio
    if modifiers.fromCenter then Anchor.Center
    else
      handle match
        case Handle.N => if keepRatio then Anchor.SouthSide else Anchor.BottomRight
        case Handle.E => if keepRatio then Anchor.WestSide else Anchor.TopLeft
        case Handle.S => if keepRatio then Anchor.NorthSide else Anchor.TopLeft
        case Handle.W => if keepRatio then Anchor.EastSide else Anchor.BottomRight
        case Handle.NE => Anchor.BottomLeft
        case Handle.NW => Anchor.BottomRight
        case Handle.SE => Anchor.TopLeft
        case Handle.SW => Anchor.TopRight

  /** Where the corner of a rotated element goes, so that the anchor stays in place. */
  private def resizedOrigin(
      anchor: Anchor,
      corner: Point,
      original: Element,
      newW: Double,
      newH: Double,
  ): Point =
    val Point(x, y) = corner
    val oldW = original.width
    val oldH = original.height
    val s = sin(original.angle)
    val c = cos(original.angle)
    anchor match
      case Anchor.TopLeft =>
        Point(
          x + (oldW - newW) / 2 + (newW - oldW) / 2 * c + (oldH - newH) / 2 * s,
          y + (oldH - newH) / 2 + (newW - oldW) / 2 * s + (newH - oldH) / 2 * c,
        )
      case Anchor.TopRight =>
        Point(
          x + (oldW - newW) / 2 * (c + 1) + (oldH - newH) / 2 * s,
          y + (oldH - newH) / 2 + (oldW - newW) / 2 * s + (newH - oldH) / 2 * c,
        )
      case Anchor.BottomLeft =>
        Point(
          x + (oldW - newW) / 2 * (1 - c) + (newH - oldH) / 2 * s,
          y + (oldH - newH) / 2 * (c + 1) + (newW - oldW) / 2 * s,
        )
      case Anchor.BottomRight =>
        Point(
          x + (oldW - newW) / 2 * (c + 1) + (newH - oldH) / 2 * s,
          y + (oldH - newH) / 2 * (c + 1) + (oldW - newW) / 2 * s,
        )
      case Anchor.Center => Point(x - (newW - oldW) / 2, y - (newH - oldH) / 2)
      case Anchor.EastSide =>
        Point(x + (oldW - newW) / 2 * (c + 1), y + (oldW - newW) / 2 * s + (oldH - newH) / 2)
      case Anchor.WestSide =>
        Point(x + (oldW - newW) / 2 * (1 - c), y + (newW - oldW) / 2 * s + (oldH - newH) / 2)
      case Anchor.NorthSide =>
        Point(x + (oldW - newW) / 2 + (oldH - newH) / 2 * s, y + (newH - oldH) / 2 * (c - 1))
      case Anchor.SouthSide =>
        Point(x + (oldW - newW) / 2 + (newH - oldH) / 2 * s, y + (oldH - newH) / 2 * (c + 1))

  /** The size that puts the dragged edge under the pointer. */
  private def sizeAtPointer(
      latest: Element,
      original: Element,
      handle: Handle,
      pointer: Point,
      modifiers: Modifiers,
  ): (Double, Double) =
    val start = resizedCoords(original, original.width, original.height)
    val Point(x, y) = pointer.rotate(start.middle, -original.angle)
    val current = resizedCoords(latest, latest.width, latest.height)
    val nextWidth =
      if handle.movesWest then start.maxX - x
      else if handle.movesEast then x - start.minX
      else start.width
    val nextHeight =
      if handle.movesNorth then start.maxY - y
      else if handle.movesSouth then y - start.minY
      else start.height
    val scaledWidth = latest.width * (nextWidth / current.width)
    val scaledHeight = latest.height * (nextHeight / current.height)
    val (width, height) =
      if modifiers.fromCenter then (2 * scaledWidth - original.width, 2 * scaledHeight - original.height)
      else (scaledWidth, scaledHeight)
    if !modifiers.keepRatio then (width, height)
    else
      val widthRatio = abs(width) / original.width
      val heightRatio = abs(height) / original.height
      if handle.isCorner then
        val ratio = max(widthRatio, heightRatio)
        (original.width * ratio * signum(width), original.height * ratio * signum(height))
      else (width * heightRatio, height * widthRatio)

  def one(scene: Scene, latest: Element, original: Element, handle: Handle, pointer: Point, modifiers: Modifiers): Unit =
    val (width, height) = sizeAtPointer(latest, original, handle, pointer, modifiers)
    val position = original.position
    val corner = if original.isLinear then ElementBounds.of(original).topLeft else position
    val resized = resizedOrigin(anchorOf(handle, modifiers), corner, original, width, height)
    val rescaled =
      Option.when(original.hasPoints)(rescaledPoints(original, width, height, normalize = true))
    val (origin, points) = rescaled match
      case Some(points) if original.isLinear =>
        // Lines keep their first point at the position.
        val first = points.head
        (resized + (position - corner) + first, Some(points.map(_ - first)))
      case points => (resized, points)
    val x = if width < 0 then origin.x + width else origin.x
    val y = if height < 0 then origin.y + height else origin.y
    if width != 0 && height != 0 && x.isFinite && y.isFinite then
      scene.mutate(
        latest,
        Update(x = Some(x), y = Some(y), width = Some(abs(width)), height = Some(abs(height)), points = points),
      )
