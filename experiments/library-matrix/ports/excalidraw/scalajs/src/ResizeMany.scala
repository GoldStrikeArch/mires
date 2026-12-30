// The other half of element/resizeElements.ts: resizes a whole selection.

package excalidraw

import scala.collection.immutable.ArraySeq
import scala.math.{abs, max, signum}

def resize(
    scene: Scene,
    elements: ArraySeq[Element],
    originals: ElementMap,
    handle: Handle,
    pointer: Point,
    modifiers: Modifiers,
): Unit = elements match
  case ArraySeq(latest) => originals.get(latest.id).foreach(Resize.one(scene, latest, _, handle, pointer, modifiers))
  case _ => ResizeMany(scene, withOriginals(elements, originals), handle, pointer, modifiers)

private object ResizeMany:
  def apply(
      scene: Scene,
      targets: ArraySeq[(Element, Element)],
      handle: Handle,
      pointer: Point,
      modifiers: Modifiers,
  ): Unit =
    val bounds = ElementBounds.common(targets.map(_._2))
    val anchor = fixedPoint(bounds, handle, modifiers)
    val (pointerWidth, nextHeight) = sizeAtPointer(bounds, handle, pointer, anchor, modifiers)
    if pointerWidth != 0 && nextHeight != 0 then
      val ratio = bounds.width / bounds.height
      val nextWidth =
        if modifiers.keepRatio && abs(pointerWidth / nextHeight - ratio) > 0.001 then nextHeight * ratio
        else pointerWidth
      val (scaleX, scaleY) =
        scales(targets, handle, modifiers, abs(nextWidth) / bounds.width, abs(nextHeight) / bounds.height)
      val flipX = (handle.movesEast && pointer.x < anchor.x) || (handle.movesWest && pointer.x > anchor.x)
      val flipY = (handle.movesSouth && pointer.y < anchor.y) || (handle.movesNorth && pointer.y > anchor.y)
      val factorX = if flipX then -1 else 1
      val factorY = if flipY then -1 else 1
      def update(original: Element): Update =
        val width = original.width * scaleX
        val height = original.height * scaleY
        // A box has its position at the other corner once it is mirrored.
        val shiftX = if flipX && !original.hasPoints then width else 0.0
        val shiftY = if flipY && !original.hasPoints then height else 0.0
        Update(
          x = Some(anchor.x + factorX * ((original.x - anchor.x) * scaleX + shiftX)),
          y = Some(anchor.y + factorY * ((original.y - anchor.y) * scaleY + shiftY)),
          width = Some(width),
          height = Some(height),
          angle = Some(normalizeAngle(original.angle * factorX * factorY)),
          points = Option.when(original.hasPoints):
            Resize.rescaledPoints(original, width * factorX, height * factorY, normalize = false),
        )
      val updates = targets.map((latest, original) => latest -> update(original))
      for (latest, update) <- updates do scene.mutate(latest, update)
      scene.triggerUpdate()

  /** The point on the other side of the selection, which does not move. */
  private def fixedPoint(bounds: Bounds, handle: Handle, modifiers: Modifiers): Point =
    if modifiers.fromCenter then bounds.middle
    else
      val center = bounds.center
      Point(
        if handle.movesEast then bounds.minX
        else if handle.movesWest then bounds.maxX
        else center.x,
        if handle.movesSouth then bounds.minY
        else if handle.movesNorth then bounds.maxY
        else center.y,
      )

  /** The size of the whole selection under the pointer. */
  private def sizeAtPointer(
      bounds: Bounds,
      handle: Handle,
      pointer: Point,
      anchor: Point,
      modifiers: Modifiers,
  ): (Double, Double) =
    val factor = if modifiers.fromCenter then 2 else 1
    val reach = pointer - anchor
    if modifiers.keepRatio then
      val scale = max(abs(reach.x) / bounds.width, abs(reach.y) / bounds.height) * factor
      (bounds.width * scale * signum(reach.x), bounds.height * scale * signum(reach.y))
    else
      (
        if handle.isHorizontal then abs(reach.x) * factor else bounds.width,
        if handle.isVertical then abs(reach.y) * factor else bounds.height,
      )

  /** The factors for both sides. Rotated and grouped elements keep their ratio. */
  private def scales(
      targets: ArraySeq[(Element, Element)],
      handle: Handle,
      modifiers: Modifiers,
      ratioX: Double,
      ratioY: Double,
  ): (Double, Double) =
    val keepsRatio =
      modifiers.keepRatio || targets.exists((latest, _) => latest.angle != 0 || latest.groupIds.nonEmpty)
    if keepsRatio then
      val scale =
        if handle.isCorner then max(ratioX, ratioY)
        else if handle.isHorizontal then ratioX
        else ratioY
      (scale, scale)
    else (if handle.isHorizontal then ratioX else 1, if handle.isVertical then ratioY else 1)
