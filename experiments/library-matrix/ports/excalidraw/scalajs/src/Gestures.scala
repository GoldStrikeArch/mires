// What a pointer does to the selected elements: element/dragElements.ts without snapping, and the
// rotation in element/resizeElements.ts.

package excalidraw

import scala.collection.immutable.ArraySeq
import scala.math.{atan2, Pi}
import scala.scalajs.js

/** The eight handles around a selection. */
enum Handle:
  case N, S, E, W, NE, NW, SE, SW

  def movesEast: Boolean = this == E || this == NE || this == SE
  def movesWest: Boolean = this == W || this == NW || this == SW
  def movesNorth: Boolean = this == N || this == NE || this == NW
  def movesSouth: Boolean = this == S || this == SE || this == SW
  def isHorizontal: Boolean = movesEast || movesWest
  def isVertical: Boolean = movesNorth || movesSouth
  def isCorner: Boolean = isHorizontal && isVertical

/** The modifier keys. */
final case class Modifiers(discreteAngle: Boolean, fromCenter: Boolean, keepRatio: Boolean)

/** The elements with what they were when the gesture began. */
def withOriginals(elements: ArraySeq[Element], originals: ElementMap): ArraySeq[(Element, Element)] =
  elements.flatMap(element => originals.get(element.id).map(element -> _))

/** Moves the elements by an offset from where the gesture found them. */
def drag(
    scene: Scene,
    elements: ArraySeq[Element],
    originals: ElementMap,
    offset: Point,
    gridSize: Option[Double],
): Unit =
  // js.Math.round rounds a half up.
  def toGrid(value: Double) = gridSize.fold(value)(size => js.Math.round(value / size) * size)
  val placed = withOriginals(elements, originals)
  val bounds = ElementBounds.common(placed.map(_._2))
  val dx = toGrid(bounds.minX + offset.x) - bounds.minX
  val dy = toGrid(bounds.minY + offset.y) - bounds.minY
  for (element, original) <- placed do
    scene.mutate(element, Update(x = Some(original.x + dx), y = Some(original.y + dy)))

private val DiscreteStep = Pi / 12

private def angleTo(pointer: Point, center: Point, modifiers: Modifiers): Double =
  val angle = 5 * Pi / 2 + atan2(pointer.y - center.y, pointer.x - center.x)
  if modifiers.discreteAngle then
    val shifted = angle + DiscreteStep / 2
    shifted - shifted % DiscreteStep
  else angle

def rotate(
    scene: Scene,
    elements: ArraySeq[Element],
    originals: ElementMap,
    pointer: Point,
    center: Point,
    modifiers: Modifiers,
): Unit = elements match
  case ArraySeq(element) =>
    val angle = angleTo(pointer, ElementBounds.coords(element).middle, modifiers)
    scene.mutate(element, Update(angle = Some(normalizeAngle(angle))))
  case _ =>
    val centerAngle = angleTo(pointer, center, modifiers)
    for element <- elements do
      val from = ElementBounds.coords(element).middle
      val originalAngle = originals.get(element.id).fold(element.angle)(_.angle)
      val to = from.rotate(center, centerAngle + originalAngle - element.angle)
      val update = Update(
        x = Some(element.x + (to.x - from.x)),
        y = Some(element.y + (to.y - from.y)),
        angle = Some(normalizeAngle(centerAngle + originalAngle)),
      )
      scene.mutate(element, update)
    scene.triggerUpdate()
