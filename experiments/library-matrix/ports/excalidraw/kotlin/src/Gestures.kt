// What a pointer does to the selected elements: element/dragElements.ts without snapping, and the
// rotation in element/resizeElements.ts.

package excalidraw

import kotlin.math.PI
import kotlin.math.atan2
import kotlin.math.roundToInt

/** The eight handles around a selection. */
enum class Handle(val movesNorth: Boolean, val movesSouth: Boolean, val movesEast: Boolean, val movesWest: Boolean) {
    N(true, false, false, false),
    S(false, true, false, false),
    E(false, false, true, false),
    W(false, false, false, true),
    NE(true, false, true, false),
    NW(true, false, false, true),
    SE(false, true, true, false),
    SW(false, true, false, true);

    val isHorizontal get() = movesEast || movesWest
    val isVertical get() = movesNorth || movesSouth
    val isCorner get() = isHorizontal && isVertical
}

/** The modifier keys. */
class Modifiers(val discreteAngle: Boolean, val fromCenter: Boolean, val keepRatio: Boolean)

/** An element, and what it was when the gesture began. */
class Target(val latest: Element, val original: Element)

fun withOriginals(elements: List<Element>, originals: ElementMap): List<Target> =
    elements.mapNotNull { element -> originals[element.id]?.let { Target(element, it) } }

/** Moves the elements by an offset from where the gesture found them. */
fun drag(scene: Scene, elements: List<Element>, originals: ElementMap, offset: Point, gridSize: Double?) {
    fun toGrid(value: Double) = if (gridSize == null) value else (value / gridSize).roundToInt() * gridSize
    val targets = withOriginals(elements, originals)
    val bounds = commonBounds(targets.map { it.original })
    val dx = toGrid(bounds.minX + offset.x) - bounds.minX
    val dy = toGrid(bounds.minY + offset.y) - bounds.minY
    for (target in targets) {
        scene.mutate(target.latest, Update(x = target.original.x + dx, y = target.original.y + dy))
    }
}

private const val DISCRETE_STEP = PI / 12

private fun angleTo(pointer: Point, center: Point, modifiers: Modifiers): Double {
    val angle = 5 * PI / 2 + atan2(pointer.y - center.y, pointer.x - center.x)
    if (!modifiers.discreteAngle) return angle
    val shifted = angle + DISCRETE_STEP / 2
    return shifted - shifted % DISCRETE_STEP
}

fun rotate(
    scene: Scene,
    elements: List<Element>,
    originals: ElementMap,
    pointer: Point,
    center: Point,
    modifiers: Modifiers,
) {
    elements.singleOrNull()?.let { element ->
        val angle = angleTo(pointer, coordsOf(element).middle, modifiers)
        return scene.mutate(element, Update(angle = normalizeAngle(angle)))
    }
    val centerAngle = angleTo(pointer, center, modifiers)
    for (element in elements) {
        val from = coordsOf(element).middle
        val originalAngle = originals[element.id]?.angle ?: element.angle
        val to = from.rotate(center, centerAngle + originalAngle - element.angle)
        val update = Update(
            x = element.x + (to.x - from.x),
            y = element.y + (to.y - from.y),
            angle = normalizeAngle(centerAngle + originalAngle),
        )
        scene.mutate(element, update)
    }
    scene.triggerUpdate()
}
