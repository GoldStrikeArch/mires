// The other half of element/resizeElements.ts: resizes a whole selection.

package excalidraw

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sign

fun resize(
    scene: Scene,
    elements: List<Element>,
    originals: ElementMap,
    handle: Handle,
    pointer: Point,
    modifiers: Modifiers,
) {
    val targets = withOriginals(elements, originals)
    if (elements.size == 1) targets.forEach { resizeOne(scene, it, handle, pointer, modifiers) }
    else resizeMany(scene, targets, handle, pointer, modifiers)
}

private fun resizeMany(scene: Scene, targets: List<Target>, handle: Handle, pointer: Point, modifiers: Modifiers) {
    val bounds = commonBounds(targets.map { it.original })
    val anchor = fixedPoint(bounds, handle, modifiers)
    val (pointerWidth, nextHeight) = sizeAtPointer(bounds, handle, pointer, anchor, modifiers)
    if (pointerWidth == 0.0 || nextHeight == 0.0) return
    val ratio = bounds.width / bounds.height
    val nextWidth =
        if (modifiers.keepRatio && abs(pointerWidth / nextHeight - ratio) > 0.001) nextHeight * ratio else pointerWidth
    val (scaleX, scaleY) =
        scales(targets, handle, modifiers, abs(nextWidth) / bounds.width, abs(nextHeight) / bounds.height)
    val flipX = (handle.movesEast && pointer.x < anchor.x) || (handle.movesWest && pointer.x > anchor.x)
    val flipY = (handle.movesSouth && pointer.y < anchor.y) || (handle.movesNorth && pointer.y > anchor.y)
    val factorX = if (flipX) -1 else 1
    val factorY = if (flipY) -1 else 1

    fun updateOf(original: Element): Update {
        val width = original.width * scaleX
        val height = original.height * scaleY
        // A box has its position at the other corner once it is mirrored.
        val shiftX = if (flipX && !original.hasPoints) width else 0.0
        val shiftY = if (flipY && !original.hasPoints) height else 0.0
        return Update(
            x = anchor.x + factorX * ((original.x - anchor.x) * scaleX + shiftX),
            y = anchor.y + factorY * ((original.y - anchor.y) * scaleY + shiftY),
            width = width,
            height = height,
            angle = normalizeAngle(original.angle * factorX * factorY),
            points =
                if (original.hasPoints) rescaledPoints(original, width * factorX, height * factorY, normalize = false)
                else null,
        )
    }
    val updates = targets.map { updateOf(it.original) }
    for ((target, update) in targets.zip(updates)) scene.mutate(target.latest, update)
    scene.triggerUpdate()
}

/** The point on the other side of the selection, which does not move. */
private fun fixedPoint(bounds: Bounds, handle: Handle, modifiers: Modifiers): Point {
    if (modifiers.fromCenter) return bounds.middle
    val center = bounds.center
    return Point(
        when {
            handle.movesEast -> bounds.minX
            handle.movesWest -> bounds.maxX
            else -> center.x
        },
        when {
            handle.movesSouth -> bounds.minY
            handle.movesNorth -> bounds.maxY
            else -> center.y
        },
    )
}

/** The width and the height of the whole selection under the pointer. */
private fun sizeAtPointer(
    bounds: Bounds,
    handle: Handle,
    pointer: Point,
    anchor: Point,
    modifiers: Modifiers,
): Pair<Double, Double> {
    val factor = if (modifiers.fromCenter) 2 else 1
    val reach = pointer - anchor
    if (modifiers.keepRatio) {
        val scale = max(abs(reach.x) / bounds.width, abs(reach.y) / bounds.height) * factor
        return Pair(bounds.width * scale * sign(reach.x), bounds.height * scale * sign(reach.y))
    }
    return Pair(
        if (handle.isHorizontal) abs(reach.x) * factor else bounds.width,
        if (handle.isVertical) abs(reach.y) * factor else bounds.height,
    )
}

/** The factors for both sides. Rotated and grouped elements keep their ratio. */
private fun scales(
    targets: List<Target>,
    handle: Handle,
    modifiers: Modifiers,
    ratioX: Double,
    ratioY: Double,
): Pair<Double, Double> {
    val keepsRatio =
        modifiers.keepRatio || targets.any { it.latest.angle != 0.0 || it.latest.groupIds.isNotEmpty() }
    if (keepsRatio) {
        val scale = when {
            handle.isCorner -> max(ratioX, ratioY)
            handle.isHorizontal -> ratioX
            else -> ratioY
        }
        return Pair(scale, scale)
    }
    return Pair(if (handle.isHorizontal) ratioX else 1.0, if (handle.isVertical) ratioY else 1.0)
}
