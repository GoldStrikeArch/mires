// A running hash of the scene.

package program

import excalidraw.Element
import kotlin.math.floor

private fun mix(hash: Int, value: Int) = hash * 31 + value
private fun mix(hash: Int, text: String) = text.fold(hash) { next, unit -> mix(next, unit.code) }
private fun mix(hash: Int, value: Double) = mix(hash, floor(value * 256).toInt())

private fun placement(hash: Int, element: Element): Int {
    var next = mix(hash, element.id)
    next = mix(next, element.x)
    next = mix(next, element.y)
    next = mix(next, element.width)
    next = mix(next, element.height)
    next = mix(next, element.angle)
    return mix(next, element.version)
}

fun hashPlacements(elements: List<Element>): Int = elements.fold(17, ::placement)

fun hashScene(elements: List<Element>): Int = elements.fold(17) { hash, element ->
    var next = mix(placement(hash, element), element.index.orEmpty())
    next = mix(next, element.versionNonce)
    next = mix(next, if (element.isDeleted) 1 else 0)
    next = mix(next, element.strokeWidth)
    next = mix(next, element.roundness.code)
    next = mix(next, element.backgroundColor)
    for (groupId in element.groupIds) next = mix(next, groupId)
    for (point in element.points) next = mix(mix(next, point.x), point.y)
    next
}
