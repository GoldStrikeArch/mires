// A running hash of the scene.

package program

import excalidraw.*

private def mix(hash: Int, value: Int): Int = hash * 31 + value
private def mix(hash: Int, text: String): Int = text.foldLeft(hash)((hash, unit) => mix(hash, unit.toInt))
private def mix(hash: Int, value: Double): Int = mix(hash, math.floor(value * 256).toInt)

private def placement(hash: Int, element: Element): Int =
  val withId = mix(hash, element.id)
  val geometry = Seq(element.x, element.y, element.width, element.height, element.angle)
  mix(geometry.foldLeft(withId)(mix), element.version)

def hashPlacements(elements: Iterable[Element]): Int = elements.foldLeft(17)(placement)

def hashScene(elements: Iterable[Element]): Int = elements.foldLeft(17): (hash, element) =>
  var next = mix(placement(hash, element), element.index.getOrElse(""))
  next = mix(next, element.versionNonce)
  next = mix(next, if element.isDeleted then 1 else 0)
  next = mix(next, element.strokeWidth)
  next = mix(next, element.roundness.code)
  next = mix(next, element.backgroundColor)
  next = element.groupIds.foldLeft(next)(mix)
  element.points.foldLeft(next)((hash, point) => mix(mix(hash, point.x), point.y))
