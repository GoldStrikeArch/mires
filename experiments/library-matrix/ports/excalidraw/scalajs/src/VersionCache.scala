package excalidraw

import scala.scalajs.js
import scala.scalajs.js.annotation.JSGlobal

@js.native
@JSGlobal
private class WeakMap[K, V] extends js.Object:
  def get(key: K): js.UndefOr[V] = js.native
  def set(key: K, value: V): this.type = js.native

/** Keeps what was computed for the last version of each element. */
final class VersionCache[A]:
  private val entries = WeakMap[Element, (Int, A)]()

  def getOrCompute(element: Element)(compute: => A): A =
    entries.get(element).toOption match
      case Some((version, value)) if version == element.version => value
      case _ =>
        val value = compute
        entries.set(element, (element.version, value))
        value
