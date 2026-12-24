// The JavaScript Map and Set. (js.Map and js.Set are the same globals behind wrappers of the Scala
// collections.)
package table

import scala.scalajs.js
import scala.scalajs.js.annotation.JSGlobal

@js.native @JSGlobal("Map")
final class StringMap[V] extends js.Object:
  def size: Int = js.native
  def get(key: String): js.UndefOr[V] = js.native
  def set(key: String, value: V): this.type = js.native

/** Compares strings and numbers by value. */
@js.native @JSGlobal("Set")
final class ValueSet extends js.Object:
  def size: Int = js.native
  def has(value: Any): Boolean = js.native
  def add(value: Any): this.type = js.native
