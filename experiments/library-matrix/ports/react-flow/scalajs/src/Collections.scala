// The JavaScript Map and Set. They iterate in insertion order and may change during forEach: an
// added item is visited, a deleted one is not. (js.Map and js.Set are the same globals behind
// wrappers of the Scala collections.)
package reactflow

import scala.scalajs.js
import scala.scalajs.js.annotation.JSGlobal

@js.native @JSGlobal("Map")
final class StringMap[V](from: js.UndefOr[StringMap[V]] = js.undefined) extends js.Object:
  def size: Int = js.native
  def get(key: String): js.UndefOr[V] = js.native
  def has(key: String): Boolean = js.native
  def set(key: String, value: V): this.type = js.native
  def delete(key: String): Boolean = js.native
  def clear(): Unit = js.native
  def forEach(f: js.Function2[V, String, Unit]): Unit = js.native

@js.native @JSGlobal("Set")
final class ValueSet[A](from: js.UndefOr[js.Array[A]] = js.undefined) extends js.Object:
  def size: Int = js.native
  def has(value: A): Boolean = js.native
  def add(value: A): this.type = js.native
  def delete(value: A): Boolean = js.native
  def forEach(f: js.Function1[A, Unit]): Unit = js.native
