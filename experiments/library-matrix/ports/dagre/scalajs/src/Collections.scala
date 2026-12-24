// The JavaScript Map and Set, typed for string keys. They iterate in insertion order, and a key that
// is deleted and added again moves to the end. (js.Map and js.Set are the same globals behind
// wrappers of the Scala collections.)
package dagre

import scala.scalajs.js
import scala.scalajs.js.annotation.JSGlobal

@js.native @JSGlobal("Map")
final class StringMap[V] extends js.Object:
  def size: Int = js.native
  def get(key: String): js.UndefOr[V] = js.native
  def has(key: String): Boolean = js.native
  def set(key: String, value: V): this.type = js.native
  def delete(key: String): Boolean = js.native
  def forEach(f: js.Function2[V, String, Unit]): Unit = js.native

@js.native @JSGlobal("Set")
final class StringSet extends js.Object:
  def size: Int = js.native
  def has(key: String): Boolean = js.native
  def add(key: String): this.type = js.native
  def delete(key: String): Boolean = js.native
  def forEach(f: js.Function1[String, Unit]): Unit = js.native

object Collections:
  def keys[V](map: StringMap[V]): js.Array[String] =
    val out = js.Array[String]()
    map.forEach((_, key) => out.push(key))
    out

  def values[V](map: StringMap[V]): js.Array[V] =
    val out = js.Array[V]()
    map.forEach((value, _) => out.push(value))
    out

  def items(set: StringSet): js.Array[String] =
    val out = js.Array[String]()
    set.forEach(item => out.push(item))
    out
