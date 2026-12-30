// The JavaScript Map, Set and WeakSet, which tell objects apart by identity.
package gridlayout

import scala.scalajs.js
import scala.scalajs.js.annotation.JSGlobal

@js.native
@JSGlobal("Map")
final class JsMap[K, V] extends js.Object:
  def get(key: K): js.UndefOr[V] = js.native
  def has(key: K): Boolean = js.native
  def set(key: K, value: V): this.type = js.native
  def delete(key: K): Boolean = js.native

@js.native
@JSGlobal("Set")
final class JsSet[A] extends js.Object:
  def has(value: A): Boolean = js.native
  def add(value: A): this.type = js.native
  def forEach(f: js.Function1[A, Unit]): Unit = js.native

@js.native
@JSGlobal("WeakSet")
final class WeakSet[A] extends js.Object:
  def has(value: A): Boolean = js.native
  def add(value: A): this.type = js.native
