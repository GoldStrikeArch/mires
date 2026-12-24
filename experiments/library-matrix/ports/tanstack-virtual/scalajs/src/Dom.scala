// The browser API the virtualizer and the driver use.
package virtual

import scala.scalajs.js
import scala.scalajs.js.annotation.JSGlobal

@js.native
trait Node extends js.Object:
  val ownerDocument: PageDocument = js.native
  def innerHTML: String = js.native
  def clientWidth: Double = js.native
  def clientHeight: Double = js.native
  def scrollHeight: Double = js.native
  var scrollTop: Double = js.native
  def appendChild(node: Node): Unit = js.native
  def remove(): Unit = js.native
  def click(): Unit = js.native
  def querySelector(selector: String): Node = js.native
  def scrollTo(options: js.Object): Unit = js.native
  def dispatchEvent(event: Event): Unit = js.native
  def addEventListener(kind: String, listener: js.Function0[Unit], options: js.Object): Unit = js.native
  def removeEventListener(kind: String, listener: js.Function0[Unit]): Unit = js.native
  def removeEventListener(kind: String, listener: js.Function0[Unit], options: js.Object): Unit = js.native

@js.native
trait Window extends js.Object:
  def setTimeout(callback: js.Function0[Unit], delay: Int): Int = js.native
  def clearTimeout(timer: js.UndefOr[Int]): Unit = js.native

@js.native
trait PageDocument extends js.Object:
  val defaultView: Window = js.native

@js.native
@JSGlobal
class ResizeObserver(callback: js.Function0[Unit]) extends js.Object:
  def observe(target: Node, options: js.Object): Unit = js.native
  def unobserve(target: Node): Unit = js.native

@js.native
@JSGlobal
class Event(kind: String) extends js.Object

@js.native
@JSGlobal("document")
object Document extends js.Object:
  val body: Node = js.native
  def createElement(tag: String): Node = js.native
