// The DOM facades the port uses, and the props of host elements.
package gridlayout

import scala.scalajs.js
import scala.scalajs.js.annotation.JSGlobal

type Listener = js.Function1[DomEvent, Unit]

@js.native
trait EventTarget extends js.Object:
  def addEventListener(kind: String, listener: Listener, capture: Boolean): Unit = js.native
  def removeEventListener(kind: String, listener: Listener, capture: Boolean): Unit = js.native
  def dispatchEvent(event: js.Object): Boolean = js.native

@js.native
trait DomNode extends EventTarget:
  val innerHTML: String = js.native
  val children: DomNodes = js.native
  val firstElementChild: DomNode = js.native
  val lastElementChild: DomNode = js.native
  val parentElement: DomNode | Null = js.native
  val offsetParent: DomNode | Null = js.native
  val style: DomStyle = js.native
  val clientHeight: Double = js.native
  val clientWidth: Double = js.native
  val clientLeft: Double = js.native
  val clientTop: Double = js.native
  val scrollHeight: Double = js.native
  val scrollWidth: Double = js.native
  var scrollLeft: Double = js.native
  var scrollTop: Double = js.native
  def appendChild(node: DomNode): Unit = js.native
  def remove(): Unit = js.native
  def matches(selector: String): Boolean = js.native
  def querySelectorAll(selector: String): DomNodes = js.native
  def getBoundingClientRect(): DomRect = js.native

@js.native
trait DomNodes extends js.Object:
  val length: Int = js.native
  def item(index: Int): DomNode = js.native

@js.native
trait DomStyle extends js.Object:
  var cssText: String = js.native
  val height: String = js.native

@js.native
trait DomRect extends js.Object:
  val left: Double = js.native
  val top: Double = js.native
  val right: Double = js.native
  val bottom: Double = js.native
  val width: Double = js.native
  val height: Double = js.native

/** A mouse or keyboard event, native or React's own. */
@js.native
trait DomEvent extends js.Object:
  val target: DomNode = js.native
  val currentTarget: DomNode = js.native
  val nativeEvent: js.UndefOr[DomEvent] = js.native
  val `type`: String = js.native
  val button: Int = js.native
  val clientX: Double = js.native
  val clientY: Double = js.native
  val key: String = js.native
  val ctrlKey: Boolean = js.native
  val metaKey: Boolean = js.native
  val altKey: Boolean = js.native
  val defaultPrevented: Boolean = js.native
  def preventDefault(): Unit = js.native
  def stopPropagation(): Unit = js.native

@js.native
@JSGlobal
class MouseEvent(kind: String, init: js.Object) extends js.Object

@js.native
@JSGlobal
class KeyboardEvent(kind: String, init: js.Object) extends js.Object

@js.native
trait ComputedStyle extends js.Object:
  val overflowX: String = js.native
  val overflowY: String = js.native
  val direction: String = js.native

@js.native
@JSGlobal("window")
object Window extends js.Object:
  def getComputedStyle(element: DomNode): ComputedStyle = js.native
  def requestAnimationFrame(callback: js.Function0[Unit]): Int = js.native
  def cancelAnimationFrame(frame: Int): Unit = js.native

@js.native
@JSGlobal("document")
object Document extends EventTarget:
  val body: DomNode = js.native
  def createElement(tag: String): DomNode = js.native

/** What the grid reads from a child. */
trait ChildProps extends js.Object:
  val className: js.UndefOr[String]
  val style: js.UndefOr[Style]
  val children: js.UndefOr[Children]
  val `data-grid`: js.UndefOr[DataGrid]

/** The mouse handlers that an enclosing DraggableCore gives its child. */
trait MouseProps extends js.Object:
  val onMouseDown: js.UndefOr[Listener] = js.undefined
  val onMouseUp: js.UndefOr[Listener] = js.undefined

/** The names that are not empty. */
def classes(names: js.UndefOr[String]*): String = names.iterator.flatMap(_.toOption).filter(_.nonEmpty).mkString(" ")
def when(condition: Boolean, name: String): js.UndefOr[String] = if condition then name else js.undefined
