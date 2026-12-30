package cmdk

import scala.scalajs.js
import scala.scalajs.js.annotation.JSGlobal

/** The DOM facades the port uses. */
object dom:
  @js.native
  trait Element extends js.Object:
    val id: String = js.native
    val hidden: Boolean = js.native
    val textContent: String = js.native
    val innerHTML: String = js.native
    val value: String = js.native
    val style: Style = js.native
    val offsetHeight: Int = js.native
    val scrollTop: Double = js.native
    val parentElement: Element | Null = js.native
    val firstChild: Element | Null = js.native
    val nextElementSibling: Element | Null = js.native
    val previousElementSibling: Element | Null = js.native
    def appendChild(child: Element): Unit = js.native
    def remove(): Unit = js.native
    def matches(selector: String): Boolean = js.native
    def closest(selector: String): Element | Null = js.native
    def querySelector(selector: String): Element | Null = js.native
    def querySelectorAll(selector: String): NodeList = js.native
    def hasAttribute(name: String): Boolean = js.native
    def getAttribute(name: String): String | Null = js.native
    def setAttribute(name: String, value: String): Unit = js.native
    def focus(): Unit = js.native
    def scrollIntoView(options: js.Object): Unit = js.native
    def setRangeText(text: String, start: Int, end: Int, mode: String): Unit = js.native
    def dispatchEvent(event: Event): Boolean = js.native
    def addEventListener(kind: String, listener: js.Function0[Unit]): Unit = js.native
    def removeEventListener(kind: String, listener: js.Function0[Unit]): Unit = js.native

  @js.native
  trait NodeList extends js.Object:
    val length: Int = js.native
    def item(index: Int): Element = js.native

  @js.native
  trait Style extends js.Object:
    var cssText: String = js.native
    def setProperty(name: String, value: String): Unit = js.native

  @js.native
  @JSGlobal("document")
  object document extends js.Object:
    val body: Element = js.native
    val activeElement: Element | Null = js.native
    def createElement(tag: String): Element = js.native
    def getElementById(id: String): Element | Null = js.native

  @js.native
  @JSGlobal("window")
  object window extends js.Object:
    def requestAnimationFrame(callback: js.Function0[Unit]): Int = js.native
    def cancelAnimationFrame(frame: Int): Unit = js.native

  @js.native
  @JSGlobal
  class ResizeObserver(callback: js.Function0[Unit]) extends js.Object:
    def observe(element: Element): Unit = js.native
    def unobserve(element: Element): Unit = js.native

  @js.native
  @JSGlobal
  class Event(kind: String, options: js.Object = js.native) extends js.Object

  @js.native
  @JSGlobal
  class MouseEvent(kind: String, options: js.Object) extends Event(kind, options)

  @js.native
  @JSGlobal
  class PointerEvent(kind: String, options: js.Object) extends Event(kind, options)

  @js.native
  @JSGlobal
  class KeyboardEvent(kind: String, options: js.Object) extends Event(kind, options):
    val isComposing: Boolean = js.native

  /** React's keyboard event. */
  @js.native
  trait KeyEvent extends js.Object:
    val key: String = js.native
    val keyCode: Int = js.native
    val ctrlKey: Boolean = js.native
    val altKey: Boolean = js.native
    val metaKey: Boolean = js.native
    val defaultPrevented: Boolean = js.native
    val nativeEvent: KeyboardEvent = js.native
    def preventDefault(): Unit = js.native

  @js.native
  trait ChangeEvent extends js.Object:
    val target: Element = js.native

  /** The DOM's lookups with options in place of null. */
  extension (element: Element)
    def attribute(name: String): Option[String] = Option(element.getAttribute(name)).map(_.nn)
    def parent: Option[Element] = Option(element.parentElement).map(_.nn)
    def nearest(selector: String): Option[Element] = Option(element.closest(selector)).map(_.nn)
    def query(selector: String): Option[Element] = Option(element.querySelector(selector)).map(_.nn)
    def queryAll(selector: String): Vector[Element] =
      val nodes = element.querySelectorAll(selector)
      Vector.tabulate(nodes.length)(nodes.item)
    def scrollToNearest(): Unit = element.scrollIntoView(js.Dynamic.literal(block = "nearest"))

  def activeElement: Option[Element] = Option(document.activeElement).map(_.nn)
  def elementById(id: String): Option[Element] = Option(document.getElementById(id)).map(_.nn)
