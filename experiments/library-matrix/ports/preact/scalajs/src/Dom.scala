// The browser API of the renderer, and what Preact keeps on its DOM nodes.
package preact

import scala.collection.mutable.ArrayBuffer
import scala.scalajs.js
import scala.scalajs.js.annotation.{JSBracketAccess, JSGlobal, JSName}
import scala.util.control.NonFatal

@js.native
trait Event extends js.Object:
  val target: DomNode = js.native
  val currentTarget: DomNode = js.native

  /** The logical time at which any listener first saw the event. */
  @JSName("_dispatched")
  var dispatched: js.UndefOr[Int] = js.native

@js.native
trait CssStyle extends js.Object:
  var cssText: String = js.native
  def setProperty(name: String, value: String): Unit = js.native
  @JSBracketAccess
  def update(name: String, value: String): Unit = js.native

/** Elements, text nodes and comments behind one type: the renderer asks each for what it has. */
@js.native
trait DomNode extends js.Object:
  val ownerDocument: Document = js.native
  val namespaceURI: String = js.native
  val nodeType: Int = js.native
  val parentNode: DomNode = js.native
  val nextSibling: DomNode = js.native
  val firstChild: DomNode = js.native
  val style: CssStyle = js.native
  val checked: Boolean = js.native
  var value: String = js.native
  var data: String = js.native
  var title: String = js.native

  @JSName("_preact")
  var state: js.UndefOr[ElementState] = js.native
  def remove(): Unit = js.native
  def insertBefore(node: DomNode, before: DomNode): Unit = js.native
  def moveBefore(node: DomNode, before: DomNode): Unit = js.native
  def setAttribute(name: String, value: js.Any): Unit = js.native
  def removeAttribute(name: String): Unit = js.native
  def addEventListener(event: String, listener: js.Function1[Event, Unit], capture: Boolean): Unit = js.native
  def removeEventListener(event: String, listener: js.Function1[Event, Unit], capture: Boolean): Unit = js.native
  @JSBracketAccess
  def update(name: String, value: js.Any): Unit = js.native

@js.native
trait Document extends js.Object:
  val body: DomNode = js.native
  def createElement(tag: String): DomNode = js.native
  def createTextNode(text: String): DomNode = js.native
  def createElementNS(namespace: String, tag: String, options: DomNode): DomNode = js.native

@js.native
@JSGlobal
val document: Document = js.native

final class Listener(val name: String):
  var handler: Option[Handler] = None
  var attached = 0

/** What a callback ref left on its element, until the ref is detached. */
final class Attachment(val cleanup: Option[Cleanup])

final class ElementState:
  val listeners = ArrayBuffer.empty[Listener]
  var attachment: Option[Attachment] = None

enum Namespace(val uri: String):
  case Html extends Namespace("http://www.w3.org/1999/xhtml")
  case Svg extends Namespace("http://www.w3.org/2000/svg")

extension (node: DomNode)
  def stateOrNew: ElementState = node.state.getOrElse:
    val state = ElementState()
    node.state = state
    state

  def isComment: Boolean = node.nodeType == 8
  def isAttached: Boolean = node.parentNode != null
  def canMove: Boolean = js.special.in("moveBefore", node)
  def following: Option[DomNode] = Option(node.nextSibling)
  def namespace: Namespace = if node.namespaceURI == Namespace.Svg.uri then Namespace.Svg else Namespace.Html
  private def owner = Option(node.ownerDocument).getOrElse(document)
  def createText(text: String): DomNode = node.owner.createTextNode(text)

  /** Creates an element for a child of this node, which doubles as the creation options. */
  def createElement(namespace: Namespace, tag: String): DomNode =
    node.owner.createElementNS(namespace.uri, tag, node)

  /** `node[name] = value`; false when the property cannot be written. */
  def assign(name: String, value: js.Any): Boolean =
    try
      node(name) = value
      true
    catch case NonFatal(_) => false
