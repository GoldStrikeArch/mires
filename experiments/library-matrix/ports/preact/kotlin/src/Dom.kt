// The browser API of the renderer, and what Preact keeps on its DOM nodes.

internal external interface Event {
    val target: DomNode
    val currentTarget: DomNode

    /** The logical time at which any listener first saw the event. */
    @JsName("_dispatched")
    var dispatched: Int?
}

internal external interface CssStyle {
    var cssText: String
    fun setProperty(name: String, value: String)
}

/** Elements, text nodes and comments behind one type: the renderer asks each for what it has. */
internal external interface DomNode {
    val ownerDocument: Document?
    val namespaceURI: String?
    val nodeType: Int
    val parentNode: DomNode?
    val nextSibling: DomNode?
    val firstChild: DomNode?
    val style: CssStyle
    val checked: Boolean
    var value: String
    var data: String
    var title: String

    @JsName("_preact")
    var state: ElementState?
    fun remove()
    fun insertBefore(node: DomNode, before: DomNode?)
    fun moveBefore(node: DomNode, before: DomNode?)
    fun setAttribute(name: String, value: Any)
    fun removeAttribute(name: String)
    fun addEventListener(event: String, listener: (Event) -> Unit, capture: Boolean)
    fun removeEventListener(event: String, listener: (Event) -> Unit, capture: Boolean)
}

internal external interface Document {
    val body: DomNode
    fun createElement(tag: String): DomNode
    fun createTextNode(text: String): DomNode
    fun createElementNS(namespace: String, tag: String, options: DomNode): DomNode
}

internal external val document: Document

internal external object Reflect {
    fun has(target: DomNode, name: String): Boolean
    fun set(target: Any, name: String, value: Any): Boolean
}

/** `node[name] = value`; false when the property cannot be written. */
internal fun DomNode.assign(name: String, value: Any) =
    try {
        Reflect.set(this, name, value)
    } catch (_: Throwable) {
        false
    }

internal class Listener(val name: String) {
    var handler: Handler? = null
    var attached = 0
}

/** What a callback ref left on its element, until the ref is detached. */
internal class Attachment(val cleanup: (() -> Unit)?)

internal class ElementState {
    val listeners = ArrayList<Listener>()
    var attachment: Attachment? = null
}

internal fun DomNode.stateOrDefault(): ElementState = state ?: ElementState().also { state = it }

internal val DomNode.isComment get() = nodeType == 8
internal val DomNode.canMove get() = Reflect.has(this, "moveBefore")

private val DomNode.owner get() = ownerDocument ?: document

internal fun DomNode.createText(text: String) = owner.createTextNode(text)

/** Creates an element for a child of this node, which doubles as the creation options. */
internal fun DomNode.createElement(namespace: Namespace, tag: String) =
    owner.createElementNS(namespace.uri, tag, this)

internal enum class Namespace(val uri: String) {
    HTML("http://www.w3.org/1999/xhtml"),
    SVG("http://www.w3.org/2000/svg"),
}

internal val DomNode.namespace get() = if (namespaceURI == Namespace.SVG.uri) Namespace.SVG else Namespace.HTML
