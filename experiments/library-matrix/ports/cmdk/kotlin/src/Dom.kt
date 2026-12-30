/** The parts of the DOM the port uses. */
internal external interface Element {
    val id: String
    val hidden: Boolean
    val textContent: String
    val innerHTML: String
    val value: String
    val style: InlineStyle
    val offsetHeight: Int
    val scrollTop: Double
    val parentElement: Element?
    val firstChild: Element?
    val nextElementSibling: Element?
    val previousElementSibling: Element?

    fun appendChild(child: Element)
    fun remove()
    fun matches(selector: String): Boolean
    fun closest(selector: String): Element?
    fun querySelector(selector: String): Element?
    fun querySelectorAll(selector: String): NodeList
    fun hasAttribute(name: String): Boolean
    fun getAttribute(name: String): String?
    fun setAttribute(name: String, value: String)
    fun focus()
    fun scrollIntoView(options: ScrollOptions)
    fun setRangeText(text: String, start: Int, end: Int, mode: String)
    fun dispatchEvent(event: Event): Boolean
    fun addEventListener(type: String, listener: () -> Unit)
    fun removeEventListener(type: String, listener: () -> Unit)
}

internal external interface NodeList {
    val length: Int
    fun item(index: Int): Element
}

internal external interface InlineStyle {
    var cssText: String
    fun setProperty(name: String, value: String)
}

internal external interface ScrollOptions {
    var block: String
}

internal external interface Document {
    val body: Element
    val activeElement: Element?
    fun createElement(tag: String): Element
    fun getElementById(id: String): Element?
}

internal external interface EventOptions {
    var bubbles: Boolean
    var cancelable: Boolean
}

internal external interface KeyOptions : EventOptions {
    var key: String
    var ctrlKey: Boolean
    var altKey: Boolean
    var metaKey: Boolean
    var isComposing: Boolean
}

internal open external class Event(type: String, options: EventOptions = definedExternally)
internal external class MouseEvent(type: String, options: EventOptions) : Event
internal external class PointerEvent(type: String, options: EventOptions) : Event
internal external class KeyboardEvent(type: String, options: KeyOptions) : Event {
    val isComposing: Boolean
}

internal external class ResizeObserver(callback: () -> Unit) {
    fun observe(element: Element)
    fun unobserve(element: Element)
}

/** React's keyboard event. */
internal external interface KeyEvent {
    val key: String
    val keyCode: Int
    val ctrlKey: Boolean
    val altKey: Boolean
    val metaKey: Boolean
    val defaultPrevented: Boolean
    val nativeEvent: KeyboardEvent
    fun preventDefault()
}

internal external interface ChangeEvent {
    val target: Element
}

internal external val document: Document
internal external fun encodeURIComponent(text: String): String
internal external fun requestAnimationFrame(callback: () -> Unit): Int
internal external fun cancelAnimationFrame(frame: Int)

@JsName("Object")
internal external object JsObject {
    fun <T : Any> assign(target: T, source: Any): T
}

/** A plain JS object filled in place, the usual way to write props. */
internal inline fun <T : Any> props(fill: T.() -> Unit): T = js("({})").unsafeCast<T>().apply(fill)

internal fun Element.queryAll(selector: String): List<Element> {
    val nodes = querySelectorAll(selector)
    return List(nodes.length, nodes::item)
}

internal fun Element.scrollToNearest() = scrollIntoView(props { block = "nearest" })
