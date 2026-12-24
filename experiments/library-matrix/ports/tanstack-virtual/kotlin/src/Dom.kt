// The browser API the virtualizer and the driver use.
internal external interface Node {
    val ownerDocument: Document
    val innerHTML: String
    val clientWidth: Double
    val clientHeight: Double
    val scrollHeight: Double
    var scrollTop: Double
    fun appendChild(node: Node)
    fun remove()
    fun click()
    fun querySelector(selector: String): Node
    fun scrollTo(options: ScrollOptions)
    fun dispatchEvent(event: Event)
    fun addEventListener(type: String, listener: () -> Unit, options: ListenerOptions)
    fun removeEventListener(type: String, listener: () -> Unit)
    fun removeEventListener(type: String, listener: () -> Unit, options: ListenerOptions)
}

internal external interface Document {
    val defaultView: Window
}

internal external interface Window {
    fun setTimeout(callback: () -> Unit, delay: Int): Int
    fun clearTimeout(timer: Int?)
}

internal external interface ScrollOptions {
    var top: Double
    var behavior: String?
}

internal external interface ListenerOptions {
    var capture: Boolean
    var passive: Boolean
}

internal external interface ObserveOptions {
    var box: String
}

internal external class ResizeObserver(callback: () -> Unit) {
    fun observe(target: Node, options: ObserveOptions)
    fun unobserve(target: Node)
}

internal external class Event(type: String)

internal external object document {
    val body: Node
    fun createElement(tag: String): Node
}
