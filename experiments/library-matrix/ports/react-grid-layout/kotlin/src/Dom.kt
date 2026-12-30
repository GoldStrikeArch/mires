// The parts of the DOM the port uses.
internal external interface Node {
    val innerHTML: String
    val children: NodeCollection
    val firstElementChild: Node
    val lastElementChild: Node
    val parentElement: Node?
    val offsetParent: Node?
    val style: Style
    val clientHeight: Double
    val clientWidth: Double
    val clientLeft: Double
    val clientTop: Double
    val scrollHeight: Double
    val scrollWidth: Double
    var scrollLeft: Double
    var scrollTop: Double

    fun appendChild(child: Node)
    fun remove()
    fun matches(selector: String): Boolean
    fun querySelectorAll(selector: String): NodeCollection
    fun getBoundingClientRect(): DomRect
    fun dispatchEvent(event: DomEvent): Boolean
    fun addEventListener(type: String, listener: (DomEvent) -> Unit, capture: Boolean)
    fun removeEventListener(type: String, listener: (DomEvent) -> Unit, capture: Boolean)
}

internal external interface NodeCollection {
    val length: Int
    fun item(index: Int): Node
}

internal external interface DomRect {
    val left: Double
    val top: Double
    val right: Double
    val bottom: Double
    val width: Double
    val height: Double
}

/** A mouse or keyboard event, native or React's own. */
internal external interface DomEvent {
    val target: Node
    val currentTarget: Node
    val nativeEvent: DomEvent?
    val type: String
    val button: Int
    val clientX: Double
    val clientY: Double
    val key: String
    val ctrlKey: Boolean
    val metaKey: Boolean
    val altKey: Boolean
    val defaultPrevented: Boolean
    fun preventDefault()
    fun stopPropagation()
}

internal external interface MouseInit {
    var bubbles: Boolean
    var cancelable: Boolean
    var button: Int
    var clientX: Double
    var clientY: Double
}

internal external interface KeyboardInit {
    var bubbles: Boolean
    var cancelable: Boolean
    var key: String
}

internal external class MouseEvent(type: String, init: MouseInit)
internal external class KeyboardEvent(type: String, init: KeyboardInit)

/** Inline styles: a plain object for React, or the declaration of an element. */
internal external interface Style {
    var cssText: String
    var transform: String
    var WebkitTransform: String
    var MozTransform: String
    var msTransform: String
    var OTransform: String
    var top: String
    var left: String
    var width: String
    var height: String
    var position: String
    var backgroundColor: String
}

internal external interface ComputedStyle {
    val overflowX: String
    val overflowY: String
    val direction: String
}

internal external interface Document {
    val body: Node
    fun createElement(tag: String): Node
    fun addEventListener(type: String, listener: (DomEvent) -> Unit, capture: Boolean)
    fun removeEventListener(type: String, listener: (DomEvent) -> Unit, capture: Boolean)
}

internal external val document: Document
internal external fun getComputedStyle(element: Node): ComputedStyle
internal external fun requestAnimationFrame(callback: () -> Unit): Int
internal external fun cancelAnimationFrame(frame: Int)

@JsName("Object")
internal external object JsObject {
    fun keys(value: Any): Array<String>
    fun <T : Any> assign(target: T, vararg sources: Any?): T
}

/** A plain JS object filled in place, the usual way to write props. */
internal inline fun <T : Any> props(fill: T.() -> Unit): T = js("({})").unsafeCast<T>().apply(fill)
