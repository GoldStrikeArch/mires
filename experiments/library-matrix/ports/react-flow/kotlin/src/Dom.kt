internal external interface Node {
    val innerHTML: String
    val children: NodeList
    val childElementCount: Int
    val style: CssStyle
    fun appendChild(node: Node)
    fun remove()
    fun getAttribute(name: String): String
    fun querySelector(selector: String): Node
    fun dispatchEvent(event: MouseEvent): Boolean
}

internal external interface NodeList {
    fun item(index: Int): Node
}

internal external interface CssStyle {
    var transform: String
}

internal external interface MouseEventInit {
    var bubbles: Boolean
}

internal external class MouseEvent(type: String, init: MouseEventInit)

internal external object document {
    val body: Node
    fun createElement(tag: String): Node
}
