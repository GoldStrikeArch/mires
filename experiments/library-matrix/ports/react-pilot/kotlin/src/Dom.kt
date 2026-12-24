internal external interface Node {
    var title: String
    val innerHTML: String
    val textContent: String
    fun appendChild(node: Node)
    fun remove()
    fun click()
    fun querySelector(selector: String): Node
    fun querySelectorAll(selector: String): NodeList
}

internal external interface NodeList {
    val length: Int
    fun item(index: Int): Node
}

internal external object document {
    val body: Node
    fun createElement(tag: String): Node
}
