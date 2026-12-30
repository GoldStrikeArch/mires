package prosemirror

/** A node of the persistent document tree. */
open class Node(val type: NodeType, val attrs: Attrs, val content: Fragment, val marks: List<Mark>) {
    open val nodeSize: Int get() = if (isLeaf) 1 else 2 + content.size
    val childCount: Int get() = content.childCount
    val firstChild: Node? get() = content.firstChild
    val lastChild: Node? get() = content.lastChild
    val isBlock: Boolean get() = type.isBlock
    val isTextblock: Boolean get() = type.isTextblock
    val inlineContent: Boolean get() = type.inlineContent
    val isInline: Boolean get() = type.isInline
    val isLeaf: Boolean get() = type.isLeaf
    val isAtom: Boolean get() = type.isAtom

    fun child(index: Int): Node = content.child(index)

    fun maybeChild(index: Int): Node? = content.maybeChild(index)

    fun forEach(visit: (node: Node, offset: Int) -> Unit) {
        var offset = 0
        for (child in content.content) {
            visit(child, offset)
            offset += child.nodeSize
        }
    }

    fun nodesBetween(from: Int, to: Int, startPos: Int = 0, visit: NodeVisitor) =
        content.nodesBetween(from, to, startPos, this, visit)

    fun textBetween(from: Int, to: Int, blockSeparator: String = "", leafText: String = "") =
        content.textBetween(from, to, blockSeparator, leafText)

    open fun eq(other: Node): Boolean = this === other || (sameMarkup(other) && content.eq(other.content))

    fun sameMarkup(other: Node) = hasMarkup(other.type, other.attrs, other.marks)

    fun hasMarkup(type: NodeType, attrs: Attrs?, marks: List<Mark> = Mark.none): Boolean =
        this.type === type &&
            this.attrs == (attrs ?: type.defaultAttrs ?: emptyMap<String, Json>()) &&
            Mark.sameSet(this.marks, marks)

    fun copy(content: Fragment): Node = if (content === this.content) this else Node(type, attrs, content, marks)

    open fun mark(marks: List<Mark>): Node = if (marks === this.marks) this else Node(type, attrs, content, marks)

    open fun cut(from: Int, to: Int): Node =
        if (from == 0 && to == content.size) this else copy(content.cut(from, to))

    fun slice(from: Int, to: Int, includeParents: Boolean = false): Slice {
        if (from == to) return Slice.empty
        val start = resolve(from)
        val end = resolve(to)
        val depth = if (includeParents) 0 else start.sharedDepth(to)
        val offset = start.start(depth)
        val content = start.node(depth).content.cut(start.pos - offset, end.pos - offset)
        return Slice(content, start.depth - depth, end.depth - depth)
    }

    fun replace(from: Int, to: Int, slice: Slice): Node = replace(resolve(from), resolve(to), slice)

    fun nodeAt(position: Int): Node? {
        var pos = position
        var node = this
        while (true) {
            val (index, offset) = node.content.findIndex(pos)
            node = node.maybeChild(index) ?: return null
            if (offset == pos || node is TextNode) return node
            pos -= offset + 1
        }
    }

    fun resolve(pos: Int): ResolvedPos = ResolvedPos.resolveCached(this, pos)

    fun resolveNoCache(pos: Int): ResolvedPos = ResolvedPos.resolve(this, pos)

    fun rangeHasMark(from: Int, to: Int, type: MarkType): Boolean {
        var found = false
        if (to > from) {
            nodesBetween(from, to) { node, _, _, _ ->
                if (type.isInSet(node.marks) != null) found = true
                !found
            }
        }
        return found
    }

    fun contentMatchAt(index: Int): ContentMatch =
        type.contentMatch.matchFragment(content, 0, index)
            ?: error("Called contentMatchAt on a node with invalid content")

    fun canReplace(from: Int, to: Int, replacement: Fragment = Fragment.empty): Boolean {
        val start = contentMatchAt(from).matchFragment(replacement)
        val end = start?.matchFragment(content, to)
        return end != null && end.validEnd && replacement.content.all { type.allowsMarks(it.marks) }
    }

    fun canReplaceWith(from: Int, to: Int, type: NodeType, marks: List<Mark>? = null): Boolean {
        if (marks != null && !this.type.allowsMarks(marks)) return false
        val start = contentMatchAt(from).matchType(type)
        val end = start?.matchFragment(content, to)
        return end != null && end.validEnd
    }

    /** Throws when this node or one below it breaks the schema. */
    fun check() {
        type.checkContent(content)
        checkAttrs(type.attrs, attrs, "node", type.name)
        var copy = Mark.none
        for (mark in marks) {
            checkAttrs(mark.type.attrs, mark.attrs, "mark", mark.type.name)
            copy = mark.addToSet(copy)
        }
        if (!Mark.sameSet(copy, marks)) {
            val names = marks.joinToString(",") { it.type.name }
            throw ProseMirrorException("Invalid collection of marks for node ${type.name}: $names")
        }
        for (child in content.content) child.check()
    }

    override fun toString(): String {
        val name = if (content.size > 0) "${type.name}(${content.toStringInner()})" else type.name
        return wrapMarks(marks, name)
    }

    open fun toJson(): Json = JsonObject(jsonFields())

    protected fun jsonFields(): MutableMap<String, Json> {
        val json = linkedMapOf<String, Json>("type" to JsonString(type.name))
        if (attrs.isNotEmpty()) json["attrs"] = JsonObject(attrs)
        if (content.size > 0) json["content"] = content.toJson()
        if (marks.isNotEmpty()) json["marks"] = JsonArray(marks.map { it.toJson() })
        return json
    }

    companion object {
        fun fromJson(schema: Schema, json: Json?): Node {
            if (json !is JsonObject) throw ProseMirrorException("Invalid input for Node.fromJSON")
            val marks = when (val marks = json["marks"]) {
                null, JsonNull -> null
                is JsonArray -> marks.items.map { Mark.fromJson(schema, it) }
                else -> throw ProseMirrorException("Invalid mark data for Node.fromJSON")
            }
            val name = json.string("type")
            if (name == "text") {
                val text = json.string("text") ?: throw ProseMirrorException("Invalid text node in JSON")
                return schema.text(text, marks)
            }
            val content = Fragment.fromJson(schema, json["content"])
            return schema.nodeType(name).create((json["attrs"] as? JsonObject)?.fields, content, marks)
        }
    }
}

class TextNode(type: NodeType, attrs: Attrs, val text: String, marks: List<Mark>) :
    Node(type, attrs, Fragment.empty, marks) {
    init {
        if (text.isEmpty()) throw ProseMirrorException("Empty text nodes are not allowed")
    }

    override val nodeSize: Int get() = text.length

    override fun mark(marks: List<Mark>): Node = if (marks === this.marks) this else TextNode(type, attrs, text, marks)

    fun withText(text: String): TextNode = if (text == this.text) this else TextNode(type, attrs, text, marks)

    override fun cut(from: Int, to: Int): Node =
        if (from == 0 && to == text.length) this else withText(text.substring(from, to))

    override fun eq(other: Node): Boolean = sameMarkup(other) && other is TextNode && text == other.text

    override fun toString(): String = wrapMarks(marks, JSON.stringify(text))

    override fun toJson(): Json = JsonObject(jsonFields().also { it["text"] = JsonString(text) })
}

private fun wrapMarks(marks: List<Mark>, text: String): String =
    marks.foldRight(text) { mark, inner -> "${mark.type.name}($inner)" }

private fun checkAttrs(attrs: Map<String, Attribute>, values: Attrs, kind: String, name: String) {
    for (attr in values.keys) {
        if (attr !in attrs) throw ProseMirrorException("Unsupported attribute $attr for $kind of type $name")
    }
    for ((attr, definition) in attrs) definition.validate(values[attr] ?: JsonNull)
}
