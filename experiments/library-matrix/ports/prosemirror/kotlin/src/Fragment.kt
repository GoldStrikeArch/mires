package prosemirror

import kotlin.math.max
import kotlin.math.min

/** Called with a node, its position, its parent and its index; `false` skips the node's children. */
typealias NodeVisitor = (node: Node, pos: Int, parent: Node?, index: Int) -> Boolean

data class ChildPosition(val index: Int, val offset: Int)

/** The persistent list of a node's children. */
class Fragment(val content: List<Node>, val size: Int) {
    constructor(content: List<Node>) : this(content, content.sumOf { it.nodeSize })

    val firstChild: Node? get() = content.firstOrNull()
    val lastChild: Node? get() = content.lastOrNull()
    val childCount: Int get() = content.size

    fun child(index: Int): Node = content[index]

    fun maybeChild(index: Int): Node? = content.getOrNull(index)

    fun nodesBetween(from: Int, to: Int, nodeStart: Int = 0, parent: Node? = null, visit: NodeVisitor) {
        var i = 0
        var pos = 0
        while (pos < to) {
            val child = content[i]
            val end = pos + child.nodeSize
            if (end > from && visit(child, nodeStart + pos, parent, i) && child.content.size > 0) {
                val start = pos + 1
                child.nodesBetween(
                    max(0, from - start), min(child.content.size, to - start), nodeStart + start, visit,
                )
            }
            pos = end
            i++
        }
    }

    fun textBetween(from: Int, to: Int, blockSeparator: String = "", leafText: String = ""): String {
        val text = StringBuilder()
        var first = true
        nodesBetween(from, to) { node, pos, _, _ ->
            val nodeText = when {
                node is TextNode -> node.text.substring(max(from, pos) - pos, min(node.text.length, to - pos))
                node.isLeaf -> leafText
                else -> ""
            }
            if (node.isBlock && (node.isLeaf && nodeText.isNotEmpty() || node.isTextblock) && blockSeparator.isNotEmpty()) {
                if (first) first = false else text.append(blockSeparator)
            }
            text.append(nodeText)
            true
        }
        return text.toString()
    }

    fun append(other: Fragment): Fragment {
        if (other.size == 0) return this
        if (size == 0) return other
        val last = content.last()
        val first = other.content.first()
        val joined = content.toMutableList()
        var i = 0
        if (last is TextNode && first is TextNode && last.sameMarkup(first)) {
            joined[joined.lastIndex] = last.withText(last.text + first.text)
            i = 1
        }
        while (i < other.content.size) joined.add(other.content[i++])
        return Fragment(joined, size + other.size)
    }

    fun cut(from: Int, to: Int = size): Fragment {
        if (from == 0 && to == size) return this
        val result = mutableListOf<Node>()
        var newSize = 0
        if (to > from) {
            var i = 0
            var pos = 0
            while (pos < to) {
                var child = content[i++]
                val end = pos + child.nodeSize
                if (end > from) {
                    if (pos < from || end > to) {
                        child = if (child is TextNode) {
                            child.cut(max(0, from - pos), min(child.text.length, to - pos))
                        } else {
                            child.cut(max(0, from - pos - 1), min(child.content.size, to - pos - 1))
                        }
                    }
                    result.add(child)
                    newSize += child.nodeSize
                }
                pos = end
            }
        }
        return Fragment(result, newSize)
    }

    fun cutByIndex(from: Int, to: Int): Fragment = when {
        from == to -> empty
        from == 0 && to == content.size -> this
        else -> Fragment(content.subList(from, to).toList())
    }

    fun replaceChild(index: Int, node: Node): Fragment {
        val current = content[index]
        if (current === node) return this
        val copy = content.toMutableList()
        copy[index] = node
        return Fragment(copy, size + node.nodeSize - current.nodeSize)
    }

    fun eq(other: Fragment): Boolean =
        content.size == other.content.size && content.indices.all { content[it].eq(other.content[it]) }

    fun findDiffStart(other: Fragment, start: Int = 0): Int? = findDiffStart(this, other, start)

    fun findDiffEnd(other: Fragment, pos: Int = size, otherPos: Int = other.size): DiffEnd? =
        findDiffEnd(this, other, pos, otherPos)

    /** The child at or after `pos`, and where it starts. */
    fun findIndex(pos: Int): ChildPosition {
        if (pos == 0) return ChildPosition(0, pos)
        if (pos == size) return ChildPosition(content.size, pos)
        if (pos > size || pos < 0) throw ProseMirrorException("Position $pos outside of fragment ($this)")
        var i = 0
        var start = 0
        while (true) {
            val end = start + content[i].nodeSize
            if (end == pos) return ChildPosition(i + 1, end)
            if (end > pos) return ChildPosition(i, start)
            start = end
            i++
        }
    }

    override fun toString() = "<${toStringInner()}>"

    fun toStringInner() = content.joinToString(", ")

    fun toJson(): Json = if (content.isEmpty()) JsonNull else JsonArray(content.map { it.toJson() })

    companion object {
        val empty = Fragment(emptyList(), 0)

        fun from(node: Node) = Fragment(listOf(node), node.nodeSize)

        /** Joins adjacent text nodes with the same marks. */
        fun from(nodes: List<Node>): Fragment {
            if (nodes.isEmpty()) return empty
            var joined: MutableList<Node>? = null
            var size = 0
            for ((i, node) in nodes.withIndex()) {
                size += node.nodeSize
                if (i > 0 && node is TextNode && nodes[i - 1].sameMarkup(node)) {
                    val target = joined ?: nodes.subList(0, i).toMutableList().also { joined = it }
                    target[target.lastIndex] = node.withText((target.last() as TextNode).text + node.text)
                } else {
                    joined?.add(node)
                }
            }
            return Fragment(joined ?: nodes, size)
        }

        fun fromJson(schema: Schema, value: Json?): Fragment = when (value) {
            null, JsonNull -> empty
            is JsonArray -> from(value.items.map { Node.fromJson(schema, it) })
            else -> throw ProseMirrorException("Invalid input for Fragment.fromJSON")
        }
    }
}
