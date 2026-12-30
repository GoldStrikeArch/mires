package prosemirror

/** An ancestor of a position, the index of the child it points at, and where that child starts. */
class PathStep(val node: Node, val index: Int, val offset: Int)

/** A position with the nodes around it. */
class ResolvedPos(val pos: Int, private val path: List<PathStep>, val parentOffset: Int) {
    val depth: Int = path.size - 1

    val parent: Node get() = path[depth].node
    val doc: Node get() = path[0].node

    fun node(depth: Int): Node = path[depth].node

    fun index(depth: Int = this.depth): Int = path[depth].index

    fun indexAfter(depth: Int = this.depth): Int =
        index(depth) + if (depth == this.depth && textOffset == 0) 0 else 1

    fun start(depth: Int = this.depth): Int = if (depth == 0) 0 else path[depth - 1].offset + 1

    fun end(depth: Int = this.depth): Int = start(depth) + node(depth).content.size

    fun before(depth: Int = this.depth): Int {
        if (depth == 0) throw ProseMirrorException("There is no position before the top-level node")
        return if (depth == this.depth + 1) pos else path[depth - 1].offset
    }

    fun after(depth: Int = this.depth): Int {
        if (depth == 0) throw ProseMirrorException("There is no position after the top-level node")
        return if (depth == this.depth + 1) pos else path[depth - 1].offset + path[depth].node.nodeSize
    }

    val textOffset: Int get() = pos - path[depth].offset

    val nodeAfter: Node?
        get() {
            val index = index()
            if (index == parent.childCount) return null
            val child = parent.child(index)
            val offset = textOffset
            return if (offset > 0) child.cut(offset, child.nodeSize) else child
        }

    val nodeBefore: Node?
        get() {
            val index = index()
            val offset = textOffset
            if (offset > 0) return parent.child(index).cut(0, offset)
            return if (index == 0) null else parent.child(index - 1)
        }

    /** The marks that text typed here gets. */
    fun marks(): List<Mark> {
        val index = index()
        if (parent.content.size == 0) return Mark.none
        if (textOffset > 0) return parent.child(index).marks
        val before = parent.maybeChild(index - 1)
        val after = parent.maybeChild(index)
        val main = before ?: after!!
        val other = if (before == null) null else after
        var marks = main.marks
        var i = 0
        while (i < marks.size) {
            val mark = marks[i]
            if (!mark.type.spec.inclusive && (other == null || !mark.isInSet(other.marks))) {
                marks = mark.removeFromSet(marks)
            } else {
                i++
            }
        }
        return marks
    }

    fun sharedDepth(pos: Int): Int {
        for (depth in this.depth downTo 1) if (start(depth) <= pos && end(depth) >= pos) return depth
        return 0
    }

    fun blockRange(other: ResolvedPos = this, accept: ((Node) -> Boolean)? = null): NodeRange? {
        if (other.pos < pos) return other.blockRange(this)
        for (d in depth - (if (parent.inlineContent || pos == other.pos) 1 else 0) downTo 0) {
            if (other.pos <= end(d) && (accept == null || accept(node(d)))) return NodeRange(this, other, d)
        }
        return null
    }

    override fun toString(): String =
        (1..depth).joinToString("/") { "${node(it).type.name}_${index(it - 1)}" } + ":$parentOffset"

    companion object {
        fun resolve(doc: Node, pos: Int): ResolvedPos {
            if (pos < 0 || pos > doc.content.size) throw ProseMirrorException("Position $pos out of range")
            val path = mutableListOf<PathStep>()
            var start = 0
            var parentOffset = pos
            var node = doc
            while (true) {
                val (index, offset) = node.content.findIndex(parentOffset)
                val rest = parentOffset - offset
                path.add(PathStep(node, index, start + offset))
                if (rest == 0) break
                node = node.child(index)
                if (node is TextNode) break
                parentOffset = rest - 1
                start += offset + 1
            }
            return ResolvedPos(pos, path, parentOffset)
        }

        fun resolveCached(doc: Node, pos: Int): ResolvedPos {
            val cache = resolveCache.get(doc) ?: ResolveCache().also { resolveCache.set(doc, it) }
            return cache.find(pos) ?: resolve(doc, pos).also(cache::add)
        }
    }
}

/** The last positions that were resolved in a document. */
private class ResolveCache {
    private val entries = mutableListOf<ResolvedPos>()
    private var oldest = 0

    fun find(pos: Int): ResolvedPos? {
        for (entry in entries) if (entry.pos == pos) return entry
        return null
    }

    fun add(entry: ResolvedPos) {
        if (entries.size < CAPACITY) entries.add(entry) else entries[oldest] = entry
        oldest = (oldest + 1) % CAPACITY
    }

    private companion object {
        const val CAPACITY = 12
    }
}

private external class WeakMap<K : Any, V : Any> {
    fun get(key: K): V?
    fun set(key: K, value: V)
}

private val resolveCache = WeakMap<Node, ResolveCache>()

/** A flat range of siblings between two positions, at a depth that both share. */
class NodeRange(val from: ResolvedPos, val to: ResolvedPos, val depth: Int) {
    val start: Int get() = from.before(depth + 1)
    val end: Int get() = to.after(depth + 1)
    val parent: Node get() = from.node(depth)
    val startIndex: Int get() = from.index(depth)
    val endIndex: Int get() = to.indexAfter(depth)
}
