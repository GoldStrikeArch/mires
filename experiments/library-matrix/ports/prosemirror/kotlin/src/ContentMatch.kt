package prosemirror

class MatchEdge(val type: NodeType, val next: ContentMatch)

/** A state of the automaton that a content expression compiles to. */
class ContentMatch(val validEnd: Boolean) {
    val next = mutableListOf<MatchEdge>()
    private val wrapCache = mutableListOf<Pair<NodeType, List<NodeType>?>>()

    fun matchType(type: NodeType): ContentMatch? {
        for (edge in next) if (edge.type === type) return edge.next
        return null
    }

    fun matchFragment(fragment: Fragment, start: Int = 0, end: Int = fragment.childCount): ContentMatch? {
        var current: ContentMatch? = this
        var i = start
        while (current != null && i < end) current = current.matchType(fragment.child(i++).type)
        return current
    }

    val inlineContent: Boolean get() = next.isNotEmpty() && next[0].type.isInline

    fun compatible(other: ContentMatch): Boolean =
        next.any { edge -> other.next.any { it.type === edge.type } }

    /** The nodes to insert before `after` so that it matches here, and up to a valid end with `toEnd`. */
    fun fillBefore(after: Fragment, toEnd: Boolean = false, startIndex: Int = 0): Fragment? {
        val seen = mutableListOf(this)
        fun search(match: ContentMatch, types: List<NodeType>): Fragment? {
            val finished = match.matchFragment(after, startIndex)
            if (finished != null && (!toEnd || finished.validEnd)) {
                return Fragment.from(types.map { it.createAndFill()!! })
            }
            for (edge in match.next) {
                if (edge.type.isGeneratable && edge.next !in seen) {
                    seen.add(edge.next)
                    search(edge.next, types + edge.type)?.let { return it }
                }
            }
            return null
        }
        return search(this, emptyList())
    }

    /** The shortest list of node types that `target` can be wrapped in to fit here. */
    fun findWrapping(target: NodeType): List<NodeType>? {
        for ((type, wrapping) in wrapCache) if (type === target) return wrapping
        return computeWrapping(target).also { wrapCache.add(target to it) }
    }

    private class Active(val match: ContentMatch, val type: NodeType?, val via: Active?)

    private fun computeWrapping(target: NodeType): List<NodeType>? {
        val seen = mutableSetOf<String>()
        val active = mutableListOf(Active(this, null, null))
        while (active.isNotEmpty()) {
            val current = active.removeAt(0)
            if (current.match.matchType(target) != null) {
                return generateSequence(current) { it.via }.mapNotNull { it.type }.toList().reversed()
            }
            for (edge in current.match.next) {
                val type = edge.type
                if (!type.isLeaf && !type.hasRequiredAttrs && type.name !in seen &&
                    (current.type == null || edge.next.validEnd)
                ) {
                    active.add(Active(type.contentMatch, type, current))
                    seen.add(type.name)
                }
            }
        }
        return null
    }

    override fun toString(): String {
        val seen = mutableListOf<ContentMatch>()
        fun scan(match: ContentMatch) {
            seen.add(match)
            for (edge in match.next) if (edge.next !in seen) scan(edge.next)
        }
        scan(this)
        return seen.withIndex().joinToString("\n") { (i, match) ->
            val edges = match.next.joinToString(", ") { "${it.type.name}->${seen.indexOf(it.next)}" }
            "$i${if (match.validEnd) "*" else " "} $edges"
        }
    }

    companion object {
        val empty = ContentMatch(true)

        fun parse(source: String, nodeTypes: Map<String, NodeType>): ContentMatch {
            val stream = TokenStream(source, nodeTypes)
            if (stream.next == null) return empty
            val expression = parseExpression(stream)
            if (stream.next != null) stream.fail("Unexpected trailing text")
            return compileToDfa(compileToNfa(expression)).also { checkForDeadEnds(it, stream) }
        }
    }
}

private fun checkForDeadEnds(match: ContentMatch, stream: TokenStream) {
    val work = mutableListOf(match)
    var i = 0
    while (i < work.size) {
        val state = work[i++]
        var dead = !state.validEnd
        for (edge in state.next) {
            if (dead && edge.type.isGeneratable) dead = false
            if (edge.next !in work) work.add(edge.next)
        }
        if (dead) {
            val names = state.next.joinToString(", ") { it.type.name }
            stream.fail(
                "Only non-generatable nodes ($names) in a required position " +
                    "(see https://prosemirror.net/docs/guide/#generatable)",
            )
        }
    }
}
