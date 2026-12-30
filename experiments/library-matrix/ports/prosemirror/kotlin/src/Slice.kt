package prosemirror

/** A piece cut out of a document. The nodes on its edges are open to the given depths. */
class Slice(val content: Fragment, val openStart: Int, val openEnd: Int) {
    val size: Int get() = content.size - openStart - openEnd

    fun insertAt(pos: Int, fragment: Fragment): Slice? =
        insertInto(content, pos + openStart, fragment, openStart + 1, openEnd + 1, null)
            ?.let { Slice(it, openStart, openEnd) }

    fun removeBetween(from: Int, to: Int) =
        Slice(removeRange(content, from + openStart, to + openStart), openStart, openEnd)

    fun eq(other: Slice) = content.eq(other.content) && openStart == other.openStart && openEnd == other.openEnd

    override fun toString() = "$content($openStart,$openEnd)"

    fun toJson(): Json {
        if (content.size == 0) return JsonNull
        val json = linkedMapOf("content" to content.toJson())
        if (openStart > 0) json["openStart"] = JsonNumber(openStart)
        if (openEnd > 0) json["openEnd"] = JsonNumber(openEnd)
        return JsonObject(json)
    }

    companion object {
        val empty = Slice(Fragment.empty, 0, 0)

        fun fromJson(schema: Schema, json: Json?): Slice = when (json) {
            null, JsonNull -> empty
            is JsonObject -> Slice(
                Fragment.fromJson(schema, json["content"]),
                openDepth(json["openStart"]),
                openDepth(json["openEnd"]),
            )
            else -> throw ProseMirrorException("Invalid input for Slice.fromJSON")
        }

        private fun openDepth(json: Json?): Int = when (json) {
            null -> 0
            is JsonNumber -> json.value
            else -> throw ProseMirrorException("Invalid input for Slice.fromJSON")
        }

        /** The slice of `fragment` that is as open as possible on both sides. */
        fun maxOpen(fragment: Fragment): Slice {
            val left = generateSequence(fragment.firstChild) { it.firstChild }.takeWhile { !it.isLeaf }
            val right = generateSequence(fragment.lastChild) { it.lastChild }.takeWhile { !it.isLeaf }
            return Slice(fragment, left.count(), right.count())
        }
    }
}

private fun removeRange(content: Fragment, from: Int, to: Int): Fragment {
    val (index, offset) = content.findIndex(from)
    val child = content.maybeChild(index)
    val (indexTo, offsetTo) = content.findIndex(to)
    if (child == null || offset == from || child is TextNode) {
        if (offsetTo != to && content.child(indexTo) !is TextNode) {
            throw ProseMirrorException("Removing non-flat range")
        }
        return content.cut(0, from).append(content.cut(to))
    }
    if (index != indexTo) throw ProseMirrorException("Removing non-flat range")
    val inner = removeRange(child.content, from - offset - 1, to - offset - 1)
    return content.replaceChild(index, child.copy(inner))
}

private fun insertInto(
    content: Fragment, distance: Int, insert: Fragment, openStart: Int, openEnd: Int, parent: Node?,
): Fragment? {
    val (index, offset) = content.findIndex(distance)
    val child = content.maybeChild(index)
    if (child == null || offset == distance || child is TextNode) {
        if (parent != null && openStart <= 0 && openEnd <= 0 && !parent.canReplace(index, index, insert)) return null
        return content.cut(0, distance).append(insert).append(content.cut(distance))
    }
    val inner = insertInto(
        child.content, distance - offset - 1, insert,
        if (index == 0) openStart - 1 else 0,
        if (index == content.childCount - 1) openEnd - 1 else 0,
        child,
    )
    return inner?.let { content.replaceChild(index, child.copy(it)) }
}
