package prosemirror

class NodeSpecifier(val type: NodeType, val attrs: Attrs? = null)

private fun canCut(node: Node, start: Int, end: Int) =
    (start == 0 || node.canReplace(start, node.childCount)) && (end == node.childCount || node.canReplace(0, end))

/** The depth that the content of a range can be lifted to. */
fun liftTarget(range: NodeRange): Int? {
    val content = range.parent.content.cutByIndex(range.startIndex, range.endIndex)
    var contentBefore = 0
    var contentAfter = 0
    for (depth in range.depth downTo 0) {
        val node = range.from.node(depth)
        val index = range.from.index(depth) + contentBefore
        val endIndex = range.to.indexAfter(depth) - contentAfter
        if (depth < range.depth && node.canReplace(index, endIndex, content)) return depth
        if (depth == 0 || node.type.spec.isolating || !canCut(node, index, endIndex)) break
        if (index > 0) contentBefore = 1
        if (endIndex < node.childCount) contentAfter = 1
    }
    return null
}

/** Moves the content of a range out of its parents up to depth `target`, splitting them where needed. */
fun Transform.lift(range: NodeRange, target: Int) {
    val from = range.from
    val to = range.to
    val gapStart = from.before(range.depth + 1)
    val gapEnd = to.after(range.depth + 1)
    var start = gapStart
    var end = gapEnd

    var before = Fragment.empty
    var openStart = 0
    var splitting = false
    for (d in range.depth downTo target + 1) {
        if (splitting || from.index(d) > 0) {
            splitting = true
            before = Fragment.from(from.node(d).copy(before))
            openStart++
        } else {
            start--
        }
    }
    var after = Fragment.empty
    var openEnd = 0
    splitting = false
    for (d in range.depth downTo target + 1) {
        if (splitting || to.after(d + 1) < to.end(d)) {
            splitting = true
            after = Fragment.from(to.node(d).copy(after))
            openEnd++
        } else {
            end++
        }
    }
    val slice = Slice(before.append(after), openStart, openEnd)
    step(ReplaceAroundStep(start, end, gapStart, gapEnd, slice, before.size - openStart, true))
}

/** The wrappers that let a node of `type` be put around a range, including that node. */
fun findWrapping(range: NodeRange, type: NodeType, attrs: Attrs? = null): List<NodeSpecifier>? {
    val around = findWrappingOutside(range, type) ?: return null
    val inner = findWrappingInside(range, type) ?: return null
    return around.map { NodeSpecifier(it) } + NodeSpecifier(type, attrs) + inner.map { NodeSpecifier(it) }
}

private fun findWrappingOutside(range: NodeRange, type: NodeType): List<NodeType>? {
    val around = range.parent.contentMatchAt(range.startIndex).findWrapping(type) ?: return null
    val outer = around.firstOrNull() ?: type
    return around.takeIf { range.parent.canReplaceWith(range.startIndex, range.endIndex, outer) }
}

private fun findWrappingInside(range: NodeRange, type: NodeType): List<NodeType>? {
    val inner = range.parent.child(range.startIndex)
    val inside = type.contentMatch.findWrapping(inner.type) ?: return null
    val last = inside.lastOrNull() ?: type
    val match = last.contentMatch.matchFragment(range.parent.content, range.startIndex, range.endIndex)
    return inside.takeIf { match != null && match.validEnd }
}

fun Transform.wrap(range: NodeRange, wrappers: List<NodeSpecifier>) {
    val content = wrappers.foldRight(Fragment.empty) { wrapper, inner ->
        if (inner.size > 0 && wrapper.type.contentMatch.matchFragment(inner)?.validEnd != true) {
            throw ProseMirrorException(
                "Wrapper type given to Transform.wrap does not form valid content of its parent wrapper",
            )
        }
        Fragment.from(wrapper.type.create(wrapper.attrs, inner))
    }
    val start = range.start
    val end = range.end
    step(ReplaceAroundStep(start, end, start, end, Slice(content, 0, 0), wrappers.size, true))
}

/** What happens to line breaks when content moves between nodes that treat them differently. */
private enum class LinebreakConversion { NONE, TO_NEWLINES, TO_NODES }

private fun linebreakConversion(type: NodeType): LinebreakConversion {
    val replacement = type.schema.linebreakReplacement ?: return LinebreakConversion.NONE
    val pre = type.whitespace == Whitespace.PRE
    val supported = type.contentMatch.matchType(replacement) != null
    return when {
        pre && !supported -> LinebreakConversion.TO_NEWLINES
        !pre && supported -> LinebreakConversion.TO_NODES
        else -> LinebreakConversion.NONE
    }
}

/** Changes the textblocks in a range to another type of textblock. */
fun Transform.setBlockType(from: Int, to: Int, type: NodeType, attrs: Attrs? = null) {
    if (!type.isTextblock) throw ProseMirrorException("Type given to setBlockType should be a textblock")
    val mapFrom = steps.size
    doc.nodesBetween(from, to) { node, pos, _, _ ->
        if (node.isTextblock && !node.hasMarkup(type, attrs) &&
            canChangeType(doc, mapping.slice(mapFrom).map(pos), type)
        ) {
            val conversion = linebreakConversion(type)
            if (conversion == LinebreakConversion.TO_NEWLINES) replaceLinebreaks(node, pos, mapFrom)
            clearIncompatible(
                mapping.slice(mapFrom).map(pos, 1), type, clearNewlines = conversion == LinebreakConversion.NONE,
            )
            val current = mapping.slice(mapFrom)
            val start = current.map(pos, 1)
            val end = current.map(pos + node.nodeSize, 1)
            val slice = Slice(Fragment.from(type.create(attrs, marks = node.marks)), 0, 0)
            step(ReplaceAroundStep(start, end, start + 1, end - 1, slice, 1, true))
            if (conversion == LinebreakConversion.TO_NODES) replaceNewlines(node, pos, mapFrom)
            false
        } else {
            true
        }
    }
}

private fun Transform.replaceNewlines(node: Node, pos: Int, mapFrom: Int) = node.forEach { child, offset ->
    if (child is TextNode) {
        for ((i, char) in child.text.withIndex()) {
            if (char == '\n' || char == '\r') {
                val start = mapping.slice(mapFrom).map(pos + 1 + offset + i)
                replaceWith(start, start + 1, node.type.schema.linebreakReplacement!!.create())
            }
        }
    }
}

private fun Transform.replaceLinebreaks(node: Node, pos: Int, mapFrom: Int) = node.forEach { child, offset ->
    if (child.type === child.type.schema.linebreakReplacement) {
        val start = mapping.slice(mapFrom).map(pos + 1 + offset)
        replaceWith(start, start + 1, node.type.schema.text("\n"))
    }
}

private fun canChangeType(doc: Node, pos: Int, type: NodeType): Boolean {
    val start = doc.resolve(pos)
    val index = start.index()
    return start.parent.canReplaceWith(index, index + 1, type)
}

/** Changes the type, attributes and marks of the node at `pos`. */
fun Transform.setNodeMarkup(pos: Int, newType: NodeType?, attrs: Attrs? = null, marks: List<Mark>? = null) {
    val node = doc.nodeAt(pos) ?: throw ProseMirrorException("No node at given position")
    val type = newType ?: node.type
    val newNode = type.create(attrs, marks = marks ?: node.marks)
    if (node.isLeaf) {
        replaceWith(pos, pos + node.nodeSize, newNode)
        return
    }
    if (!type.validContent(node.content)) throw ProseMirrorException("Invalid content for node type ${type.name}")
    val end = pos + node.nodeSize
    step(ReplaceAroundStep(pos, end, pos + 1, end - 1, Slice(Fragment.from(newNode), 0, 0), 1, true))
}

/** Whether the node at `pos` can be split `depth` levels up. `typesAfter` overrides the types after the split. */
fun canSplit(doc: Node, pos: Int, depth: Int = 1, typesAfter: List<NodeSpecifier?> = emptyList()): Boolean {
    val at = doc.resolve(pos)
    val base = at.depth - depth
    val parent = at.parent
    val innerType = typesAfter.lastOrNull()?.type ?: parent.type
    if (base < 0 || parent.type.spec.isolating || !parent.canReplace(at.index(), parent.childCount) ||
        !innerType.validContent(parent.content.cutByIndex(at.index(), parent.childCount))
    ) {
        return false
    }
    var i = depth - 2
    for (d in at.depth - 1 downTo base + 1) {
        val node = at.node(d)
        val index = at.index(d)
        if (node.type.spec.isolating) return false
        var rest = node.content.cutByIndex(index, node.childCount)
        typesAfter.getOrNull(i + 1)?.let { rest = rest.replaceChild(0, it.type.create(it.attrs)) }
        val after = typesAfter.getOrNull(i)?.type ?: node.type
        if (!node.canReplace(index + 1, node.childCount) || !after.validContent(rest)) return false
        i--
    }
    val index = at.indexAfter(base)
    val baseType = typesAfter.firstOrNull()?.type ?: at.node(base + 1).type
    return at.node(base).canReplaceWith(index, index, baseType)
}

fun Transform.split(pos: Int, depth: Int = 1, typesAfter: List<NodeSpecifier?> = emptyList()) {
    val at = doc.resolve(pos)
    var before = Fragment.empty
    var after = Fragment.empty
    var i = depth - 1
    for (d in at.depth downTo at.depth - depth + 1) {
        before = Fragment.from(at.node(d).copy(before))
        val typeAfter = typesAfter.getOrNull(i--)
        after = Fragment.from(typeAfter?.type?.create(typeAfter.attrs, after) ?: at.node(d).copy(after))
    }
    step(ReplaceStep(pos, pos, Slice(before.append(after), depth, depth), true))
}

fun canJoin(doc: Node, pos: Int): Boolean {
    val at = doc.resolve(pos)
    val index = at.index()
    return joinable(at.nodeBefore, at.nodeAfter) && at.parent.canReplace(index, index + 1)
}

private fun canAppendWithSubstitutedLinebreaks(a: Node, b: Node): Boolean {
    var match = a.contentMatchAt(a.childCount)
    val schema = a.type.schema
    for (child in b.content.content) {
        val type = if (child.type === schema.linebreakReplacement) schema.text else child.type
        match = match.matchType(type) ?: return false
        if (!a.type.allowsMarks(child.marks)) return false
    }
    return match.validEnd
}

private fun joinable(a: Node?, b: Node?) =
    a != null && b != null && !a.isLeaf && canAppendWithSubstitutedLinebreaks(a, b)

/** The nearest position at or above `pos` where two blocks that are not textblocks can be joined. */
fun joinPoint(doc: Node, pos: Int, dir: Int = -1): Int? {
    val at = doc.resolve(pos)
    var point = pos
    for (d in at.depth downTo 0) {
        val before: Node?
        val after: Node?
        var index = at.index(d)
        if (d == at.depth) {
            before = at.nodeBefore
            after = at.nodeAfter
        } else if (dir > 0) {
            before = at.node(d + 1)
            index++
            after = at.node(d).maybeChild(index)
        } else {
            before = at.node(d).maybeChild(index - 1)
            after = at.node(d + 1)
        }
        if (before != null && !before.isTextblock && joinable(before, after) &&
            at.node(d).canReplace(index, index + 1)
        ) {
            return point
        }
        if (d > 0) point = if (dir < 0) at.before(d) else at.after(d)
    }
    return null
}

/** Joins the blocks around `pos`, `depth` levels deep. */
fun Transform.join(pos: Int, depth: Int = 1) {
    val before = doc.resolve(pos - depth)
    val beforeType = before.parent.type
    val conversion = if (beforeType.inlineContent) linebreakConversion(beforeType) else LinebreakConversion.NONE
    val mapFrom = steps.size
    if (conversion == LinebreakConversion.TO_NEWLINES) {
        val after = doc.resolve(pos + depth)
        replaceLinebreaks(after.parent, after.before(), mapFrom)
    }
    if (beforeType.inlineContent) {
        clearIncompatible(
            pos + depth - 1, beforeType, before.parent.contentMatchAt(before.index()),
            conversion == LinebreakConversion.NONE,
        )
    }
    val current = mapping.slice(mapFrom)
    val start = current.map(pos - depth)
    step(ReplaceStep(start, current.map(pos + depth, -1), Slice.empty, true))
    if (conversion == LinebreakConversion.TO_NODES) {
        val full = doc.resolve(start)
        replaceNewlines(full.parent, full.before(), steps.size)
    }
}

/** A position near `pos` where a node of `type` can be inserted, searching upwards at the edge of parents. */
fun insertPoint(doc: Node, pos: Int, type: NodeType): Int? {
    val at = doc.resolve(pos)
    if (at.parent.canReplaceWith(at.index(), at.index(), type)) return pos
    if (at.parentOffset == 0) {
        for (d in at.depth - 1 downTo 0) {
            val index = at.index(d)
            if (at.node(d).canReplaceWith(index, index, type)) return at.before(d + 1)
            if (index > 0) return null
        }
    }
    if (at.parentOffset == at.parent.content.size) {
        for (d in at.depth - 1 downTo 0) {
            val index = at.indexAfter(d)
            if (at.node(d).canReplaceWith(index, index, type)) return at.after(d + 1)
            if (index < at.node(d).childCount) return null
        }
    }
    return null
}

/** Where a dropped slice goes: the closest position around `pos` that accepts it, if necessary wrapped. */
fun dropPoint(doc: Node, pos: Int, slice: Slice): Int? {
    val at = doc.resolve(pos)
    if (slice.content.size == 0) return pos
    val content = (0 until slice.openStart).fold(slice.content) { inner, _ -> inner.firstChild!!.content }
    for (wrapping in if (slice.openStart == 0 && slice.size > 0) listOf(false, true) else listOf(false)) {
        for (d in at.depth downTo 0) {
            val nearest = when {
                d == at.depth -> 0
                at.pos * 2 <= at.start(d + 1) + at.end(d + 1) -> -1
                else -> 1
            }
            for (bias in if (nearest == 0) listOf(0) else listOf(nearest, -nearest)) {
                val insertPos = at.index(d) + if (bias > 0) 1 else 0
                val parent = at.node(d)
                val fits = if (wrapping) {
                    parent.contentMatchAt(insertPos).findWrapping(content.firstChild!!.type)?.firstOrNull()
                        ?.let { parent.canReplaceWith(insertPos, insertPos, it) } ?: false
                } else {
                    parent.canReplace(insertPos, insertPos, content)
                }
                if (fits) return if (bias == 0) at.pos else if (bias < 0) at.before(d + 1) else at.after(d + 1)
            }
        }
    }
    return null
}
