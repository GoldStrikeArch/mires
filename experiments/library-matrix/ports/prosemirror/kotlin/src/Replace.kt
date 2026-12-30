package prosemirror

/** The document around `from` with everything up to `to` replaced by the slice. */
fun replace(from: ResolvedPos, to: ResolvedPos, slice: Slice): Node {
    if (slice.openStart > from.depth) throw ReplaceException("Inserted content deeper than insertion position")
    if (from.depth - slice.openStart != to.depth - slice.openEnd) throw ReplaceException("Inconsistent open depths")
    return replaceOuter(from, to, slice, 0)
}

private fun replaceOuter(from: ResolvedPos, to: ResolvedPos, slice: Slice, depth: Int): Node {
    val index = from.index(depth)
    val node = from.node(depth)
    if (index == to.index(depth) && depth < from.depth - slice.openStart) {
        return node.copy(node.content.replaceChild(index, replaceOuter(from, to, slice, depth + 1)))
    }
    if (slice.content.size == 0) return close(node, replaceTwoWay(from, to, depth))
    if (slice.openStart == 0 && slice.openEnd == 0 && from.depth == depth && to.depth == depth) {
        val content = from.parent.content
        val before = content.cut(0, from.parentOffset)
        return close(from.parent, before.append(slice.content).append(content.cut(to.parentOffset)))
    }
    val (start, end) = prepareSliceForReplace(slice, from)
    return close(node, replaceThreeWay(from, start, end, to, depth))
}

private fun checkJoin(main: Node, sub: Node) {
    if (!sub.type.compatibleContent(main.type)) {
        throw ReplaceException("Cannot join ${sub.type.name} onto ${main.type.name}")
    }
}

private fun joinable(before: ResolvedPos, after: ResolvedPos, depth: Int): Node {
    val node = before.node(depth)
    checkJoin(node, after.node(depth))
    return node
}

private fun addNode(child: Node, target: MutableList<Node>) {
    val last = target.lastOrNull()
    if (child is TextNode && last is TextNode && child.sameMarkup(last)) {
        target[target.lastIndex] = child.withText(last.text + child.text)
    } else {
        target.add(child)
    }
}

private fun addRange(start: ResolvedPos?, end: ResolvedPos?, depth: Int, target: MutableList<Node>) {
    val node = (end ?: start)!!.node(depth)
    var startIndex = 0
    val endIndex = end?.index(depth) ?: node.childCount
    if (start != null) {
        startIndex = start.index(depth)
        if (start.depth > depth) {
            startIndex++
        } else if (start.textOffset > 0) {
            addNode(start.nodeAfter!!, target)
            startIndex++
        }
    }
    for (i in startIndex until endIndex) addNode(node.child(i), target)
    if (end != null && end.depth == depth && end.textOffset > 0) addNode(end.nodeBefore!!, target)
}

private fun close(node: Node, content: Fragment): Node {
    if (!node.type.validContent(content)) throw ReplaceException("Invalid content for node ${node.type.name}")
    return node.copy(content)
}

private fun replaceThreeWay(
    from: ResolvedPos, start: ResolvedPos, end: ResolvedPos, to: ResolvedPos, depth: Int,
): Fragment {
    val openStart = if (from.depth > depth) joinable(from, start, depth + 1) else null
    val openEnd = if (to.depth > depth) joinable(end, to, depth + 1) else null
    val content = mutableListOf<Node>()
    addRange(null, from, depth, content)
    if (openStart != null && openEnd != null && start.index(depth) == end.index(depth)) {
        checkJoin(openStart, openEnd)
        addNode(close(openStart, replaceThreeWay(from, start, end, to, depth + 1)), content)
    } else {
        if (openStart != null) addNode(close(openStart, replaceTwoWay(from, start, depth + 1)), content)
        addRange(start, end, depth, content)
        if (openEnd != null) addNode(close(openEnd, replaceTwoWay(end, to, depth + 1)), content)
    }
    addRange(to, null, depth, content)
    return Fragment(content)
}

private fun replaceTwoWay(from: ResolvedPos, to: ResolvedPos, depth: Int): Fragment {
    val content = mutableListOf<Node>()
    addRange(null, from, depth, content)
    if (from.depth > depth) {
        val node = joinable(from, to, depth + 1)
        addNode(close(node, replaceTwoWay(from, to, depth + 1)), content)
    }
    addRange(to, null, depth, content)
    return Fragment(content)
}

/** Wraps the slice in the ancestors it goes into, so that its ends resolve to the same depths. */
private fun prepareSliceForReplace(slice: Slice, along: ResolvedPos): Pair<ResolvedPos, ResolvedPos> {
    val extra = along.depth - slice.openStart
    var node = along.node(extra).copy(slice.content)
    for (i in extra - 1 downTo 0) node = along.node(i).copy(Fragment.from(node))
    return node.resolveNoCache(slice.openStart + extra) to
        node.resolveNoCache(node.content.size - slice.openEnd - extra)
}
