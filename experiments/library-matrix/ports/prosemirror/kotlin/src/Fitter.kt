package prosemirror

/** The step that replaces a range by the parts of `slice` that fit there, or null if nothing changes. */
fun replaceStep(doc: Node, from: Int, to: Int, slice: Slice): Step? {
    if (from == to && slice.size == 0) return null
    val start = doc.resolve(from)
    val end = doc.resolve(to)
    if (fitsTrivially(start, end, slice)) return ReplaceStep(from, to, slice)
    return Fitter(start, end, slice).fit()
}

fun fitsTrivially(from: ResolvedPos, to: ResolvedPos, slice: Slice) =
    slice.openStart == 0 && slice.openEnd == 0 && from.start() == to.start() &&
        from.parent.canReplace(from.index(), to.index(), slice.content)

/** An open node on the edge that content is placed at, and what it accepts next. */
private class FrontierNode(val type: NodeType, var match: ContentMatch)

/** A place in the frontier for the content at `sliceDepth`, after `inject` or inside `wrap`. */
private class Fittable(
    val sliceDepth: Int,
    val frontierDepth: Int,
    val parent: Node?,
    val inject: Fragment? = null,
    val wrap: List<NodeType> = emptyList(),
)

private class CloseLevel(val depth: Int, val fit: Fragment, val move: ResolvedPos)

/**
 * Places the content of a slice into the gap between two positions. The content of each node that is open
 * on the left can be placed on its own: `frontier` holds the open nodes at the end of what has been
 * `placed`, starting with the ancestors of `from`, and is at last joined to `to`. What does not fit yet
 * stays in `unplaced`; there, more nodes are opened, or dropped if that does not help.
 */
private class Fitter(private val from: ResolvedPos, private val to: ResolvedPos, private var unplaced: Slice) {
    private val frontier = (0..from.depth).mapTo(mutableListOf()) { depth ->
        val node = from.node(depth)
        FrontierNode(node.type, node.contentMatchAt(from.indexAfter(depth)))
    }
    private var placed =
        (from.depth downTo 1).fold(Fragment.empty) { inner, depth -> Fragment.from(from.node(depth).copy(inner)) }

    private val depth: Int get() = frontier.size - 1

    fun fit(): Step? {
        while (unplaced.size > 0) {
            val fit = findFittable()
            if (fit != null) placeNodes(fit) else if (!openMore()) dropNode()
        }
        // Inline content after both the frontier and `to` has to move into the frontier's textblock. The
        // step is then a ReplaceAroundStep, and the fitting goes on to the end of the textblock around `to`.
        val moveInline = mustMoveInline()
        val placedSize = placed.size - depth - from.depth
        val end = close(if (moveInline == null) to else from.doc.resolve(moveInline)) ?: return null

        var content = placed
        var openStart = from.depth
        var openEnd = end.depth
        while (openStart > 0 && openEnd > 0 && content.childCount == 1) {
            content = content.firstChild!!.content
            openStart--
            openEnd--
        }
        val slice = Slice(content, openStart, openEnd)
        return when {
            moveInline != null -> ReplaceAroundStep(from.pos, moveInline, to.pos, to.end(), slice, placedSize)
            slice.size > 0 || from.pos != to.pos -> ReplaceStep(from.pos, end.pos, slice)
            else -> null
        }
    }

    private fun findFittable(): Fittable? {
        var startDepth = unplaced.openStart
        var current = unplaced.content
        var openEnd = unplaced.openEnd
        for (d in 0 until startDepth) {
            val node = current.firstChild!!
            if (current.childCount > 1) openEnd = 0
            if (node.type.spec.isolating && openEnd <= d) {
                startDepth = d
                break
            }
            current = node.content
        }
        // Wrapping is only tried when there is no place without it.
        for (wrapping in listOf(false, true)) {
            for (sliceDepth in (if (wrapping) unplaced.openStart else startDepth) downTo 0) {
                val parent = if (sliceDepth > 0) contentAt(unplaced.content, sliceDepth - 1).firstChild else null
                val first = (parent?.content ?: unplaced.content).firstChild
                for (frontierDepth in depth downTo 0) {
                    val open = frontier[frontierDepth]
                    if (wrapping) {
                        val wrap = first?.let { open.match.findWrapping(it.type) }
                        if (wrap != null) return Fittable(sliceDepth, frontierDepth, parent, wrap = wrap)
                    } else if (first != null) {
                        if (open.match.matchType(first.type) != null) return Fittable(sliceDepth, frontierDepth, parent)
                        val inject = open.match.fillBefore(Fragment.from(first))
                        if (inject != null) return Fittable(sliceDepth, frontierDepth, parent, inject)
                    } else if (parent != null && open.type.compatibleContent(parent.type)) {
                        return Fittable(sliceDepth, frontierDepth, parent)
                    }
                    if (parent != null && open.match.matchType(parent.type) != null) break
                }
            }
        }
        return null
    }

    private fun openMore(): Boolean {
        val content = unplaced.content
        val openStart = unplaced.openStart
        var openEnd = unplaced.openEnd
        if (openDepth(content, Fragment::firstChild) <= openStart) return false
        if (unplaced.size > 1 && openDepth(content, Fragment::lastChild) > openEnd) openEnd++
        unplaced = Slice(content, openStart + 1, openEnd)
        return true
    }

    private fun dropNode() {
        val content = unplaced.content
        val openStart = unplaced.openStart
        val openEnd = unplaced.openEnd
        val inner = contentAt(content, openStart)
        unplaced = if (inner.childCount <= 1 && openStart > 0) {
            val openAtEnd = content.size - openStart <= openStart + inner.size
            Slice(
                dropFromFragment(content, openStart - 1, 1), openStart - 1, if (openAtEnd) openStart - 1 else openEnd,
            )
        } else {
            Slice(dropFromFragment(content, openStart, 1), openStart, openEnd)
        }
    }

    private fun placeNodes(fit: Fittable) {
        while (depth > fit.frontierDepth) closeFrontierNode()
        for (type in fit.wrap) openFrontierNode(type)

        val slice = unplaced
        val sliceDepth = fit.sliceDepth
        val fragment = fit.parent?.content ?: slice.content
        val openStart = slice.openStart - sliceDepth
        var taken = 0
        val added = mutableListOf<Node>()
        val target = frontier[fit.frontierDepth]
        var match = target.match
        if (fit.inject != null) {
            added.addAll(fit.inject.content)
            match = match.matchFragment(fit.inject)!!
        }
        // How many nodes stay open at the end of the fragment: zero for the parent only, less for nothing.
        var openEndCount = fragment.size + sliceDepth - (slice.content.size - slice.openEnd)
        while (taken < fragment.childCount) {
            val next = fragment.child(taken)
            val matches = match.matchType(next.type) ?: break
            taken++
            if (taken > 1 || openStart == 0 || next.content.size > 0) { // Drop empty open nodes
                match = matches
                added.add(
                    closeNodeStart(
                        next.mark(target.type.allowedMarks(next.marks)),
                        if (taken == 1) openStart else 0,
                        if (taken == fragment.childCount) openEndCount else -1,
                    ),
                )
            }
        }
        val toEnd = taken == fragment.childCount
        if (!toEnd) openEndCount = -1

        placed = addToFragment(placed, fit.frontierDepth, Fragment.from(added))
        target.match = match

        // A node that was moved as a whole and is not open closes its frontier node.
        if (toEnd && openEndCount < 0 && fit.parent != null && fit.parent.type === frontier[depth].type &&
            frontier.size > 1
        ) {
            closeFrontierNode()
        }
        var current = added.lastOrNull()
        for (i in 0 until openEndCount) {
            val node = current ?: break
            frontier.add(FrontierNode(node.type, node.contentMatchAt(node.childCount)))
            current = node.lastChild
        }

        unplaced = when {
            !toEnd -> Slice(dropFromFragment(slice.content, sliceDepth, taken), sliceDepth, slice.openEnd)
            sliceDepth == 0 -> Slice.empty
            else -> Slice(
                dropFromFragment(slice.content, sliceDepth - 1, 1),
                sliceDepth - 1, if (openEndCount < 0) slice.openEnd else sliceDepth - 1,
            )
        }
    }

    /** Where the inline content after `to` ends, if it has to move into the frontier's textblock. */
    private fun mustMoveInline(): Int? {
        if (!to.parent.isTextblock) return null
        val top = frontier[depth]
        if (!top.type.isTextblock || contentAfterFits(to, to.depth, top.type, top.match, false) == null ||
            (to.depth == depth && findCloseLevel(to)?.depth == depth)
        ) {
            return null
        }
        var d = to.depth
        var after = to.after(d)
        while (d > 1 && after == to.end(--d)) after++
        return after
    }

    private fun findCloseLevel(to: ResolvedPos): CloseLevel? {
        for (i in minOf(depth, to.depth) downTo 0) {
            val open = frontier[i]
            val dropInner = i < to.depth && to.end(i + 1) == to.pos + (to.depth - (i + 1))
            val fit = contentAfterFits(to, i, open.type, open.match, dropInner) ?: continue
            val closes = (i - 1 downTo 0).all { d ->
                val matches = contentAfterFits(to, d, frontier[d].type, frontier[d].match, true)
                matches != null && matches.childCount == 0
            }
            if (closes) return CloseLevel(i, fit, if (dropInner) to.doc.resolve(to.after(i + 1)) else to)
        }
        return null
    }

    private fun close(to: ResolvedPos): ResolvedPos? {
        val close = findCloseLevel(to) ?: return null
        while (depth > close.depth) closeFrontierNode()
        if (close.fit.childCount > 0) placed = addToFragment(placed, close.depth, close.fit)
        val end = close.move
        for (d in close.depth + 1..end.depth) {
            val node = end.node(d)
            val added = node.type.contentMatch.fillBefore(node.content, true, end.index(d))!!
            openFrontierNode(node.type, node.attrs, added)
        }
        return end
    }

    private fun openFrontierNode(type: NodeType, attrs: Attrs? = null, content: Fragment = Fragment.empty) {
        val top = frontier[depth]
        // While closing there may be no match, as the fitted content was not counted; nothing reads it then.
        top.match = top.match.matchType(type) ?: top.match
        placed = addToFragment(placed, depth, Fragment.from(type.create(attrs, content)))
        frontier.add(FrontierNode(type, type.contentMatch))
    }

    private fun closeFrontierNode() {
        val open = frontier.removeLast()
        val added = open.match.fillBefore(Fragment.empty, true)!!
        if (added.childCount > 0) placed = addToFragment(placed, frontier.size, added)
    }
}

private fun dropFromFragment(fragment: Fragment, depth: Int, count: Int): Fragment {
    if (depth == 0) return fragment.cutByIndex(count, fragment.childCount)
    val first = fragment.firstChild!!
    return fragment.replaceChild(0, first.copy(dropFromFragment(first.content, depth - 1, count)))
}

private fun addToFragment(fragment: Fragment, depth: Int, content: Fragment): Fragment {
    if (depth == 0) return fragment.append(content)
    val last = fragment.lastChild!!
    return fragment.replaceChild(fragment.childCount - 1, last.copy(addToFragment(last.content, depth - 1, content)))
}

private fun contentAt(fragment: Fragment, depth: Int): Fragment =
    (0 until depth).fold(fragment) { inner, _ -> inner.firstChild!!.content }

/** Fills in what is missing before the content of the nodes that are open at the start. */
private fun closeNodeStart(node: Node, openStart: Int, openEnd: Int): Node {
    if (openStart <= 0) return node
    var fragment = node.content
    if (openStart > 1) {
        val inner = closeNodeStart(fragment.firstChild!!, openStart - 1, if (fragment.childCount == 1) openEnd - 1 else 0)
        fragment = fragment.replaceChild(0, inner)
    }
    val start = node.type.contentMatch
    fragment = start.fillBefore(fragment)!!.append(fragment)
    if (openEnd <= 0) fragment = fragment.append(start.matchFragment(fragment)!!.fillBefore(Fragment.empty, true)!!)
    return node.copy(fragment)
}

private fun contentAfterFits(to: ResolvedPos, depth: Int, type: NodeType, match: ContentMatch, open: Boolean): Fragment? {
    val node = to.node(depth)
    val index = if (open) to.indexAfter(depth) else to.index(depth)
    if (index == node.childCount && !type.compatibleContent(node.type)) return null
    val fit = match.fillBefore(node.content, true, index) ?: return null
    val invalidMarks = (index until node.childCount).any { !type.allowsMarks(node.child(it).marks) }
    return if (invalidMarks) null else fit
}

/** How many nodes can be opened along one side of a fragment. */
private inline fun openDepth(fragment: Fragment, side: (Fragment) -> Node?): Int {
    var current = fragment
    var count = 0
    while (true) {
        val child = side(current)
        if (child == null || child.isAtom) return count
        current = child.content
        count++
    }
}
