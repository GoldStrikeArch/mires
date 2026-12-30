// diff/children.js
import kotlin.math.sign

/** The first DOM node of the children from `start` on, or of what follows the component. */
internal fun VNode.firstDom(start: Int): DomNode? {
    val children = children.orEmpty()
    for (index in start until children.size) children[index]?.dom?.let { return it }
    return if (isDom) null else domSibling()
}

internal fun VNode.domSibling(): DomNode? = parent?.firstDom(index + 1)

internal fun diffChildren(
    parentDom: DomNode, rendered: Child?, parent: VNode, oldParent: VNode?, context: ContextMap,
    namespace: Namespace, commit: Commit, startDom: DomNode?,
): DomNode? {
    val oldChildren = oldParent?.children.orEmpty()
    var oldDom = constructNewChildren(parent, rendered, oldChildren, startDom)
    var firstDom: DomNode? = null
    parent.children?.forEachIndexed { index, child ->
        if (child == null) return@forEachIndexed
        val old = oldChildren.getOrNull(child.index)
        child.index = index
        val result = diff(parentDom, child, old, context, namespace, commit, oldDom)
        val dom = child.dom
        if (old?.ref != child.ref) {
            old?.ref?.let { applyRef(it, null, child, old) }
            commit.addRef(child)
        }
        firstDom = firstDom ?: dom

        oldDom = when {
            child.needsInsertion && (child.isDom || child.original == 0 || oldDom == null || oldDom !== old?.dom) ->
                insert(child, oldDom, parentDom, isMounting = old == null || old.original == 0)
            !child.isDom -> result
            else -> dom?.nextSibling
        }
        if (old?.parent != null) {
            old.parent = null
            old.dom = null
        }
        child.needsInsertion = false
        child.isLisCandidate = false
    }
    parent.dom = firstDom
    return oldDom
}

/** The vnode of a child: a new one for text, a list or a vnode that is already in use. */
private fun Child.toVNode(): VNode =
    when (this) {
        is VNode -> if (depth > 0) duplicate() else this
        is Text -> createVNode(TextNode(text))
        is Children -> createVNode(FragmentElement(this))
    }

/**
 * Matches the children with the old ones and marks those to insert or move. `skew` follows how far
 * insertions and removals have shifted the old positions.
 */
private fun constructNewChildren(
    parent: VNode, rendered: Child?, oldChildren: List<VNode?>, startDom: DomNode?,
): DomNode? {
    val items = if (rendered is Children) rendered.items else listOf(rendered)
    val children = ArrayList<VNode?>(items.size)
    parent.children = children
    var remaining = oldChildren.size
    var skew = 0
    var hasMoved = false

    for ((index, item) in items.withIndex()) {
        val child = item?.toVNode()
        children.add(child)
        if (child == null) continue
        val skewedIndex = index + skew
        child.parent = parent
        child.depth = parent.depth + 1
        val matchingIndex = findMatchingIndex(child, oldChildren, skewedIndex, remaining)
        child.index = matchingIndex
        val old = oldChildren.getOrNull(matchingIndex)
        if (matchingIndex != -1) remaining--
        old?.isMatched = true

        if (old == null || old.original == 0) {
            if (matchingIndex == -1) skew += oldChildren.size.compareTo(items.size)
            child.needsInsertion = child.isDom
        } else {
            child.isLisCandidate = true
            when (val distance = matchingIndex - skewedIndex) {
                -1, 0, 1 -> skew += distance
                else -> {
                    skew -= distance.sign
                    hasMoved = true
                }
            }
        }
    }
    if (hasMoved) markMoves(children)

    var oldDom = startDom
    if (remaining > 0) {
        for (old in oldChildren) {
            if (old == null || old.isMatched) continue
            if (old.dom === oldDom) oldDom = old.domSibling()
            unmount(old, old)
        }
    }
    return oldDom
}

/** Keeps a longest increasing run of old positions in place; the other matched children move. */
private fun markMoves(children: List<VNode?>) {
    val tails = ArrayList<Int>()
    val lengths = children.map { child ->
        if (child == null || !child.isLisCandidate) return@map 0
        var low = 0
        var high = tails.size
        while (low < high) {
            val middle = (low + high) shr 1
            if (tails[middle] < child.index) low = middle + 1 else high = middle
        }
        if (low == tails.size) tails.add(child.index) else tails[low] = child.index
        low + 1
    }
    var length = tails.size
    for (index in children.indices.reversed()) {
        when (lengths[index]) {
            0 -> {}
            length -> length--
            else -> children[index]?.needsInsertion = true
        }
    }
}

private fun findMatchingIndex(child: VNode, oldChildren: List<VNode?>, skewedIndex: Int, remaining: Int): Int {
    val candidate = oldChildren.getOrNull(skewedIndex)
    if (candidate == null && child.key == null && skewedIndex in oldChildren.indices) return skewedIndex
    if (candidate.matches(child)) return skewedIndex
    val isCandidateFree = candidate != null && !candidate.isMatched
    if (remaining > if (isCandidateFree) 1 else 0) {
        for (index in skewedIndex - 1 downTo 0) {
            if (oldChildren.getOrNull(index).matches(child)) return index
        }
        for (index in maxOf(skewedIndex + 1, 0) until oldChildren.size) {
            if (oldChildren[index].matches(child)) return index
        }
    }
    return -1
}

private fun VNode?.matches(child: VNode) =
    this != null && !isMatched && key == child.key && kind.hasTypeOf(child.kind)

private fun Kind.hasTypeOf(other: Kind) =
    when (this) {
        is TextNode -> other is TextNode
        is Element -> other is Element && tag == other.tag
        is ComponentElement<*> -> other is ComponentElement<*> && type === other.type
    }

/** Puts the DOM of the vnode before `before` and returns the node that follows it. */
private fun insert(vnode: VNode, before: DomNode?, parentDom: DomNode, isMounting: Boolean): DomNode? {
    if (!vnode.isDom) {
        return vnode.children.orEmpty().fold(before) { next, child ->
            if (child == null) return@fold next
            child.parent = vnode
            insert(child, next, parentDom, isMounting = false)
        }
    }
    var oldDom = before
    if (oldDom != null && oldDom.parentNode == null) oldDom = vnode.domSibling()?.takeIf { it.parentNode != null }
    val dom = vnode.dom ?: return oldDom
    val next = generateSequence(oldDom) { it.nextSibling }.firstOrNull { !it.isComment }
    if (dom !== next) {
        if (!isMounting && parentDom.canMove && dom.parentNode != null) {
            parentDom.moveBefore(dom, oldDom)
        } else {
            parentDom.insertBefore(dom, oldDom)
        }
    }
    // Comments belong to the server's markup, except those that open a streamed part.
    return generateSequence(dom.nextSibling) { it.nextSibling }
        .firstOrNull { !it.isComment || it.data.startsWith("\$s") }
}
