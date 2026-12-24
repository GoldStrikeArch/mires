// List.js of Immutable.js 5.2.1 for Int values: a 32-way trie of fixed depth plus a tail node with
// the last one to 32 values. `origin` and `capacity` are the raw indices of the first value and of
// the end, so shifting and unshifting move the origin.
package immutable

import kotlin.math.max
import kotlin.math.min

private const val MAX_LIST_SIZE = 1073741824

/** The value of a leaf slot outside the list's bounds, which nothing reads. */
private const val HOLE = 0

/** `VNode`: inner nodes hold nodes and leaves hold values. An array may be shorter than 32. */
internal abstract class VNode(val owner: Owner?) {
    abstract val isEmpty: Boolean
    abstract fun removeBefore(owner: Owner, level: Int, index: Int): VNode
    abstract fun removeAfter(owner: Owner, level: Int, index: Int): VNode

    fun isEditableBy(owner: Owner?): Boolean = owner != null && owner === this.owner
}

internal class Branch(owner: Owner?, private var children: Array<VNode?>) : VNode(owner) {
    override val isEmpty get() = children.size == 0

    fun childAt(idx: Int): VNode? = if (idx < children.size) children[idx] else null

    /** `editableVNode`, followed by the write of one slot. */
    fun withChild(owner: Owner?, idx: Int, child: VNode?): Branch {
        if (!isEditableBy(owner)) return Branch(owner, children.with(idx, child, null))
        if (idx < children.size) children[idx] = child else children = children.with(idx, child, null)
        return this
    }

    override fun removeBefore(owner: Owner, level: Int, index: Int): VNode {
        if (index and ((1 shl (level + SHIFT)) - 1) == 0 || isEmpty) return this
        val originIndex = (index ushr level) and MASK
        if (originIndex >= children.size) return Branch(owner, emptyArray())
        val removingFirst = originIndex == 0
        val oldChild = children[originIndex]
        val newChild = oldChild?.removeBefore(owner, level - SHIFT, index)
        if (removingFirst && (newChild == null || newChild === oldChild)) return this
        val editable = if (isEditableBy(owner)) this else Branch(owner, children.copyOf())
        for (i in 0 until originIndex) editable.children[i] = null
        if (newChild != null) editable.children[originIndex] = newChild
        return editable
    }

    override fun removeAfter(owner: Owner, level: Int, index: Int): VNode {
        if (index == 1 shl (level + SHIFT) || isEmpty) return this
        val sizeIndex = ((index - 1) ushr level) and MASK
        if (sizeIndex >= children.size) return this
        val oldChild = children[sizeIndex]
        val newChild = oldChild?.removeAfter(owner, level - SHIFT, index)
        if (newChild === oldChild && sizeIndex == children.size - 1) return this
        val newChildren = if (isEditableBy(owner)) children.first(sizeIndex + 1) else children.copyOfRange(0, sizeIndex + 1)
        if (newChild != null) newChildren[sizeIndex] = newChild
        if (!isEditableBy(owner)) return Branch(owner, newChildren)
        children = newChildren
        return this
    }
}

internal class Leaf(owner: Owner?, private var values: Array<Int>) : VNode(owner) {
    override val isEmpty get() = values.size == 0

    fun valueAt(idx: Int): Int = values[idx]

    fun holds(idx: Int, value: Int): Boolean = idx < values.size && values[idx] == value

    /** `editableVNode`, followed by the write of one slot. */
    fun withValue(owner: Owner?, idx: Int, value: Int): Leaf {
        if (!isEditableBy(owner)) return Leaf(owner, values.with(idx, value, HOLE))
        if (idx < values.size) values[idx] = value else values = values.with(idx, value, HOLE)
        return this
    }

    override fun removeBefore(owner: Owner, level: Int, index: Int): VNode {
        val originIndex = index and MASK
        if (originIndex == 0 || isEmpty) return this
        if (originIndex >= values.size) return Leaf(owner, emptyArray())
        val editable = if (isEditableBy(owner)) this else Leaf(owner, values.copyOf())
        for (i in 0 until originIndex) editable.values[i] = HOLE
        return editable
    }

    override fun removeAfter(owner: Owner, level: Int, index: Int): VNode {
        if (index == SIZE || isEmpty) return this
        val sizeIndex = (index - 1) and MASK
        if (sizeIndex >= values.size) return this
        if (!isEditableBy(owner)) return Leaf(owner, values.copyOfRange(0, sizeIndex + 1))
        values = values.first(sizeIndex + 1)
        return this
    }
}

private fun childAt(node: VNode?, idx: Int): VNode? = if (node is Branch) node.childAt(idx) else null

private fun withChild(node: VNode?, owner: Owner?, idx: Int, child: VNode?): Branch =
    if (node is Branch) node.withChild(owner, idx, child) else Branch(owner, emptyArray<VNode?>().with(idx, child, null))

/** Returns the node itself when it held the value already. */
private fun updateVNode(node: VNode?, owner: Owner?, level: Int, index: Int, value: Int, didAlter: Ref): VNode? {
    val idx = (index ushr level) and MASK
    if (level > 0) {
        val lowerNode = childAt(node, idx)
        val newLowerNode = updateVNode(lowerNode, owner, level - SHIFT, index, value, didAlter)
        return if (newLowerNode === lowerNode) node else withChild(node, owner, idx, newLowerNode)
    }
    if (node is Leaf) {
        if (node.holds(idx, value)) return node
        didAlter.value = true
        return node.withValue(owner, idx, value)
    }
    didAlter.value = true
    return Leaf(owner, emptyArray<Int>().with(idx, value, HOLE))
}

/** Puts the old tail at its place in the trie. */
private fun mergeTail(node: VNode?, owner: Owner, level: Int, tailOffset: Int, tail: VNode): VNode {
    val idx = (tailOffset ushr level) and MASK
    val child = if (level > SHIFT) mergeTail(childAt(node, idx), owner, level - SHIFT, tailOffset, tail) else tail
    return withChild(node, owner, idx, child)
}

private fun tailOffset(size: Int): Int = if (size < SIZE) 0 else ((size - 1) ushr SHIFT) shl SHIFT

private fun resolveIndex(index: Int, size: Int): Int = if (index < 0) max(0, size + index) else min(size, index)

class ImmutableList private constructor(
    private var origin: Int, private var capacity: Int, private var level: Int, private var root: VNode?, private var tail: VNode?,
    private var owner: Owner?,
) {
    /** An empty list. */
    constructor() : this(0, 0, SHIFT, null, null, null)

    var size = capacity - origin
        private set
    private var altered = false

    /** `wrapIndex`: a negative index counts from the end. */
    private fun wrapIndex(index: Int): Int = if (index < 0) size + index else index

    fun get(index: Int, notSet: Int): Int {
        val wrapped = wrapIndex(index)
        if (wrapped < 0 || wrapped >= size) return notSet
        val rawIndex = wrapped + origin
        val node = listNodeFor(rawIndex)
        return if (node is Leaf) node.valueAt(rawIndex and MASK) else notSet
    }

    /** The leaf that holds the raw index, or null for a region without one. */
    private fun listNodeFor(rawIndex: Int): VNode? {
        if (rawIndex >= tailOffset(capacity)) return tail
        if (rawIndex >= 1 shl (level + SHIFT)) return null
        var node = root
        var level = level
        while (node != null && level > 0) {
            node = childAt(node, (rawIndex ushr level) and MASK)
            level -= SHIFT
        }
        return node
    }

    fun set(index: Int, value: Int): ImmutableList {
        val wrapped = wrapIndex(index)
        if (wrapped >= size || wrapped < 0) {
            return withMutations { list ->
                if (wrapped < 0) list.setBounds(wrapped, null).set(0, value)
                else list.setBounds(0, wrapped + 1).set(wrapped, value)
            }
        }

        val rawIndex = wrapped + origin
        var newTail = tail
        var newRoot = root
        val didAlter = Ref()
        if (rawIndex >= tailOffset(capacity)) newTail = updateVNode(newTail, owner, 0, rawIndex, value, didAlter)
        else newRoot = updateVNode(newRoot, owner, level, rawIndex, value, didAlter)
        if (!didAlter.value) return this
        if (owner != null) {
            root = newRoot
            tail = newTail
            altered = true
            return this
        }
        return ImmutableList(origin, capacity, level, newRoot, newTail, null)
    }

    fun push(value: Int): ImmutableList {
        val oldSize = size
        return withMutations { list ->
            list.setBounds(0, oldSize + 1)
            list.set(oldSize, value)
        }
    }

    fun pop(): ImmutableList = setBounds(0, -1)

    fun unshift(value: Int): ImmutableList = withMutations { list ->
        list.setBounds(-1, null)
        list.set(0, value)
    }

    fun shift(): ImmutableList = setBounds(1, null)

    fun slice(begin: Int, end: Int): ImmutableList =
        if ((begin == 0 || begin <= -size) && end >= size) this
        else setBounds(resolveIndex(begin, size), resolveIndex(end, size))

    private fun clear(): ImmutableList {
        if (size == 0) return this
        if (owner == null) return ImmutableList()
        size = 0
        origin = 0
        capacity = 0
        level = SHIFT
        root = null
        tail = null
        altered = true
        return this
    }

    /**
     * `setListBounds`: moves the start by `begin` and sets the end, relative to the old end when
     * `end` is negative and unchanged when it is null.
     */
    private fun setBounds(begin: Int, end: Int?): ImmutableList {
        val owner = owner ?: Owner()
        var oldOrigin = origin
        var oldCapacity = capacity
        var newOrigin = oldOrigin + begin
        var newCapacity = if (end == null) oldCapacity else if (end < 0) oldCapacity + end else oldOrigin + end
        // `validateListBoundsRequest`: keep the bounds in the trie's 32-bit range.
        require(newCapacity <= MAX_LIST_SIZE && newOrigin >= -MAX_LIST_SIZE && newCapacity - newOrigin <= MAX_LIST_SIZE) {
            "Invalid List size: a List cannot hold more than $MAX_LIST_SIZE (2 ** 30) values."
        }
        if (newOrigin == oldOrigin && newCapacity == oldCapacity) return this

        // If it's going to end after it starts, it's empty.
        if (newOrigin >= newCapacity) return clear()

        var newLevel = level
        var newRoot = root

        // A new origin below zero needs a higher root, which shifts every raw index.
        var offsetShift = 0
        while (newOrigin + offsetShift < 0) {
            newRoot = Branch(owner, if (newRoot != null && !newRoot.isEmpty) arrayOf(null, newRoot) else emptyArray())
            newLevel += SHIFT
            offsetShift += 1 shl newLevel
        }
        if (offsetShift != 0) {
            newOrigin += offsetShift
            oldOrigin += offsetShift
            newCapacity += offsetShift
            oldCapacity += offsetShift
        }

        val oldTailOffset = tailOffset(oldCapacity)
        val newTailOffset = tailOffset(newCapacity)

        // A new size might need a higher root. From 2 ** 31 on, a level holds every size.
        while (newLevel + SHIFT < 31 && newTailOffset >= 1 shl (newLevel + SHIFT)) {
            newRoot = Branch(owner, if (newRoot != null && !newRoot.isEmpty) arrayOf(newRoot) else emptyArray())
            newLevel += SHIFT
        }

        // Locate or create the new tail.
        val oldTail = tail
        var newTail = if (newTailOffset < oldTailOffset) listNodeFor(newCapacity - 1)
        else if (newTailOffset > oldTailOffset) Leaf(owner, emptyArray())
        else oldTail

        if (oldTail != null && newTailOffset > oldTailOffset && newOrigin < oldCapacity && !oldTail.isEmpty) {
            newRoot = mergeTail(newRoot, owner, newLevel, oldTailOffset, oldTail)
        }

        // If the size has been reduced, the tail may need a trim.
        if (newCapacity < oldCapacity) newTail = newTail?.removeAfter(owner, 0, newCapacity)

        if (newOrigin >= newTailOffset) {
            // The new origin is within the tail: no root is needed.
            newOrigin -= newTailOffset
            newCapacity -= newTailOffset
            newLevel = SHIFT
            newRoot = null
            newTail = newTail?.removeBefore(owner, 0, newOrigin)
        } else if (newOrigin > oldOrigin || newTailOffset < oldTailOffset) {
            // The root has been trimmed: find the top node of what is left.
            offsetShift = 0
            while (newRoot != null) {
                val beginIndex = (newOrigin ushr newLevel) and MASK
                if (beginIndex != newTailOffset ushr newLevel) break
                offsetShift += (1 shl newLevel) * beginIndex
                newLevel -= SHIFT
                newRoot = childAt(newRoot, beginIndex)
            }

            // Trim the new sides of the new root.
            if (newOrigin > oldOrigin) newRoot = newRoot?.removeBefore(owner, newLevel, newOrigin - offsetShift)
            if (newTailOffset < oldTailOffset) newRoot = newRoot?.removeAfter(owner, newLevel, newTailOffset - offsetShift)
            newOrigin -= offsetShift
            newCapacity -= offsetShift
        }

        if (this.owner != null) {
            size = newCapacity - newOrigin
            origin = newOrigin
            capacity = newCapacity
            level = newLevel
            root = newRoot
            tail = newTail
            altered = true
            return this
        }
        return ImmutableList(newOrigin, newCapacity, newLevel, newRoot, newTail, null)
    }

    private fun ensureOwner(owner: Owner?): ImmutableList {
        if (owner === this.owner) return this
        if (owner != null) return ImmutableList(origin, capacity, level, root, tail, owner)
        if (size == 0) return ImmutableList()
        this.owner = null
        altered = false
        return this
    }

    fun withMutations(fn: (ImmutableList) -> Unit): ImmutableList {
        val draft = if (owner != null) this else ensureOwner(Owner())
        fn(draft)
        return if (draft.altered) draft.ensureOwner(owner) else this
    }

    /** `iterateList`: a function that returns the next value, and null at the end. */
    private fun iterator(): () -> Int? {
        val left = origin
        val right = capacity
        val tailPos = tailOffset(right)

        fun iterateLeaf(node: VNode?, offset: Int): () -> Int? {
            val leaf = if (offset == tailPos) tail else node
            var from = if (offset > left) 0 else left - offset
            val to = min(right - offset, SIZE)
            return { if (from == to || leaf !is Leaf) null else leaf.valueAt(from++) }
        }

        fun iterateNode(node: VNode?, level: Int, offset: Int): () -> Int? {
            if (level == 0) return iterateLeaf(node, offset)
            var values: (() -> Int?)? = null
            var from = if (offset > left) 0 else (left - offset) shr level
            val to = min(((right - offset) shr level) + 1, SIZE)
            return next@{
                while (true) {
                    val value = values?.invoke()
                    if (value != null) return@next value
                    if (from == to) return@next null
                    val idx = from++
                    values = iterateNode(childAt(node, idx), level - SHIFT, offset + (idx shl level))
                }
                @Suppress("UNREACHABLE_CODE") null
            }
        }

        return iterateNode(root, level, 0)
    }

    fun forEach(fn: (Int) -> Unit) {
        val values = iterator()
        while (true) fn(values() ?: return)
    }
}
