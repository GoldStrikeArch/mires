// Map.js of Immutable.js 5.2.1 for Int values: a persistent hash trie, 32 ways per level. An update
// copies the path to the changed leaf, except for nodes that the map's own `withMutations` session
// created: those carry its owner and change in place.
package immutable

private const val MAX_ARRAY_MAP_SIZE = 8
private const val MAX_BITMAP_INDEXED_SIZE = 16
private const val MIN_HASH_ARRAY_MAP_SIZE = 8
private const val MIN_HASH_COLLISION_INDEX_SIZE = 16

internal class Entry<K>(val key: K, var value: Int)

private fun fragment(keyHash: Int, shift: Int): Int = (keyHash ushr shift) and MASK

internal abstract class Node<K>(val owner: Owner?) {
    /** The value of `key`, or null. `keyHash` is null until a node needs it. */
    abstract fun find(keys: KeyType<K>, shift: Int, keyHash: Int?, key: K): Int?

    /**
     * Sets `key` to `value`, or removes it when `value` is null. Returns this node when nothing
     * changed, and null when nothing is left.
     */
    abstract fun update(
        keys: KeyType<K>, owner: Owner?, shift: Int, keyHash: Int?, key: K, value: Int?, didChangeSize: Ref?, didAlter: Ref?,
    ): Node<K>?

    abstract fun iterate(fn: (Entry<K>) -> Unit)

    fun isEditableBy(owner: Owner?): Boolean = owner != null && owner === this.owner
}

/** The leaves of the trie: `isLeafNode`. */
internal abstract class LeafNode<K>(owner: Owner?, val keyHash: Int) : Node<K>(owner)

/** The position of `key`, or the number of entries. */
private fun <K> scan(keys: KeyType<K>, entries: ArrayList<Entry<K>>, key: K): Int {
    val length = entries.size
    var idx = 0
    while (idx < length && !keys.same(key, entries[idx].key)) idx++
    return idx
}

/** The removal of `ArrayMapNode` and `HashCollisionNode`: the last entry fills the gap. */
private fun <K> swapPop(entries: ArrayList<Entry<K>>, idx: Int) {
    val last = entries.removeAt(entries.size - 1)
    if (idx < entries.size) entries[idx] = last
}

internal class ArrayMapNode<K>(owner: Owner?, private val entries: ArrayList<Entry<K>>) : Node<K>(owner) {
    override fun find(keys: KeyType<K>, shift: Int, keyHash: Int?, key: K): Int? {
        val idx = scan(keys, entries, key)
        return if (idx < entries.size) entries[idx].value else null
    }

    override fun update(
        keys: KeyType<K>, owner: Owner?, shift: Int, keyHash: Int?, key: K, value: Int?, didChangeSize: Ref?, didAlter: Ref?,
    ): Node<K>? {
        val length = entries.size
        val idx = scan(keys, entries, key)
        val exists = idx < length
        if (if (exists) entries[idx].value == value else value == null) return this

        didAlter?.value = true
        if (value == null || !exists) didChangeSize?.value = true

        if (value == null && length == 1) return null
        if (!exists && value != null && length >= MAX_ARRAY_MAP_SIZE) return createNodes(keys, owner, entries, key, value)

        val isEditable = isEditableBy(owner)
        val newEntries = if (isEditable) entries else ArrayList(entries)
        if (value == null) swapPop(newEntries, idx)
        else if (exists) newEntries[idx] = Entry(key, value)
        else newEntries.add(Entry(key, value))
        return if (isEditable) this else ArrayMapNode(owner, newEntries)
    }

    override fun iterate(fn: (Entry<K>) -> Unit) {
        for (i in 0 until entries.size) fn(entries[i])
    }
}

internal class BitmapIndexedNode<K>(owner: Owner?, private var bitmap: Int, private var nodes: Array<Node<K>>) : Node<K>(owner) {
    override fun find(keys: KeyType<K>, shift: Int, keyHash: Int?, key: K): Int? {
        val hash = keyHash ?: keys.hash(key)
        val bit = 1 shl fragment(hash, shift)
        if (bitmap and bit == 0) return null
        return nodes[popCount(bitmap and (bit - 1))].find(keys, shift + SHIFT, hash, key)
    }

    override fun update(
        keys: KeyType<K>, owner: Owner?, shift: Int, keyHash: Int?, key: K, value: Int?, didChangeSize: Ref?, didAlter: Ref?,
    ): Node<K>? {
        val hash = keyHash ?: keys.hash(key)
        val keyHashFrag = fragment(hash, shift)
        val bit = 1 shl keyHashFrag
        val bitmap = bitmap
        val exists = bitmap and bit != 0
        if (!exists && value == null) return this

        val idx = popCount(bitmap and (bit - 1))
        val nodes = nodes
        val node = if (exists) nodes[idx] else null
        val newNode = updateNode(keys, node, owner, shift + SHIFT, hash, key, value, didChangeSize, didAlter)
        if (newNode === node) return this

        val length = nodes.size
        if (!exists && newNode != null && length >= MAX_BITMAP_INDEXED_SIZE) {
            return expandNodes(owner, nodes, bitmap, keyHashFrag, newNode)
        }
        if (exists && newNode == null && length == 2 && nodes[idx xor 1] is LeafNode<K>) return nodes[idx xor 1]
        if (exists && newNode != null && length == 1 && newNode is LeafNode<K>) return newNode

        val isEditable = isEditableBy(owner)
        val newBitmap = if (!exists) bitmap or bit else if (newNode == null) bitmap xor bit else bitmap
        val newNodes = if (newNode == null) spliceOut(nodes, idx)
        else if (exists) setAt(nodes, idx, newNode, isEditable)
        else spliceIn(nodes, idx, newNode)
        if (isEditable) {
            this.bitmap = newBitmap
            this.nodes = newNodes
            return this
        }
        return BitmapIndexedNode(owner, newBitmap, newNodes)
    }

    override fun iterate(fn: (Entry<K>) -> Unit) {
        for (i in 0 until nodes.size) nodes[i].iterate(fn)
    }
}

internal class HashArrayMapNode<K>(owner: Owner?, private var count: Int, private val nodes: Array<Node<K>?>) : Node<K>(owner) {
    override fun find(keys: KeyType<K>, shift: Int, keyHash: Int?, key: K): Int? {
        val hash = keyHash ?: keys.hash(key)
        val node = nodes[fragment(hash, shift)] ?: return null
        return node.find(keys, shift + SHIFT, hash, key)
    }

    override fun update(
        keys: KeyType<K>, owner: Owner?, shift: Int, keyHash: Int?, key: K, value: Int?, didChangeSize: Ref?, didAlter: Ref?,
    ): Node<K>? {
        val hash = keyHash ?: keys.hash(key)
        val idx = fragment(hash, shift)
        val node = nodes[idx]
        if (value == null && node == null) return this

        val newNode = updateNode(keys, node, owner, shift + SHIFT, hash, key, value, didChangeSize, didAlter)
        if (newNode === node) return this

        var newCount = count
        if (node == null) {
            newCount++
        } else if (newNode == null) {
            newCount--
            if (newCount < MIN_HASH_ARRAY_MAP_SIZE) return packNodes(owner, nodes, newCount, idx)
        }

        val isEditable = isEditableBy(owner)
        val newNodes = setAt(nodes, idx, newNode, isEditable)
        if (isEditable) {
            count = newCount
            return this
        }
        return HashArrayMapNode(owner, newCount, newNodes)
    }

    override fun iterate(fn: (Entry<K>) -> Unit) {
        for (i in 0 until nodes.size) nodes[i]?.iterate(fn)
    }
}

internal class HashCollisionNode<K>(owner: Owner?, keyHash: Int, private val entries: ArrayList<Entry<K>>) : LeafNode<K>(owner, keyHash) {
    /** Entry positions by secondary hash, built on demand for a large node. */
    private var index: HashMap<Int, ArrayList<Int>>? = null

    /**
     * The position of `key`, or the number of entries. Reads and in-place updates build the index
     * of a large node; a persistent update copies the entries anyway and does not.
     */
    private fun positionOf(keys: KeyType<K>, key: K, buildIndex: Boolean): Int {
        if (index == null && buildIndex && entries.size >= MIN_HASH_COLLISION_INDEX_SIZE) index = buildIndex(keys)
        val index = index ?: return scan(keys, entries, key)
        val positions = index[keys.hashCollision(key)] ?: return entries.size
        for (i in 0 until positions.size) {
            if (keys.same(key, entries[positions[i]].key)) return positions[i]
        }
        return entries.size
    }

    private fun buildIndex(keys: KeyType<K>): HashMap<Int, ArrayList<Int>> {
        val index = HashMap<Int, ArrayList<Int>>()
        for (i in 0 until entries.size) index.getOrPut(keys.hashCollision(entries[i].key)) { ArrayList() }.add(i)
        return index
    }

    override fun find(keys: KeyType<K>, shift: Int, keyHash: Int?, key: K): Int? {
        val idx = positionOf(keys, key, true)
        return if (idx < entries.size) entries[idx].value else null
    }

    override fun update(
        keys: KeyType<K>, owner: Owner?, shift: Int, keyHash: Int?, key: K, value: Int?, didChangeSize: Ref?, didAlter: Ref?,
    ): Node<K>? {
        val hash = keyHash ?: keys.hash(key)
        if (hash != this.keyHash) {
            if (value == null) return this
            didAlter?.value = true
            didChangeSize?.value = true
            return mergeIntoNode(this, owner, shift, hash, Entry(key, value))
        }

        val length = entries.size
        val isEditable = isEditableBy(owner)
        val idx = positionOf(keys, key, isEditable)
        val exists = idx < length
        if (if (exists) entries[idx].value == value else value == null) return this

        didAlter?.value = true
        if (value == null || !exists) didChangeSize?.value = true
        if (value == null && length == 2) return ValueNode(owner, hash, entries[idx xor 1])

        val newEntries = if (isEditable) entries else ArrayList(entries)
        if (value == null) {
            swapPop(newEntries, idx)
            // The removal moved an entry: drop the stale index.
            if (isEditable) index = null
        } else if (exists) {
            newEntries[idx] = Entry(key, value)
        } else {
            newEntries.add(Entry(key, value))
            if (isEditable) index?.getOrPut(keys.hashCollision(key)) { ArrayList() }?.add(length)
        }
        return if (isEditable) this else HashCollisionNode(owner, hash, newEntries)
    }

    override fun iterate(fn: (Entry<K>) -> Unit) {
        for (i in 0 until entries.size) fn(entries[i])
    }
}

internal class ValueNode<K>(owner: Owner?, keyHash: Int, val entry: Entry<K>) : LeafNode<K>(owner, keyHash) {
    override fun find(keys: KeyType<K>, shift: Int, keyHash: Int?, key: K): Int? =
        if (keys.same(key, entry.key)) entry.value else null

    override fun update(
        keys: KeyType<K>, owner: Owner?, shift: Int, keyHash: Int?, key: K, value: Int?, didChangeSize: Ref?, didAlter: Ref?,
    ): Node<K>? {
        val keyMatch = keys.same(key, entry.key)
        if (if (keyMatch) entry.value == value else value == null) return this

        didAlter?.value = true
        if (value == null) {
            didChangeSize?.value = true
            return null
        }
        if (keyMatch) {
            if (isEditableBy(owner)) {
                entry.value = value
                return this
            }
            return ValueNode(owner, this.keyHash, Entry(key, value))
        }
        didChangeSize?.value = true
        return mergeIntoNode(this, owner, shift, keys.hash(key), Entry(key, value))
    }

    override fun iterate(fn: (Entry<K>) -> Unit) = fn(entry)
}

private fun <K> updateNode(
    keys: KeyType<K>, node: Node<K>?, owner: Owner?, shift: Int, keyHash: Int, key: K, value: Int?, didChangeSize: Ref?, didAlter: Ref?,
): Node<K>? {
    if (node != null) return node.update(keys, owner, shift, keyHash, key, value, didChangeSize, didAlter)
    if (value == null) return null
    didAlter?.value = true
    didChangeSize?.value = true
    return ValueNode(owner, keyHash, Entry(key, value))
}

private fun <K> mergeIntoNode(node: LeafNode<K>, owner: Owner?, shift: Int, keyHash: Int, entry: Entry<K>): Node<K> {
    // Only a value node can meet its own hash here.
    if (node.keyHash == keyHash && node is ValueNode<K>) {
        return HashCollisionNode(owner, keyHash, arrayListOf(node.entry, entry))
    }
    val idx1 = fragment(node.keyHash, shift)
    val idx2 = fragment(keyHash, shift)
    val nodes: Array<Node<K>> = if (idx1 == idx2) {
        arrayOf(mergeIntoNode(node, owner, shift + SHIFT, keyHash, entry))
    } else {
        val newNode = ValueNode(owner, keyHash, entry)
        if (idx1 < idx2) arrayOf(node, newNode) else arrayOf(newNode, node)
    }
    return BitmapIndexedNode(owner, (1 shl idx1) or (1 shl idx2), nodes)
}

/** Replaces a full array map by a trie, built in place under one owner. */
private fun <K> createNodes(keys: KeyType<K>, owner: Owner?, entries: ArrayList<Entry<K>>, key: K, value: Int): Node<K> {
    val session = owner ?: Owner()
    var node: Node<K> = ValueNode(session, keys.hash(key), Entry(key, value))
    for (i in 0 until entries.size) {
        val entry = entries[i]
        node = node.update(keys, session, 0, null, entry.key, entry.value, null, null)!!
    }
    return node
}

private fun <K> packNodes(owner: Owner?, nodes: Array<Node<K>?>, count: Int, excluding: Int): Node<K> {
    var bitmap = 0
    var packedIdx = 0
    val packed = arrayOfNulls<Node<K>>(count)
    for (i in 0 until nodes.size) {
        val node = nodes[i]
        if (node != null && i != excluding) {
            bitmap = bitmap or (1 shl i)
            packed[packedIdx++] = node
        }
    }
    // All `count` slots are filled now.
    return BitmapIndexedNode(owner, bitmap, packed.unsafeCast<Array<Node<K>>>())
}

private fun <K> expandNodes(owner: Owner?, nodes: Array<Node<K>>, bitmap: Int, including: Int, node: Node<K>): Node<K> {
    var count = 0
    var bits = bitmap
    val expanded = arrayOfNulls<Node<K>>(SIZE)
    var i = 0
    while (bits != 0) {
        if (bits and 1 != 0) expanded[i] = nodes[count++]
        i++
        bits = bits ushr 1
    }
    expanded[including] = node
    return HashArrayMapNode(owner, count + 1, expanded)
}

private fun popCount(bits: Int): Int {
    var x = bits
    x -= (x shr 1) and 0x55555555
    x = (x and 0x33333333) + ((x shr 2) and 0x33333333)
    x = (x + (x shr 4)) and 0x0f0f0f0f
    x += x shr 8
    x += x shr 16
    return x and 0x7f
}

private fun <T> setAt(nodes: Array<T>, idx: Int, node: T, canEdit: Boolean): Array<T> {
    val newNodes = if (canEdit) nodes else nodes.copyOf()
    newNodes[idx] = node
    return newNodes
}

private fun <K> spliceIn(nodes: Array<Node<K>>, idx: Int, node: Node<K>): Array<Node<K>> =
    Array(nodes.size + 1) { i -> if (i < idx) nodes[i] else if (i == idx) node else nodes[i - 1] }

private fun <K> spliceOut(nodes: Array<Node<K>>, idx: Int): Array<Node<K>> {
    val newLength = nodes.size - 1
    val newNodes = nodes.copyOfRange(0, newLength)
    for (i in idx until newLength) newNodes[i] = nodes[i + 1]
    return newNodes
}

class ImmutableMap<K> private constructor(private val keys: KeyType<K>, size: Int, private var root: Node<K>?, private var owner: Owner?) {
    /** An empty map. */
    constructor(keys: KeyType<K>) : this(keys, 0, null, null)

    var size = size
        private set
    private var altered = false

    private fun find(key: K): Int? = root?.find(keys, 0, null, key)

    fun get(key: K, notSet: Int): Int = find(key) ?: notSet
    fun has(key: K): Boolean = find(key) != null
    fun set(key: K, value: Int): ImmutableMap<K> = updateMap(key, value)
    fun remove(key: K): ImmutableMap<K> = updateMap(key, null)

    fun update(key: K, notSet: Int, updater: (Int) -> Int): ImmutableMap<K> {
        val value = get(key, notSet)
        val updated = updater(value)
        return if (updated == value) this else set(key, updated)
    }

    private fun updateMap(key: K, value: Int?): ImmutableMap<K> {
        val root = root
        val newRoot: Node<K>?
        val newSize: Int
        if (root == null) {
            if (value == null) return this
            newSize = 1
            newRoot = ArrayMapNode(owner, arrayListOf(Entry(key, value)))
        } else {
            val didChangeSize = Ref()
            val didAlter = Ref()
            newRoot = root.update(keys, owner, 0, null, key, value, didChangeSize, didAlter)
            if (!didAlter.value) return this
            newSize = size + if (!didChangeSize.value) 0 else if (value == null) -1 else 1
        }
        if (owner != null) {
            size = newSize
            this.root = newRoot
            altered = true
            return this
        }
        return ImmutableMap(keys, newSize, newRoot, null)
    }

    private fun ensureOwner(owner: Owner?): ImmutableMap<K> {
        if (owner === this.owner) return this
        if (owner != null) return ImmutableMap(keys, size, root, owner)
        if (size == 0) return ImmutableMap(keys)
        this.owner = null
        altered = false
        return this
    }

    fun withMutations(fn: (ImmutableMap<K>) -> Unit): ImmutableMap<K> {
        val draft = if (owner != null) this else ensureOwner(Owner())
        fn(draft)
        return if (draft.altered) draft.ensureOwner(owner) else this
    }

    fun forEach(fn: (value: Int, key: K) -> Unit) {
        root?.iterate { entry -> fn(entry.value, entry.key) }
    }
}
