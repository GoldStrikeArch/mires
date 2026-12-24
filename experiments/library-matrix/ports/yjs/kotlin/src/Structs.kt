// ID, AbstractStruct, GC and Item of yjs/src/structs.

package yjs

class ID(val client: Int, var clock: Int)

fun compareIDs(a: ID?, b: ID?): Boolean =
    a === b || (a != null && b != null && a.client == b.client && a.clock == b.clock)

abstract class Struct(val id: ID, var length: Int) {
    abstract val deleted: Boolean

    /** Merges [right] into this struct if they are contiguous. */
    abstract fun mergeWith(right: Struct): Boolean

    abstract fun write(encoder: Encoder, offset: Int)

    /**
     * The client whose structs must be integrated first, or null; then the ids of this struct are
     * resolved.
     */
    abstract fun getMissing(transaction: Transaction, store: StructStore): Int?

    abstract fun integrate(transaction: Transaction, offset: Int)

    /** For the identity sets of [Item.integrate]; the default one adds a property to the object. */
    override fun hashCode(): Int = id.clock

    override fun equals(other: Any?): Boolean = this === other
}

class GC(id: ID, length: Int) : Struct(id, length) {
    override val deleted: Boolean get() = true

    override fun mergeWith(right: Struct): Boolean {
        if (right !is GC) return false
        length += right.length
        return true
    }

    override fun integrate(transaction: Transaction, offset: Int) {
        if (offset > 0) {
            id.clock += offset
            length -= offset
        }
        transaction.doc.store.addStruct(this)
    }

    override fun write(encoder: Encoder, offset: Int) {
        encoder.write(0)
        encoder.writeVarUint(length - offset)
    }

    override fun getMissing(transaction: Transaction, store: StructStore): Int? = null
}

private const val KEEP = 1
private const val COUNTABLE = 2
private const val DELETED = 4
private const val MARKER = 8

class Item(
    id: ID,
    var left: Item?,
    /** The item that was originally to the left. */
    var origin: ID?,
    var right: Item?,
    /** The item that was originally to the right. */
    var rightOrigin: ID?,
    /** The type that holds the item. Until [getMissing] resolves it, a decoded item has [parentId]. */
    var parent: AbstractType?,
    private var parentId: ID?,
    /** The key in a map, or null for an element of a list. */
    var parentSub: String?,
    var content: Content,
) : Struct(id, content.length) {
    /** Set by an undo manager only. */
    var redone: ID? = null
    private var info = if (content.isCountable) COUNTABLE else 0

    var marker: Boolean
        get() = (info and MARKER) > 0
        set(isMarked) {
            if (((info and MARKER) > 0) != isMarked) info = info xor MARKER
        }

    var keep: Boolean
        get() = (info and KEEP) > 0
        set(doKeep) {
            if (((info and KEEP) > 0) != doKeep) info = info xor KEEP
        }

    val countable: Boolean get() = (info and COUNTABLE) > 0

    override val deleted: Boolean get() = (info and DELETED) > 0

    fun markDeleted() {
        info = info or DELETED
    }

    val lastId: ID get() = if (length == 1) id else ID(id.client, id.clock + length - 1)

    /** The previous item that is not deleted. */
    val prev: Item?
        get() {
            var n = left
            while (n != null && n.deleted) n = n.left
            return n
        }

    override fun getMissing(transaction: Transaction, store: StructStore): Int? {
        val origin = this.origin
        val rightOrigin = this.rightOrigin
        val parentId = this.parentId
        val client = id.client
        if (origin != null && origin.client != client && origin.clock >= store.getState(origin.client)) {
            return origin.client
        }
        if (rightOrigin != null && rightOrigin.client != client &&
            rightOrigin.clock >= store.getState(rightOrigin.client)
        ) {
            return rightOrigin.client
        }
        if (parentId != null && client != parentId.client && parentId.clock >= store.getState(parentId.client)) {
            return parentId.client
        }
        // All missing ids are here, now find the items. A neighbour that was collected takes this
        // item with it: without a parent it is integrated as a GC.
        var isCollected = false
        if (origin != null) {
            val struct = store.getItemCleanEnd(transaction, origin)
            if (struct is Item) {
                left = struct
                this.origin = struct.lastId
            } else {
                isCollected = true
            }
        }
        if (rightOrigin != null) {
            val struct = store.getItemCleanStart(transaction, rightOrigin)
            if (struct is Item) {
                right = struct
                this.rightOrigin = struct.id
            } else {
                isCollected = true
            }
        }
        if (isCollected) {
            parent = null
        } else if (parentId != null) {
            // The parent has no type any more when it was deleted and collected.
            val parentItem = store.find(parentId)
            val content = if (parentItem is Item) parentItem.content else null
            parent = if (content is ContentType) content.type else null
        } else if (parent == null) {
            val neighbour = left ?: right
            if (neighbour != null) {
                parent = neighbour.parent
                parentSub = neighbour.parentSub
            }
        }
        this.parentId = null
        return null
    }

    override fun integrate(transaction: Transaction, offset: Int) {
        val store = transaction.doc.store
        if (offset > 0) {
            id.clock += offset
            val struct = store.getItemCleanEnd(transaction, ID(id.client, id.clock - 1)) as Item
            this.left = struct
            origin = struct.lastId
            content = content.splice(offset)
            length -= offset
        }
        val parent = this.parent
        if (parent == null) {
            // Without a parent, a GC takes the item's place.
            GC(id, length).integrate(transaction, 0)
            return
        }
        val parentSub = this.parentSub
        var left = this.left
        var right = this.right
        if ((left == null && (right == null || right.left != null)) || (left != null && left.right !== right)) {
            // Set o to the first conflicting item.
            var o = when {
                left != null -> left.right
                parentSub != null -> leftmost(parent.map[parentSub])
                else -> parent.start
            }
            val conflictingItems = HashSet<Struct>()
            val itemsBeforeOrigin = HashSet<Struct>()
            // Let c in conflictingItems, b in itemsBeforeOrigin
            // ***{origin}bbbb{this}{c,b}{c,b}{o}***
            // Note that conflictingItems is a subset of itemsBeforeOrigin
            while (o != null && o !== right) {
                itemsBeforeOrigin.add(o)
                conflictingItems.add(o)
                val otherOrigin = o.origin
                if (compareIDs(origin, otherOrigin)) {
                    // case 1
                    if (o.id.client < id.client) {
                        left = o
                        conflictingItems.clear()
                    } else if (compareIDs(rightOrigin, o.rightOrigin)) {
                        // Both have the same integration points: the id decides which comes first.
                        break
                    }
                } else if (otherOrigin != null && itemsBeforeOrigin.contains(store.find(otherOrigin))) {
                    // case 2
                    if (!conflictingItems.contains(store.find(otherOrigin))) {
                        left = o
                        conflictingItems.clear()
                    }
                } else {
                    break
                }
                o = o.right
            }
            this.left = left
        }
        // Reconnect left and right, and update the parent's map or start.
        if (left != null) {
            right = left.right
            left.right = this
        } else if (parentSub != null) {
            right = leftmost(parent.map[parentSub])
        } else {
            right = parent.start
            parent.start = this
        }
        this.right = right
        if (right != null) {
            right.left = this
        } else if (parentSub != null) {
            // This is the current value of the key; the one before it goes.
            parent.map[parentSub] = this
            left?.delete(transaction)
        }
        if (parentSub == null && countable && !deleted) parent.length += length
        store.addStruct(this)
        content.integrate(transaction, this)
        addChangedTypeToTransaction(transaction, parent, parentSub)
        val parentItem = parent.item
        if ((parentItem != null && parentItem.deleted) || (parentSub != null && right != null)) {
            // The parent is deleted, or this is not the current value of the key.
            delete(transaction)
        }
    }

    private fun leftmost(item: Item?): Item? {
        var o = item ?: return null
        while (true) o = o.left ?: return o
    }

    override fun mergeWith(right: Struct): Boolean {
        if (right is Item &&
            compareIDs(right.origin, lastId) &&
            this.right === right &&
            compareIDs(rightOrigin, right.rightOrigin) &&
            id.client == right.id.client &&
            id.clock + length == right.id.clock &&
            deleted == right.deleted &&
            redone == null &&
            right.redone == null &&
            content.mergeWith(right.content)
        ) {
            val searchMarker = parent!!.searchMarker
            if (searchMarker != null) {
                for (i in 0 until searchMarker.size) {
                    val marker = searchMarker[i]
                    if (marker.p === right) {
                        // right is about to be forgotten
                        marker.p = this
                        if (!deleted && countable) marker.index -= length
                    }
                }
            }
            if (right.keep) keep = true
            val next = right.right
            this.right = next
            if (next != null) next.left = this
            length += right.length
            return true
        }
        return false
    }

    fun delete(transaction: Transaction) {
        if (!deleted) {
            val parent = this.parent!!
            if (countable && parentSub == null) parent.length -= length
            markDeleted()
            transaction.deleteSet.add(id.client, id.clock, length)
            addChangedTypeToTransaction(transaction, parent, parentSub)
            content.delete(transaction)
        }
    }

    fun gc(store: StructStore, parentGCd: Boolean) {
        check(deleted) { "only deleted items are collected" }
        content.gc(store)
        if (parentGCd) store.replaceStruct(this, GC(id, length)) else content = ContentDeleted(length)
    }

    override fun write(encoder: Encoder, offset: Int) {
        val origin = if (offset > 0) ID(id.client, id.clock + offset - 1) else this.origin
        val rightOrigin = this.rightOrigin
        val parentSub = this.parentSub
        encoder.write(
            (content.ref and 0x1f) or
                (if (origin == null) 0 else 0x80) or
                (if (rightOrigin == null) 0 else 0x40) or
                (if (parentSub == null) 0 else 0x20),
        )
        if (origin != null) encoder.writeId(origin)
        if (rightOrigin != null) encoder.writeId(rightOrigin)
        if (origin == null && rightOrigin == null) {
            val parent = this.parent!!
            val parentItem = parent.item
            if (parentItem == null) {
                // a root type: write its key
                encoder.writeParentInfo(true)
                encoder.writeVarString(parent.doc!!.findRootTypeKey(parent))
            } else {
                encoder.writeParentInfo(false)
                encoder.writeId(parentItem.id)
            }
            if (parentSub != null) encoder.writeVarString(parentSub)
        }
        content.write(encoder, offset)
    }
}

/** Splits [leftItem] at [diff] and returns the right part, which the caller puts into the store. */
fun splitItem(transaction: Transaction, leftItem: Item, diff: Int): Item {
    val client = leftItem.id.client
    val clock = leftItem.id.clock
    val parent = leftItem.parent
    val parentSub = leftItem.parentSub
    val rightItem = Item(
        ID(client, clock + diff), leftItem, ID(client, clock + diff - 1), leftItem.right, leftItem.rightOrigin,
        parent, null, parentSub, leftItem.content.splice(diff),
    )
    if (leftItem.deleted) rightItem.markDeleted()
    if (leftItem.keep) rightItem.keep = true
    val redone = leftItem.redone
    if (redone != null) rightItem.redone = ID(redone.client, redone.clock + diff)
    // The left item keeps its rightOrigin; changing it would break syncing.
    leftItem.right = rightItem
    val next = rightItem.right
    if (next != null) next.left = rightItem
    transaction.mergeStructs.add(rightItem)
    if (parentSub != null && next == null) parent!!.map[parentSub] = rightItem
    leftItem.length = diff
    return rightItem
}
