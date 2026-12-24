// yjs/src/types: AbstractType with its search markers and list and map operations, YText, YArray
// and YMap.

package yjs

import kotlin.math.abs

private const val MAX_SEARCH_MARKER = 80

/**
 * Remembers the index of an item, so that positions near it are found without a walk from the
 * start of the list.
 */
class ArraySearchMarker(var p: Item, var index: Int, var timestamp: Int) {
    init {
        p.marker = true
    }

    fun overwrite(p: Item, index: Int, timestamp: Int) {
        this.p.marker = false
        this.p = p
        p.marker = true
        this.index = index
        this.timestamp = timestamp
    }
}

private fun markPosition(
    doc: Doc,
    searchMarker: ArrayList<ArraySearchMarker>,
    p: Item,
    index: Int,
): ArraySearchMarker {
    if (searchMarker.size >= MAX_SEARCH_MARKER) {
        // overwrite the oldest marker
        var marker = searchMarker[0]
        for (i in 1 until searchMarker.size) {
            val b = searchMarker[i]
            if (marker.timestamp >= b.timestamp) marker = b
        }
        marker.overwrite(p, index, doc.searchMarkerTimestamp++)
        return marker
    }
    val marker = ArraySearchMarker(p, index, doc.searchMarkerTimestamp++)
    searchMarker.add(marker)
    return marker
}

/** A marker at or before [index], or null for "start from the beginning". */
fun findMarker(yarray: AbstractType, index: Int): ArraySearchMarker? {
    val start = yarray.start
    val searchMarker = yarray.searchMarker
    if (start == null || index == 0 || searchMarker == null) return null
    val doc = yarray.doc!!
    var p: Item = start
    var pindex = 0
    var marker: ArraySearchMarker? = null
    if (searchMarker.size > 0) {
        // the closest marker
        var a = searchMarker[0]
        for (i in 1 until searchMarker.size) {
            val b = searchMarker[i]
            if (abs(index - a.index) >= abs(index - b.index)) a = b
        }
        marker = a
        p = a.p
        pindex = a.index
        a.timestamp = doc.searchMarkerTimestamp++
    }
    // iterate to the right if possible
    while (pindex < index) {
        val right = p.right ?: break
        if (!p.deleted && p.countable) {
            if (index < pindex + p.length) break
            pindex += p.length
        }
        p = right
    }
    // iterate to the left if necessary
    while (pindex > index) {
        p = p.left ?: break
        if (!p.deleted && p.countable) pindex -= p.length
    }
    // p must not be mergeable with its left neighbour, or the marker would break
    while (true) {
        val left = p.left ?: break
        if (left.id.client != p.id.client || left.id.clock + left.length != p.id.clock) break
        p = left
        if (!p.deleted && p.countable) pindex -= p.length
    }
    if (marker != null && abs(marker.index - pindex) < p.parent!!.length.toDouble() / MAX_SEARCH_MARKER) {
        // adjust the marker
        marker.overwrite(p, pindex, doc.searchMarkerTimestamp++)
        return marker
    }
    return markPosition(doc, searchMarker, p, pindex)
}

/** Moves the markers after an insertion ([len] > 0) or a deletion ([len] < 0) at [index]. */
fun updateMarkerChanges(searchMarker: ArrayList<ArraySearchMarker>, index: Int, len: Int) {
    for (i in searchMarker.size - 1 downTo 0) {
        val m = searchMarker[i]
        if (len > 0) {
            var p: Item? = m.p
            m.p.marker = false
            // go back to an item that counts, so that the positions can be compared
            while (p != null && (p.deleted || !p.countable)) {
                p = p.left
                if (p != null && !p.deleted && p.countable) m.index -= p.length
            }
            if (p == null || p.marker) {
                // there is no such item, or it has a marker
                searchMarker.removeAt(i)
                continue
            }
            m.p = p
            p.marker = true
        }
        if (index < m.index || (len > 0 && index == m.index)) {
            val moved = m.index + len
            m.index = if (index > moved) index else moved
        }
    }
}

/** What the observers of a type are told. */
class YEvent(
    val target: AbstractType,
    val transaction: Transaction,
    /** The map keys that changed, for a text or a map. */
    val keysChanged: HashSet<String?>?,
    /** Whether the characters of a text changed. */
    val childListChanged: Boolean,
)

/** Records the event under the type and all its parents. */
private fun callTypeObservers(changedType: AbstractType, transaction: Transaction, event: YEvent) {
    val changedParentTypes = transaction.changedParentTypes
    var type = changedType
    while (true) {
        changedParentTypes.getOrPut(type) { ArrayList() }.add(event)
        val item = type.item ?: break
        type = item.parent!!
    }
}

abstract class AbstractType : Value() {
    /** The item that holds this type, or null for a root type. */
    var item: Item? = null
    var map = LinkedHashMap<String, Item>()
    var start: Item? = null
    var doc: Doc? = null
    var length = 0
    open val searchMarker: ArrayList<ArraySearchMarker>? get() = null

    abstract val typeRef: Int

    open fun integrate(doc: Doc, item: Item?) {
        this.doc = doc
        this.item = item
    }

    open fun callObserver(transaction: Transaction, parentSubs: HashSet<String?>) {
        if (!transaction.local) searchMarker?.clear()
    }

    /** For the maps of [Transaction]; the default one adds a property to the object. */
    override fun hashCode(): Int = item?.id?.clock ?: 0

    override fun equals(other: Any?): Boolean = this === other
}

fun createType(typeRef: Int): AbstractType = when (typeRef) {
    0 -> YArray()
    1 -> YMap()
    2 -> YText()
    else -> error("Unexpected type")
}

/** Creates the next item of this client and integrates it. */
private fun insertItem(
    transaction: Transaction,
    parent: AbstractType,
    left: Item?,
    right: Item?,
    parentSub: String?,
    content: Content,
): Item {
    val doc = transaction.doc
    val id = ID(doc.clientID, doc.store.getState(doc.clientID))
    val item = Item(id, left, left?.lastId, right, right?.id, parent, null, parentSub, content)
    item.integrate(transaction, 0)
    return item
}

private fun typeListGet(type: AbstractType, position: Int): Value? {
    var index = position
    val marker = findMarker(type, index)
    var n = type.start
    if (marker != null) {
        n = marker.p
        index -= marker.index
    }
    while (n != null) {
        if (!n.deleted && n.countable) {
            if (index < n.length) return n.content.at(index)
            index -= n.length
        }
        n = n.right
    }
    return null
}

private fun typeListInsertAfter(
    transaction: Transaction,
    parent: AbstractType,
    referenceItem: Item?,
    content: ArrayList<Value>,
) {
    var left = referenceItem
    val right = if (referenceItem == null) parent.start else referenceItem.right
    var jsonContent = ArrayList<Value>()
    for (i in 0 until content.size) {
        val c = content[i]
        if (c is AbstractType) {
            if (jsonContent.size > 0) {
                left = insertItem(transaction, parent, left, right, null, ContentAny(jsonContent))
                jsonContent = ArrayList()
            }
            left = insertItem(transaction, parent, left, right, null, ContentType(c))
        } else {
            jsonContent.add(c)
        }
    }
    if (jsonContent.size > 0) insertItem(transaction, parent, left, right, null, ContentAny(jsonContent))
}

private fun typeListInsert(
    transaction: Transaction,
    parent: AbstractType,
    startIndex: Int,
    content: ArrayList<Value>,
) {
    require(startIndex <= parent.length) { "Length exceeded!" }
    val searchMarker = parent.searchMarker
    if (startIndex == 0) {
        if (searchMarker != null) updateMarkerChanges(searchMarker, 0, content.size)
        typeListInsertAfter(transaction, parent, null, content)
        return
    }
    var index = startIndex
    val marker = findMarker(parent, index)
    var n = parent.start
    if (marker != null) {
        n = marker.p
        index -= marker.index
        if (index == 0) {
            // the left item that is not deleted, so that index can decrease
            n = marker.p.prev
            index += if (n != null && n.countable && !n.deleted) n.length else 0
        }
    }
    while (n != null) {
        if (!n.deleted && n.countable) {
            if (index <= n.length) {
                if (index < n.length) {
                    // insert in between
                    transaction.doc.store.getItemCleanStart(transaction, ID(n.id.client, n.id.clock + index))
                }
                break
            }
            index -= n.length
        }
        n = n.right
    }
    if (searchMarker != null) updateMarkerChanges(searchMarker, startIndex, content.size)
    typeListInsertAfter(transaction, parent, n, content)
}

private fun typeListDelete(transaction: Transaction, parent: AbstractType, startIndex: Int, startLength: Int) {
    if (startLength == 0) return
    val store = transaction.doc.store
    var index = startIndex
    var length = startLength
    val marker = findMarker(parent, index)
    var n = parent.start
    if (marker != null) {
        n = marker.p
        index -= marker.index
    }
    // find the first item to delete
    while (n != null && index > 0) {
        if (!n.deleted && n.countable) {
            if (index < n.length) store.getItemCleanStart(transaction, ID(n.id.client, n.id.clock + index))
            index -= n.length
        }
        n = n.right
    }
    // delete items until done
    while (length > 0 && n != null) {
        if (!n.deleted) {
            if (length < n.length) store.getItemCleanStart(transaction, ID(n.id.client, n.id.clock + length))
            n.delete(transaction)
            length -= n.length
        }
        n = n.right
    }
    require(length <= 0) { "Length exceeded!" }
    val searchMarker = parent.searchMarker
    if (searchMarker != null) updateMarkerChanges(searchMarker, startIndex, -startLength + length)
}

class YMap : AbstractType() {
    /** The entries set before the map is part of a document. */
    private var prelimContent: LinkedHashMap<String, Value>? = LinkedHashMap()

    override val typeRef: Int get() = 1

    override fun integrate(doc: Doc, item: Item?) {
        super.integrate(doc, item)
        for ((key, value) in prelimContent!!) set(key, value)
        prelimContent = null
    }

    override fun callObserver(transaction: Transaction, parentSubs: HashSet<String?>) =
        callTypeObservers(this, transaction, YEvent(this, transaction, parentSubs, false))

    operator fun set(key: String, value: Value) {
        val doc = this.doc
        if (doc == null) {
            prelimContent!![key] = value
            return
        }
        transact(doc) { transaction ->
            val content = if (value is AbstractType) ContentType(value) else ContentAny(arrayListOf(value))
            insertItem(transaction, this, map[key], null, key, content)
        }
    }

    fun delete(key: String) {
        val doc = this.doc
        if (doc == null) {
            prelimContent!!.remove(key)
            return
        }
        transact(doc) { transaction -> map[key]?.delete(transaction) }
    }

    /** The value of [key], or null for undefined. */
    operator fun get(key: String): Value? {
        val item = map[key]
        return if (item != null && !item.deleted) item.content.at(item.length - 1) else null
    }

    fun keys(): ArrayList<String> {
        val keys = ArrayList<String>()
        for ((key, item) in map) if (!item.deleted) keys.add(key)
        return keys
    }
}

class YArray : AbstractType() {
    /** The elements inserted before the array is part of a document. */
    private var prelimContent: ArrayList<Value>? = ArrayList()

    override val searchMarker = ArrayList<ArraySearchMarker>()

    override val typeRef: Int get() = 0

    override fun integrate(doc: Doc, item: Item?) {
        super.integrate(doc, item)
        insert(0, prelimContent!!)
        prelimContent = null
    }

    override fun callObserver(transaction: Transaction, parentSubs: HashSet<String?>) {
        super.callObserver(transaction, parentSubs)
        callTypeObservers(this, transaction, YEvent(this, transaction, null, false))
    }

    fun insert(index: Int, content: ArrayList<Value>) {
        val doc = this.doc
        if (doc == null) {
            prelimContent!!.addAll(index, content)
            return
        }
        transact(doc) { transaction -> typeListInsert(transaction, this, index, content) }
    }

    fun delete(index: Int, length: Int) {
        val doc = this.doc
        if (doc == null) {
            prelimContent!!.subList(index, index + length).clear()
            return
        }
        transact(doc) { transaction -> typeListDelete(transaction, this, index, length) }
    }

    operator fun get(index: Int): Value? = typeListGet(this, index)

    fun <T> map(f: (Value) -> T): ArrayList<T> {
        val result = ArrayList<T>()
        var n = start
        while (n != null) {
            if (n.countable && !n.deleted) {
                val content = n.content
                for (i in 0 until n.length) result.add(f(content.at(i)))
            }
            n = n.right
        }
        return result
    }
}

/** A position in a text: between two items, with the number of characters before it. */
private class ItemTextListPosition(var left: Item?, var right: Item?, var index: Int) {
    fun forward() {
        val right = this.right!!
        if (!right.deleted) index += right.length
        left = right
        this.right = right.right
    }
}

private fun findNextPosition(transaction: Transaction, pos: ItemTextListPosition, distance: Int): ItemTextListPosition {
    var count = distance
    while (count > 0) {
        val right = pos.right ?: break
        if (!right.deleted) {
            if (count < right.length) {
                // split right
                transaction.doc.store.getItemCleanStart(transaction, ID(right.id.client, right.id.clock + count))
            }
            pos.index += right.length
            count -= right.length
        }
        pos.left = right
        pos.right = right.right
    }
    return pos
}

private fun findPosition(transaction: Transaction, parent: AbstractType, index: Int): ItemTextListPosition {
    val marker = findMarker(parent, index)
    if (marker != null) {
        val pos = ItemTextListPosition(marker.p.left, marker.p, marker.index)
        return findNextPosition(transaction, pos, index - marker.index)
    }
    return findNextPosition(transaction, ItemTextListPosition(null, parent.start, 0), index)
}

/**
 * The walks of minimizeAttributeChanges and insertNegatedAttributes when no attribute is set: past
 * the deleted items.
 */
private fun skipDeleted(pos: ItemTextListPosition) {
    while (pos.right?.deleted == true) pos.forward()
}

private fun insertText(transaction: Transaction, parent: YText, pos: ItemTextListPosition, text: String) {
    skipDeleted(pos)
    val content = ContentString(text)
    updateMarkerChanges(parent.searchMarker, pos.index, content.length)
    pos.right = insertItem(transaction, parent, pos.left, pos.right, null, content)
    pos.forward()
    skipDeleted(pos)
}

/**
 * cleanupFormattingGap: looks for formatting between [start] and the next visible character. This
 * port has no formatting contents, so it only walks and finds nothing to clean up.
 */
private fun cleanupFormattingGap(start: Item): Int {
    var end: Item? = start
    while (end != null && (!end.countable || end.deleted)) end = end.right
    var cleanups = 0
    var n: Item? = start
    while (n != null && n !== end) {
        if (!n.deleted && !n.countable) cleanups++
        n = n.right
    }
    return cleanups
}

private fun deleteText(transaction: Transaction, parent: YText, pos: ItemTextListPosition, startLength: Int) {
    var length = startLength
    val start = pos.right
    while (length > 0) {
        val right = pos.right ?: break
        if (!right.deleted) {
            if (length < right.length) {
                transaction.doc.store.getItemCleanStart(transaction, ID(right.id.client, right.id.clock + length))
            }
            length -= right.length
            right.delete(transaction)
        }
        pos.forward()
    }
    if (start != null) check(cleanupFormattingGap(start) == 0) { "unexpected formatting" }
    updateMarkerChanges(parent.searchMarker, pos.index, -startLength + length)
}

class YText : AbstractType() {
    override val searchMarker = ArrayList<ArraySearchMarker>()

    override val typeRef: Int get() = 2

    override fun callObserver(transaction: Transaction, parentSubs: HashSet<String?>) {
        super.callObserver(transaction, parentSubs)
        val keysChanged = HashSet<String?>()
        var childListChanged = false
        for (sub in parentSubs) if (sub == null) childListChanged = true else keysChanged.add(sub)
        callTypeObservers(this, transaction, YEvent(this, transaction, keysChanged, childListChanged))
    }

    fun insert(index: Int, text: String) {
        if (text.isEmpty()) return
        transact(doc!!) { transaction -> insertText(transaction, this, findPosition(transaction, this, index), text) }
    }

    fun delete(index: Int, length: Int) {
        if (length == 0) return
        transact(doc!!) { transaction ->
            deleteText(transaction, this, findPosition(transaction, this, index), length)
        }
    }

    override fun toString(): String {
        var str = ""
        var n = start
        while (n != null) {
            if (!n.deleted && n.countable) {
                val content = n.content
                if (content is ContentString) str += content.str
            }
            n = n.right
        }
        return str
    }
}
