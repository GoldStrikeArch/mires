// The contents of an item: yjs/src/structs/Content*.js.

package yjs

abstract class Content {
    /** The number the format gives this kind of content. */
    abstract val ref: Int
    abstract val length: Int
    abstract val isCountable: Boolean

    /** `getContent()[index]` */
    abstract fun at(index: Int): Value

    /** Cuts this content at [offset] and returns the right part. */
    abstract fun splice(offset: Int): Content

    /** Appends [right] if it is of the same kind and that kind can be merged. */
    abstract fun mergeWith(right: Content): Boolean

    open fun integrate(transaction: Transaction, item: Item) {}

    open fun delete(transaction: Transaction) {}

    open fun gc(store: StructStore) {}

    abstract fun write(encoder: Encoder, offset: Int)
}

class ContentString(var str: String) : Content() {
    override val ref: Int get() = 4
    override val length: Int get() = str.length
    override val isCountable: Boolean get() = true

    override fun at(index: Int): Value = StringValue(str[index].toString())

    override fun splice(offset: Int): Content {
        val right = ContentString(str.substring(offset))
        str = str.substring(0, offset)
        if (str[offset - 1].isHighSurrogate()) {
            // The split went through a surrogate pair: replace both halves with U+FFFD.
            str = str.substring(0, offset - 1) + "\uFFFD"
            right.str = "\uFFFD" + right.str.substring(1)
        }
        return right
    }

    override fun mergeWith(right: Content): Boolean {
        if (right !is ContentString) return false
        str += right.str
        return true
    }

    override fun write(encoder: Encoder, offset: Int) =
        encoder.writeVarString(if (offset == 0) str else str.substring(offset))
}

class ContentAny(private var arr: ArrayList<Value>) : Content() {
    override val ref: Int get() = 8
    override val length: Int get() = arr.size
    override val isCountable: Boolean get() = true

    override fun at(index: Int): Value = arr[index]

    override fun splice(offset: Int): Content {
        val right = ContentAny(ArrayList(arr.subList(offset, arr.size)))
        arr = ArrayList(arr.subList(0, offset))
        return right
    }

    override fun mergeWith(right: Content): Boolean {
        if (right !is ContentAny) return false
        val merged = ArrayList(arr)
        merged.addAll(right.arr)
        arr = merged
        return true
    }

    override fun write(encoder: Encoder, offset: Int) {
        val length = arr.size
        encoder.writeVarUint(length - offset)
        for (i in offset until length) encoder.writeAny(arr[i])
    }
}

class ContentDeleted(override var length: Int) : Content() {
    override val ref: Int get() = 1
    override val isCountable: Boolean get() = false

    override fun at(index: Int): Value = UndefinedValue

    override fun splice(offset: Int): Content {
        val right = ContentDeleted(length - offset)
        length = offset
        return right
    }

    override fun mergeWith(right: Content): Boolean {
        if (right !is ContentDeleted) return false
        length += right.length
        return true
    }

    override fun integrate(transaction: Transaction, item: Item) {
        transaction.deleteSet.add(item.id.client, item.id.clock, length)
        item.markDeleted()
    }

    override fun write(encoder: Encoder, offset: Int) = encoder.writeVarUint(length - offset)
}

class ContentType(val type: AbstractType) : Content() {
    override val ref: Int get() = 7
    override val length: Int get() = 1
    override val isCountable: Boolean get() = true

    override fun at(index: Int): Value = type

    override fun splice(offset: Int): Content = error("a shared type cannot be split")

    override fun mergeWith(right: Content): Boolean = false

    override fun integrate(transaction: Transaction, item: Item) = type.integrate(transaction.doc, item)

    override fun delete(transaction: Transaction) {
        var item = type.start
        while (item != null) {
            deleteChild(transaction, item)
            item = item.right
        }
        for (last in type.map.values) deleteChild(transaction, last)
        transaction.changed.remove(type)
    }

    private fun deleteChild(transaction: Transaction, item: Item) {
        if (!item.deleted) {
            item.delete(transaction)
        } else if (item.id.clock < (transaction.beforeState[item.id.client] ?: 0)) {
            // It is deleted already and not in the transaction's delete set, but it is collected
            // with its parent, so it may have to be merged.
            transaction.mergeStructs.add(item)
        }
    }

    override fun gc(store: StructStore) {
        var item = type.start
        while (item != null) {
            item.gc(store, true)
            item = item.right
        }
        type.start = null
        for (last in type.map.values) {
            item = last
            while (item != null) {
                item.gc(store, true)
                item = item.left
            }
        }
        type.map = LinkedHashMap()
    }

    override fun write(encoder: Encoder, offset: Int) = encoder.writeVarUint(type.typeRef)
}

fun readItemContent(decoder: Decoder, info: Int): Content = when (info and 0x1f) {
    1 -> ContentDeleted(decoder.readVarUint())
    4 -> ContentString(decoder.readVarString())
    7 -> ContentType(createType(decoder.readVarUint()))
    8 -> {
        val arr = ArrayList<Value>()
        for (i in 0 until decoder.readVarUint()) arr.add(decoder.readAny())
        ContentAny(arr)
    }
    else -> error("Unexpected content")
}
