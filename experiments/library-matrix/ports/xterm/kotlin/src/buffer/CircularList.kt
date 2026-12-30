package buffer

/** Told about every change that moves items to other indexes. */
interface ListObserver {
    fun onTrim(amount: Int)
    fun onInsert(index: Int, amount: Int)
    fun onDelete(index: Int, amount: Int)
}

/** A list with a maximum length that drops items at the start when it overflows. */
class CircularList<T : Any>(maxLength: Int, val observer: ListObserver) {
    private var slots = MutableList<T?>(maxLength) { null }
    private var start = 0

    /** Growing leaves new items missing; they must be set. */
    var length = 0

    val isFull get() = length == slots.size

    var maxLength: Int
        get() = slots.size
        set(value) {
            if (value == slots.size) return
            slots = MutableList(value) { if (it < length) this[it] else null }
            start = 0
        }

    private fun slot(index: Int) = (start + index) % slots.size

    /** Past the end, a slot may still hold an item that was popped or moved away. */
    operator fun get(index: Int): T? = slots[slot(index)]

    operator fun set(index: Int, value: T?) {
        slots[slot(index)] = value
    }

    /**
     * Sets a slot by an index that may lie before the first item. As in the original, which has no
     * bounds check, such an item lands on the end of the ring once the ring has turned.
     */
    fun setUnchecked(index: Int, value: T) {
        val slot = slot(index)
        if (slot >= 0) slots[slot] = value
    }

    fun push(value: T) {
        this[length] = value
        if (isFull) {
            start = (start + 1) % slots.size
            observer.onTrim(1)
        } else {
            length++
        }
    }

    /** Drops the first item of a full list and returns its slot's item, now the last, for reuse. */
    fun recycle(): T {
        start = (start + 1) % slots.size
        observer.onTrim(1)
        return this[length - 1]!!
    }

    fun pop() {
        length--
    }

    fun removeAt(index: Int) {
        for (i in index until length - 1) this[i] = this[i + 1]
        length--
        observer.onDelete(index, 1)
    }

    fun insert(index: Int, value: T) {
        for (i in length - 1 downTo index) this[i + 1] = this[i]
        this[index] = value
        observer.onInsert(index, 1)
        if (isFull) {
            start++
            observer.onTrim(1)
        } else {
            length++
        }
    }

    fun trimStart(count: Int) {
        val trimmed = minOf(count, length)
        start += trimmed
        length -= trimmed
        observer.onTrim(trimmed)
    }

    /** Moves [count] items by one index, over the item before them. */
    fun shiftDown(first: Int, count: Int) {
        for (i in first until first + count) this[i - 1] = this[i]
    }

    /** Moves [count] items by one index, over the item after them. */
    fun shiftUp(first: Int, count: Int) {
        for (i in first + count - 1 downTo first) this[i + 1] = this[i]
    }
}
