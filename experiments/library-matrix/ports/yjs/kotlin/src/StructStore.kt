// yjs/src/utils/StructStore.js

package yjs

import kotlin.math.floor

/** Finds the struct that contains [clock] by a binary search whose first pivot is a guess. */
fun findIndexSS(structs: ArrayList<Struct>, clock: Int): Int {
    var left = 0
    var right = structs.size - 1
    var mid = structs[right]
    var midclock = mid.id.clock
    if (midclock == clock) return right
    var midindex = floor(clock.toDouble() / (midclock + mid.length - 1) * right).toInt()
    while (left <= right) {
        mid = structs[midindex]
        midclock = mid.id.clock
        if (midclock <= clock) {
            if (clock < midclock + mid.length) return midindex
            left = midindex + 1
        } else {
            right = midindex - 1
        }
        midindex = (left + right) shr 1
    }
    error("no struct has clock $clock")
}

class StructStore {
    val clients = LinkedHashMap<Int, ArrayList<Struct>>()

    /** The next expected clock of every client. */
    fun getStateVector(): LinkedHashMap<Int, Int> {
        val vector = LinkedHashMap<Int, Int>()
        for ((client, structs) in clients) {
            val struct = structs[structs.size - 1]
            vector[client] = struct.id.clock + struct.length
        }
        return vector
    }

    fun getState(client: Int): Int {
        val structs = clients[client] ?: return 0
        val last = structs[structs.size - 1]
        return last.id.clock + last.length
    }

    fun addStruct(struct: Struct) {
        var structs = clients[struct.id.client]
        if (structs == null) {
            structs = ArrayList()
            clients[struct.id.client] = structs
        } else {
            val last = structs[structs.size - 1]
            check(last.id.clock + last.length == struct.id.clock) { "a struct is missing" }
        }
        structs.add(struct)
    }

    fun find(id: ID): Struct {
        val structs = clients[id.client]!!
        return structs[findIndexSS(structs, id.clock)]
    }

    private fun findIndexCleanStart(transaction: Transaction, structs: ArrayList<Struct>, clock: Int): Int {
        val index = findIndexSS(structs, clock)
        val struct = structs[index]
        if (struct.id.clock < clock && struct is Item) {
            structs.add(index + 1, splitItem(transaction, struct, clock - struct.id.clock))
            return index + 1
        }
        return index
    }

    /** The struct that starts at [id]; an item that only contains it is split. */
    fun getItemCleanStart(transaction: Transaction, id: ID): Struct {
        val structs = clients[id.client]!!
        return structs[findIndexCleanStart(transaction, structs, id.clock)]
    }

    /** The struct that ends at [id]; an item that only contains it is split. */
    fun getItemCleanEnd(transaction: Transaction, id: ID): Struct {
        val structs = clients[id.client]!!
        val index = findIndexSS(structs, id.clock)
        val struct = structs[index]
        if (id.clock != struct.id.clock + struct.length - 1 && struct is Item) {
            structs.add(index + 1, splitItem(transaction, struct, id.clock - struct.id.clock + 1))
        }
        return struct
    }

    fun replaceStruct(struct: Struct, newStruct: Struct) {
        val structs = clients[struct.id.client]!!
        structs[findIndexSS(structs, struct.id.clock)] = newStruct
    }
}
