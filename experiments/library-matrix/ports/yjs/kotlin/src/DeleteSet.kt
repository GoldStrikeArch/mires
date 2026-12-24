// yjs/src/utils/DeleteSet.js

package yjs

class DeleteItem(val clock: Int, val len: Int)

/** The ranges of deleted structs of a store. */
fun createDeleteSetFromStructStore(store: StructStore): DeleteSet {
    val ds = DeleteSet()
    for ((client, structs) in store.clients) {
        val dsitems = ArrayList<DeleteItem>()
        var i = 0
        while (i < structs.size) {
            val struct = structs[i]
            if (struct.deleted) {
                val clock = struct.id.clock
                var len = struct.length
                while (i + 1 < structs.size) {
                    val next = structs[i + 1]
                    if (!next.deleted) break
                    len += next.length
                    i++
                }
                dsitems.add(DeleteItem(clock, len))
            }
            i++
        }
        if (dsitems.size > 0) ds.clients[client] = dsitems
    }
    return ds
}

class DeleteSet {
    val clients = LinkedHashMap<Int, ArrayList<DeleteItem>>()

    fun add(client: Int, clock: Int, length: Int) {
        clients.getOrPut(client) { ArrayList() }.add(DeleteItem(clock, length))
    }

    fun sortAndMerge() {
        for (dels in clients.values) {
            dels.sortWith { a, b -> a.clock - b.clock }
            // i is the current item, j the position after the last one that is kept
            var j = 1
            for (i in 1 until dels.size) {
                val left = dels[j - 1]
                val right = dels[i]
                if (left.clock + left.len >= right.clock) {
                    val len = right.clock + right.len - left.clock
                    dels[j - 1] = DeleteItem(left.clock, if (left.len > len) left.len else len)
                } else {
                    if (j < i) dels[j] = right
                    j++
                }
            }
            if (j < dels.size) dels.subList(j, dels.size).clear()
        }
    }

    fun write(encoder: Encoder) {
        encoder.writeVarUint(clients.size)
        // higher client ids first, so that the result is deterministic
        for ((client, dsitems) in clients.entries.sortedWith { a, b -> b.key - a.key }) {
            val len = dsitems.size
            encoder.writeVarUint(client)
            encoder.writeVarUint(len)
            for (i in 0 until len) {
                val item = dsitems[i]
                encoder.writeVarUint(item.clock)
                encoder.writeVarUint(item.len)
            }
        }
    }
}

/** Deletes what an update says is deleted. */
fun readAndApplyDeleteSet(decoder: Decoder, transaction: Transaction, store: StructStore) {
    for (c in 0 until decoder.readVarUint()) {
        val client = decoder.readVarUint()
        val numberOfDeletes = decoder.readVarUint()
        val structs = store.clients[client] ?: ArrayList()
        val state = store.getState(client)
        for (d in 0 until numberOfDeletes) {
            val clock = decoder.readVarUint()
            val clockEnd = clock + decoder.readVarUint()
            check(clockEnd <= state) { "the update deletes structs that are missing" }
            var index = findIndexSS(structs, clock)
            var struct = structs[index]
            // split the first item if necessary
            if (!struct.deleted && struct.id.clock < clock) {
                structs.add(index + 1, splitItem(transaction, struct as Item, clock - struct.id.clock))
                index++
            }
            while (index < structs.size) {
                struct = structs[index++]
                if (struct.id.clock >= clockEnd) break
                if (!struct.deleted) {
                    val item = struct as Item
                    if (clockEnd < item.id.clock + item.length) {
                        structs.add(index, splitItem(transaction, item, clockEnd - item.id.clock))
                    }
                    item.delete(transaction)
                }
            }
        }
    }
}
