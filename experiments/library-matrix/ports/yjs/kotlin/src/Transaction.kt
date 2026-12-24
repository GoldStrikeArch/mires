// yjs/src/utils/Transaction.js

package yjs

class Transaction(val doc: Doc, val origin: String?, var local: Boolean) {
    val deleteSet = DeleteSet()
    val beforeState: LinkedHashMap<Int, Int> = doc.store.getStateVector()
    var afterState = LinkedHashMap<Int, Int>()

    /** The types that changed, with the keys that changed; null stands for the list. */
    val changed = LinkedHashMap<AbstractType, HashSet<String?>>()

    /** The events of the changed types, for each of their parents. */
    val changedParentTypes = LinkedHashMap<AbstractType, ArrayList<YEvent>>()
    val mergeStructs = ArrayList<Item>()
}

private fun writeUpdateMessage(encoder: Encoder, transaction: Transaction): Boolean {
    val beforeState = transaction.beforeState
    if (transaction.deleteSet.clients.size == 0 &&
        !transaction.afterState.any { (client, clock) -> beforeState[client] != clock }
    ) {
        return false
    }
    transaction.deleteSet.sortAndMerge()
    writeClientsStructs(encoder, transaction.doc.store, beforeState)
    transaction.deleteSet.write(encoder)
    return true
}

fun addChangedTypeToTransaction(transaction: Transaction, type: AbstractType, parentSub: String?) {
    val item = type.item
    if (item == null || (item.id.clock < (transaction.beforeState[item.id.client] ?: 0) && !item.deleted)) {
        transaction.changed.getOrPut(type) { HashSet() }.add(parentSub)
    }
}

/** Merges the struct at [pos] with the ones to its left. Returns how many were merged. */
private fun tryToMergeWithLefts(structs: ArrayList<Struct>, pos: Int): Int {
    var right = structs[pos]
    var i = pos
    while (i > 0) {
        val left = structs[i - 1]
        if (left.deleted != right.deleted || !left.mergeWith(right)) break
        if (right is Item) {
            val parentSub = right.parentSub
            if (parentSub != null) {
                val map = right.parent!!.map
                if (map[parentSub] === right) map[parentSub] = left as Item
            }
        }
        right = left
        i--
    }
    val merged = pos - i
    if (merged == 1) structs.removeAt(pos) else if (merged > 1) structs.subList(pos + 1 - merged, pos + 1).clear()
    return merged
}

private fun tryGcDeleteSet(ds: DeleteSet, store: StructStore) {
    for ((client, deleteItems) in ds.clients) {
        val structs = store.clients[client]!!
        for (di in deleteItems.size - 1 downTo 0) {
            val deleteItem = deleteItems[di]
            val end = deleteItem.clock + deleteItem.len
            var si = findIndexSS(structs, deleteItem.clock)
            while (si < structs.size) {
                val struct = structs[si]
                if (struct.id.clock >= end) break
                if (struct is Item && struct.deleted && !struct.keep) struct.gc(store, false)
                si++
            }
        }
    }
}

private fun tryMergeDeleteSet(ds: DeleteSet, store: StructStore) {
    // from right to left, so that no merge target is missed
    for ((client, deleteItems) in ds.clients) {
        val structs = store.clients[client]!!
        for (di in deleteItems.size - 1 downTo 0) {
            val deleteItem = deleteItems[di]
            // start with the struct next to the last deleted one
            val next = 1 + findIndexSS(structs, deleteItem.clock + deleteItem.len - 1)
            var si = if (next < structs.size) next else structs.size - 1
            while (si > 0 && structs[si].id.clock >= deleteItem.clock) {
                si -= 1 + tryToMergeWithLefts(structs, si)
            }
        }
    }
}

private fun cleanupTransactions(transactionCleanups: ArrayList<Transaction>, i: Int) {
    if (i >= transactionCleanups.size) return
    val transaction = transactionCleanups[i]
    val doc = transaction.doc
    val store = doc.store
    val ds = transaction.deleteSet
    val mergeStructs = transaction.mergeStructs
    ds.sortAndMerge()
    transaction.afterState = store.getStateVector()
    doc.emit("beforeObserverCalls")
    for ((type, subs) in transaction.changed) {
        val item = type.item
        if (item == null || !item.deleted) type.callObserver(transaction, subs)
    }
    doc.emit("afterTransaction")
    // Replace deleted contents; this is where content is really removed.
    tryGcDeleteSet(ds, store)
    tryMergeDeleteSet(ds, store)
    // merge the new structs of every client
    for ((client, clock) in transaction.afterState) {
        val beforeClock = transaction.beforeState[client] ?: 0
        if (beforeClock != clock) {
            val structs = store.clients[client]!!
            val found = findIndexSS(structs, beforeClock)
            val firstChangePos = if (found > 1) found else 1
            var pos = structs.size - 1
            while (pos >= firstChangePos) pos -= 1 + tryToMergeWithLefts(structs, pos)
        }
    }
    // merge what was split
    for (m in mergeStructs.size - 1 downTo 0) {
        val id = mergeStructs[m].id
        val structs = store.clients[id.client]!!
        val pos = findIndexSS(structs, id.clock)
        if (pos + 1 < structs.size) {
            if (tryToMergeWithLefts(structs, pos + 1) > 1) continue // both are merged already
        }
        if (pos > 0) tryToMergeWithLefts(structs, pos)
    }
    check(transaction.local || transaction.afterState[doc.clientID] == transaction.beforeState[doc.clientID]) {
        "another client uses this client id"
    }
    doc.emit("afterTransactionCleanup")
    if (doc.observers.containsKey("update")) {
        val encoder = Encoder(doc.scratch)
        if (writeUpdateMessage(encoder, transaction)) {
            doc.emit("update", encoder.toByteArray(), transaction.origin)
        }
    }
    if (transactionCleanups.size <= i + 1) {
        doc.transactionCleanups = ArrayList()
        doc.emit("afterAllTransactions")
    } else {
        cleanupTransactions(transactionCleanups, i + 1)
    }
}

/**
 * Runs [f] in the current transaction of [doc], or in a new one, which is cleaned up and broadcast
 * when [f] returns.
 */
fun transact(doc: Doc, origin: String? = null, local: Boolean = true, f: (Transaction) -> Unit) {
    val transactionCleanups = doc.transactionCleanups
    var transaction = doc.transaction
    val initialCall = transaction == null
    if (transaction == null) {
        transaction = Transaction(doc, origin, local)
        doc.transaction = transaction
        transactionCleanups.add(transaction)
        if (transactionCleanups.size == 1) doc.emit("beforeAllTransactions")
        doc.emit("beforeTransaction")
    }
    f(transaction)
    if (initialCall) {
        val finishCleanup = transaction === transactionCleanups[0]
        doc.transaction = null
        // Otherwise an observer started this one, and the loop that called it cleans it up.
        if (finishCleanup) cleanupTransactions(transactionCleanups, 0)
    }
}
