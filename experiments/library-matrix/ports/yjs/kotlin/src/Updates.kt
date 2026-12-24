// yjs/src/utils/encoding.js: writing and reading updates and state vectors.

package yjs

private fun writeStructs(encoder: Encoder, structs: ArrayList<Struct>, client: Int, clock: Int) {
    val firstClock = structs[0].id.clock
    val startClock = if (clock > firstClock) clock else firstClock // make sure the first id exists
    val startNewStructs = findIndexSS(structs, startClock)
    encoder.writeVarUint(structs.size - startNewStructs)
    encoder.writeVarUint(client)
    encoder.writeVarUint(startClock)
    val firstStruct = structs[startNewStructs]
    firstStruct.write(encoder, startClock - firstStruct.id.clock)
    for (i in startNewStructs + 1 until structs.size) structs[i].write(encoder, 0)
}

/** Writes every struct that [stateVector] does not have. */
fun writeClientsStructs(encoder: Encoder, store: StructStore, stateVector: Map<Int, Int>) {
    val sm = LinkedHashMap<Int, Int>()
    for ((client, clock) in stateVector) if (store.getState(client) > clock) sm[client] = clock
    for (client in store.getStateVector().keys) if (!stateVector.containsKey(client)) sm[client] = 0
    encoder.writeVarUint(sm.size)
    // Higher client ids first, which helps the conflict resolution.
    for ((client, clock) in sm.entries.sortedWith { a, b -> b.key - a.key }) {
        writeStructs(encoder, store.clients[client]!!, client, clock)
    }
}

/** The structs an update has for one client, and how many of them have been taken. */
private class StructRefs(val refs: ArrayList<Struct>) {
    var i = 0
}

private fun readClientsStructRefs(decoder: Decoder, doc: Doc): LinkedHashMap<Int, StructRefs> {
    val clientRefs = LinkedHashMap<Int, StructRefs>()
    for (i in 0 until decoder.readVarUint()) {
        val numberOfStructs = decoder.readVarUint()
        val refs = ArrayList<Struct>()
        val client = decoder.readVarUint()
        var clock = decoder.readVarUint()
        clientRefs[client] = StructRefs(refs)
        for (j in 0 until numberOfStructs) {
            val info = decoder.readUint8()
            if ((info and 0x1f) == 0) {
                val len = decoder.readVarUint()
                refs.add(GC(ID(client, clock), len))
                clock += len
            } else {
                // An item without neighbours names its parent: a root type by its key, or an item.
                val cantCopyParentInfo = (info and 0xc0) == 0
                val origin = if ((info and 0x80) != 0) decoder.readId() else null
                val rightOrigin = if ((info and 0x40) != 0) decoder.readId() else null
                val isRoot = cantCopyParentInfo && decoder.readParentInfo()
                val parent = if (isRoot) doc[decoder.readVarString()] else null
                val parentId = if (cantCopyParentInfo && !isRoot) decoder.readId() else null
                val parentSub = if (cantCopyParentInfo && (info and 0x20) != 0) decoder.readVarString() else null
                val item = Item(
                    ID(client, clock), null, origin, null, rightOrigin, parent, parentId, parentSub,
                    readItemContent(decoder, info),
                )
                refs.add(item)
                clock += item.length
            }
        }
    }
    return clientRefs
}

/** The structs of the highest client that has some left, or null. */
private fun getNextStructTarget(clientsStructRefs: Map<Int, StructRefs>, ids: ArrayList<Int>): StructRefs? {
    while (ids.size > 0) {
        val target = clientsStructRefs[ids[ids.size - 1]]!!
        if (target.refs.size != target.i) return target
        ids.removeAt(ids.size - 1)
    }
    return null
}

/**
 * Integrates the structs of an update in causal order. Yjs keeps structs whose dependencies are
 * missing for later; here every update arrives after the ones it depends on.
 */
private fun integrateStructs(transaction: Transaction, store: StructStore, clientsStructRefs: Map<Int, StructRefs>) {
    val stack = ArrayList<Struct>()
    // Take the higher id first: the lower id will probably not conflict with it.
    val clientsStructRefsIds = ArrayList(clientsStructRefs.keys)
    clientsStructRefsIds.sort()
    var curStructsTarget = getNextStructTarget(clientsStructRefs, clientsStructRefsIds) ?: return
    var stackHead = curStructsTarget.refs[curStructsTarget.i++]
    // caching the state because it is used very often
    val state = HashMap<Int, Int>()
    while (true) {
        val id = stackHead.id
        val localClock = state.getOrPut(id.client) { store.getState(id.client) }
        val offset = localClock - id.clock
        check(offset >= 0) { "an update of the same client is missing" }
        val missing = stackHead.getMissing(transaction, store)
        if (missing != null) {
            stack.add(stackHead)
            // take the struct that has to come first
            val structRefs = clientsStructRefs[missing]
            check(structRefs != null && structRefs.refs.size != structRefs.i) {
                "the update depends on one that is missing"
            }
            stackHead = structRefs.refs[structRefs.i++]
            continue
        } else if (offset == 0 || offset < stackHead.length) {
            stackHead.integrate(transaction, offset)
            state[id.client] = id.clock + stackHead.length
        }
        // the next struct
        if (stack.size > 0) {
            stackHead = stack.removeAt(stack.size - 1)
        } else {
            if (curStructsTarget.i >= curStructsTarget.refs.size) {
                curStructsTarget = getNextStructTarget(clientsStructRefs, clientsStructRefsIds) ?: break
            }
            stackHead = curStructsTarget.refs[curStructsTarget.i++]
        }
    }
}

fun applyUpdate(doc: Doc, update: ByteArray, origin: String?) {
    val decoder = Decoder(update)
    transact(doc, origin, false) { transaction ->
        transaction.local = false
        val store = doc.store
        val structRefs = readClientsStructRefs(decoder, doc)
        integrateStructs(transaction, store, structRefs)
        readAndApplyDeleteSet(decoder, transaction, store)
    }
}

private fun decodeStateVector(bytes: ByteArray): LinkedHashMap<Int, Int> {
    val decoder = Decoder(bytes)
    val vector = LinkedHashMap<Int, Int>()
    for (i in 0 until decoder.readVarUint()) {
        val client = decoder.readVarUint()
        vector[client] = decoder.readVarUint()
    }
    return vector
}

/** The whole document, or what a peer with [encodedTargetStateVector] does not have. */
fun encodeStateAsUpdate(doc: Doc, encodedTargetStateVector: ByteArray = ByteArray(1)): ByteArray {
    val target = decodeStateVector(encodedTargetStateVector)
    val encoder = Encoder(doc.scratch)
    writeClientsStructs(encoder, doc.store, target)
    createDeleteSetFromStructStore(doc.store).write(encoder)
    return encoder.toByteArray()
}

fun encodeStateVector(doc: Doc): ByteArray {
    val encoder = Encoder(doc.scratch)
    val vector = doc.store.getStateVector()
    encoder.writeVarUint(vector.size)
    for ((client, clock) in vector.entries.sortedWith { a, b -> b.key - a.key }) {
        encoder.writeVarUint(client)
        encoder.writeVarUint(clock)
    }
    return encoder.toByteArray()
}
