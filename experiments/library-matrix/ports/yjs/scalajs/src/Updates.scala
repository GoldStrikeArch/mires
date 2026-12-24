// yjs/src/utils/encoding.js: writing and reading updates and state vectors.
package yjs

import scala.scalajs.js
import scala.scalajs.js.typedarray.Uint8Array

/** The structs an update has for one client, and how many of them have been taken. */
private final class StructRefs(val refs: js.Array[Struct]):
  private var i = 0

  def isEmpty: Boolean = refs.length == i

  def next(): Struct =
    val struct = refs(i)
    i += 1
    struct

object Updates:
  /** The clients of a map, higher ids first. */
  def descendingClients[V](map: js.Map[Int, V]): js.Array[Int] =
    val clients = js.Array[Int]()
    for (client, _) <- map do clients.push(client)
    clients.sort((a, b) => b - a)

  private def writeStructs(encoder: Encoder, structs: js.Array[Struct], client: Int, clock: Int): Unit =
    val startClock = math.max(clock, structs(0).id.clock) // make sure the first id exists
    val startNewStructs = StructStore.findIndexSS(structs, startClock)
    encoder.writeVarUint(structs.length - startNewStructs)
    encoder.writeVarUint(client)
    encoder.writeVarUint(startClock)
    val firstStruct = structs(startNewStructs)
    firstStruct.write(encoder, startClock - firstStruct.id.clock)
    var i = startNewStructs + 1
    while i < structs.length do
      structs(i).write(encoder, 0)
      i += 1

  /** Writes every struct that `stateVector` does not have. */
  def writeClientsStructs(encoder: Encoder, store: StructStore, stateVector: StateVector): Unit =
    val sm = new js.Map[Int, Int]()
    for (client, clock) <- stateVector do if store.getState(client) > clock then sm(client) = clock
    for (client, _) <- store.getStateVector do if !stateVector.contains(client) then sm(client) = 0
    encoder.writeVarUint(sm.size)
    // Higher client ids first, which helps the conflict resolution.
    val clients = descendingClients(sm)
    var i = 0
    while i < clients.length do
      val client = clients(i)
      writeStructs(encoder, store.clients(client), client, sm(client))
      i += 1

  private def readClientsStructRefs(decoder: Decoder, doc: Doc): js.Map[Int, StructRefs] =
    val clientRefs = new js.Map[Int, StructRefs]()
    val numOfStateUpdates = decoder.readVarUint()
    var i = 0
    while i < numOfStateUpdates do
      val numberOfStructs = decoder.readVarUint()
      val refs = js.Array[Struct]()
      val client = decoder.readVarUint()
      var clock = decoder.readVarUint()
      clientRefs(client) = StructRefs(refs)
      var j = 0
      while j < numberOfStructs do
        val info = decoder.readUint8()
        val struct =
          if (info & 0x1f) == 0 then GC(ID(client, clock), decoder.readVarUint())
          else
            // An item without neighbours names its parent: a root type by its key, or an item.
            val cantCopyParentInfo = (info & 0xc0) == 0
            val origin = if (info & 0x80) != 0 then decoder.readId() else null
            val rightOrigin = if (info & 0x40) != 0 then decoder.readId() else null
            val isRoot = cantCopyParentInfo && decoder.readParentInfo()
            val parent = if isRoot then doc.get(decoder.readVarString()) else null
            val parentId = if cantCopyParentInfo && !isRoot then decoder.readId() else null
            val parentSub = if cantCopyParentInfo && (info & 0x20) != 0 then decoder.readVarString() else null
            Item(
              ID(client, clock), null, origin, null, rightOrigin, parent, parentId, parentSub,
              Content.read(decoder, info)
            )
        refs.push(struct)
        clock += struct.length
        j += 1
      i += 1
    clientRefs

  /** The structs of the highest client that has some left, or null. */
  private def getNextStructTarget(clientsStructRefs: js.Map[Int, StructRefs], ids: js.Array[Int]): StructRefs =
    while ids.length > 0 do
      val target = clientsStructRefs(ids(ids.length - 1))
      if !target.isEmpty then return target
      ids.pop()
    null

  /** Integrates the structs of an update in causal order. Yjs keeps structs whose dependencies are
    * missing for later; here every update arrives after the ones it depends on.
    */
  private def integrateStructs(
      transaction: Transaction,
      store: StructStore,
      clientsStructRefs: js.Map[Int, StructRefs]
  ): Unit =
    val stack = js.Array[Struct]()
    // Take the higher id first: the lower id will probably not conflict with it.
    val clientsStructRefsIds = js.Array[Int]()
    for (client, _) <- clientsStructRefs do clientsStructRefsIds.push(client)
    clientsStructRefsIds.sort((a, b) => a - b)
    var curStructsTarget = getNextStructTarget(clientsStructRefs, clientsStructRefsIds)
    var stackHead = if curStructsTarget eq null then null else curStructsTarget.next()
    // caching the state because it is used very often
    val state = new js.Map[Int, Int]()
    while stackHead ne null do
      val id = stackHead.id
      val localClock = state.getOrElseUpdate(id.client, store.getState(id.client))
      val offset = localClock - id.clock
      if offset < 0 then throw new IllegalStateException("an update of the same client is missing")
      val missing = stackHead.getMissing(transaction, store)
      if missing.isDefined then
        stack.push(stackHead)
        // take the struct that has to come first
        val structRefs = clientsStructRefs.getOrElse(missing.get, null)
        if (structRefs eq null) || structRefs.isEmpty then
          throw new IllegalStateException("the update depends on one that is missing")
        stackHead = structRefs.next()
      else
        if offset == 0 || offset < stackHead.length then
          stackHead.integrate(transaction, offset)
          state(id.client) = id.clock + stackHead.length
        // the next struct
        if stack.length > 0 then stackHead = stack.pop()
        else
          if curStructsTarget.isEmpty then
            curStructsTarget = getNextStructTarget(clientsStructRefs, clientsStructRefsIds)
          stackHead = if curStructsTarget eq null then null else curStructsTarget.next()

  def applyUpdate(doc: Doc, update: Uint8Array, origin: String): Unit =
    val decoder = Decoder(update)
    Transaction.transact(doc, origin, false) { transaction =>
      transaction.local = false
      val structRefs = readClientsStructRefs(decoder, doc)
      integrateStructs(transaction, doc.store, structRefs)
      DeleteSet.readAndApply(decoder, transaction, doc.store)
    }

  private def decodeStateVector(bytes: Uint8Array): StateVector =
    val decoder = Decoder(bytes)
    val vector = new js.Map[Int, Int]()
    var i = decoder.readVarUint()
    while i > 0 do
      val client = decoder.readVarUint()
      vector(client) = decoder.readVarUint()
      i -= 1
    vector

  /** The whole document, or what a peer with `encodedTargetStateVector` does not have. */
  def encodeStateAsUpdate(doc: Doc, encodedTargetStateVector: Uint8Array = Uint8Array(1)): Uint8Array =
    val target = decodeStateVector(encodedTargetStateVector)
    val encoder = Encoder(doc.scratch)
    writeClientsStructs(encoder, doc.store, target)
    DeleteSet.fromStructStore(doc.store).write(encoder)
    encoder.toBytes

  def encodeStateVector(doc: Doc): Uint8Array =
    val encoder = Encoder(doc.scratch)
    val vector = doc.store.getStateVector
    encoder.writeVarUint(vector.size)
    val clients = descendingClients(vector)
    var i = 0
    while i < clients.length do
      encoder.writeVarUint(clients(i))
      encoder.writeVarUint(vector(clients(i)))
      i += 1
    encoder.toBytes
