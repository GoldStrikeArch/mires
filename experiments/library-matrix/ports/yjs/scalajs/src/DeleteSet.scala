// yjs/src/utils/DeleteSet.js
package yjs

import scala.scalajs.js

final class DeleteItem(val clock: Int, val len: Int)

object DeleteSet:
  /** The ranges of deleted structs of a store. */
  def fromStructStore(store: StructStore): DeleteSet =
    val ds = DeleteSet()
    for (client, structs) <- store.clients do
      val dsitems = js.Array[DeleteItem]()
      var i = 0
      while i < structs.length do
        val struct = structs(i)
        if struct.deleted then
          var len = struct.length
          while i + 1 < structs.length && structs(i + 1).deleted do
            i += 1
            len += structs(i).length
          dsitems.push(DeleteItem(struct.id.clock, len))
        i += 1
      if dsitems.length > 0 then ds.clients(client) = dsitems
    ds

  /** Deletes what an update says is deleted. */
  def readAndApply(decoder: Decoder, transaction: Transaction, store: StructStore): Unit =
    val numClients = decoder.readVarUint()
    var c = 0
    while c < numClients do
      val client = decoder.readVarUint()
      val numberOfDeletes = decoder.readVarUint()
      val structs = store.clients.getOrElse(client, js.Array[Struct]())
      val state = store.getState(client)
      var d = 0
      while d < numberOfDeletes do
        val clock = decoder.readVarUint()
        val clockEnd = clock + decoder.readVarUint()
        if state < clockEnd then throw new IllegalStateException("the update deletes structs that are missing")
        var index = StructStore.findIndexSS(structs, clock)
        // split the first item if necessary
        structs(index) match
          case item: Item if !item.deleted && item.id.clock < clock =>
            structs.splice(index + 1, 0, Item.split(transaction, item, clock - item.id.clock))
            index += 1
          case _ =>
        while index < structs.length && structs(index).id.clock < clockEnd do
          structs(index) match
            case item: Item if !item.deleted =>
              if clockEnd < item.id.clock + item.length then
                structs.splice(index + 1, 0, Item.split(transaction, item, clockEnd - item.id.clock))
              item.delete(transaction)
            case _ =>
          index += 1
        d += 1
      c += 1

final class DeleteSet:
  val clients = new js.Map[Int, js.Array[DeleteItem]]()

  def add(client: Int, clock: Int, length: Int): Unit =
    clients.getOrElseUpdate(client, js.Array()).push(DeleteItem(clock, length))

  def sortAndMerge(): Unit =
    for (_, dels) <- clients do
      dels.sort((a, b) => a.clock - b.clock)
      // i is the current item, j the position after the last one that is kept
      var i = 1
      var j = 1
      while i < dels.length do
        val left = dels(j - 1)
        val right = dels(i)
        if left.clock + left.len >= right.clock then
          dels(j - 1) = DeleteItem(left.clock, math.max(left.len, right.clock + right.len - left.clock))
        else
          if j < i then dels(j) = right
          j += 1
        i += 1
      dels.length = j

  def write(encoder: Encoder): Unit =
    encoder.writeVarUint(clients.size)
    // higher client ids first, so that the result is deterministic
    val entries = Updates.descendingClients(clients)
    var e = 0
    while e < entries.length do
      val client = entries(e)
      val dsitems = clients(client)
      val len = dsitems.length
      encoder.writeVarUint(client)
      encoder.writeVarUint(len)
      var i = 0
      while i < len do
        val item = dsitems(i)
        encoder.writeVarUint(item.clock)
        encoder.writeVarUint(item.len)
        i += 1
      e += 1
