// yjs/src/utils/StructStore.js
package yjs

import scala.scalajs.js

/** The next expected clock of every client. */
type StateVector = js.Map[Int, Int]

object StructStore:
  /** Finds the struct that contains `clock` by a binary search whose first pivot is a guess. */
  def findIndexSS(structs: js.Array[Struct], clock: Int): Int =
    var left = 0
    var right = structs.length - 1
    var mid = structs(right)
    var midclock = mid.id.clock
    if midclock == clock then return right
    var midindex = math.floor(clock.toDouble / (midclock + mid.length - 1) * right).toInt
    while left <= right do
      mid = structs(midindex)
      midclock = mid.id.clock
      if midclock <= clock then
        if clock < midclock + mid.length then return midindex
        left = midindex + 1
      else right = midindex - 1
      midindex = (left + right) >> 1
    throw new NoSuchElementException("no struct has clock " + clock)

final class StructStore:
  import StructStore.findIndexSS

  val clients = new js.Map[Int, js.Array[Struct]]()

  def getStateVector: StateVector =
    val vector = new js.Map[Int, Int]()
    for (client, structs) <- clients do
      val struct = structs(structs.length - 1)
      vector(client) = struct.id.clock + struct.length
    vector

  def getState(client: Int): Int =
    clients.get(client) match
      case Some(structs) =>
        val last = structs(structs.length - 1)
        last.id.clock + last.length
      case None => 0

  def addStruct(struct: Struct): Unit =
    clients.get(struct.id.client) match
      case Some(structs) =>
        val last = structs(structs.length - 1)
        if last.id.clock + last.length != struct.id.clock then throw new IllegalStateException("a struct is missing")
        structs.push(struct)
      case None => clients(struct.id.client) = js.Array(struct)

  def find(id: ID): Struct =
    val structs = clients(id.client)
    structs(findIndexSS(structs, id.clock))

  private def findIndexCleanStart(transaction: Transaction, structs: js.Array[Struct], clock: Int): Int =
    val index = findIndexSS(structs, clock)
    structs(index) match
      case item: Item if item.id.clock < clock =>
        structs.splice(index + 1, 0, Item.split(transaction, item, clock - item.id.clock))
        index + 1
      case _ => index

  /** The struct that starts at `id`; an item that only contains it is split. */
  def getItemCleanStart(transaction: Transaction, id: ID): Struct =
    val structs = clients(id.client)
    structs(findIndexCleanStart(transaction, structs, id.clock))

  /** The struct that ends at `id`; an item that only contains it is split. */
  def getItemCleanEnd(transaction: Transaction, id: ID): Struct =
    val structs = clients(id.client)
    val index = findIndexSS(structs, id.clock)
    val struct = structs(index)
    struct match
      case item: Item if id.clock != item.id.clock + item.length - 1 =>
        structs.splice(index + 1, 0, Item.split(transaction, item, id.clock - item.id.clock + 1))
      case _ =>
    struct

  def replaceStruct(struct: Struct, newStruct: Struct): Unit =
    val structs = clients(struct.id.client)
    structs(findIndexSS(structs, struct.id.clock)) = newStruct
