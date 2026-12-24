// yjs/src/utils/Transaction.js
package yjs

import scala.scalajs.js

/** The keys of a type that changed; null stands for the list. */
type ParentSubs = js.Set[String]

final class Transaction(val doc: Doc, val origin: String, var local: Boolean):
  val deleteSet = DeleteSet()
  val beforeState: StateVector = doc.store.getStateVector
  var afterState: StateVector = new js.Map()

  /** The types that changed, with the keys that changed. */
  val changed = new js.Map[AbstractType, ParentSubs]()

  /** The events of the changed types, for each of their parents. */
  val changedParentTypes = new js.Map[AbstractType, js.Array[YEvent]]()
  val mergeStructs = js.Array[Item]()

  /** The state of `client` before the transaction. */
  def beforeClock(client: Int): Int = beforeState.getOrElse(client, 0)

  def addChangedType(tpe: AbstractType, parentSub: String): Unit =
    val item = tpe.item
    if (item eq null) || item.id.clock < beforeClock(item.id.client) && !item.deleted then
      changed.getOrElseUpdate(tpe, new js.Set()).add(parentSub)

object Transaction:
  private def writeUpdateMessage(encoder: Encoder, transaction: Transaction): Boolean =
    val isChanged = transaction.deleteSet.clients.size > 0 ||
      transaction.afterState.exists((client, clock) => transaction.beforeClock(client) != clock)
    if isChanged then
      transaction.deleteSet.sortAndMerge()
      Updates.writeClientsStructs(encoder, transaction.doc.store, transaction.beforeState)
      transaction.deleteSet.write(encoder)
    isChanged

  /** Merges the struct at `pos` with the ones to its left. Returns how many were merged. */
  private def tryToMergeWithLefts(structs: js.Array[Struct], pos: Int): Int =
    var right = structs(pos)
    var i = pos
    var merging = true
    while merging && i > 0 do
      val left = structs(i - 1)
      if left.deleted == right.deleted && left.mergeWith(right) then
        right match
          case item: Item if item.parentSub ne null =>
            val map = item.parent.map
            if map.getOrElse(item.parentSub, null) eq item then
              map(item.parentSub) = left.asInstanceOf[Item]
          case _ =>
        right = left
        i -= 1
      else merging = false
    val merged = pos - i
    if merged > 0 then structs.splice(pos + 1 - merged, merged)
    merged

  private def tryGcDeleteSet(ds: DeleteSet, store: StructStore): Unit =
    for (client, deleteItems) <- ds.clients do
      val structs = store.clients(client)
      var di = deleteItems.length - 1
      while di >= 0 do
        val deleteItem = deleteItems(di)
        val end = deleteItem.clock + deleteItem.len
        var si = StructStore.findIndexSS(structs, deleteItem.clock)
        while si < structs.length && structs(si).id.clock < end do
          structs(si) match
            case item: Item if item.deleted && !item.keep => item.gc(store, false)
            case _ =>
          si += 1
        di -= 1

  private def tryMergeDeleteSet(ds: DeleteSet, store: StructStore): Unit =
    // from right to left, so that no merge target is missed
    for (client, deleteItems) <- ds.clients do
      val structs = store.clients(client)
      var di = deleteItems.length - 1
      while di >= 0 do
        val deleteItem = deleteItems(di)
        // start with the struct next to the last deleted one
        val last = StructStore.findIndexSS(structs, deleteItem.clock + deleteItem.len - 1)
        var si = math.min(structs.length - 1, 1 + last)
        while si > 0 && structs(si).id.clock >= deleteItem.clock do si -= 1 + tryToMergeWithLefts(structs, si)
        di -= 1

  private def cleanupTransactions(transactionCleanups: js.Array[Transaction], i: Int): Unit =
    if i < transactionCleanups.length then
      val transaction = transactionCleanups(i)
      val doc = transaction.doc
      val store = doc.store
      val ds = transaction.deleteSet
      val mergeStructs = transaction.mergeStructs
      ds.sortAndMerge()
      transaction.afterState = store.getStateVector
      doc.emit("beforeObserverCalls")
      for (tpe, subs) <- transaction.changed do
        if (tpe.item eq null) || !tpe.item.deleted then tpe.callObserver(transaction, subs)
      doc.emit("afterTransaction")
      // Replace deleted contents; this is where content is really removed.
      tryGcDeleteSet(ds, store)
      tryMergeDeleteSet(ds, store)
      // merge the new structs of every client
      for (client, clock) <- transaction.afterState do
        val beforeClock = transaction.beforeClock(client)
        if beforeClock != clock then
          val structs = store.clients(client)
          val firstChangePos = math.max(StructStore.findIndexSS(structs, beforeClock), 1)
          var pos = structs.length - 1
          while pos >= firstChangePos do pos -= 1 + tryToMergeWithLefts(structs, pos)
      // merge what was split
      var m = mergeStructs.length - 1
      while m >= 0 do
        val id = mergeStructs(m).id
        val structs = store.clients(id.client)
        val pos = StructStore.findIndexSS(structs, id.clock)
        // when two are merged, the next check is not needed
        val done = pos + 1 < structs.length && tryToMergeWithLefts(structs, pos + 1) > 1
        if !done && pos > 0 then tryToMergeWithLefts(structs, pos)
        m -= 1
      if !transaction.local &&
        transaction.afterState.getOrElse(doc.clientID, 0) != transaction.beforeClock(doc.clientID)
      then throw new IllegalStateException("another client uses this client id")
      doc.emit("afterTransactionCleanup")
      if doc.observers.contains("update") then
        val encoder = Encoder(doc.scratch)
        if writeUpdateMessage(encoder, transaction) then doc.emit("update", encoder.toBytes, transaction.origin)
      if transactionCleanups.length <= i + 1 then
        doc.transactionCleanups = js.Array()
        doc.emit("afterAllTransactions")
      else cleanupTransactions(transactionCleanups, i + 1)

  /** Runs `f` in the current transaction of `doc`, or in a new one, which is cleaned up and
    * broadcast when `f` returns.
    */
  def transact(doc: Doc, origin: String = null, local: Boolean = true)(f: js.Function1[Transaction, Unit]): Unit =
    val transactionCleanups = doc.transactionCleanups
    var transaction = doc.transaction
    val initialCall = transaction eq null
    if initialCall then
      transaction = Transaction(doc, origin, local)
      doc.transaction = transaction
      transactionCleanups.push(transaction)
      if transactionCleanups.length == 1 then doc.emit("beforeAllTransactions")
      doc.emit("beforeTransaction")
    f(transaction)
    if initialCall then
      val finishCleanup = transaction eq transactionCleanups(0)
      doc.transaction = null
      // Otherwise an observer started this one, and the loop that called it cleans it up.
      if finishCleanup then cleanupTransactions(transactionCleanups, 0)
