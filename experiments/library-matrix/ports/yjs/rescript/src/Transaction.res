// Transaction.js and the parts of Doc.js that run transactions: every change of a document happens
// in one. When the outermost ends, deleted contents are dropped, structs are merged and the change
// is encoded for the `update` listeners.

open Model
open Lib0

let on = (doc: doc, name, listener) =>
  doc.listeners->setIfUndefined(name, () => Set.make())->Set.add(listener)

let emit = (doc: doc, name, update, origin) =>
  switch doc.listeners->Map.get(name) {
  | Some(listeners) => Set.toArray(listeners)->Array.forEach(listener => listener(update, origin))
  | None => ()
  }

/** Records the event under the type and all its parents. */
let callTypeObservers = (shared, transaction, event) => {
  let current = ref(Some(shared))
  while current.contents !== None {
    let shared = current.contents->Option.getUnsafe
    transaction.changedParentTypes->setIfUndefined(shared, () => [])->Array.push(event)
    current :=
      switch shared.item {
      | Some(item) => item.parent
      | None => None
      }
  }
}

let callObserver = (shared, transaction, subs) => {
  // the markers are not kept up to date with remote changes
  switch shared.searchMarker {
  | Some(searchMarker) if !transaction.local => searchMarker->setLength(0)
  | _ => ()
  }
  let event = switch shared.kind {
  | YText =>
    let keysChanged = Set.make()
    let childListChanged = ref(false)
    subs->Set.forEach(sub =>
      if sub === None {
        childListChanged := true
      } else {
        keysChanged->Set.add(sub)
      }
    )
    {target: shared, transaction, childListChanged: childListChanged.contents, keysChanged}
  | YMap(_) | YArray(_) => {
      target: shared,
      transaction,
      childListChanged: false,
      keysChanged: subs,
    }
  }
  callTypeObservers(shared, transaction, event)
}

/** Writes the structs of `store` that a peer with the state `known` does not have. */
let writeClientsStructs = (encoder, store, known) => {
  let sm = Map.make()
  known->Map.forEachWithKey((clock, client) =>
    if Store.getState(store, client) > clock {
      sm->Map.set(client, clock)
    }
  )
  Store.getStateVector(store)->Map.forEachWithKey((_, client) =>
    if !(known->Map.has(client)) {
      sm->Map.set(client, 0)
    }
  )
  encoder->Encoder.writeVarUint(Map.size(sm))
  // Higher client ids first: this heavily improves the conflict algorithm.
  sortedByClient(sm)->Array.forEach(((client, clock)) => {
    let structs = Store.structsOf(store, client)
    // make sure the first id exists
    let clock = Math.Int.max(clock, (structs->Array.getUnsafe(0)).id.clock)
    let start = Store.findIndexSS(structs, clock)
    let count = Array.length(structs)
    encoder->Encoder.writeVarUint(count - start)
    encoder->Encoder.writeVarUint(client)
    encoder->Encoder.writeVarUint(clock)
    let firstStruct = structs->Array.getUnsafe(start)
    Item.write(firstStruct, encoder, clock - firstStruct.id.clock)
    for i in start + 1 to count - 1 {
      Item.write(structs->Array.getUnsafe(i), encoder, 0)
    }
  })
}

let hasNewState = transaction => {
  let entries = transaction.afterState->Map.entries
  let rec any = () =>
    switch Iterator.next(entries).value {
    | Some((client, clock)) =>
      transaction.beforeState->Map.get(client) !== Some(clock) ? true : any()
    | None => false
    }
  any()
}

/** Returns false when the transaction changed nothing. */
let writeUpdateMessage = (encoder, transaction) =>
  if Map.size(transaction.deleteSet.clients) === 0 && !hasNewState(transaction) {
    false
  } else {
    DeleteSet.sortAndMerge(transaction.deleteSet)
    writeClientsStructs(encoder, transaction.doc.store, transaction.beforeState)
    DeleteSet.write(encoder, transaction.deleteSet)
    true
  }

/** Merges the struct at `pos` with those to its left. Returns how many were merged. */
let tryToMergeWithLefts = (structs, pos) => {
  let right = ref(structs->Array.getUnsafe(pos))
  let i = ref(pos)
  let merging = ref(true)
  while merging.contents && i.contents > 0 {
    let current = right.contents
    let left = structs->Array.getUnsafe(i.contents - 1)
    if isDeleted(left) === isDeleted(current) && Item.mergeWith(left, current) {
      switch (current.parentSub, current.parent) {
      | (Some(key), Some(parent)) if parent.map->Map.get(key) === Some(current) =>
        parent.map->Map.set(key, left)
      | _ => ()
      }
      right := left
      i := i.contents - 1
    } else {
      merging := false
    }
  }
  let merged = pos - i.contents
  if merged > 0 {
    structs->removeAt(pos + 1 - merged, merged)
  }
  merged
}

let tryGcDeleteSet = (ds: deleteSet, store) =>
  ds.clients->Map.forEachWithKey((deleteItems, client) => {
    let structs = Store.structsOf(store, client)
    for di in Array.length(deleteItems) - 1 downto 0 {
      let deleteItem = deleteItems->Array.getUnsafe(di)
      let end = deleteItem.clock + deleteItem.len
      let si = ref(Store.findIndexSS(structs, deleteItem.clock))
      while (
        si.contents < Array.length(structs) &&
          (structs->Array.getUnsafe(si.contents)).id.clock < end
      ) {
        let struct = structs->Array.getUnsafe(si.contents)
        if !isCollected(struct) && isDeleted(struct) && !isKept(struct) {
          Item.gc(struct, store, false)
        }
        si := si.contents + 1
      }
    }
  })

let tryMergeDeleteSet = (ds: deleteSet, store) =>
  // from right to left for better efficiency and so that no merge target is missed
  ds.clients->Map.forEachWithKey((deleteItems, client) => {
    let structs = Store.structsOf(store, client)
    for di in Array.length(deleteItems) - 1 downto 0 {
      let deleteItem = deleteItems->Array.getUnsafe(di)
      // start with merging the item next to the last deleted item
      let si = ref(
        Math.Int.min(
          Array.length(structs) - 1,
          1 + Store.findIndexSS(structs, deleteItem.clock + deleteItem.len - 1),
        ),
      )
      while (
        si.contents > 0 && (structs->Array.getUnsafe(si.contents)).id.clock >= deleteItem.clock
      ) {
        si := si.contents - 1 - tryToMergeWithLefts(structs, si.contents)
      }
    }
  })

let rec cleanupTransactions = (transactionCleanups: array<transaction>, i) =>
  if i < Array.length(transactionCleanups) {
    let transaction = transactionCleanups->Array.getUnsafe(i)
    let {doc, deleteSet: ds, mergeStructs} = transaction
    let {store} = doc
    DeleteSet.sortAndMerge(ds)
    transaction.afterState = Store.getStateVector(store)
    emit(doc, "beforeObserverCalls", None, None)
    transaction.changed->Map.forEachWithKey((subs, shared) =>
      switch shared.item {
      | Some(item) if isDeleted(item) => ()
      | _ => callObserver(shared, transaction, subs)
      }
    )
    emit(doc, "afterTransaction", None, None)
    // Replace deleted items with `Deleted` contents or collected structs.
    // This is where content is actually removed from the document.
    tryGcDeleteSet(ds, store)
    tryMergeDeleteSet(ds, store)
    // on all affected clients, try to merge
    transaction.afterState->Map.forEachWithKey((clock, client) => {
      let beforeClock = stateBefore(transaction, client)
      if beforeClock !== clock {
        let structs = Store.structsOf(store, client)
        // from right to left so that entries can be removed
        let firstChangePos = Math.Int.max(Store.findIndexSS(structs, beforeClock), 1)
        let i = ref(Array.length(structs) - 1)
        while i.contents >= firstChangePos {
          i := i.contents - 1 - tryToMergeWithLefts(structs, i.contents)
        }
      }
    })
    // try to merge what was split
    for i in Array.length(mergeStructs) - 1 downto 0 {
      let {client, clock} = (mergeStructs->Array.getUnsafe(i)).id
      let structs = Store.structsOf(store, client)
      let pos = Store.findIndexSS(structs, clock)
      let bothMerged = pos + 1 < Array.length(structs) && tryToMergeWithLefts(structs, pos + 1) > 1
      if !bothMerged && pos > 0 {
        tryToMergeWithLefts(structs, pos)->ignore
      }
    }
    if (
      !transaction.local &&
      transaction.afterState->Map.get(doc.clientId) !==
        transaction.beforeState->Map.get(doc.clientId)
    ) {
      // Upstream picks a new random client id when another peer uses this one.
      throw(Unexpected_case)
    }
    emit(doc, "afterTransactionCleanup", None, None)
    if doc.listeners->Map.has("update") {
      let encoder = Encoder.make()
      if writeUpdateMessage(encoder, transaction) {
        emit(doc, "update", Some(Encoder.toUint8Array(encoder)), transaction.origin)
      }
    }
    if Array.length(transactionCleanups) <= i + 1 {
      doc.transactionCleanups = []
      emit(doc, "afterAllTransactions", None, None)
    } else {
      cleanupTransactions(transactionCleanups, i + 1)
    }
  }

/** Runs `f` in the current transaction, or in a new one that ends with it. */
let transact = (doc: doc, f, ~origin=?, ~local=true) =>
  switch doc.transaction {
  | Some(transaction) => f(transaction)
  | None =>
    let {transactionCleanups} = doc
    let transaction = {
      doc,
      deleteSet: DeleteSet.make(),
      beforeState: Store.getStateVector(doc.store),
      afterState: Map.make(),
      changed: Map.make(),
      changedParentTypes: Map.make(),
      mergeStructs: [],
      origin,
      local,
    }
    doc.transaction = Some(transaction)
    transactionCleanups->Array.push(transaction)
    if Array.length(transactionCleanups) === 1 {
      emit(doc, "beforeAllTransactions", None, None)
    }
    emit(doc, "beforeTransaction", None, None)
    f(transaction)
    let finishCleanup = transaction === transactionCleanups->Array.getUnsafe(0)
    doc.transaction = None
    if finishCleanup {
      // A listener may start new transactions; the loop cleans them up one after another.
      cleanupTransactions(transactionCleanups, 0)
    }
  }
