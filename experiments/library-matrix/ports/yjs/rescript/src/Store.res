// StructStore.js: the structs of each client, ordered by clock.

open Model

let getStateVector = store => {
  let sm = Map.make()
  store.clients->Map.forEachWithKey((structs, client) => {
    let struct = last(structs)
    sm->Map.set(client, struct.id.clock + struct.length)
  })
  sm
}

let getState = (store, client) =>
  switch store.clients->Map.get(client) {
  | None => 0
  | Some(structs) =>
    let struct = last(structs)
    struct.id.clock + struct.length
  }

let addStruct = (store, struct) =>
  switch store.clients->Map.get(struct.id.client) {
  | None => store.clients->Map.set(struct.id.client, [struct])
  | Some(structs) =>
    let lastStruct = last(structs)
    if lastStruct.id.clock + lastStruct.length !== struct.id.clock {
      throw(Lib0.Unexpected_case)
    }
    structs->Array.push(struct)
  }

/** Binary search with a pivot guess: the index of the struct that contains `clock`. */
let findIndexSS = (structs, clock) => {
  let right = ref(Array.length(structs) - 1)
  let mid = structs->Array.getUnsafe(right.contents)
  if mid.id.clock === clock {
    right.contents
  } else {
    let left = ref(0)
    let found = ref(-1)
    let midindex = ref(
      Math.Int.floor(
        Int.toFloat(clock) /.
        Int.toFloat(mid.id.clock + mid.length - 1) *.
        Int.toFloat(right.contents),
      ),
    )
    while found.contents < 0 {
      if left.contents > right.contents {
        throw(Lib0.Unexpected_case)
      }
      let mid = structs->Array.getUnsafe(midindex.contents)
      let midclock = mid.id.clock
      if midclock <= clock && clock < midclock + mid.length {
        found := midindex.contents
      } else {
        if midclock <= clock {
          left := midindex.contents + 1
        } else {
          right := midindex.contents - 1
        }
        midindex := (left.contents + right.contents) / 2
      }
    }
    found.contents
  }
}

/** The structs of a client that is known to have some. */
let structsOf = (store, client) =>
  switch store.clients->Map.get(client) {
  | Some(structs) => structs
  | None => throw(Lib0.Unexpected_case)
  }

let getItem = (store, id: id) => {
  let structs = structsOf(store, id.client)
  structs->Array.getUnsafe(findIndexSS(structs, id.clock))
}

/** Splits a content: it keeps the first `offset` units, the rest is returned. */
let spliceContent = (content, offset) =>
  switch content {
  | Deleted(this) =>
    let right = Deleted({len: this.len - offset})
    this.len = offset
    right
  | Str(this) =>
    let right = this.str->String.slice(~start=offset)
    let left = this.str->String.slice(~start=0, ~end=offset)
    let firstCharCode = left->String.charCodeAtUnsafe(offset - 1)
    if firstCharCode >= 0xD800 && firstCharCode <= 0xDBFF {
      // The split divides a surrogate pair: both halves become replacement characters.
      this.str = left->String.slice(~start=0, ~end=offset - 1) ++ "\uFFFD"
      Str({str: "\uFFFD" ++ right->String.slice(~start=1)})
    } else {
      this.str = left
      Str({str: right})
    }
  | Any(this) =>
    let right = Any({arr: this.arr->Array.slice(~start=offset)})
    this.arr = this.arr->Array.slice(~start=0, ~end=offset)
    right
  | Type(_) | Collected => throw(Lib0.Unexpected_case)
  }

/** Splits `leftItem` after `diff` units and returns the new right half. */
let splitItem = (transaction, leftItem, diff) => {
  let {client, clock} = leftItem.id
  let rightItem = makeItem(
    createId(client, clock + diff),
    Some(leftItem),
    Some(createId(client, clock + diff - 1)),
    leftItem.right,
    leftItem.rightOrigin,
    leftItem.parent,
    leftItem.parentSub,
    spliceContent(leftItem.content, diff),
  )
  if isDeleted(leftItem) {
    markDeleted(rightItem)
  }
  if isKept(leftItem) {
    setKeep(rightItem)
  }
  switch leftItem.redone {
  | Some(redone) => rightItem.redone = Some(createId(redone.client, redone.clock + diff))
  | None => ()
  }

  // do not set leftItem.rightOrigin as it will lead to problems when syncing
  leftItem.right = Some(rightItem)
  switch rightItem.right {
  | Some(right) => right.left = Some(rightItem)
  | None =>
    switch (rightItem.parentSub, rightItem.parent) {
    | (Some(key), Some(parent)) => parent.map->Map.set(key, rightItem)
    | _ => ()
    }
  }
  transaction.mergeStructs->Array.push(rightItem)
  leftItem.length = diff
  rightItem
}

let findIndexCleanStart = (transaction, structs, clock) => {
  let index = findIndexSS(structs, clock)
  let struct = structs->Array.getUnsafe(index)
  if struct.id.clock < clock && !isCollected(struct) {
    structs->insertAt(index + 1, splitItem(transaction, struct, clock - struct.id.clock))
    index + 1
  } else {
    index
  }
}

/** The struct that starts at `id`; an item that contains it is split. */
let getItemCleanStart = (transaction, id: id) => {
  let structs = structsOf(transaction.doc.store, id.client)
  structs->Array.getUnsafe(findIndexCleanStart(transaction, structs, id.clock))
}

/** The struct that ends with `id`; an item that contains it is split. */
let getItemCleanEnd = (transaction, store, id: id) => {
  let structs = structsOf(store, id.client)
  let index = findIndexSS(structs, id.clock)
  let struct = structs->Array.getUnsafe(index)
  if id.clock !== struct.id.clock + struct.length - 1 && !isCollected(struct) {
    structs->insertAt(index + 1, splitItem(transaction, struct, id.clock - struct.id.clock + 1))
  }
  struct
}

let replaceStruct = (store, struct, newStruct) => {
  let structs = structsOf(store, struct.id.client)
  structs->Array.setUnsafe(findIndexSS(structs, struct.id.clock), newStruct)
}
