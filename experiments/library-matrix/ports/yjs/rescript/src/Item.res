// Item.js, GC.js and the contents: what happens to a struct once it is in a document.

open Model
open Lib0

let getState = Store.getState

let insertedBefore = (store, id: option<id>, client) =>
  switch id {
  | Some(id) => id.client === client || id.clock < getState(store, id.client)
  | None => true
  }

let clientOf = (id: option<id>) =>
  switch id {
  | Some(id) => Some(id.client)
  | None => None
  }

/** The client whose structs must be integrated first. When there is none, the ids of the item are
    resolved to its neighbours and its parent. */
let getMissing = (this, transaction, store) => {
  let {client} = this.id
  if isCollected(this) {
    None
  } else if !insertedBefore(store, this.origin, client) {
    clientOf(this.origin)
  } else if !insertedBefore(store, this.rightOrigin, client) {
    clientOf(this.rightOrigin)
  } else if !insertedBefore(store, this.parentId, client) {
    clientOf(this.parentId)
  } else {
    switch this.origin {
    | Some(origin) =>
      let left = Store.getItemCleanEnd(transaction, store, origin)
      this.left = Some(left)
      this.origin = Some(lastId(left))
    | None => ()
    }
    switch this.rightOrigin {
    | Some(rightOrigin) =>
      let right = Store.getItemCleanStart(transaction, rightOrigin)
      this.right = Some(right)
      this.rightOrigin = Some(right.id)
    | None => ()
    }
    switch (this.left, this.right) {
    | (Some(left), _) if isCollected(left) => this.parent = None
    | (_, Some(right)) if isCollected(right) => this.parent = None
    | (left, right) =>
      switch this.parentId {
      | Some(parentId) =>
        switch Store.getItem(store, parentId).content {
        | Type({shared}) => this.parent = Some(shared)
        | _ => this.parent = None
        }
      | None =>
        if this.parent === None {
          switch left === None ? right : left {
          | Some(neighbour) =>
            this.parent = neighbour.parent
            this.parentSub = neighbour.parentSub
          | None => ()
          }
        }
      }
    }
    this.parentId = None
    None
  }
}

let rec delete = (this, transaction) =>
  if !isDeleted(this) {
    switch this.parent {
    | Some(parent) =>
      if isCountable(this) && this.parentSub === None {
        parent.length = parent.length - this.length
      }
      markDeleted(this)
      transaction.deleteSet->addToDeleteSet(this.id.client, this.id.clock, this.length)
      addChangedType(transaction, parent, this.parentSub)
      switch this.content {
      | Type({shared}) => deleteType(shared, transaction)
      | _ => ()
      }
    | None => throw(Unexpected_case)
    }
  }

and deleteType = (shared, transaction) => {
  let item = ref(shared.start)
  while item.contents !== None {
    let child = item.contents->Option.getUnsafe
    deleteChild(child, transaction)
    item := child.right
  }
  shared.map->Map.forEach(child => deleteChild(child, transaction))
  transaction.changed->Map.delete(shared)->ignore
}

and deleteChild = (child, transaction) =>
  if !isDeleted(child) {
    delete(child, transaction)
  } else if child.id.clock < stateBefore(transaction, child.id.client) {
    // This will be gc'd later. It is not in the delete set, so merging it is noted here.
    transaction.mergeStructs->Array.push(child)
  }

let rec gc = (this, store, parentGCd) => {
  if !isDeleted(this) {
    throw(Unexpected_case)
  }
  switch this.content {
  | Type({shared}) =>
    let item = ref(shared.start)
    while item.contents !== None {
      let child = item.contents->Option.getUnsafe
      gc(child, store, true)
      item := child.right
    }
    shared.start = None
    shared.map->Map.forEach(current => {
      let item = ref(Some(current))
      while item.contents !== None {
        let child = item.contents->Option.getUnsafe
        gc(child, store, true)
        item := child.left
      }
    })
    shared.map = Map.make()
  | _ => ()
  }
  if parentGCd {
    Store.replaceStruct(store, this, makeCollected(this.id, this.length))
  } else {
    this.content = Deleted({len: this.length})
  }
}

let mergeContent = (left, right) =>
  switch (left, right) {
  | (Str(left), Str(right)) =>
    left.str = left.str ++ right.str
    true
  | (Any(left), Any(right)) =>
    left.arr = left.arr->Array.concat(right.arr)
    true
  | (Deleted(left), Deleted(right)) =>
    left.len = left.len + right.len
    true
  | _ => false
  }

/** Appends `right` to this struct when they are contiguous in every respect. */
let mergeWith = (this, right) =>
  if isCollected(this) || isCollected(right) {
    if isCollected(this) && isCollected(right) {
      this.length = this.length + right.length
      true
    } else {
      false
    }
  } else if (
    compareIds(right.origin, Some(lastId(this))) &&
    this.right === Some(right) &&
    compareIds(this.rightOrigin, right.rightOrigin) &&
    this.id.client === right.id.client &&
    this.id.clock + this.length === right.id.clock &&
    isDeleted(this) === isDeleted(right) &&
    this.redone === None &&
    right.redone === None &&
    mergeContent(this.content, right.content)
  ) {
    switch this.parent {
    | Some({searchMarker: Some(searchMarker)}) =>
      searchMarker->Array.forEach(marker =>
        if marker.p === right {
          // right is going to be forgotten
          marker.p = this
          if !isDeleted(this) && isCountable(this) {
            marker.index = marker.index - this.length
          }
        }
      )
    | _ => ()
    }
    if isKept(right) {
      setKeep(this)
    }
    this.right = right.right
    switch this.right {
    | Some(next) => next.left = Some(this)
    | None => ()
    }
    this.length = this.length + right.length
    true
  } else {
    false
  }

/** The leftmost item of a map entry. */
let firstOf = (parent, key) => {
  let item = ref(parent.map->Map.get(key))
  let walking = ref(true)
  while walking.contents {
    switch item.contents {
    | Some({left: Some(_) as left}) => item := left
    | _ => walking := false
    }
  }
  item.contents
}

let firstSibling = (this, parent) =>
  switch this.parentSub {
  | Some(key) => firstOf(parent, key)
  | None => parent.start
  }

/** The left neighbour of an item with concurrent siblings (the YATA algorithm). */
let resolveConflicts = (this, parent, store) => {
  let left = ref(this.left)
  // the first conflicting item
  let o = ref(
    switch this.left {
    | Some(left) => left.right
    | None => firstSibling(this, parent)
    },
  )
  let conflictingItems = Set.make()
  let itemsBeforeOrigin = Set.make()
  // Let c in conflictingItems, b in itemsBeforeOrigin
  // ***{origin}bbbb{this}{c,b}{c,b}{o}***
  while o.contents !== None && o.contents !== this.right {
    let other = o.contents->Option.getUnsafe
    itemsBeforeOrigin->Set.add(other)
    conflictingItems->Set.add(other)
    o := other.right
    if compareIds(this.origin, other.origin) {
      if other.id.client < this.id.client {
        left := Some(other)
        conflictingItems->Set.clear
      } else if compareIds(this.rightOrigin, other.rightOrigin) {
        // both point to the same integration points; the client id decides
        o := None
      }
    } else {
      switch other.origin {
      | Some(origin) if itemsBeforeOrigin->Set.has(Store.getItem(store, origin)) =>
        if !(conflictingItems->Set.has(Store.getItem(store, origin))) {
          left := Some(other)
          conflictingItems->Set.clear
        }
      | _ => o := None
      }
    }
  }
  left.contents
}

/** Puts a struct into the document. The first `offset` units are known already. */
let rec integrate = (this, transaction, offset) => {
  let {store} = transaction.doc
  if offset > 0 {
    this.id.clock = this.id.clock + offset
    if !isCollected(this) {
      let left = Store.getItemCleanEnd(
        transaction,
        store,
        createId(this.id.client, this.id.clock - 1),
      )
      this.left = Some(left)
      this.origin = Some(lastId(left))
      this.content = Store.spliceContent(this.content, offset)
    }
    this.length = this.length - offset
  }
  switch this.parent {
  | Some(parent) =>
    let hasConflicts = switch this.left {
    | Some(left) => left.right !== this.right
    | None =>
      switch this.right {
      | Some(right) => right.left !== None
      | None => true
      }
    }
    if hasConflicts {
      this.left = resolveConflicts(this, parent, store)
    }
    // reconnect left/right + update parent map/start if necessary
    switch this.left {
    | Some(left) =>
      this.right = left.right
      left.right = Some(this)
    | None =>
      this.right = firstSibling(this, parent)
      if this.parentSub === None {
        parent.start = Some(this)
      }
    }
    switch (this.right, this.parentSub) {
    | (Some(right), _) => right.left = Some(this)
    | (None, Some(key)) =>
      // the current value of the key
      parent.map->Map.set(key, this)
      switch this.left {
      | Some(left) => delete(left, transaction)
      | None => ()
      }
    | (None, None) => ()
    }
    if this.parentSub === None && isCountable(this) && !isDeleted(this) {
      parent.length = parent.length + this.length
    }
    Store.addStruct(store, this)
    switch this.content {
    | Type({shared}) => integrateType(shared, transaction, transaction.doc, Some(this))
    | Deleted({len}) =>
      transaction.deleteSet->addToDeleteSet(this.id.client, this.id.clock, len)
      markDeleted(this)
    | _ => ()
    }
    addChangedType(transaction, parent, this.parentSub)
    let parentDeleted = switch parent.item {
    | Some(item) => isDeleted(item)
    | None => false
    }
    if parentDeleted || (this.parentSub !== None && this.right !== None) {
      // the parent is deleted, or this is not the current value of the key
      delete(this, transaction)
    }
  | None =>
    // without a parent the struct is garbage
    Store.addStruct(store, isCollected(this) ? this : makeCollected(this.id, this.length))
  }
}

/** Makes a type part of a document, with what was put into it before. */
and integrateType = (shared, transaction, doc, item) => {
  shared.doc = Some(doc)
  shared.item = item
  switch shared.kind {
  | YMap(kind) =>
    switch kind.prelim {
    | Some(prelim) =>
      prelim->Map.forEachWithKey((value, key) => mapSet(transaction, shared, key, value))
    | None => ()
    }
    kind.prelim = None
  | YArray(kind) =>
    switch kind.prelim {
    | Some(prelim) => listInsert(transaction, shared, 0, prelim)
    | None => ()
    }
    kind.prelim = None
  | YText => ()
  }
}

/** Creates the next item of this client and integrates it. */
and insertItem = (transaction, parent, left, right, parentSub, content) => {
  let {clientId, store} = transaction.doc
  let item = makeItem(
    createId(clientId, getState(store, clientId)),
    left,
    switch left {
    | Some(left) => Some(lastId(left))
    | None => None
    },
    right,
    switch right {
    | Some(right) => Some(right.id)
    | None => None
    },
    Some(parent),
    parentSub,
    content,
  )
  integrate(item, transaction, 0)
  item
}

and mapSet = (transaction, parent, key, value) => {
  let content = switch value {
  | Plain(value) => Any({arr: [value]})
  | Shared(shared) => Type({shared: shared})
  }
  insertItem(transaction, parent, parent.map->Map.get(key), None, Some(key), content)->ignore
}

and listInsertAfter = (transaction, parent, referenceItem, content) => {
  let right = switch referenceItem {
  | None => parent.start
  | Some(item) => item.right
  }
  let left = ref(referenceItem)
  let plain = ref([])
  for i in 0 to Array.length(content) - 1 {
    switch content->Array.getUnsafe(i) {
    | Plain(value) => plain.contents->Array.push(value)
    | Shared(shared) =>
      if Array.length(plain.contents) > 0 {
        let content = Any({arr: plain.contents})
        left := Some(insertItem(transaction, parent, left.contents, right, None, content))
        plain := []
      }
      let content = Type({shared: shared})
      left := Some(insertItem(transaction, parent, left.contents, right, None, content))
    }
  }
  if Array.length(plain.contents) > 0 {
    let content = Any({arr: plain.contents})
    insertItem(transaction, parent, left.contents, right, None, content)->ignore
  }
}

and listInsert = (transaction, parent, index, content) => {
  if index > parent.length {
    throw(Unexpected_case)
  }
  if index === 0 {
    Markers.updateOf(parent, index, Array.length(content))
    listInsertAfter(transaction, parent, None, content)
  } else {
    let n = ref(parent.start)
    let rest = ref(index)
    switch Markers.findMarker(parent, index) {
    | Some(marker) =>
      n := Some(marker.p)
      rest := index - marker.index
      if rest.contents === 0 {
        // the undeleted item to the left, so that the index can decrease
        n := marker.p.left
        let walking = ref(true)
        while walking.contents {
          switch n.contents {
          | Some(item) if isDeleted(item) => n := item.left
          | Some(item) =>
            rest := (isCountable(item) ? item.length : 0)
            walking := false
          | None => walking := false
          }
        }
      }
    | None => ()
    }
    let walking = ref(true)
    while walking.contents {
      switch n.contents {
      | Some(item) =>
        let length = item.length
        if isDeleted(item) || !isCountable(item) {
          n := item.right
        } else if rest.contents <= length {
          if rest.contents < length {
            // insert in between
            let id = createId(item.id.client, item.id.clock + rest.contents)
            Store.getItemCleanStart(transaction, id)->ignore
          }
          walking := false
        } else {
          rest := rest.contents - length
          n := item.right
        }
      | None => walking := false
      }
    }
    Markers.updateOf(parent, index, Array.length(content))
    listInsertAfter(transaction, parent, n.contents, content)
  }
}

let contentRef = content =>
  switch content {
  | Collected => 0
  | Deleted(_) => 1
  | Str(_) => 4
  | Type(_) => 7
  | Any(_) => 8
  }

let findRootTypeKey = (shared: sharedType) => {
  let share = switch shared.doc {
  | Some(doc) => doc.share->Map.entries
  | None => throw(Unexpected_case)
  }
  let rec find = () =>
    switch Iterator.next(share).value {
    | Some((key, value)) => value === shared ? key : find()
    | None => throw(Unexpected_case)
    }
  find()
}

let writeId = (encoder, id: id) => {
  encoder->Encoder.writeVarUint(id.client)
  encoder->Encoder.writeVarUint(id.clock)
}

let writeContent = (encoder, content, offset) =>
  switch content {
  | Deleted({len}) => encoder->Encoder.writeVarUint(len - offset)
  | Str({str}) =>
    encoder->Encoder.writeVarString(offset === 0 ? str : str->String.slice(~start=offset))
  | Any({arr}) =>
    let len = Array.length(arr)
    encoder->Encoder.writeVarUint(len - offset)
    for i in offset to len - 1 {
      encoder->Encoder.writeAny(arr->Array.getUnsafe(i))
    }
  | Type({shared}) =>
    encoder->Encoder.writeVarUint(
      switch shared.kind {
      | YArray(_) => 0
      | YMap(_) => 1
      | YText => 2
      },
    )
  | Collected => throw(Unexpected_case)
  }

let write = (this, encoder, offset) =>
  if isCollected(this) {
    encoder->Encoder.write(0)
    encoder->Encoder.writeVarUint(this.length - offset)
  } else {
    let origin =
      offset > 0 ? Some(createId(this.id.client, this.id.clock + offset - 1)) : this.origin
    let {rightOrigin, parentSub} = this
    let info =
      contentRef(this.content) |||
      ((origin === None ? 0 : 128) |||
      ((rightOrigin === None ? 0 : 64) ||| (parentSub === None ? 0 : 32)))
    encoder->Encoder.write(info)
    switch origin {
    | Some(origin) => encoder->writeId(origin)
    | None => ()
    }
    switch rightOrigin {
    | Some(rightOrigin) => encoder->writeId(rightOrigin)
    | None => ()
    }
    if origin === None && rightOrigin === None {
      switch this.parent {
      | Some({item: Some(parentItem)}) =>
        encoder->Encoder.writeVarUint(0)
        encoder->writeId(parentItem.id)
      | Some(parent) =>
        // a root type, written by its name
        encoder->Encoder.writeVarUint(1)
        encoder->Encoder.writeVarString(findRootTypeKey(parent))
      | None => throw(Unexpected_case)
      }
      switch parentSub {
      | Some(key) => encoder->Encoder.writeVarString(key)
      | None => ()
      }
    }
    writeContent(encoder, this.content, offset)
  }
