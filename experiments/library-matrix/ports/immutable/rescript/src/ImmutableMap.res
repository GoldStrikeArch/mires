// Map.js of Immutable.js 5.2.1: a persistent hash trie, 32 ways per level. An update copies the
// path to the changed leaf, except for nodes that the map's own `withMutations` session created:
// those carry its owner and change in place.

/** `OwnerID`: compared by identity. */
type owner = {mutable session: unit}
let makeOwner = () => {session: ()}

/** `ownerID && ownerID === node.ownerID` */
let isOwned = (owner: option<owner>, nodeOwner) => owner !== None && owner === nodeOwner

let shiftStep = 5
let size = 32
let mask = 31
let maxArrayMapSize = 8
let maxBitmapIndexedSize = 16
let minHashArrayMapSize = 8
let minHashCollisionIndexSize = 16

let popCount = x => {
  let x = x - (x >> 1 &&& 0x55555555)
  let x = (x &&& 0x33333333) + (x >> 2 &&& 0x33333333)
  let x = x + (x >> 4) &&& 0x0f0f0f0f
  let x = x + (x >> 8)
  let x = x + (x >> 16)
  x &&& 0x7f
}

let setAt = (array, idx, value, canEdit) => {
  let newArray = canEdit ? array : array->Array.copy
  newArray->Array.setUnsafe(idx, value)
  newArray
}

let spliceIn = (array, idx, value, canEdit) => {
  let length = array->Array.length
  if canEdit && idx === length {
    array->Array.push(value)
    array
  } else {
    let newArray = Belt.Array.makeUninitializedUnsafe(length + 1)
    for i in 0 to idx - 1 {
      newArray->Array.setUnsafe(i, array->Array.getUnsafe(i))
    }
    newArray->Array.setUnsafe(idx, value)
    for i in idx + 1 to length {
      newArray->Array.setUnsafe(i, array->Array.getUnsafe(i - 1))
    }
    newArray
  }
}

let spliceOut = (array, idx, canEdit) => {
  let newLength = array->Array.length - 1
  if canEdit && idx === newLength {
    array->Array.pop->ignore
    array
  } else {
    let newArray = Belt.Array.makeUninitializedUnsafe(newLength)
    for i in 0 to idx - 1 {
      newArray->Array.setUnsafe(i, array->Array.getUnsafe(i))
    }
    for i in idx to newLength - 1 {
      newArray->Array.setUnsafe(i, array->Array.getUnsafe(i + 1))
    }
    newArray
  }
}

/** The removal of `ArrayMapNode` and `HashCollisionNode`: the last entry fills the gap. */
let swapPop = (entries, idx) => {
  let last = entries->Array.getUnsafe(entries->Array.length - 1)
  entries->Array.pop->ignore
  if idx < entries->Array.length {
    entries->Array.setUnsafe(idx, last)
  }
}

module Make = (Key: Keys.Key) => {
  type entry = {key: Key.t, mutable value: int}

  type rec node =
    | ArrayMap({owner: option<owner>, entries: array<entry>})
    | BitmapIndexed({owner: option<owner>, mutable bitmap: int, mutable nodes: array<node>})
    | HashArrayMap({owner: option<owner>, mutable count: int, nodes: array<option<node>>})
    | HashCollision({
        owner: option<owner>,
        keyHash: int,
        entries: array<entry>,
        /** Entry positions by secondary hash, built on demand for a large node. */
        mutable index: option<Map.t<int, array<int>>>,
      })
    | Value({owner: option<owner>, keyHash: int, entry: entry})

  type t = {
    mutable size: int,
    mutable root: option<node>,
    mutable owner: option<owner>,
    mutable altered: bool,
  }

  let fragment = (keyHash, shift) => keyHash >>> shift &&& mask

  let hashOf = (keyHash, key) =>
    switch keyHash {
    | Some(keyHash) => keyHash
    | None => Key.hash(key)
    }

  /** The position of `key`, or the length of `entries`. */
  let scan = (entries, key) => {
    let length = entries->Array.length
    let idx = ref(0)
    while idx.contents < length && !Key.equal(key, (entries->Array.getUnsafe(idx.contents)).key) {
      idx := idx.contents + 1
    }
    idx.contents
  }

  let addPosition = (index, key, position) => {
    let secondary = Key.hashCollision(key)
    switch index->Map.get(secondary) {
    | Some(positions) => positions->Array.push(position)
    | None => index->Map.set(secondary, [position])
    }
  }

  let buildIndex = entries => {
    let index = Map.make()
    entries->Array.forEachWithIndex((entry, position) => index->addPosition(entry.key, position))
    index
  }

  let lookUp = (index, entries, key) =>
    switch index->Map.get(Key.hashCollision(key)) {
    | None => entries->Array.length
    | Some(positions) =>
      let rec search = i =>
        if i >= positions->Array.length {
          entries->Array.length
        } else {
          let position = positions->Array.getUnsafe(i)
          Key.equal(key, (entries->Array.getUnsafe(position)).key) ? position : search(i + 1)
        }
      search(0)
    }

  let valueAt = (entries, idx) =>
    idx < entries->Array.length ? Some((entries->Array.getUnsafe(idx)).value) : None

  let rec find = (node, shift, keyHash, key) =>
    switch node {
    | ArrayMap({entries}) => entries->valueAt(entries->scan(key))
    | BitmapIndexed({bitmap, nodes}) =>
      let keyHash = hashOf(keyHash, key)
      let bit = 1 << fragment(keyHash, shift)
      if (bitmap &&& bit) === 0 {
        None
      } else {
        nodes
        ->Array.getUnsafe(popCount(bitmap &&& bit - 1))
        ->find(shift + shiftStep, Some(keyHash), key)
      }
    | HashArrayMap({nodes}) =>
      let keyHash = hashOf(keyHash, key)
      switch nodes->Array.getUnsafe(fragment(keyHash, shift)) {
      | Some(node) => node->find(shift + shiftStep, Some(keyHash), key)
      | None => None
      }
    | HashCollision(node) =>
      let entries = node.entries
      if node.index === None && entries->Array.length >= minHashCollisionIndexSize {
        node.index = Some(buildIndex(entries))
      }
      switch node.index {
      | Some(index) => entries->valueAt(index->lookUp(entries, key))
      | None => entries->valueAt(entries->scan(key))
      }
    | Value({entry}) => Key.equal(key, entry.key) ? Some(entry.value) : None
    }

  let isLeaf = node =>
    switch node {
    | Value(_) | HashCollision(_) => true
    | _ => false
    }

  let packNodes = (owner, nodes, count, excluding) => {
    let bitmap = ref(0)
    let packed = Belt.Array.makeUninitializedUnsafe(count)
    let next = ref(0)
    for i in 0 to nodes->Array.length - 1 {
      switch nodes->Array.getUnsafe(i) {
      | Some(node) if i !== excluding =>
        bitmap := bitmap.contents ||| 1 << i
        packed->Array.setUnsafe(next.contents, node)
        next := next.contents + 1
      | _ => ()
      }
    }
    BitmapIndexed({owner, bitmap: bitmap.contents, nodes: packed})
  }

  let expandNodes = (owner, nodes, bitmap, including, node) => {
    let expanded = Array.make(~length=size, None)
    let count = ref(0)
    let bits = ref(bitmap)
    let i = ref(0)
    while bits.contents !== 0 {
      if (bits.contents &&& 1) !== 0 {
        expanded->Array.setUnsafe(i.contents, Some(nodes->Array.getUnsafe(count.contents)))
        count := count.contents + 1
      }
      i := i.contents + 1
      bits := bits.contents >>> 1
    }
    expanded->Array.setUnsafe(including, Some(node))
    HashArrayMap({owner, count: count.contents + 1, nodes: expanded})
  }

  /** `mergeIntoNode` for a leaf `node` with the hash `nodeHash`; `first` is the entry of a value
      node, the only leaf that can meet its own hash here. */
  let rec mergeIntoNode = (node, nodeHash, owner, shift, keyHash, entry) =>
    switch node {
    | Value({entry: first}) if nodeHash === keyHash =>
      HashCollision({owner, keyHash, entries: [first, entry], index: None})
    | _ =>
      let idx1 = fragment(nodeHash, shift)
      let idx2 = fragment(keyHash, shift)
      let nodes = if idx1 === idx2 {
        [node->mergeIntoNode(nodeHash, owner, shift + shiftStep, keyHash, entry)]
      } else {
        let added = Value({owner, keyHash, entry})
        idx1 < idx2 ? [node, added] : [added, node]
      }
      BitmapIndexed({owner, bitmap: 1 << idx1 ||| 1 << idx2, nodes})
    }

  /** Sets `key` to `value`, or removes it when `value` is None. The result is the same node when
      nothing changed, and None when nothing is left. */
  let rec update = (node, owner, shift, keyHash, key, value, didChangeSize, didAlter) =>
    switch node {
    | ArrayMap({owner: nodeOwner, entries}) =>
      let length = entries->Array.length
      let idx = entries->scan(key)
      let exists = idx < length
      if exists ? Some((entries->Array.getUnsafe(idx)).value) === value : value === None {
        Some(node)
      } else {
        didAlter := true
        if value === None || !exists {
          didChangeSize := true
        }
        switch value {
        | None if length === 1 => None
        | Some(value) if !exists && length >= maxArrayMapSize =>
          Some(createNodes(owner, entries, key, value))
        | _ =>
          let isEditable = isOwned(owner, nodeOwner)
          let entries = isEditable ? entries : entries->Array.copy
          switch value {
          | None => entries->swapPop(idx)
          | Some(value) if exists => entries->Array.setUnsafe(idx, {key, value})
          | Some(value) => entries->Array.push({key, value})
          }
          Some(isEditable ? node : ArrayMap({owner, entries}))
        }
      }

    | BitmapIndexed({owner: nodeOwner, bitmap, nodes} as this) =>
      let keyHash = hashOf(keyHash, key)
      let frag = fragment(keyHash, shift)
      let bit = 1 << frag
      let exists = (bitmap &&& bit) !== 0
      if !exists && value === None {
        Some(node)
      } else {
        let idx = popCount(bitmap &&& bit - 1)
        let child = exists ? Some(nodes->Array.getUnsafe(idx)) : None
        let newChild = updateNode(
          child,
          owner,
          shift + shiftStep,
          keyHash,
          key,
          value,
          didChangeSize,
          didAlter,
        )
        if newChild === child {
          Some(node)
        } else {
          let length = nodes->Array.length
          switch newChild {
          | Some(newChild) if !exists && length >= maxBitmapIndexedSize =>
            Some(expandNodes(owner, nodes, bitmap, frag, newChild))
          | None if exists && length === 2 && isLeaf(nodes->Array.getUnsafe(idx ^^^ 1)) =>
            Some(nodes->Array.getUnsafe(idx ^^^ 1))
          | Some(leaf) if exists && length === 1 && isLeaf(leaf) => newChild
          | _ =>
            let isEditable = isOwned(owner, nodeOwner)
            let newBitmap = if !exists {
              bitmap ||| bit
            } else if newChild === None {
              bitmap ^^^ bit
            } else {
              bitmap
            }
            let newNodes = switch newChild {
            | Some(newChild) if exists => nodes->setAt(idx, newChild, isEditable)
            | Some(newChild) => nodes->spliceIn(idx, newChild, isEditable)
            | None => nodes->spliceOut(idx, isEditable)
            }
            if isEditable {
              this.bitmap = newBitmap
              this.nodes = newNodes
              Some(node)
            } else {
              Some(BitmapIndexed({owner, bitmap: newBitmap, nodes: newNodes}))
            }
          }
        }
      }

    | HashArrayMap({owner: nodeOwner, count, nodes} as this) =>
      let keyHash = hashOf(keyHash, key)
      let idx = fragment(keyHash, shift)
      let child = nodes->Array.getUnsafe(idx)
      if value === None && child === None {
        Some(node)
      } else {
        let newChild = updateNode(
          child,
          owner,
          shift + shiftStep,
          keyHash,
          key,
          value,
          didChangeSize,
          didAlter,
        )
        if newChild === child {
          Some(node)
        } else {
          let newCount = if child === None {
            count + 1
          } else if newChild === None {
            count - 1
          } else {
            count
          }
          if newCount < count && newCount < minHashArrayMapSize {
            Some(packNodes(owner, nodes, newCount, idx))
          } else {
            let isEditable = isOwned(owner, nodeOwner)
            let newNodes = nodes->setAt(idx, newChild, isEditable)
            if isEditable {
              this.count = newCount
              Some(node)
            } else {
              Some(HashArrayMap({owner, count: newCount, nodes: newNodes}))
            }
          }
        }
      }

    | HashCollision({owner: nodeOwner, keyHash: nodeHash, entries} as this) =>
      let keyHash = hashOf(keyHash, key)
      if keyHash !== nodeHash {
        switch value {
        | None => Some(node)
        | Some(value) =>
          didAlter := true
          didChangeSize := true
          Some(node->mergeIntoNode(nodeHash, owner, shift, keyHash, {key, value}))
        }
      } else {
        let length = entries->Array.length
        let isEditable = isOwned(owner, nodeOwner)
        // Only a node that stays pays for an index: a persistent update copies the entries anyway.
        if isEditable && this.index === None && length >= minHashCollisionIndexSize {
          this.index = Some(buildIndex(entries))
        }
        let idx = switch this.index {
        | Some(index) => index->lookUp(entries, key)
        | None => entries->scan(key)
        }
        let exists = idx < length
        if exists ? Some((entries->Array.getUnsafe(idx)).value) === value : value === None {
          Some(node)
        } else {
          didAlter := true
          if value === None || !exists {
            didChangeSize := true
          }
          if value === None && length === 2 {
            Some(Value({owner, keyHash, entry: entries->Array.getUnsafe(idx ^^^ 1)}))
          } else {
            let newEntries = isEditable ? entries : entries->Array.copy
            switch value {
            | None =>
              newEntries->swapPop(idx)
              // The removal moved an entry: drop the stale index.
              if isEditable {
                this.index = None
              }
            | Some(value) if exists => newEntries->Array.setUnsafe(idx, {key, value})
            | Some(value) =>
              newEntries->Array.push({key, value})
              switch this.index {
              | Some(index) if isEditable => index->addPosition(key, length)
              | _ => ()
              }
            }
            Some(
              isEditable ? node : HashCollision({owner, keyHash, entries: newEntries, index: None}),
            )
          }
        }
      }

    | Value({owner: nodeOwner, keyHash: nodeHash, entry}) =>
      let keyMatch = Key.equal(key, entry.key)
      if keyMatch ? value === Some(entry.value) : value === None {
        Some(node)
      } else {
        didAlter := true
        switch value {
        | None =>
          didChangeSize := true
          None
        | Some(value) if keyMatch =>
          if isOwned(owner, nodeOwner) {
            entry.value = value
            Some(node)
          } else {
            Some(Value({owner, keyHash: nodeHash, entry: {key, value}}))
          }
        | Some(value) =>
          didChangeSize := true
          Some(node->mergeIntoNode(nodeHash, owner, shift, Key.hash(key), {key, value}))
        }
      }
    }

  and updateNode = (node, owner, shift, keyHash, key, value, didChangeSize, didAlter) =>
    switch (node, value) {
    | (Some(node), _) =>
      node->update(owner, shift, Some(keyHash), key, value, didChangeSize, didAlter)
    | (None, None) => None
    | (None, Some(value)) =>
      didAlter := true
      didChangeSize := true
      Some(Value({owner, keyHash, entry: {key, value}}))
    }

  /** Replaces a full array map by a trie, built in place under one owner. */
  and createNodes = (owner, entries, key, value) => {
    let owner = owner === None ? Some(makeOwner()) : owner
    let node = ref(Value({owner, keyHash: Key.hash(key), entry: {key, value}}))
    let ignored = ref(false)
    entries->Array.forEach(entry =>
      switch node.contents->update(
        owner,
        0,
        None,
        entry.key,
        Some(entry.value),
        ignored,
        ignored,
      ) {
      | Some(next) => node := next
      | None => ()
      }
    )
    node.contents
  }

  let rec iterate = (node, fn) =>
    switch node {
    | ArrayMap({entries}) | HashCollision({entries}) =>
      for i in 0 to entries->Array.length - 1 {
        fn(entries->Array.getUnsafe(i))
      }
    | BitmapIndexed({nodes}) =>
      for i in 0 to nodes->Array.length - 1 {
        nodes->Array.getUnsafe(i)->iterate(fn)
      }
    | HashArrayMap({nodes}) =>
      for i in 0 to nodes->Array.length - 1 {
        switch nodes->Array.getUnsafe(i) {
        | Some(node) => node->iterate(fn)
        | None => ()
        }
      }
    | Value({entry}) => fn(entry)
    }

  let makeMap = (size, root, owner) => {size, root, owner, altered: false}

  let empty = makeMap(0, None, None)

  let updateMap = (map, key, value) => {
    let commit = (size, root) =>
      if map.owner !== None {
        map.size = size
        map.root = root
        map.altered = true
        map
      } else if root === None {
        empty
      } else {
        makeMap(size, root, None)
      }
    switch (map.root, value) {
    | (None, None) => map
    | (None, Some(value)) =>
      commit(1, Some(ArrayMap({owner: map.owner, entries: [{key, value}]})))
    | (Some(root), _) =>
      let didChangeSize = ref(false)
      let didAlter = ref(false)
      let newRoot = root->update(map.owner, 0, None, key, value, didChangeSize, didAlter)
      if !didAlter.contents {
        map
      } else if !didChangeSize.contents {
        commit(map.size, newRoot)
      } else {
        commit(value === None ? map.size - 1 : map.size + 1, newRoot)
      }
    }
  }

  let lookup = (map, key) =>
    switch map.root {
    | Some(root) => root->find(0, None, key)
    | None => None
    }

  let get = (map, key, notSet) => map->lookup(key)->Option.getOr(notSet)
  let has = (map, key) => map->lookup(key) !== None
  let set = (map, key, value) => map->updateMap(key, Some(value))
  let remove = (map, key) => map->updateMap(key, None)

  let update = (map, key, notSet, updater) => {
    let existing = map->lookup(key)
    let value = existing->Option.getOr(notSet)
    let updated = updater(value)
    updated === value ? map : map->set(key, updated)
  }

  let ensureOwner = (map, owner) =>
    if owner === map.owner {
      map
    } else if owner !== None {
      makeMap(map.size, map.root, owner)
    } else if map.size === 0 {
      empty
    } else {
      map.owner = None
      map.altered = false
      map
    }

  let withMutations = (map, fn) => {
    let draft = map.owner === None ? map->ensureOwner(Some(makeOwner())) : map
    fn(draft)
    draft.altered ? draft->ensureOwner(map.owner) : map
  }

  let forEach = (map, fn) =>
    switch map.root {
    | Some(root) => root->iterate(entry => fn(entry.value, entry.key))
    | None => ()
    }
}
