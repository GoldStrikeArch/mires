// encoding.js: update format V1.

open Model
open Lib0

type structRefs = {mutable i: int, refs: array<item>}

let readId = decoder => {
  let client = Decoder.readVarUint(decoder)
  createId(client, Decoder.readVarUint(decoder))
}

let readContent = (decoder, info) =>
  switch info &&& 31 {
  | 1 => Deleted({len: Decoder.readVarUint(decoder)})
  | 4 => Str({str: Decoder.readVarString(decoder)})
  | 7 =>
    Type({
      shared: switch Decoder.readVarUint(decoder) {
      | 0 => makeArray()
      | 1 => makeMap()
      | 2 => makeText()
      | _ => throw(Unexpected_case)
      },
    })
  | 8 =>
    let len = Decoder.readVarUint(decoder)
    let arr = []
    for _ in 1 to len {
      arr->Array.push(Decoder.readAny(decoder))
    }
    Any({arr: arr})
  | _ => throw(Unexpected_case)
  }

let readItem = (decoder, doc: doc, id, info) => {
  let origin = (info &&& 128) === 128 ? Some(readId(decoder)) : None
  let rightOrigin = (info &&& 64) === 64 ? Some(readId(decoder)) : None
  let hasParentInfo = (info &&& 192) === 0
  let parent = ref(None)
  let parentId = ref(None)
  if hasParentInfo {
    if Decoder.readVarUint(decoder) === 1 {
      // The program defines every root type before it applies an update.
      switch doc.share->Map.get(Decoder.readVarString(decoder)) {
      | Some(_) as shared => parent := shared
      | None => throw(Unexpected_case)
      }
    } else {
      parentId := Some(readId(decoder))
    }
  }
  let parentSub =
    hasParentInfo && (info &&& 32) === 32 ? Some(Decoder.readVarString(decoder)) : None
  let content = readContent(decoder, info)
  let item = makeItem(id, None, origin, None, rightOrigin, parent.contents, parentSub, content)
  item.parentId = parentId.contents
  item
}

let readClientsStructRefs = (decoder, doc) => {
  let clientRefs = Map.make()
  for _ in 1 to Decoder.readVarUint(decoder) {
    let numberOfStructs = Decoder.readVarUint(decoder)
    let refs = []
    let client = Decoder.readVarUint(decoder)
    let clock = ref(Decoder.readVarUint(decoder))
    clientRefs->Map.set(client, {i: 0, refs})
    for _ in 1 to numberOfStructs {
      let info = Decoder.readUint8(decoder)
      let id = createId(client, clock.contents)
      let struct = if (info &&& 31) === 0 {
        makeCollected(id, Decoder.readVarUint(decoder))
      } else {
        readItem(decoder, doc, id, info)
      }
      refs->Array.push(struct)
      clock := clock.contents + struct.length
    }
  }
  clientRefs
}

/** Upstream keeps structs that depend on an unknown update for later. This program delivers the
    updates in order, so there are none. */
exception Pending_structs

let integrateStructs = (transaction, store, clientsStructRefs) => {
  let stack = []
  // the highest client id is last and taken first
  let ids = clientsStructRefs->Map.keys->Array.fromIterator
  ids->Array.sort((a, b) => Int.toFloat(a - b))
  let nextStruct = target => {
    let struct = target.refs->Array.getUnsafe(target.i)
    target.i = target.i + 1
    struct
  }
  let rec getNextStructTarget = () =>
    if Array.length(ids) === 0 {
      None
    } else {
      switch clientsStructRefs->Map.get(last(ids)) {
      | Some(target) if Array.length(target.refs) !== target.i => Some(target)
      | _ =>
        ids->Array.pop->ignore
        getNextStructTarget()
      }
    }
  let target = ref(getNextStructTarget())
  // caching the state because it is used very often
  let state = Map.make()
  let head = ref(
    switch target.contents {
    | Some(target) => Some(nextStruct(target))
    | None => None
    },
  )
  while head.contents !== None {
    let struct = head.contents->Option.getUnsafe
    let {client} = struct.id
    let localClock = state->setIfUndefined(client, () => Store.getState(store, client))
    let offset = localClock - struct.id.clock
    if offset < 0 {
      // an update from the same client is missing
      throw(Pending_structs)
    }
    switch Item.getMissing(struct, transaction, store) {
    | Some(missing) =>
      stack->Array.push(struct)
      // continue with the struct that has to come first
      switch clientsStructRefs->Map.get(missing) {
      | Some(target) if Array.length(target.refs) !== target.i => head := Some(nextStruct(target))
      | _ => throw(Pending_structs)
      }
    | None =>
      if offset === 0 || offset < struct.length {
        Item.integrate(struct, transaction, offset)
        state->Map.set(client, struct.id.clock + struct.length)
      }
      head := if Array.length(stack) > 0 {
          stack->Array.pop
        } else {
          switch target.contents {
          | Some(current) if current.i < Array.length(current.refs) => Some(nextStruct(current))
          | _ =>
            target := getNextStructTarget()
            switch target.contents {
            | Some(next) => Some(nextStruct(next))
            | None => None
            }
          }
        }
    }
  }
}

let readAndApplyDeleteSet = (decoder, transaction, store) =>
  for _ in 1 to Decoder.readVarUint(decoder) {
    let client = Decoder.readVarUint(decoder)
    let numberOfDeletes = Decoder.readVarUint(decoder)
    let structs = switch store.clients->Map.get(client) {
    | Some(structs) => structs
    | None => []
    }
    let state = Store.getState(store, client)
    for _ in 1 to numberOfDeletes {
      let clock = Decoder.readVarUint(decoder)
      let clockEnd = clock + Decoder.readVarUint(decoder)
      if state < clockEnd {
        throw(Pending_structs)
      }
      let index = ref(Store.findIndexSS(structs, clock))
      // split the first item if necessary
      let first = structs->Array.getUnsafe(index.contents)
      if !isDeleted(first) && first.id.clock < clock {
        structs->insertAt(
          index.contents + 1,
          Store.splitItem(transaction, first, clock - first.id.clock),
        )
        index := index.contents + 1
      }
      while (
        index.contents < Array.length(structs) &&
          (structs->Array.getUnsafe(index.contents)).id.clock < clockEnd
      ) {
        let struct = structs->Array.getUnsafe(index.contents)
        index := index.contents + 1
        if !isDeleted(struct) {
          if clockEnd < struct.id.clock + struct.length {
            structs->insertAt(
              index.contents,
              Store.splitItem(transaction, struct, clockEnd - struct.id.clock),
            )
          }
          Item.delete(struct, transaction)
        }
      }
    }
  }

let applyUpdate = (doc: doc, update, origin) => {
  let decoder = Decoder.make(update)
  Transaction.transact(
    doc,
    transaction => {
      transaction.local = false
      let {store} = doc
      let structRefs = readClientsStructRefs(decoder, doc)
      integrateStructs(transaction, store, structRefs)
      readAndApplyDeleteSet(decoder, transaction, store)
    },
    ~origin,
    ~local=false,
  )
}

let decodeStateVector = bytes => {
  let decoder = Decoder.make(bytes)
  let sv = Map.make()
  for _ in 1 to Decoder.readVarUint(decoder) {
    let client = Decoder.readVarUint(decoder)
    sv->Map.set(client, Decoder.readVarUint(decoder))
  }
  sv
}

/** The structs that a peer with the given state vector does not have, and all deletions. */
let encodeStateAsUpdate = (doc: doc, ~target=Uint8Array.fromArray([0])) => {
  let known = decodeStateVector(target)
  let encoder = Encoder.make()
  Transaction.writeClientsStructs(encoder, doc.store, known)
  DeleteSet.write(encoder, DeleteSet.fromStore(doc.store))
  Encoder.toUint8Array(encoder)
}

let encodeStateVector = (doc: doc) => {
  let sv = Store.getStateVector(doc.store)
  let encoder = Encoder.make()
  encoder->Encoder.writeVarUint(Map.size(sv))
  sortedByClient(sv)->Array.forEach(((client, clock)) => {
    encoder->Encoder.writeVarUint(client)
    encoder->Encoder.writeVarUint(clock)
  })
  Encoder.toUint8Array(encoder)
}
