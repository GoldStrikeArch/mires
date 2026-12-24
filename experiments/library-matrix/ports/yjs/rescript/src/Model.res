// The records of a document. Upstream these are the classes ID, Item, GC, AbstractType and its
// subclasses, Doc, StructStore, DeleteSet, Transaction and YEvent.

type any = Lib0.any

type id = {client: int, mutable clock: int}

type deleteItem = {clock: int, len: int}
type deleteSet = {clients: Map.t<int, array<deleteItem>>}

/** A struct of the store. A garbage-collected one (upstream's `GC`) has the content `Collected`:
    its id and length count, the rest is unused. */
type rec item = {
  id: id,
  mutable length: int,
  mutable origin: option<id>,
  mutable left: option<item>,
  mutable right: option<item>,
  mutable rightOrigin: option<id>,
  mutable parent: option<sharedType>,
  /** The parent of a decoded item until `getMissing` has found the type. */
  mutable parentId: option<id>,
  mutable parentSub: option<string>,
  mutable redone: option<id>,
  mutable content: content,
  mutable info: int,
}

and content =
  | Deleted({mutable len: int})
  | Str({mutable str: string})
  | Any({mutable arr: array<any>})
  | Type({shared: sharedType})
  | Collected

/** A text, map or array. */
and sharedType = {
  mutable item: option<item>,
  mutable map: Map.t<string, item>,
  mutable start: option<item>,
  mutable doc: option<doc>,
  mutable length: int,
  searchMarker: option<array<marker>>,
  kind: kind,
}

/** `prelim` holds what was put into a map or an array before it was part of a document. */
and kind =
  | YMap({mutable prelim: option<Map.t<string, value>>})
  | YArray({mutable prelim: option<array<value>>})
  | YText

/** A value of a map or an array: plain data or another shared type. */
and value = Plain(any) | Shared(sharedType)

and marker = {mutable p: item, mutable index: int, mutable timestamp: int}

and store = {clients: Map.t<int, array<item>>}

and doc = {
  clientId: int,
  share: Map.t<string, sharedType>,
  store: store,
  listeners: Map.t<string, Set.t<listener>>,
  mutable transaction: option<transaction>,
  mutable transactionCleanups: array<transaction>,
  /** Orders the uses of the search markers. It is global upstream; only markers of one type are
      compared, so a counter per document gives the same order. */
  mutable markerTimestamp: int,
}

/** Only `update` events carry an update and the origin of the transaction. */
and listener = (option<Uint8Array.t>, option<string>) => unit

and transaction = {
  doc: doc,
  deleteSet: deleteSet,
  beforeState: Map.t<int, int>,
  mutable afterState: Map.t<int, int>,
  /** The changed types with the changed keys; `None` stands for the list. */
  changed: Map.t<sharedType, Set.t<option<string>>>,
  changedParentTypes: Map.t<sharedType, array<event>>,
  mergeStructs: array<item>,
  origin: option<string>,
  mutable local: bool,
}

and event = {
  target: sharedType,
  transaction: transaction,
  childListChanged: bool,
  keysChanged: Set.t<option<string>>,
}

// The bits of `info`.
@inline let keepBit = 1
@inline let countableBit = 2
@inline let deletedBit = 4
@inline let markerBit = 8

let isKept = item => (item.info &&& keepBit) > 0
let isCountable = item => (item.info &&& countableBit) > 0
let isDeleted = item => (item.info &&& deletedBit) > 0
let isMarked = item => (item.info &&& markerBit) > 0
let isCollected = item => item.content === Collected
let markDeleted = item => item.info = item.info ||| deletedBit
let setKeep = item => item.info = item.info ||| keepBit

let setMarker = (item, isMarkedNow) =>
  if isMarked(item) !== isMarkedNow {
    item.info = item.info ^^^ markerBit
  }

let createId = (client, clock): id => {client, clock}

let compareIds = (a: option<id>, b: option<id>) =>
  a === b ||
    switch (a, b) {
    | (Some(a), Some(b)) => a.client === b.client && a.clock === b.clock
    | _ => false
    }

/** The id of the last unit; an item of length 1 shares its id. */
let lastId = item =>
  item.length === 1 ? item.id : createId(item.id.client, item.id.clock + item.length - 1)

let contentLength = content =>
  switch content {
  | Deleted({len}) => len
  | Str({str}) => String.length(str)
  | Any({arr}) => Array.length(arr)
  | Type(_) => 1
  | Collected => 0
  }

let makeItem = (id, left, origin, right, rightOrigin, parent, parentSub, content) => {
  id,
  length: contentLength(content),
  origin,
  left,
  right,
  rightOrigin,
  parent,
  parentId: None,
  parentSub,
  redone: None,
  content,
  info: switch content {
  | Deleted(_) | Collected => 0
  | Str(_) | Any(_) | Type(_) => countableBit
  },
}

let makeCollected = (id, length) => {
  id,
  length,
  origin: None,
  left: None,
  right: None,
  rightOrigin: None,
  parent: None,
  parentId: None,
  parentSub: None,
  redone: None,
  content: Collected,
  info: deletedBit,
}

let makeType = (kind, searchMarker) => {
  item: None,
  map: Map.make(),
  start: None,
  doc: None,
  length: 0,
  searchMarker,
  kind,
}
let makeText = () => makeType(YText, Some([]))
let makeMap = () => makeType(YMap({prelim: Some(Map.make())}), None)
let makeArray = () => makeType(YArray({prelim: Some([])}), Some([]))

// JS array operations that change an array in place.
@send external insertAt: (array<'a>, int, @as(0) _, 'a) => unit = "splice"
@send external removeAt: (array<'a>, int, int) => unit = "splice"
@set external setLength: (array<'a>, int) => unit = "length"

let last = array => array->Array.getUnsafe(Array.length(array) - 1)

/** lib0's `map.setIfUndefined`. */
let setIfUndefined = (map, key, create) => {
  let value = map->Map.get(key)
  if value === None {
    let value = create()
    map->Map.set(key, value)
    value
  } else {
    // the values are never `undefined` themselves
    value->Option.getUnsafe
  }
}

/** Entries sorted by descending client id. */
let sortedByClient = (map: Map.t<int, 'a>) => {
  let entries = map->Map.entries->Array.fromIterator
  entries->Array.sort(((a, _), (b, _)) => Int.toFloat(b - a))
  entries
}

let addToDeleteSet = (ds: deleteSet, client, clock, len) =>
  ds.clients->setIfUndefined(client, () => [])->Array.push({clock, len})

/** The state of a client before the transaction. */
let stateBefore = (transaction, client) =>
  switch transaction.beforeState->Map.get(client) {
  | Some(clock) => clock
  | None => 0
  }

let addChangedType = (transaction, shared, parentSub) => {
  let changed = switch shared.item {
  | None => true
  | Some(item) => item.id.clock < stateBefore(transaction, item.id.client) && !isDeleted(item)
  }
  if changed {
    transaction.changed->setIfUndefined(shared, () => Set.make())->Set.add(parentSub)
  }
}
