// Doc.js: a document and its root types.

open Model
open Transaction

let make = clientId => {
  clientId,
  share: Map.make(),
  store: {clients: Map.make()},
  listeners: Map.make(),
  transaction: None,
  transactionCleanups: [],
  markerTimestamp: 0,
}

let define = (doc, name, shared: sharedType) => {
  doc.share->Map.set(name, shared)
  shared.doc = Some(doc)
  switch shared.kind {
  | YText => ()
  | YMap(kind) => kind.prelim = None
  | YArray(_) => transact(doc, transaction => Item.integrateType(shared, transaction, doc, None))
  }
  shared
}

let getText = (doc, name) => doc->define(name, makeText())
let getMap = (doc, name) => doc->define(name, makeMap())
let getArray = (doc, name) => doc->define(name, makeArray())

/** Runs `f` in a transaction of the type's document. */
let change = (shared: sharedType, f) =>
  switch shared.doc {
  | Some(doc) => transact(doc, f)
  | None => throw(Lib0.Unexpected_case)
  }

/** `content.getContent()[index]`; the values are in a map or an array. */
let valueAt = (content, index) =>
  switch content {
  | Any({arr}) => Plain(arr->Array.getUnsafe(index))
  | Type({shared}) => Shared(shared)
  | Str({str}) => Plain(String(str->String.charAt(index)))
  | Deleted(_) | Collected => Plain(Undefined)
  }
