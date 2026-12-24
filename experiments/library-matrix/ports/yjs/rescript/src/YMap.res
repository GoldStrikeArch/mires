// YMap.js.

open Model
open Doc

let set = (map: sharedType, key, value) =>
  switch (map.doc, map.kind) {
  | (Some(doc), _) =>
    Transaction.transact(doc, transaction => Item.mapSet(transaction, map, key, value))
  | (None, YMap({prelim: Some(prelim)})) => prelim->Map.set(key, value)
  | _ => throw(Lib0.Unexpected_case)
  }

let delete = (map, key) =>
  map->change(transaction =>
    switch map.map->Map.get(key) {
    | Some(item) => Item.delete(item, transaction)
    | None => ()
    }
  )

let get = (map, key) =>
  switch map.map->Map.get(key) {
  | Some(item) if !isDeleted(item) => valueAt(item.content, item.length - 1)
  | _ => Plain(Undefined)
  }

let keys = map => {
  let keys = []
  map.map->Map.forEachWithKey((item, key) =>
    if !isDeleted(item) {
      keys->Array.push(key)
    }
  )
  keys
}
