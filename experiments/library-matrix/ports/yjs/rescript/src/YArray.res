// YArray.js and the list functions of AbstractType.js.

open Model
open Doc

let insert = (list, index, content) =>
  list->change(transaction => Item.listInsert(transaction, list, index, content))

let get = (list, index) => {
  let n = ref(list.start)
  let index = ref(index)
  switch Markers.findMarker(list, index.contents) {
  | Some(marker) =>
    n := Some(marker.p)
    index := index.contents - marker.index
  | None => ()
  }
  let found = ref(None)
  while found.contents === None && n.contents !== None {
    let item = n.contents->Option.getUnsafe
    if !isDeleted(item) && isCountable(item) {
      if index.contents < item.length {
        found := Some(valueAt(item.content, index.contents))
      }
      index := index.contents - item.length
    }
    n := item.right
  }
  found.contents
}

let delete = (list, index, length) =>
  if length > 0 {
    list->change(transaction => {
      let n = ref(list.start)
      let offset = ref(index)
      switch Markers.findMarker(list, index) {
      | Some(marker) =>
        n := Some(marker.p)
        offset := index - marker.index
      | None => ()
      }
      // compute the first item to be deleted
      while offset.contents > 0 && n.contents !== None {
        let item = n.contents->Option.getUnsafe
        if !isDeleted(item) && isCountable(item) {
          if offset.contents < item.length {
            let id = createId(item.id.client, item.id.clock + offset.contents)
            Store.getItemCleanStart(transaction, id)->ignore
          }
          offset := offset.contents - item.length
        }
        n := item.right
      }
      // delete all items until done
      let rest = ref(length)
      while rest.contents > 0 && n.contents !== None {
        let item = n.contents->Option.getUnsafe
        if !isDeleted(item) {
          if rest.contents < item.length {
            let id = createId(item.id.client, item.id.clock + rest.contents)
            Store.getItemCleanStart(transaction, id)->ignore
          }
          Item.delete(item, transaction)
          rest := rest.contents - item.length
        }
        n := item.right
      }
      if rest.contents > 0 {
        throw(Lib0.Unexpected_case)
      }
      Markers.updateOf(list, index, rest.contents - length)
    })
  }

let map = (list, f) => {
  let result = []
  let n = ref(list.start)
  while n.contents !== None {
    let item = n.contents->Option.getUnsafe
    if isCountable(item) && !isDeleted(item) {
      for i in 0 to item.length - 1 {
        result->Array.push(f(valueAt(item.content, i)))
      }
    }
    n := item.right
  }
  result
}
