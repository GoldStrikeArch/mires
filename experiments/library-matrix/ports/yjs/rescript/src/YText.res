// YText.js without formatting.

open Model
open Doc

/** A position between two items, with the number of characters before it. */
type position = {
  mutable left: option<item>,
  mutable right: option<item>,
  mutable index: int,
}

let forward = (pos, right) => {
  if !isDeleted(right) {
    pos.index = pos.index + right.length
  }
  pos.left = Some(right)
  pos.right = right.right
}

let findPosition = (transaction, parent, index) => {
  let (pos, count) = switch Markers.findMarker(parent, index) {
  | Some({p, index: markerIndex}) => (
      {left: p.left, right: Some(p), index: markerIndex},
      index - markerIndex,
    )
  | None => ({left: None, right: parent.start, index: 0}, index)
  }
  let count = ref(count)
  while pos.right !== None && count.contents > 0 {
    let right = pos.right->Option.getUnsafe
    if !isDeleted(right) {
      if count.contents < right.length {
        // split right
        let id = createId(right.id.client, right.id.clock + count.contents)
        Store.getItemCleanStart(transaction, id)->ignore
      }
      count := count.contents - right.length
    }
    forward(pos, right)
  }
  pos
}

/** The walks of `minimizeAttributeChanges` and `insertNegatedAttributes` without attributes:
    past the deleted items. */
let skipDeleted = pos => {
  let walking = ref(true)
  while walking.contents {
    switch pos.right {
    | Some(right) if isDeleted(right) => forward(pos, right)
    | _ => walking := false
    }
  }
}

let insert = (text, index, string) =>
  if String.length(string) > 0 {
    text->change(transaction => {
      let pos = findPosition(transaction, text, index)
      skipDeleted(pos)
      Markers.updateOf(text, pos.index, String.length(string))
      let content = Str({str: string})
      let item = Item.insertItem(transaction, text, pos.left, pos.right, None, content)
      forward(pos, item)
      skipDeleted(pos)
    })
  }

/** `cleanupFormattingGap`: looks for formats from `start` to the next visible character. This
    port has no format contents, so it walks and finds nothing. */
let cleanupFormattingGap = start => {
  let end = ref(Some(start))
  let walking = ref(true)
  while walking.contents {
    switch end.contents {
    | Some(item) if !isCountable(item) || isDeleted(item) => end := item.right
    | _ => walking := false
    }
  }
  let formats = ref(0)
  let item = ref(Some(start))
  while item.contents !== end.contents {
    let current = item.contents->Option.getUnsafe
    if !isDeleted(current) && !isCountable(current) {
      formats := formats.contents + 1
    }
    item := current.right
  }
  formats.contents
}

let delete = (text, index, length) =>
  if length > 0 {
    text->change(transaction => {
      let pos = findPosition(transaction, text, index)
      let start = pos.right
      let rest = ref(length)
      while rest.contents > 0 && pos.right !== None {
        let right = pos.right->Option.getUnsafe
        if !isDeleted(right) {
          if rest.contents < right.length {
            let id = createId(right.id.client, right.id.clock + rest.contents)
            Store.getItemCleanStart(transaction, id)->ignore
          }
          rest := rest.contents - right.length
          Item.delete(right, transaction)
        }
        forward(pos, right)
      }
      switch start {
      | Some(start) if cleanupFormattingGap(start) > 0 => throw(Lib0.Unexpected_case)
      | _ => ()
      }
      Markers.updateOf(text, pos.index, rest.contents - length)
    })
  }

let toString = text => {
  let str = ref("")
  let n = ref(text.start)
  while n.contents !== None {
    let item = n.contents->Option.getUnsafe
    if !isDeleted(item) && isCountable(item) {
      switch item.content {
      | Str({str: part}) => str := str.contents ++ part
      | _ => ()
      }
    }
    n := item.right
  }
  str.contents
}
