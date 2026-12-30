// A list with a maximum length that drops items at the start when it overflows.

// Told about every change that moves items to other indexes.
type observer = {
  onTrim: int => unit,
  onInsert: (~index: int, ~amount: int) => unit,
  onDelete: (~index: int, ~amount: int) => unit,
}

type t<'a> = {
  mutable slots: array<'a>,
  mutable start: int,
  // Growing leaves new items missing; they must be set.
  mutable length: int,
  observer: observer,
}

// Slots that were never set read as `None`.
@new external emptySlots: int => array<'a> = "Array"

let make = (maxLength, observer) => {slots: emptySlots(maxLength), start: 0, length: 0, observer}

let maxLength = list => list.slots->Array.length

let isFull = list => list.length === list->maxLength

let slot = (list, index) => (list.start + index) % list->maxLength

// Past the end, a slot may still hold an item that was popped or moved away.
let get = (list, index) => list.slots[list->slot(index)]

let getOrThrow = (list, index) => list->get(index)->Option.getOrThrow

let set = (list, index, value) => list.slots->Array.setUnsafe(list->slot(index), value)

// Moves an item, or its absence.
let move = (list, ~from, ~to_) =>
  switch list->get(from) {
  | Some(value) => list->set(to_, value)
  | None => ()
  }

// Sets a slot by an index that may lie before the first item. As in the original, which has no
// bounds check, such an item lands on the end of the ring once the ring has turned.
let setUnchecked = (list, index, value) => {
  let slot = list->slot(index)
  if slot >= 0 {
    list.slots->Array.setUnsafe(slot, value)
  }
}

let setMaxLength = (list, newMaxLength) =>
  if newMaxLength !== list->maxLength {
    let slots = emptySlots(newMaxLength)
    for i in 0 to Math.Int.min(newMaxLength, list.length) - 1 {
      list->get(i)->Option.forEach(value => slots->Array.setUnsafe(i, value))
    }
    list.slots = slots
    list.start = 0
  }

let advance = list => list.start = (list.start + 1) % list->maxLength

let push = (list, value) => {
  list->set(list.length, value)
  if list->isFull {
    list->advance
    list.observer.onTrim(1)
  } else {
    list.length = list.length + 1
  }
}

// Drops the first item of a full list and returns its slot's item, now the last, for reuse.
let recycle = list => {
  list->advance
  list.observer.onTrim(1)
  list->getOrThrow(list.length - 1)
}

let pop = list => list.length = list.length - 1

let remove = (list, index) => {
  for i in index to list.length - 2 {
    list->move(~from=i + 1, ~to_=i)
  }
  list.length = list.length - 1
  list.observer.onDelete(~index, ~amount=1)
}

let insert = (list, index, value) => {
  for i in list.length - 1 downto index {
    list->move(~from=i, ~to_=i + 1)
  }
  list->set(index, value)
  list.observer.onInsert(~index, ~amount=1)
  if list->isFull {
    list.start = list.start + 1
    list.observer.onTrim(1)
  } else {
    list.length = list.length + 1
  }
}

let trimStart = (list, count) => {
  let trimmed = Math.Int.min(count, list.length)
  list.start = list.start + trimmed
  list.length = list.length - trimmed
  list.observer.onTrim(trimmed)
}

// Moves `count` items by one index, over the item before them.
let shiftDown = (list, first, count) =>
  for i in first to first + count - 1 {
    list->move(~from=i, ~to_=i - 1)
  }

// Moves `count` items by one index, over the item after them.
let shiftUp = (list, first, count) =>
  for i in first + count - 1 downto first {
    list->move(~from=i, ~to_=i + 1)
  }
