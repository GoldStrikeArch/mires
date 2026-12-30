// The ranges that a step replaced. Positions are mapped through them; with an `assoc` below zero, a
// position stays before inserted content.

type range = {start: int, oldSize: int, newSize: int}

/** An inverted map shares the ranges, and swaps their sizes. */
type t = {ranges: array<range>, inverted: bool}

/** Where a position inside a replaced range was: enough to find it again in the inverse map. */
type recovery = {range: int, offset: int}

/** What was deleted around a position. `side` is the side that the position was associated with. */
type deletion = {before: bool, after: bool, across: bool, side: bool}

type result = {pos: int, deletion: deletion, recover: option<recovery>}

let make = ranges => {ranges, inverted: false}
let empty = make([])
let invert = map => {...map, inverted: !map.inverted}
let oldSize = (map, range) => map.inverted ? range.newSize : range.oldSize
let newSize = (map, range) => map.inverted ? range.oldSize : range.newSize
let nothingDeleted = {before: false, after: false, across: false, side: false}

let mergeDeletions = (a, b) => {
  before: a.before || b.before,
  after: a.after || b.after,
  across: a.across || b.across,
  side: a.side || b.side,
}

let deletedBefore = ({before, across}) => before || across
let deletedAfter = ({after, across}) => after || across

let recover = (map, {range, offset}) => {
  let diff = ref(0)
  if !map.inverted {
    for i in 0 to range - 1 {
      let {oldSize, newSize} = map.ranges->Array.getUnsafe(i)
      diff := diff.contents + newSize - oldSize
    }
  }
  Array.getUnsafe(map.ranges, range).start + diff.contents + offset
}

/** Finds the range that `pos` is in or at the edge of, with its index and its start on the old side.
    Without one, returns the offset to add to the position. */
let locate = (map, pos) => {
  let rec go = (i, diff) =>
    switch map.ranges->Array.get(i) {
    | None => Error(diff)
    | Some(range) =>
      let start = range.start - (map.inverted ? diff : 0)
      if start > pos {
        Error(diff)
      } else if pos <= start + map->oldSize(range) {
        Ok((i, range, start, diff))
      } else {
        go(i + 1, diff + map->newSize(range) - map->oldSize(range))
      }
    }
  go(0, 0)
}

let mapInRange = (map, pos, ~assoc, range, start, diff) => {
  let oldSize = map->oldSize(range)
  let side = if oldSize == 0 {
    assoc
  } else if pos == start {
    -1
  } else if pos == start + oldSize {
    1
  } else {
    assoc
  }
  start + diff + (side < 0 ? 0 : map->newSize(range))
}

let map = (map, pos, ~assoc=1) =>
  switch map->locate(pos) {
  | Error(diff) => pos + diff
  | Ok((_, range, start, diff)) => map->mapInRange(pos, ~assoc, range, start, diff)
  }

let mapResult = (map, pos, ~assoc=1) =>
  switch map->locate(pos) {
  | Error(diff) => {pos: pos + diff, deletion: nothingDeleted, recover: None}
  | Ok((index, range, start, diff)) =>
    let size = map->oldSize(range)
    let isKeptEdge = pos == (assoc < 0 ? start : start + size)
    let before = pos == start + size
    let after = pos == start
    {
      pos: map->mapInRange(pos, ~assoc, range, start, diff),
      deletion: size == 0
        ? nothingDeleted
        : {before, after, across: !(before || after), side: !isKeptEdge},
      recover: isKeptEdge ? None : Some({range: index, offset: pos - start}),
    }
  }

/** Calls `f` with each range on both sides. */
let forEach = (map, f) => {
  let diff = ref(0)
  map.ranges->Array.forEach(range => {
    let oldStart = range.start - (map.inverted ? diff.contents : 0)
    let newStart = range.start + (map.inverted ? 0 : diff.contents)
    let oldSize = map->oldSize(range)
    let newSize = map->newSize(range)
    f(~oldStart, ~oldEnd=oldStart + oldSize, ~newStart, ~newEnd=newStart + newSize)
    diff := diff.contents + newSize - oldSize
  })
}

/** Goes over the ranges of a map, with positions in the documents before (a) and after it (b). */
type cursor = {
  map: t,
  mutable index: int,
  mutable fromA: int,
  mutable fromB: int,
  mutable deleted: int,
  mutable inserted: int,
  /** What the ranges before this one add up to. */
  mutable offset: int,
}

let pastEnd = 1000000000

let advance = cursor => {
  cursor.offset = cursor.offset + cursor.inserted - cursor.deleted
  switch cursor.map.ranges->Array.get(cursor.index) {
  | Some(range) =>
    cursor.fromA = range.start - (cursor.map.inverted ? cursor.offset : 0)
    cursor.fromB = range.start + (cursor.map.inverted ? 0 : cursor.offset)
    cursor.deleted = cursor.map->oldSize(range)
    cursor.inserted = cursor.map->newSize(range)
    cursor.index = cursor.index + 1
  | None =>
    cursor.fromA = pastEnd
    cursor.fromB = pastEnd
    cursor.deleted = 0
    cursor.inserted = 0
  }
}

let cursor = map => {
  let cursor = {map, index: 0, fromA: 0, fromB: 0, deleted: 0, inserted: 0, offset: 0}
  advance(cursor)
  cursor
}

/** One map with the effect of `a` followed by `b`. */
let compose = (a, b) => {
  let first = cursor(a)
  let second = cursor(b)
  let ranges = []

  // Takes in the ranges of both maps that touch the current one, which goes up to `end` in the middle
  // document, and returns its sizes.
  let rec absorb = (deleted, inserted, end) => {
    let take = (cursor, start, size) => {
      let overlap = Math.Int.min(start + size, end) - start
      let deleted = deleted + cursor.deleted - overlap
      let inserted = inserted + cursor.inserted - overlap
      advance(cursor)
      absorb(deleted, inserted, Math.Int.max(end, start + size))
    }
    if first.fromB < second.fromA && first.fromB < end {
      take(first, first.fromB, first.inserted)
    } else if second.fromA < end {
      take(second, second.fromA, second.deleted)
    } else {
      (deleted, inserted)
    }
  }

  let addFrom = (cursor, start, end) => {
    let {deleted, inserted} = cursor
    advance(cursor)
    let (oldSize, newSize) = absorb(deleted, inserted, end)
    ranges->Array.push({start, oldSize, newSize})
  }

  if a.ranges->Array.length == 0 {
    b
  } else if b.ranges->Array.length == 0 {
    a
  } else {
    while first.fromA != pastEnd || second.fromA != pastEnd {
      if first.fromB < second.fromA {
        first->addFrom(first.fromA, first.fromB + first.inserted)
      } else {
        second->addFrom(second.fromA - first.offset, second.fromA + second.deleted)
      }
    }
    make(ranges)
  }
}
