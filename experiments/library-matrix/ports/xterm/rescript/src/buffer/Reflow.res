// Rewrapping of wrapped lines when the width changes. A group is a line and the wrapped lines below
// it.

type lines = CircularList.t<BufferLine.t>

type range = {start: int, count: int}

type insertion = {start: int, lines: array<BufferLine.t>}

let at = (group, index) => group[index]->Option.getOrThrow

// The length of a line of a group, without the empty last cell that a wide character leaves when it
// wraps.
let wrappedLength = (group, index, cols) => {
  let line = group->at(index)
  switch group[index + 1] {
  | None => line->BufferLine.trimmedLength
  | Some(next) =>
    let endsEmpty =
      !(line->BufferLine.hasContent(cols - 1)) && line->BufferLine.width(cols - 1) === 1
    endsEmpty && next->BufferLine.width(0) === 2 ? cols - 1 : cols
  }
}

// Returns how many lines at the end of the group are left empty.
let unwrapGroup = (group, ~oldCols, ~newCols, ~empty) => {
  let to_ = ref(0)
  let toCol = ref(group->wrappedLength(0, oldCols))
  let from = ref(1)
  let fromCol = ref(0)
  while from.contents < group->Array.length {
    let fromLength = group->wrappedLength(from.contents, oldCols)
    let count = Math.Int.min(fromLength - fromCol.contents, newCols - toCol.contents)
    group
    ->at(to_.contents)
    ->BufferLine.copyCellsFrom(
      group->at(from.contents),
      ~sourceCol=fromCol.contents,
      ~col=toCol.contents,
      ~count,
    )
    toCol := toCol.contents + count
    if toCol.contents === newCols {
      to_ := to_.contents + 1
      toCol := 0
    }
    fromCol := fromCol.contents + count
    if fromCol.contents === fromLength {
      from := from.contents + 1
      fromCol := 0
    }

    // A wide character must not be cut at the end of the line above.
    if toCol.contents === 0 && to_.contents !== 0 {
      let above = group->at(to_.contents - 1)
      if above->BufferLine.width(newCols - 1) === 2 {
        group
        ->at(to_.contents)
        ->BufferLine.copyCellsFrom(above, ~sourceCol=newCols - 1, ~col=0, ~count=1)
        toCol := 1
        above->BufferLine.setCell(newCols - 1, empty)
      }
    }
  }
  group->at(to_.contents)->BufferLine.replaceCells(toCol.contents, newCols, empty)

  let last = ref(group->Array.length - 1)
  while (
    last.contents > 0 &&
      (last.contents > to_.contents || group->at(last.contents)->BufferLine.trimmedLength === 0)
  ) {
    last := last.contents - 1
  }
  group->Array.length - 1 - last.contents
}

// Moves cells up within every group and returns the lines that are left empty.
let unwrapLines = (lines: lines, ~oldCols, ~newCols, ~cursorRow, ~empty, ~reflowCursorLine) => {
  let toRemove = []
  let y = ref(0)
  while y.contents < lines.length - 1 {
    let group = [lines->CircularList.getOrThrow(y.contents)]
    let end = ref(y.contents + 1)
    while end.contents < lines.length && (lines->CircularList.getOrThrow(end.contents)).isWrapped {
      group->Array.push(lines->CircularList.getOrThrow(end.contents))
      end := end.contents + 1
    }
    let hasCursor = cursorRow >= y.contents && cursorRow < end.contents
    if group->Array.length > 1 && (reflowCursorLine || !hasCursor) {
      let count = group->unwrapGroup(~oldCols, ~newCols, ~empty)
      if count > 0 {
        toRemove->Array.push({start: end.contents - count, count})
      }
    }
    y := end.contents
  }
  toRemove
}

// Takes the emptied lines out in one pass and returns how many there were.
let removeLines = (lines: lines, ranges: array<range>) => {
  let kept = []
  let next = ref(0)
  let removed = ref(0)
  let index = ref(0)
  while index.contents < lines.length {
    switch ranges[next.contents] {
    | Some({start, count}) if start === index.contents =>
      lines.observer.onDelete(~index=start - removed.contents, ~amount=count)
      index := start + count
      removed := removed.contents + count
      next := next.contents + 1
    | _ =>
      kept->Array.push(lines->CircularList.getOrThrow(index.contents))
      index := index.contents + 1
    }
  }
  kept->Array.forEachWithIndex((line, i) => lines->CircularList.set(i, line))
  lines.length = kept->Array.length
  removed.contents
}

// The line lengths of a group at a smaller width. A line is one cell shorter if a wide character
// would be cut.
let narrowerLengths = (group, ~oldCols, ~newCols) => {
  let lengths = []
  let needed =
    group->Array.reduceWithIndex(0, (sum, _, i) => sum + group->wrappedLength(i, oldCols))
  let col = ref(0)
  let line = ref(0)
  let available = ref(0)
  while available.contents < needed {
    let length = if needed - available.contents < newCols {
      needed - available.contents
    } else {
      col := col.contents + newCols
      let oldLength = group->wrappedLength(line.contents, oldCols)
      if col.contents > oldLength {
        col := col.contents - oldLength
        line := line.contents + 1
      }
      if group->at(line.contents)->BufferLine.width(col.contents - 1) === 2 {
        col := col.contents - 1
        newCols - 1
      } else {
        newCols
      }
    }
    lengths->Array.push(length)
    available := available.contents + length
  }
  lengths
}

// Rewraps a group to a smaller width. Appends the lines it needs in addition to `group` and returns
// how many there are; -1 if a line of empty cells needs none at all.
let wrapGroup = (group, ~oldCols, ~newCols, ~empty) => {
  let oldCount = group->Array.length
  let fromCol = ref(group->at(oldCount - 1)->BufferLine.trimmedLength)
  let lengths = group->narrowerLengths(~oldCols, ~newCols)
  let linesToAdd = lengths->Array.length - oldCount
  for _ in 1 to linesToAdd {
    group->Array.push(BufferLine.make(newCols, empty, ~isWrapped=true))
  }

  // Backwards, because the cells move down within the same lines.
  let from = ref(oldCount - 1)
  let to_ = ref(lengths->Array.length - 1)
  let toCol = ref(lengths[to_.contents]->Option.getOr(0))
  while from.contents >= 0 && to_.contents >= 0 {
    let count = Math.Int.min(fromCol.contents, toCol.contents)
    fromCol := fromCol.contents - count
    toCol := toCol.contents - count
    group
    ->at(to_.contents)
    ->BufferLine.copyCellsFrom(
      group->at(from.contents),
      ~sourceCol=fromCol.contents,
      ~col=toCol.contents,
      ~count,
      ~reverse=true,
    )
    if toCol.contents === 0 {
      to_ := to_.contents - 1
      toCol := lengths[to_.contents]->Option.getOr(0)
    }
    if fromCol.contents === 0 {
      from := from.contents - 1
      fromCol := group->wrappedLength(Math.Int.max(from.contents, 0), oldCols)
    }
  }

  // A wide character that moved to the next line leaves an empty cell.
  lengths->Array.forEachWithIndex((length, i) =>
    if length < newCols {
      group->at(i)->BufferLine.setCell(length, empty)
    }
  )
  linesToAdd
}

// Puts the added lines into the list in one pass, dropping lines at the start that do not fit.
// `insertions` start with the last one.
let insertLines = (lines: lines, insertions, inserted) => {
  let originals = Array.fromInitializer(~length=lines.length, i => lines->CircularList.get(i))
  let originalCount = lines.length
  let maxLength = lines->CircularList.maxLength
  let events: array<range> = []
  let original = ref(originalCount - 1)
  let next = ref(0)
  let insertedSoFar = ref(0)
  lines.length = Math.Int.min(maxLength, originalCount + inserted)
  let index = ref(lines.length - 1)
  while index.contents >= 0 {
    switch insertions[next.contents] {
    | Some(insertion) if insertion.start > original.contents + insertedSoFar.contents =>
      let count = insertion.lines->Array.length
      for i in count - 1 downto 0 {
        lines->CircularList.setUnchecked(index.contents, insertion.lines->at(i))
        index := index.contents - 1
      }
      events->Array.push({start: original.contents + 1, count})
      insertedSoFar := insertedSoFar.contents + count
      next := next.contents + 1
    | _ =>
      switch originals[original.contents] {
      | Some(Some(line)) => lines->CircularList.set(index.contents, line)
      | _ => ()
      }
      index := index.contents - 1
      original := original.contents - 1
    }
  }
  events
  ->Array.toReversed
  ->Array.reduce(0, (emitted, {start, count}) => {
    lines.observer.onInsert(~index=start + emitted, ~amount=count)
    emitted + count
  })
  ->ignore
  let overflow = originalCount + inserted - maxLength
  if overflow > 0 {
    lines.observer.onTrim(overflow)
  }
}
