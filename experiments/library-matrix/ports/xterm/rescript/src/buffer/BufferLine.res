// One row of cells. Combined text and extended attributes live beside the packed words and are only
// meaningful where a cell's flags say so.
open Attributes

type t = {
  mutable data: Int32Array.t,
  mutable combined: Map.t<int, string>,
  mutable extended: Map.t<int, Extended.t>,
  mutable length: int,
  mutable isWrapped: bool,
}

// 32-bit words per cell: content, foreground, background.
let cellSize = 3
let fgWord = 1
let bgWord = 2

@new external copyMap: Map.t<'k, 'v> => Map.t<'k, 'v> = "Map"

let copyWords = (data, cols) => data->TypedArray.slice(~start=0, ~end=cols * cellSize)

let clone = line => {
  ...line,
  data: line.data->copyWords(line.length),
  combined: copyMap(line.combined),
  extended: copyMap(line.extended),
}

// Reads outside of the line are 0 and writes outside are dropped: a wide character cut off at the
// end of a line reports a trimmed length one past the line, and the cursor may stand past the last
// column.
let has = (line, index) => index >= 0 && index < line.length

let word = (line, index, word) =>
  if line->has(index) {
    line.data->Ints.get(index * cellSize + word)
  } else {
    0
  }

let write = (line, index, ~content, ~fg, ~bg) =>
  if line->has(index) {
    let cell = index * cellSize
    line.data->TypedArray.set(cell, content)
    line.data->TypedArray.set(cell + fgWord, fg)
    line.data->TypedArray.set(cell + bgWord, bg)
  }

let content = (line, index) => line->word(index, 0)
let fg = (line, index) => line->word(index, fgWord)
let bg = (line, index) => line->word(index, bgWord)
let width = (line, index) => line->content(index) >> Content.widthShift
let hasWidth = (line, index) => (line->content(index) &&& Content.widthMask) !== 0
let hasContent = (line, index) => (line->content(index) &&& Content.hasContent) !== 0
let isProtected = (line, index) => (line->bg(index) &&& Bg.protected) !== 0

let combinedText = (line, index) => line.combined->Map.get(index)->Option.getOr("")
let extendedAttrs = (line, index) => line.extended->Map.get(index)->Option.getOr(Extended.none)

// The text of a cell, empty for an empty cell.
let text = (line, index) => {
  let content = line->content(index)
  if (content &&& Content.isCombined) !== 0 {
    line->combinedText(index)
  } else {
    switch content &&& Content.codepointMask {
    | 0 => ""
    | codepoint => String.fromCodePoint(codepoint)
    }
  }
}

let loadCell = (line, index, cell: Cell.t) => {
  cell.content = line->content(index)
  cell.attributes.fg = line->fg(index)
  cell.attributes.bg = line->bg(index)
  if cell->Cell.isCombined {
    cell.combined = line->combinedText(index)
  }
  if cell.attributes->hasExtended {
    cell.attributes.extended = line->extendedAttrs(index)
  }
}

let setCell = (line, index, cell: Cell.t) => {
  let {content, attributes: {fg, bg, extended} as attributes, combined} = cell
  if cell->Cell.isCombined {
    line.combined->Map.set(index, combined)
  }
  if attributes->hasExtended {
    line.extended->Map.set(index, extended)
  }
  line->write(index, ~content, ~fg, ~bg)
}

let setCodepoint = (line, index, codepoint, ~width, attributes: Attributes.t) => {
  if attributes->hasExtended {
    line.extended->Map.set(index, attributes.extended)
  }
  let content = codepoint ||| width << Content.widthShift
  line->write(index, ~content, ~fg=attributes.fg, ~bg=attributes.bg)
}

let make = (cols, fill, ~isWrapped=false) => {
  let line = {
    data: Int32Array.fromLength(cols * cellSize),
    combined: Map.make(),
    extended: Map.make(),
    length: cols,
    isWrapped,
  }
  for i in 0 to cols - 1 {
    line->setCell(i, fill)
  }
  line
}

// Stacks a combining character onto a cell. A width of 0 keeps the cell's width.
let addCodepoint = (line, index, codepoint, ~width) => {
  let content = line->content(index)
  let base = content &&& Content.codepointMask
  let stacked = if (content &&& Content.isCombined) !== 0 {
    line.combined->Map.set(index, line->combinedText(index) ++ String.fromCodePoint(codepoint))
    content
  } else if base !== 0 {
    line.combined->Map.set(index, String.fromCodePointMany([base, codepoint]))
    content &&& ~~~Content.codepointMask ||| Content.isCombined
  } else {
    codepoint ||| 1 << Content.widthShift
  }
  let content = if width !== 0 {
    stacked &&& ~~~Content.widthMask ||| width << Content.widthShift
  } else {
    stacked
  }
  line->write(index, ~content, ~fg=line->fg(index), ~bg=line->bg(index))
}

// Replaces one half of a wide character by an empty cell.
let clearHalf = (line, index, fill: Cell.t) =>
  line->setCodepoint(index, 0, ~width=1, fill.attributes)

let fillRange = (line, start, end, fill) =>
  for i in start to end - 1 {
    line->setCell(i, fill)
  }

let insertCells = (line, at, count, fill: Cell.t) => {
  let at = at % line.length
  if at > 0 && line->width(at - 1) === 2 {
    line->clearHalf(at - 1, fill)
  }
  if count < line.length - at {
    let cell = Cell.empty(fill.attributes)
    for i in line.length - at - count - 1 downto 0 {
      line->loadCell(at + i, cell)
      line->setCell(at + count + i, cell)
    }
    line->fillRange(at, at + count, fill)
  } else {
    line->fillRange(at, line.length, fill)
  }
  if line->width(line.length - 1) === 2 {
    line->clearHalf(line.length - 1, fill)
  }
}

let deleteCells = (line, at, count, fill: Cell.t) => {
  let at = at % line.length
  if count < line.length - at {
    let cell = Cell.empty(fill.attributes)
    for i in 0 to line.length - at - count - 1 {
      line->loadCell(at + count + i, cell)
      line->setCell(at + i, cell)
    }
    line->fillRange(line.length - count, line.length, fill)
  } else {
    line->fillRange(at, line.length, fill)
  }
  if at > 0 && line->width(at - 1) === 2 {
    line->clearHalf(at - 1, fill)
  }
  if line->width(at) === 0 && !(line->hasContent(at)) {
    line->clearHalf(at, fill)
  }
}

let replaceCells = (line, start, end, fill, ~respectProtect=false) => {
  let isOpen = index => !respectProtect || !(line->isProtected(index))
  if start > 0 && line->width(start - 1) === 2 && isOpen(start - 1) {
    line->clearHalf(start - 1, fill)
  }
  if end < line.length && line->width(end - 1) === 2 && isOpen(end) {
    line->clearHalf(end, fill)
  }
  for i in start to Math.Int.min(end, line.length) - 1 {
    if isOpen(i) {
      line->setCell(i, fill)
    }
  }
}

let dropFrom = (map, cols) =>
  map->Map.forEachWithKey((_, index) =>
    if index >= cols {
      map->Map.delete(index)->ignore
    }
  )

// Shrinking keeps the array, so growing back is free of copies.
let resize = (line, cols, fill) => {
  let oldLength = line.length
  line.length = cols
  if cols > oldLength {
    if line.data->TypedArray.length < cols * cellSize {
      let grown = Int32Array.fromLength(cols * cellSize)
      grown->Ints.setAll(line.data)
      line.data = grown
    }
    line->fillRange(oldLength, cols, fill)
  } else if cols < oldLength {
    line.combined->dropFrom(cols)
    line.extended->dropFrom(cols)
  }
}

let fill = (line, fill, ~respectProtect=false) =>
  if respectProtect {
    for i in 0 to line.length - 1 {
      if !(line->isProtected(i)) {
        line->setCell(i, fill)
      }
    }
  } else {
    line.combined = Map.make()
    line.extended = Map.make()
    line->fillRange(0, line.length, fill)
  }

let copyFrom = (line, source) => {
  if line.length === source.length {
    line.data->Ints.setAll(
      source.data->TypedArray.subarray(~start=0, ~end=source.length * cellSize),
    )
  } else {
    line.data = source.data->copyWords(source.length)
  }
  line.length = source.length
  line.combined = copyMap(source.combined)
  line.extended = copyMap(source.extended)
  line.isWrapped = source.isWrapped
}

let trimmedLength = line => {
  let i = ref(line.length - 1)
  while i.contents >= 0 && !(line->hasContent(i.contents)) {
    i := i.contents - 1
  }
  i.contents < 0 ? 0 : i.contents + line->width(i.contents)
}

let copyCell = (line, source, from, to_) => {
  let bg = source->bg(from)
  line->write(to_, ~content=source->content(from), ~fg=source->fg(from), ~bg)
  if (bg &&& Bg.hasExtended) !== 0 {
    line.extended->Map.set(to_, source->extendedAttrs(from))
  }
}

// Copies cells of a line, which may be this one, and all of its combined text from `sourceCol` on.
let copyCellsFrom = (line, source, ~sourceCol, ~col, ~count, ~reverse=false) => {
  if reverse {
    for i in count - 1 downto 0 {
      line->copyCell(source, sourceCol + i, col + i)
    }
  } else {
    for i in 0 to count - 1 {
      line->copyCell(source, sourceCol + i, col + i)
    }
  }
  if source.combined->Map.size > 0 {
    // In ascending order: within one line, text may be overwritten before it is read.
    source.combined
    ->Map.keys
    ->Array.fromIterator
    ->Array.filter(index => index >= sourceCol)
    ->Array.toSorted(Int.compare)
    ->Array.forEach(index =>
      line.combined->Map.set(index - sourceCol + col, source->combinedText(index))
    )
  }
}

// The text of the line up to its last cell with content.
let trimmedText = line => {
  let end = Math.Int.min(line.length, line->trimmedLength)
  let trimmed = ref("")
  let col = ref(0)
  while col.contents < end {
    let cell = line->text(col.contents)
    trimmed := trimmed.contents ++ (cell === "" ? " " : cell)
    col := col.contents + Math.Int.max(line->width(col.contents), 1)
  }
  trimmed.contents
}
