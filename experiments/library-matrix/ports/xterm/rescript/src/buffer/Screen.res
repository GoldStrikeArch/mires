// One screen with its scrollback: the `Buffer` of the original.

type options = {scrollback: int, reflowCursorLine: bool}

// What DECSC saves.
type savedCursor = {
  mutable x: int,
  mutable y: int,
  fg: int,
  bg: int,
  charset: option<Charset.t>,
}

type t = {
  hasScrollback: bool,
  options: options,
  links: Links.t,
  mutable cols: int,
  mutable rows: int,
  mutable markers: Links.Markers.t,
  mutable lines: CircularList.t<BufferLine.t>,
  // First row of the viewport and first row of the screen, as indexes into `lines`.
  mutable ydisp: int,
  mutable ybase: int,
  // Cursor, relative to the screen. `x` is one past the last column before a wrap.
  mutable x: int,
  mutable y: int,
  mutable scrollTop: int,
  mutable scrollBottom: int,
  tabs: Set.t<int>,
  mutable saved: savedCursor,
}

let tabStopWidth = 8

let maxLines = (~hasScrollback, options, rows) => hasScrollback ? rows + options.scrollback : rows

let addTabStops = (screen, from) => {
  let col = ref(from)
  while col.contents < screen.cols {
    screen.tabs->Set.add(col.contents)
    col := col.contents + tabStopWidth
  }
}

let make = (~hasScrollback, options, links, ~cols, ~rows) => {
  let markers = Links.Markers.make(links)
  let screen = {
    hasScrollback,
    options,
    links,
    cols,
    rows,
    markers,
    lines: CircularList.make(
      maxLines(~hasScrollback, options, rows),
      markers->Links.Markers.observer,
    ),
    ydisp: 0,
    ybase: 0,
    x: 0,
    y: 0,
    scrollTop: 0,
    scrollBottom: rows - 1,
    tabs: Set.make(),
    saved: {x: 0, y: 0, fg: 0, bg: 0, charset: None},
  }
  screen->addTabStops(0)
  screen
}

// Leaves what DECSC saved.
let clear = screen => {
  let {hasScrollback, options, links, rows} = screen
  screen.ydisp = 0
  screen.ybase = 0
  screen.x = 0
  screen.y = 0
  screen.markers = Links.Markers.make(links)
  screen.lines = CircularList.make(
    maxLines(~hasScrollback, options, rows),
    screen.markers->Links.Markers.observer,
  )
  screen.scrollTop = 0
  screen.scrollBottom = rows - 1
  screen.tabs->Set.clear
  screen->addTabStops(0)
}

// Index in `lines` of the cursor's row.
let row = screen => screen.ybase + screen.y

let cursorLine = screen => screen.lines->CircularList.getOrThrow(screen->row)

let blankLine = (screen, attributes, ~isWrapped=false) =>
  BufferLine.make(screen.cols, Cell.empty(attributes), ~isWrapped)

let fillViewportRows = (screen, attributes) =>
  if screen.lines.length === 0 {
    for _ in 1 to screen.rows {
      screen.lines->CircularList.push(screen->blankLine(attributes))
    }
  }

let resizeLines = (screen, cols, empty) =>
  for i in 0 to screen.lines.length - 1 {
    screen.lines->CircularList.getOrThrow(i)->BufferLine.resize(cols, empty)
  }

// Adds or removes rows and returns how far the cursor moves down for it.
let resizeRows = (screen, ~newCols, ~newRows, ~empty) => {
  let {lines} = screen
  let addToY = ref(0)
  for _ in screen.rows + 1 to newRows {
    if lines.length < newRows + screen.ybase {
      if screen.ybase > 0 && lines.length <= screen->row + addToY.contents + 1 {
        // There is scrollback and nothing below the cursor: scroll up.
        screen.ybase = screen.ybase - 1
        addToY := addToY.contents + 1
        if screen.ydisp > 0 {
          screen.ydisp = screen.ydisp - 1
        }
      } else {
        lines->CircularList.push(BufferLine.make(newCols, empty))
      }
    }
  }
  for _ in newRows + 1 to screen.rows {
    if lines.length > newRows + screen.ybase {
      if lines.length > screen->row + 1 {
        // A line below the cursor.
        lines->CircularList.pop
      } else {
        screen.ybase = screen.ybase + 1
        screen.ydisp = screen.ydisp + 1
      }
    }
  }
  addToY.contents
}

let reflowLarger = (screen, ~newCols, ~newRows, ~empty) => {
  let {lines, options: {reflowCursorLine}} = screen
  let toRemove =
    lines->Reflow.unwrapLines(
      ~oldCols=screen.cols,
      ~newCols,
      ~cursorRow=screen->row,
      ~empty,
      ~reflowCursorLine,
    )
  if toRemove->Array.length > 0 {
    let removed = lines->Reflow.removeLines(toRemove)
    for _ in 1 to removed {
      if screen.ybase === 0 {
        if screen.y > 0 {
          screen.y = screen.y - 1
        }
        if lines.length < newRows {
          lines->CircularList.push(BufferLine.make(newCols, empty))
        }
      } else {
        if screen.ydisp === screen.ybase {
          screen.ydisp = screen.ydisp - 1
        }
        screen.ybase = screen.ybase - 1
      }
    }
    screen.saved.y = Math.Int.max(screen.saved.y - removed, 0)
  }
}

// Makes room on the screen for one of the `inserted` lines.
let moveViewportDown = (screen, ~newRows, ~inserted) => {
  let {lines} = screen
  if screen.ybase > 0 {
    let filled = Math.Int.min(lines->CircularList.maxLength, lines.length + inserted)
    if screen.ybase < filled - newRows {
      if screen.ybase === screen.ydisp {
        screen.ydisp = screen.ydisp + 1
      }
      screen.ybase = screen.ybase + 1
    }
  } else if screen.y < newRows - 1 {
    screen.y = screen.y + 1
    lines->CircularList.pop
  } else {
    screen.ybase = screen.ybase + 1
    screen.ydisp = screen.ydisp + 1
  }
}

let reflowSmaller = (screen, ~newCols, ~newRows, ~empty) => {
  let {lines, saved, options: {reflowCursorLine}} = screen
  let insertions = []
  let inserted = ref(0)
  // Backwards, because lines at the start may be trimmed.
  let end = ref(lines.length)
  while end.contents > 0 {
    let start = ref(end.contents - 1)
    let needsWrap = switch lines->CircularList.get(start.contents) {
    | Some(line) => line.isWrapped || line->BufferLine.trimmedLength > newCols
    | None => false
    }
    if needsWrap {
      while start.contents > 0 && (lines->CircularList.getOrThrow(start.contents)).isWrapped {
        start := start.contents - 1
      }
      let oldCount = end.contents - start.contents
      let hasCursor = screen->row >= start.contents && screen->row < end.contents
      if reflowCursorLine || !hasCursor {
        let group = Array.fromInitializer(~length=oldCount, i =>
          lines->CircularList.getOrThrow(start.contents + i)
        )
        let linesToAdd = group->Reflow.wrapGroup(~oldCols=screen.cols, ~newCols, ~empty)
        let filled = screen.ybase === 0 && screen.y !== lines.length - 1 ? screen.y : lines.length
        let trimmed = Math.Int.max(0, filled - lines->CircularList.maxLength + linesToAdd)
        if linesToAdd > 0 {
          insertions->Array.push({
            Reflow.start: end.contents + inserted.contents,
            lines: group->Array.slice(~start=oldCount),
          })
          inserted := inserted.contents + linesToAdd
        }
        for _ in 1 to linesToAdd - trimmed {
          screen->moveViewportDown(~newRows, ~inserted=inserted.contents)
        }
        saved.y = Math.Int.min(saved.y + linesToAdd, screen.ybase + newRows - 1)
      }
    }
    end := start.contents
  }
  if insertions->Array.length > 0 {
    lines->Reflow.insertLines(insertions, inserted.contents)
  }
}

let resize = (screen, newCols, newRows) => {
  let {lines, saved, hasScrollback, options} = screen
  let empty = Cell.empty(Attributes.make())
  let newMaxLength = maxLines(~hasScrollback, options, newRows)
  if newMaxLength > lines->CircularList.maxLength {
    lines->CircularList.setMaxLength(newMaxLength)
  }

  if lines.length > 0 {
    if screen.cols < newCols {
      screen->resizeLines(newCols, empty)
    }
    let addToY = screen->resizeRows(~newCols, ~newRows, ~empty)
    if newMaxLength < lines->CircularList.maxLength {
      let excess = lines.length - newMaxLength
      if excess > 0 {
        lines->CircularList.trimStart(excess)
        screen.ybase = Math.Int.max(screen.ybase - excess, 0)
        screen.ydisp = Math.Int.max(screen.ydisp - excess, 0)
        saved.y = Math.Int.max(saved.y - excess, 0)
      }
      lines->CircularList.setMaxLength(newMaxLength)
    }
    screen.x = Math.Int.min(screen.x, newCols - 1)
    screen.y = Math.Int.min(screen.y, newRows - 1) + addToY
    saved.x = Math.Int.min(saved.x, newCols - 1)
    screen.scrollTop = 0
  }
  screen.scrollBottom = newRows - 1

  if hasScrollback {
    if newCols > screen.cols {
      screen->reflowLarger(~newCols, ~newRows, ~empty)
    } else if newCols < screen.cols {
      screen->reflowSmaller(~newCols, ~newRows, ~empty)
      screen->resizeLines(newCols, empty)
    }
  }
  screen.cols = newCols
  screen.rows = newRows
}

let clampCol = (screen, col) => col >= screen.cols ? screen.cols - 1 : Math.Int.max(col, 0)

let previousStop = (screen, from) => {
  let col = ref(from - 1)
  while !(screen.tabs->Set.has(col.contents)) && col.contents > 0 {
    col := col.contents - 1
  }
  screen->clampCol(col.contents)
}

let nextStop = (screen, from) => {
  let col = ref(from + 1)
  while !(screen.tabs->Set.has(col.contents)) && col.contents < screen.cols {
    col := col.contents + 1
  }
  screen->clampCol(col.contents)
}

// Continues the tab stops after a resize from the last one before `col`.
let extendTabStops = (screen, col) =>
  screen->addTabStops(screen.tabs->Set.has(col) ? col : screen->previousStop(col))
