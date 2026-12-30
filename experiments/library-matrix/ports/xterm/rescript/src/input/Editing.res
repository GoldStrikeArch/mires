// Erasing, inserting, deleting and scrolling of cells and lines.
open State

let eraseCells = (state, y, start, end, ~clearWrap, ~respectProtect) => {
  let {lines, ybase} = state->screen
  switch lines->CircularList.get(ybase + y) {
  | Some(line) =>
    line->BufferLine.replaceCells(start, end, state->eraseCell, ~respectProtect)
    if clearWrap {
      line.isWrapped = false
    }
  | None => ()
  }
}

let resetLine = (state, y, ~respectProtect) => {
  let {lines, ybase, markers} = state->screen
  switch lines->CircularList.get(ybase + y) {
  | Some(line) =>
    line->BufferLine.fill(state->eraseCell, ~respectProtect)
    markers->Links.Markers.clearLine(ybase + y)
    line.isWrapped = false
  | None => ()
  }
}

let eraseInDisplay = (state, params, ~respectProtect) => {
  let {dirtyRows, screens: {cols, rows}} = state
  state->restrictCursor(~maxCol=cols)
  let {x, y, lines} as screen = state->screen
  switch params->Params.get(0) {
  | 0 =>
    dirtyRows->DirtyRows.mark(y)
    state->eraseCells(y, x, cols, ~clearWrap=x === 0, ~respectProtect)
    for row in y + 1 to rows - 1 {
      state->resetLine(row, ~respectProtect)
    }
    dirtyRows->DirtyRows.mark(rows)
  | 1 =>
    dirtyRows->DirtyRows.mark(y)
    state->eraseCells(y, 0, x + 1, ~clearWrap=true, ~respectProtect)
    if x + 1 >= cols {
      // The original leaves out the scrollback here and changes line y + 1 of it.
      (lines->CircularList.getOrThrow(y + 1)).isWrapped = false
    }
    for row in y - 1 downto 0 {
      state->resetLine(row, ~respectProtect)
    }
    dirtyRows->DirtyRows.mark(0)
  | 2 =>
    dirtyRows->DirtyRows.mark(rows - 1)
    for row in rows - 1 downto 0 {
      state->resetLine(row, ~respectProtect)
    }
    dirtyRows->DirtyRows.mark(0)
  | 3 =>
    let scrollback = lines.length - rows
    if scrollback > 0 {
      lines->CircularList.trimStart(scrollback)
      screen.ybase = Math.Int.max(screen.ybase - scrollback, 0)
      screen.ydisp = Math.Int.max(screen.ydisp - scrollback, 0)
    }
  | _ => ()
  }
}

let eraseInLine = (state, params, ~respectProtect) => {
  let {cols} = state.screens
  state->restrictCursor(~maxCol=cols)
  let {x, y} = state->screen
  switch params->Params.get(0) {
  | 0 => state->eraseCells(y, x, cols, ~clearWrap=x === 0, ~respectProtect)
  | 1 => state->eraseCells(y, 0, x + 1, ~clearWrap=false, ~respectProtect)
  | 2 => state->eraseCells(y, 0, cols, ~clearWrap=true, ~respectProtect)
  | _ => ()
  }
  state->markCursorRow
}

// Changes the cursor's line, starting at the cursor.
let editLine = (state, edit) => {
  state->restrictCursor
  let {lines, x} as screen = state->screen
  lines
  ->CircularList.get(screen->Screen.row)
  ->Option.forEach(line => {
    edit(line, x)
    state->markCursorRow
  })
}

let insertChars = (state, params) =>
  state->editLine((line, x) =>
    line->BufferLine.insertCells(x, params->Params.count, state->eraseCell)
  )

let deleteChars = (state, params) =>
  state->editLine((line, x) =>
    line->BufferLine.deleteCells(x, params->Params.count, state->eraseCell)
  )

let eraseChars = (state, params) =>
  state->editLine((line, x) =>
    line->BufferLine.replaceCells(x, offset(x, params->Params.count), state->eraseCell)
  )

let isInScrollRegion = state => {
  let {y, scrollTop, scrollBottom} = state->screen
  y >= scrollTop && y <= scrollBottom
}

// Repeatedly takes one line out and puts a blank one in elsewhere.
let rotateLines = (state, params, ~from, ~to_, attributes) => {
  let {lines} as screen = state->screen
  for _ in 1 to params->Params.count {
    lines->CircularList.remove(screen.ybase + from)
    lines->CircularList.insert(screen.ybase + to_, screen->Screen.blankLine(attributes))
  }
}

let insertLines = (state, params) => {
  state->restrictCursor
  if state->isInScrollRegion {
    let {y, scrollBottom} = state->screen
    state->rotateLines(params, ~from=scrollBottom, ~to_=y, state->eraseAttributes)
    state.dirtyRows->DirtyRows.markRange(y, scrollBottom)
    (state->screen).x = 0
  }
}

let deleteLines = (state, params) => {
  state->restrictCursor
  if state->isInScrollRegion {
    let {y, scrollBottom} = state->screen
    state->rotateLines(params, ~from=y, ~to_=scrollBottom, state->eraseAttributes)
    state.dirtyRows->DirtyRows.markRange(y, scrollBottom)
    (state->screen).x = 0
  }
}

let scrollUp = (state, params) => {
  let {scrollTop, scrollBottom} = state->screen
  state->rotateLines(params, ~from=scrollTop, ~to_=scrollBottom, state->eraseAttributes)
  state->markScrollRegion
}

let scrollDown = (state, params) => {
  let {scrollTop, scrollBottom} = state->screen
  state->rotateLines(params, ~from=scrollBottom, ~to_=scrollTop, Attributes.make())
  state->markScrollRegion
}

// Changes every line of the scroll region if the cursor is inside of it.
let editRegion = (state, edit) =>
  if state->isInScrollRegion {
    let {lines, ybase, scrollTop, scrollBottom} = state->screen
    for y in scrollTop to scrollBottom {
      let line = lines->CircularList.getOrThrow(ybase + y)
      edit(line)
      line.isWrapped = false
    }
    state->markScrollRegion
  }

let scrollLeft = (state, params) =>
  state->editRegion(BufferLine.deleteCells(_, 0, params->Params.count, state->eraseCell))

let scrollRight = (state, params) =>
  state->editRegion(BufferLine.insertCells(_, 0, params->Params.count, state->eraseCell))

let insertColumns = (state, params) => {
  let {x} = state->screen
  state->editRegion(BufferLine.insertCells(_, x, params->Params.count, state->eraseCell))
}

let deleteColumns = (state, params) => {
  let {x} = state->screen
  state->editRegion(BufferLine.deleteCells(_, x, params->Params.count, state->eraseCell))
}

// DECSCA.
let selectProtected = ({attributes}, params) =>
  switch params->Params.get(0) {
  | 1 => attributes.bg = attributes.bg ||| Attributes.Bg.protected
  | 0 | 2 => attributes.bg = attributes.bg &&& ~~~Attributes.Bg.protected
  | _ => ()
  }

// DECALN: fills the screen with E.
let screenAlignmentPattern = state => {
  let {attributes: {fg, bg}, screens: {rows}} = state
  let cell = Cell.make(0x45, Attributes.make(~fg, ~bg))
  state->setCursor(0, 0)
  let {lines} as screen = state->screen
  let row = screen->Screen.row
  for y in 0 to rows - 1 {
    lines
    ->CircularList.get(row + y)
    ->Option.forEach(line => {
      line->BufferLine.fill(cell)
      line.isWrapped = false
    })
  }
  state.dirtyRows->DirtyRows.markRange(0, rows - 1)
  state->setCursor(0, 0)
}
