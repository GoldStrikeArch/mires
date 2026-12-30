// Cursor movement, tab stops, line feeds and what DECSC keeps.
open State

let lineFeed = state => {
  let screen = state->screen
  let {cols, rows} = state.screens
  state->markCursorRow
  if state.convertEol {
    screen.x = 0
  }
  screen.y = screen.y + 1
  if screen.y === screen.scrollBottom + 1 {
    screen.y = screen.y - 1
    state->scroll
  } else if screen.y >= rows {
    screen.y = rows - 1
  } else {
    (screen->Screen.cursorLine).isWrapped = false
  }
  if screen.x >= cols {
    screen.x = screen.x - 1
  }
  state->markCursorRow
}

let carriageReturn = state => (state->screen).x = 0

let backspace = state => {
  let screen = state->screen
  let {cols} = state.screens
  if !state.modes.reverseWraparound {
    state->restrictCursor
    if screen.x > 0 {
      screen.x = screen.x - 1
    }
  } else {
    state->restrictCursor(~maxCol=cols)
    if screen.x > 0 {
      screen.x = screen.x - 1
    } else if (
      screen.y > screen.scrollTop &&
      screen.y <= screen.scrollBottom &&
      (screen->Screen.cursorLine).isWrapped
    ) {
      (screen->Screen.cursorLine).isWrapped = false
      screen.y = screen.y - 1
      screen.x = cols - 1
      // A wide character that did not fit leaves an empty last cell.
      let line = screen->Screen.cursorLine
      if line->BufferLine.hasWidth(screen.x) && !(line->BufferLine.hasContent(screen.x)) {
        screen.x = screen.x - 1
      }
    }
    state->restrictCursor
  }
}

let tab = state => {
  let screen = state->screen
  if screen.x < state.screens.cols {
    screen.x = screen->Screen.nextStop(screen.x)
  }
}

let index = state => {
  let screen = state->screen
  let {rows} = state.screens
  state->restrictCursor
  screen.y = screen.y + 1
  if screen.y === screen.scrollBottom + 1 {
    screen.y = screen.y - 1
    state->scroll
  } else if screen.y >= rows {
    screen.y = rows - 1
  }
  state->restrictCursor
}

let nextLine = state => {
  state->carriageReturn
  state->index
}

let reverseIndex = state => {
  let screen = state->screen
  state->restrictCursor
  if screen.y === screen.scrollTop {
    let row = screen->Screen.row
    screen.lines->CircularList.shiftUp(row, screen.scrollBottom - screen.scrollTop)
    screen.lines->CircularList.set(row, screen->Screen.blankLine(state->eraseAttributes))
    state->markScrollRegion
  } else {
    screen.y = screen.y - 1
    state->restrictCursor
  }
}

let tabSet = state => {
  let {tabs, x} = state->screen
  tabs->Set.add(x)
}

let tabClear = (state, params) => {
  let {tabs, x} = state->screen
  switch params->Params.get(0) {
  | 0 => tabs->Set.delete(x)->ignore
  | 3 => tabs->Set.clear
  | _ => ()
  }
}

let moveToTab = (state, params, stop) => {
  let screen = state->screen
  if screen.x < state.screens.cols {
    for _ in 1 to params->Params.count {
      screen.x = screen->stop(screen.x)
    }
  }
}

let cursorForwardTab = (state, params) => state->moveToTab(params, Screen.nextStop)

let cursorBackwardTab = (state, params) => state->moveToTab(params, Screen.previousStop)

let cursorUp = (state, params) => {
  let {y, scrollTop} = state->screen
  let count = params->Params.count
  state->moveCursor(0, -(y >= scrollTop ? Math.Int.min(count, y - scrollTop) : count))
}

let cursorDown = (state, params) => {
  let {y, scrollBottom} = state->screen
  let count = params->Params.count
  state->moveCursor(0, y <= scrollBottom ? Math.Int.min(count, scrollBottom - y) : count)
}

let cursorForward = (state, params) => state->moveCursor(params->Params.count, 0)

let cursorBackward = (state, params) => state->moveCursor(-(params->Params.count), 0)

let cursorNextLine = (state, params) => {
  state->cursorDown(params)
  state->carriageReturn
}

let cursorPrecedingLine = (state, params) => {
  state->cursorUp(params)
  state->carriageReturn
}

let cursorCharAbsolute = (state, params) =>
  state->setCursor(params->Params.count - 1, (state->screen).y)

let cursorPosition = (state, params) => {
  let x = params.Params.length >= 2 ? Math.Int.max(params->Params.get(1), 1) - 1 : 0
  state->setCursor(x, params->Params.count - 1)
}

let linePositionAbsolute = (state, params) =>
  state->setCursor((state->screen).x, params->Params.count - 1)

let verticalPositionRelative = (state, params) => state->moveCursor(0, params->Params.count)

let setScrollRegion = (state, params) => {
  let screen = state->screen
  let {rows} = state.screens
  let top = params->Params.count
  let bottom = switch params.length < 2 ? 0 : params->Params.get(1) {
  | 0 => rows
  | bottom => Math.Int.min(bottom, rows)
  }
  if bottom > top {
    screen.scrollTop = top - 1
    screen.scrollBottom = bottom - 1
    state->setCursor(0, 0)
  }
}

let saveCursor = state => {
  let screen = state->screen
  let {attributes: {fg, bg}, charsets: {charset}} = state
  screen.saved = {x: screen.x, y: screen->Screen.row, fg, bg, charset}
}

// Extended attributes are not saved.
let restoreCursor = state => {
  let {saved, ybase} as screen = state->screen
  screen.x = saved.x
  screen.y = Math.Int.max(saved.y - ybase, 0)
  state.attributes.fg = saved.fg
  state.attributes.bg = saved.bg
  state.charsets.charset = saved.charset
  state->restrictCursor
}
