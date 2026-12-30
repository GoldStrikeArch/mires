// The state that sequences act on, and what the groups of handlers share.

type t = {
  links: Links.t,
  screens: Screens.t,
  charsets: Charset.Slots.t,
  dirtyRows: DirtyRows.t,
  parser: Parser.t,
  onReply: string => unit,
  mutable attributes: Attributes.t,
  mutable modes: Modes.t,
  mutable mouseProtocol: Modes.mouseProtocol,
  mutable mouseEncoding: Modes.mouseEncoding,
  // These survive a reset.
  mutable cursorHidden: bool,
  mutable convertEol: bool,
  mutable cursorBlink: bool,
  mutable windowTitle: string,
  mutable iconName: string,
}

let make = (options, ~cols, ~rows, ~onReply) => {
  let links = Links.make()
  {
    links,
    screens: Screens.make(options, links, ~cols, ~rows),
    charsets: Charset.Slots.make(),
    dirtyRows: DirtyRows.make(),
    parser: Parser.make(),
    onReply,
    attributes: Attributes.make(),
    modes: Modes.make(),
    mouseProtocol: NoMouse,
    mouseEncoding: DefaultEncoding,
    cursorHidden: false,
    convertEol: false,
    cursorBlink: false,
    windowTitle: "",
    iconName: "",
  }
}

let screen = state => state.screens->Screens.current

// Erased cells keep the background colour and nothing else.
let eraseAttributes = state => Attributes.make(~bg=state.attributes.bg &&& Attributes.Color.mask)

let eraseCell = state => Cell.empty(state->eraseAttributes)

let markCursorRow = state => state.dirtyRows->DirtyRows.mark((state->screen).y)

let markScrollRegion = state => {
  let {scrollTop, scrollBottom} = state->screen
  state.dirtyRows->DirtyRows.markRange(scrollTop, scrollBottom)
}

// RIS.
let fullReset = state => {
  state.parser->Parser.reset
  state.attributes = Attributes.make()
  state.screens->Screens.reset
  state->markScrollRegion
  state.charsets->Charset.Slots.reset
  state.modes = Modes.make()
  state.mouseProtocol = NoMouse
  state.mouseEncoding = DefaultEncoding
}

let scroll = (state, ~isWrapped=false) => {
  state.screens->Screens.scroll(state->eraseAttributes, ~isWrapped)
  state->markScrollRegion
}

let clamp = (value, min, max) => Math.Int.min(Math.Int.max(value, min), max)

// Moves the cursor into the screen, or into the scroll region in origin mode.
let restrictCursor = (state, ~maxCol=state.screens.cols - 1) => {
  let screen = state->screen
  screen.x = clamp(screen.x, 0, maxCol)
  screen.y = if state.modes.origin {
    clamp(screen.y, screen.scrollTop, screen.scrollBottom)
  } else {
    clamp(screen.y, 0, state.screens.rows - 1)
  }
  state->markCursorRow
}

// A position on the screen, which is not negative, moved by a parameter of any size.
let offset = (position, by) =>
  by > Int.Constants.maxValue - position ? Int.Constants.maxValue : position + by

let setCursor = (state, x, y) => {
  let screen = state->screen
  state->markCursorRow
  screen.x = x
  screen.y = state.modes.origin ? offset(screen.scrollTop, y) : y
  state->restrictCursor
  state->markCursorRow
}

let moveCursor = (state, x, y) => {
  let screen = state->screen
  state->restrictCursor
  state->setCursor(offset(screen.x, x), offset(screen.y, y))
}
