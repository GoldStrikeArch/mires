// The size of the terminal, its two screens, and scrolling: `BufferService` and `BufferSet` of the
// original.

type active = Normal | Alternate

type t = {
  options: Screen.options,
  links: Links.t,
  mutable cols: int,
  mutable rows: int,
  // With scrollback.
  mutable normal: Screen.t,
  // Without scrollback.
  mutable alternate: Screen.t,
  mutable active: active,
  // Copied for every scrolled line while the erase colour stays the same.
  mutable blankLine: option<BufferLine.t>,
}

let makeNormal = (options, links, ~cols, ~rows) => {
  let screen = Screen.make(~hasScrollback=true, options, links, ~cols, ~rows)
  screen->Screen.fillViewportRows(Attributes.make())
  screen
}

let makeAlternate = Screen.make(~hasScrollback=false, ...)

let make = (options, links, ~cols, ~rows) => {
  options,
  links,
  cols,
  rows,
  normal: makeNormal(options, links, ~cols, ~rows),
  alternate: makeAlternate(options, links, ~cols, ~rows),
  active: Normal,
  blankLine: None,
}

let reset = screens => {
  let {options, links, cols, rows} = screens
  screens.normal = makeNormal(options, links, ~cols, ~rows)
  screens.alternate = makeAlternate(options, links, ~cols, ~rows)
  screens.active = Normal
}

let current = screens =>
  switch screens.active {
  | Normal => screens.normal
  | Alternate => screens.alternate
  }

// Returns whether the screen changed.
let activateNormal = screens =>
  switch screens.active {
  | Normal => false
  | Alternate =>
    let {normal, alternate} = screens
    normal.x = alternate.x
    normal.y = alternate.y
    alternate.markers->Links.Markers.clear
    alternate->Screen.clear
    screens.active = Normal
    true
  }

let activateAlternate = (screens, fill) =>
  switch screens.active {
  | Alternate => false
  | Normal =>
    let {normal, alternate} = screens
    alternate->Screen.fillViewportRows(fill)
    alternate.x = normal.x
    alternate.y = normal.y
    screens.active = Alternate
    true
  }

let resize = (screens, cols, rows) => {
  let {normal, alternate} = screens
  screens.cols = cols
  screens.rows = rows
  normal->Screen.resize(cols, rows)
  alternate->Screen.resize(cols, rows)
  normal->Screen.extendTabStops(cols)
  alternate->Screen.extendTabStops(cols)
}

// Scrolls the scroll region up by one line. The top line goes to the scrollback if the region starts
// at the top of the screen.
let scroll = (screens, erase: Attributes.t, ~isWrapped) => {
  let screen = screens->current
  let {lines, ybase, scrollTop, scrollBottom} = screen
  let blank = switch screens.blankLine {
  | Some(line)
    if line.length === screens.cols &&
    line->BufferLine.fg(0) === erase.fg &&
    line->BufferLine.bg(0) === erase.bg => line
  | _ =>
    let line = screen->Screen.blankLine(erase)
    screens.blankLine = Some(line)
    line
  }
  blank.isWrapped = isWrapped

  let bottom = ybase + scrollBottom
  if scrollTop === 0 {
    let willTrim = lines->CircularList.isFull
    if bottom !== lines.length - 1 {
      lines->CircularList.insert(bottom + 1, blank->BufferLine.clone)
    } else if willTrim {
      lines->CircularList.recycle->BufferLine.copyFrom(blank)
    } else {
      lines->CircularList.push(blank->BufferLine.clone)
    }
    if !willTrim {
      screen.ybase = ybase + 1
    }
  } else {
    lines->CircularList.shiftDown(ybase + scrollTop + 1, scrollBottom - scrollTop)
    lines->CircularList.set(bottom, blank->BufferLine.clone)
  }
  screen.ydisp = screen.ybase
}
