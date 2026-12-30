open State

// Continues in column `col` of the next row.
let wrapCursor = (state, col) => {
  let screen = state->screen
  screen.x = col
  screen.y = screen.y + 1
  if screen.y === screen.scrollBottom + 1 {
    screen.y = screen.y - 1
    state->scroll(~isWrapped=true)
  } else {
    screen.y = Math.Int.min(screen.y, state.screens.rows - 1)
    (screen->Screen.cursorLine).isWrapped = true
  }
}

// Prints a run of characters into the grid.
let print = (state, data, start, end) => {
  let screen = state->screen
  let {attributes, modes, parser, charsets: {charset}, screens: {cols}} = state
  let line = ref(screen->Screen.cursorLine)
  state->markCursorRow

  let put = (codepoint, width) => {
    line.contents->BufferLine.setCodepoint(screen.x, codepoint, ~width, attributes)
    screen.x = screen.x + 1
  }

  // Printing over the second half of a wide character clears the first.
  if screen.x > 0 && end > start && line.contents->BufferLine.width(screen.x - 1) === 2 {
    line.contents->BufferLine.setCodepoint(screen.x - 1, 0, ~width=1, attributes)
  }

  let preceding = ref(parser.preceding)
  for i in start to end - 1 {
    let code = data->Ints.get(i)
    let code = switch charset {
    | Some(charset) if code < 127 => charset->Charset.translate(code)
    | _ => code
    }
    let properties = CharProperties.make(code, ~preceding=preceding.contents)
    let width = properties->CharProperties.width
    let shouldJoin = properties->CharProperties.shouldJoin
    let oldWidth = shouldJoin ? preceding.contents->CharProperties.width : 0
    preceding := properties

    let {urlId} = attributes.extended
    if urlId !== 0 {
      state.links->Links.addLine(screen.markers, urlId, screen->Screen.row)
    }

    let overflows = screen.x + width - oldWidth > cols
    if overflows {
      if modes.wraparound {
        // The last cells move along when the character that is being extended no longer fits.
        let oldLine = line.contents
        let oldCol = screen.x - oldWidth
        state->wrapCursor(oldWidth)
        line := screen->Screen.cursorLine
        if oldWidth > 0 {
          line.contents->BufferLine.copyCellsFrom(
            oldLine,
            ~sourceCol=oldCol,
            ~col=0,
            ~count=oldWidth,
          )
        }
        for col in oldCol to cols - 1 {
          oldLine->BufferLine.setCodepoint(col, 0, ~width=1, attributes)
        }
      } else {
        screen.x = cols - 1
      }
    }

    if overflows && !modes.wraparound && width === 2 {
      // A wide character is dropped where it can neither fit nor wrap.
      ()
    } else if shouldJoin && screen.x > 0 {
      let offset = line.contents->BufferLine.width(screen.x - 1) > 0 ? 1 : 2
      line.contents->BufferLine.addCodepoint(screen.x - offset, code, ~width)
      for _ in oldWidth + 1 to width {
        put(0, 0)
      }
    } else {
      if modes.insert {
        line.contents->BufferLine.insertCells(screen.x, width - oldWidth, Cell.empty(attributes))
        if line.contents->BufferLine.width(cols - 1) === 2 {
          line.contents->BufferLine.setCodepoint(cols - 1, 0, ~width=1, attributes)
        }
      }
      put(code, width)
      for _ in 2 to width {
        put(0, 0)
      }
    }
  }
  parser.preceding = preceding.contents

  // What is left of a wide character whose first half was overwritten.
  if (
    screen.x < cols &&
    end > start &&
    line.contents->BufferLine.width(screen.x) === 0 &&
    !(line.contents->BufferLine.hasContent(screen.x))
  ) {
    line.contents->BufferLine.setCodepoint(screen.x, 0, ~width=1, attributes)
  }
  state->markCursorRow
}

// REP.
let repeatPrecedingCharacter = (state, params) => {
  let {preceding} = state.parser
  if preceding !== CharProperties.none {
    let screen = state->screen
    let codepoints =
      screen
      ->Screen.cursorLine
      ->BufferLine.text(screen.x - preceding->CharProperties.width)
      ->Array.fromString
      ->Array.map(char => char->String.codePointAt(0)->Option.getOr(0))
    let length = codepoints->Array.length
    let data = Int32Array.fromLength(length * params->Params.count)
    for i in 0 to data->TypedArray.length - 1 {
      data->TypedArray.set(i, codepoints[i % length]->Option.getOr(0))
    }
    state->print(data, 0, data->TypedArray.length)
  }
}
