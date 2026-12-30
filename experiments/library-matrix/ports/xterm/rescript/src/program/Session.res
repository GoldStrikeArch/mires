// The terminal under test and the running record of what it did.

type t = {
  terminal: Terminal.t,
  record: Record.t,
  cell: Cell.t,
  mutable writes: int,
  mutable bytes: int,
  mutable resizes: int,
}

let make = (options, ~cols, ~rows, ~detail) => {
  let record = Record.make(~detail)
  {
    terminal: Terminal.make(options, ~cols, ~rows, ~onReply=reply =>
      record->Record.addReply(reply)
    ),
    record,
    cell: Cell.empty(Attributes.make()),
    writes: 0,
    bytes: 0,
    resizes: 0,
  }
}

let recordWrite = ({terminal: {state}, record} as session, length) => {
  session.writes = session.writes + 1
  session.bytes = session.bytes + length
  let {x, y, ybase, ydisp, lines} = state->State.screen
  record->Record.add(x)
  record->Record.add(y)
  record->Record.add(ybase)
  record->Record.add(ydisp)
  record->Record.add(lines.length)
  record->Record.add(state.dirtyRows.start)
  record->Record.add(state.dirtyRows.end)
}

let writeText = (session, text) => {
  session.terminal->Terminal.writeText(text)
  session->recordWrite(text->String.length)
}

let writeBytes = (session, data) => {
  session.terminal->Terminal.writeBytes(data)
  session->recordWrite(data->TypedArray.length)
}

let addLine = ({record, cell}, line: BufferLine.t) => {
  record->Record.addBool(line.isWrapped)
  record->Record.add(line.length)
  for x in 0 to line.length - 1 {
    line->BufferLine.loadCell(x, cell)
    record->Record.add(cell.content)
    record->Record.add(cell.attributes.fg)
    record->Record.add(cell.attributes.bg)
    if cell->Cell.isCombined {
      record->Record.addText(cell.combined)
    }
    if cell.attributes->Attributes.hasExtended {
      record->Record.add(cell.attributes.extended->Attributes.Extended.packed)
      record->Record.add(cell.attributes.extended.urlId)
    }
  }
}

let addLines = (session, lines: CircularList.t<_>, start, count) =>
  for y in start to start + count - 1 {
    // Some resizes leave fewer lines than the viewport needs (CONTRACT.md).
    if y >= lines.length {
      session.record->Record.add(-1)
    } else {
      session->addLine(lines->CircularList.getOrThrow(y))
    }
  }

let resize = ({terminal, record} as session, cols, rows) => {
  terminal->Terminal.resize(cols, rows)
  session.resizes = session.resizes + 1
  let {x, y, ybase, lines} = terminal.state->State.screen
  record->Record.add(x)
  record->Record.add(y)
  session->addLines(lines, ybase, terminal.state.screens.rows)
}

let addScreen = ({terminal, record} as session, screen: Screen.t) => {
  let {x, y, ybase, ydisp, scrollTop, scrollBottom, saved, lines} = screen
  [x, y, ybase, ydisp, scrollTop, scrollBottom, saved.x, saved.y]->Array.forEach(value =>
    record->Record.add(value)
  )
  for x in 0 to terminal.state.screens.cols - 1 {
    record->Record.addBool(screen.tabs->Set.has(x))
  }
  record->Record.add(screen.markers->Links.Markers.count)
  record->Record.add(lines.length)
  session->addLines(lines, 0, lines.length)
}

// Adds everything that is left to compare.
let finish = ({terminal: {state}, record} as session) => {
  session->addScreen(state.screens.normal)
  session->addScreen(state.screens.alternate)
  record->Record.add(state.attributes.fg)
  record->Record.add(state.attributes.bg)
  state.links->Links.forEach(({id, uri, lines}) => {
    record->Record.add(id)
    record->Record.addText(uri)
    lines->Array.forEach(marker => record->Record.add(marker.line))
  })
}
