// Which sequence runs which handler.
open State

let registerCsi = state => {
  // These always handle their sequence.
  let on = (id, handler) =>
    state.parser->Parser.onCsi(id, params => {
      state->handler(params)
      true
    })
  on("@", Editing.insertChars)
  on(" @", Editing.scrollLeft)
  on("A", Cursor.cursorUp)
  on(" A", Editing.scrollRight)
  on("B", Cursor.cursorDown)
  on("C", Cursor.cursorForward)
  on("D", Cursor.cursorBackward)
  on("E", Cursor.cursorNextLine)
  on("F", Cursor.cursorPrecedingLine)
  on("G", Cursor.cursorCharAbsolute)
  on("H", Cursor.cursorPosition)
  on("I", Cursor.cursorForwardTab)
  on("J", Editing.eraseInDisplay(~respectProtect=false, ...))
  on("?J", Editing.eraseInDisplay(~respectProtect=true, ...))
  on("K", Editing.eraseInLine(~respectProtect=false, ...))
  on("?K", Editing.eraseInLine(~respectProtect=true, ...))
  on("L", Editing.insertLines)
  on("M", Editing.deleteLines)
  on("P", Editing.deleteChars)
  on("S", Editing.scrollUp)
  on("T", Editing.scrollDown)
  on("X", Editing.eraseChars)
  on("Z", Cursor.cursorBackwardTab)
  on("`", Cursor.cursorCharAbsolute)
  on("a", Cursor.cursorForward)
  on("b", Print.repeatPrecedingCharacter)
  on("c", Reports.deviceAttributesPrimary)
  on(">c", Reports.deviceAttributesSecondary)
  on("d", Cursor.linePositionAbsolute)
  on("e", Cursor.verticalPositionRelative)
  on("f", Cursor.cursorPosition)
  on("g", Cursor.tabClear)
  on("h", (state, params) => state->ModeHandlers.changeMode(params, true))
  on("?h", ModeHandlers.setModePrivate)
  on("l", (state, params) => state->ModeHandlers.changeMode(params, false))
  on("?l", ModeHandlers.resetModePrivate)
  on("m", Rendition.charAttributes)
  on("n", Reports.deviceStatus)
  on("?n", Reports.deviceStatusPrivate)
  on("!p", (state, _) => state->ModeHandlers.softReset)
  on(" q", ModeHandlers.setCursorStyle)
  on("r", Cursor.setScrollRegion)
  on("s", (state, _) => state->Cursor.saveCursor)
  on("u", (state, _) => state->Cursor.restoreCursor)
  on("'}", Editing.insertColumns)
  on("'~", Editing.deleteColumns)
  on("\"q", Editing.selectProtected)
  on("$p", Reports.requestMode)
  on("?$p", Reports.requestModePrivate)
}

let registerExecute = state => {
  let on = (code, handler) => state.parser->Parser.onExecute(code, () => state->handler)
  on(0x08, Cursor.backspace)
  on(0x09, Cursor.tab)
  on(0x0a, Cursor.lineFeed)
  on(0x0b, Cursor.lineFeed)
  on(0x0c, Cursor.lineFeed)
  on(0x0d, Cursor.carriageReturn)
  on(0x0e, ({charsets}) => charsets->Charset.Slots.setLevel(1))
  on(0x0f, ({charsets}) => charsets->Charset.Slots.setLevel(0))
  on(0x84, Cursor.index)
  on(0x85, Cursor.nextLine)
  on(0x88, Cursor.tabSet)
}

// Intermediates that designate a character set, with the slot they designate it to.
let charsetSlots = [("(", 0), (")", 1), ("*", 2), ("+", 3), ("-", 1), (".", 2)]

let registerEsc = state => {
  let on = (id, handler) => state.parser->Parser.onEsc(id, () => state->handler)
  on("7", Cursor.saveCursor)
  on("8", Cursor.restoreCursor)
  on("D", Cursor.index)
  on("E", Cursor.nextLine)
  on("H", Cursor.tabSet)
  on("M", Cursor.reverseIndex)
  on("=", ({modes}) => modes.applicationKeypad = true)
  on(">", ({modes}) => modes.applicationKeypad = false)
  on("c", fullReset)
  [("n", 2), ("o", 3), ("|", 3), ("}", 2), ("~", 1)]->Array.forEach(((id, level)) =>
    on(id, ({charsets}) => charsets->Charset.Slots.setLevel(level))
  )
  ["%@", "%G"]->Array.forEach(id =>
    on(id, ({charsets}) => {
      charsets->Charset.Slots.setLevel(0)
      charsets->Charset.Slots.designate(0, None)
    })
  )
  Charset.byFinalByte->Array.forEach(((finalByte, charset)) =>
    charsetSlots->Array.forEach(((intermediate, slot)) =>
      on(
        intermediate ++ finalByte,
        ({charsets}) => charsets->Charset.Slots.designate(slot, charset),
      )
    )
  )
  on("#8", Editing.screenAlignmentPattern)
}

let registerStrings = state => {
  let {parser} = state
  parser->Parser.onOsc(0, data => {
    state.windowTitle = data
    state.iconName = data
    true
  })
  parser->Parser.onOsc(1, data => {
    state.iconName = data
    true
  })
  parser->Parser.onOsc(2, data => {
    state.windowTitle = data
    true
  })
  parser->Parser.onOsc(8, data => state->Reports.setHyperlink(data))
  parser->Parser.onDcs("$q", (data, _) => {
    state->Reports.requestStatusString(data)
    true
  })
}

let make = (options, ~cols, ~rows, ~onReply) => {
  let state = State.make(options, ~cols, ~rows, ~onReply)
  state.parser->Parser.setPrintHandler((data, start, end) => state->Print.print(data, start, end))
  state->registerCsi
  state->registerExecute
  state->registerEsc
  state->registerStrings
  state
}
