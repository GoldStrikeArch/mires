// Setting and resetting modes.
open State

// SM and RM.
let changeMode = (state, params, enabled) =>
  params->Params.forEach(mode =>
    switch mode {
    | 4 => state.modes.insert = enabled
    | 20 => state.convertEol = enabled
    | _ => ()
    }
  )

// DECSET.
let setModePrivate = (state, params) => {
  let {modes, screens, charsets} = state
  params->Params.forEach(mode =>
    switch mode {
    | 1 => modes.applicationCursorKeys = true
    | 2 =>
      for level in 0 to 3 {
        charsets->Charset.Slots.designate(level, None)
      }
    | 6 =>
      modes.origin = true
      state->setCursor(0, 0)
    | 7 => modes.wraparound = true
    | 9 => state.mouseProtocol = X10
    | 12 => state.cursorBlink = true
    | 25 => state.cursorHidden = false
    | 45 => modes.reverseWraparound = true
    | 66 => modes.applicationKeypad = true
    | 1000 => state.mouseProtocol = Vt200
    | 1002 => state.mouseProtocol = Drag
    | 1003 => state.mouseProtocol = Any
    | 1004 => modes.sendFocus = true
    | 1006 => state.mouseEncoding = Sgr
    | 1016 => state.mouseEncoding = SgrPixels
    | 1048 => state->Cursor.saveCursor
    | 47 | 1047 | 1049 =>
      if mode === 1049 {
        state->Cursor.saveCursor
      }
      if screens->Screens.activateAlternate(state->eraseAttributes) {
        state->markScrollRegion
      }
    | 2004 => modes.bracketedPaste = true
    | 2026 => modes.synchronizedOutput = true
    | _ => ()
    }
  )
}

// DECRST.
let resetModePrivate = (state, params) => {
  let {modes, screens} = state
  params->Params.forEach(mode =>
    switch mode {
    | 1 => modes.applicationCursorKeys = false
    | 6 =>
      modes.origin = false
      state->setCursor(0, 0)
    | 7 => modes.wraparound = false
    | 12 => state.cursorBlink = false
    | 25 => state.cursorHidden = true
    | 45 => modes.reverseWraparound = false
    | 66 => modes.applicationKeypad = false
    | 9 | 1000 | 1002 | 1003 => state.mouseProtocol = NoMouse
    | 1004 => modes.sendFocus = false
    | 1006 | 1016 => state.mouseEncoding = DefaultEncoding
    | 1048 => state->Cursor.restoreCursor
    | 47 | 1047 | 1049 =>
      if screens->Screens.activateNormal {
        state->markScrollRegion
      }
      if mode === 1049 {
        state->Cursor.restoreCursor
      }
    | 2004 => modes.bracketedPaste = false
    | 2026 => modes.synchronizedOutput = false
    | _ => ()
    }
  )
}

// DECSCUSR.
let setCursorStyle = ({modes}, params) => {
  let style = params->Params.get(0)
  switch style {
  | 0 => modes.cursorShape = DefaultShape
  | 1 | 2 => modes.cursorShape = Block
  | 3 | 4 => modes.cursorShape = Underline
  | 5 | 6 => modes.cursorShape = Bar
  | _ => ()
  }
  modes.cursorShapeBlink = style % 2 === 1
}

// DECSTR.
let softReset = state => {
  let screen = state->screen
  state.cursorHidden = false
  screen.scrollTop = 0
  screen.scrollBottom = state.screens.rows - 1
  state.attributes = Attributes.make()
  state.modes = Modes.make()
  state.charsets->Charset.Slots.reset
  screen.saved = {x: 0, y: screen.ybase, fg: 0, bg: 0, charset: None}
}
