// Titles, links and answers to queries.
open State

let deviceAttributesPrimary = ({onReply}, params) =>
  if params->Params.get(0) === 0 {
    onReply("\x1b[?1;2c")
  }

let deviceAttributesSecondary = ({onReply}, params) =>
  if params->Params.get(0) === 0 {
    onReply("\x1b[>0;276;0c")
  }

let cursorPosition = state => {
  let {x, y} = state->screen
  `${Int.toString(y + 1)};${Int.toString(x + 1)}`
}

let deviceStatus = (state, params) =>
  switch params->Params.get(0) {
  | 5 => state.onReply("\x1b[0n")
  | 6 => state.onReply(`\x1b[${state->cursorPosition}R`)
  | _ => ()
  }

let deviceStatusPrivate = (state, params) =>
  if params->Params.get(0) === 6 {
    state.onReply(`\x1b[?${state->cursorPosition}R`)
  }

// What DECRQM answers for a mode.
type modeState =
  | @as(0) NotRecognized
  | @as(1) Set
  | @as(2) Reset
  | @as(3) PermanentlySet
  | @as(4) PermanentlyReset

let stateOf = value => value ? Set : Reset

let answerMode = ({onReply}, prefix, mode, modeState: modeState) =>
  onReply(`\x1b[${prefix}${Int.toString(mode)};${Int.toString((modeState :> int))}$y`)

let requestMode = (state, params) => {
  let mode = params->Params.get(0)
  let modeState = switch mode {
  | 2 => PermanentlyReset
  | 4 => stateOf(state.modes.insert)
  | 12 => PermanentlySet
  | 20 => stateOf(state.convertEol)
  | _ => NotRecognized
  }
  state->answerMode("", mode, modeState)
}

let requestModePrivate = (state, params) => {
  let {modes, mouseProtocol, mouseEncoding} = state
  let mode = params->Params.get(0)
  let modeState = switch mode {
  | 1 => stateOf(modes.applicationCursorKeys)
  | 6 => stateOf(modes.origin)
  | 7 => stateOf(modes.wraparound)
  | 8 => PermanentlySet
  | 9 => stateOf(mouseProtocol === X10)
  | 12 => stateOf(state.cursorBlink)
  | 25 => stateOf(!state.cursorHidden)
  | 45 => stateOf(modes.reverseWraparound)
  | 66 => stateOf(modes.applicationKeypad)
  | 67 | 1005 | 1015 => PermanentlyReset
  | 1000 => stateOf(mouseProtocol === Vt200)
  | 1002 => stateOf(mouseProtocol === Drag)
  | 1003 => stateOf(mouseProtocol === Any)
  | 1004 => stateOf(modes.sendFocus)
  | 1006 => stateOf(mouseEncoding === Sgr)
  | 1016 => stateOf(mouseEncoding === SgrPixels)
  | 1048 => Set
  | 47 | 1047 | 1049 => stateOf(state.screens.active === Alternate)
  | 2004 => stateOf(modes.bracketedPaste)
  | 2026 => stateOf(modes.synchronizedOutput)
  | _ => NotRecognized
  }
  state->answerMode("?", mode, modeState)
}

// DECRQSS.
let requestStatusString = (state, request) => {
  let status = switch request {
  | "\"q" => state.attributes->Attributes.isProtected ? "P1$r1\"q" : "P1$r0\"q"
  | "\"p" => "P1$r61;1\"p"
  | "r" =>
    let {scrollTop, scrollBottom} = state->screen
    `P1$r${Int.toString(scrollTop + 1)};${Int.toString(scrollBottom + 1)}r`
  | "m" => "P1$r0m"
  // The style option is a block, 2, or 1 if it blinks.
  | " q" => state.cursorBlink ? "P1$r1 q" : "P1$r2 q"
  | _ => "P0$r"
  }
  state.onReply(`\x1b${status}\x1b\\`)
}

let setUrlId = ({attributes}, urlId) =>
  attributes->Attributes.updateExtended({...attributes.extended, urlId})

let openHyperlink = (state, params, uri) => {
  if state.attributes.extended.urlId !== 0 {
    state->setUrlId(0)
  }
  let id =
    params
    ->String.split(":")
    ->Array.find(param => param->String.startsWith("id="))
    ->Option.map(param => param->String.slice(~start=3))
    ->Option.filter(id => id !== "")
  let {markers} as screen = state->screen
  state->setUrlId(state.links->Links.register(markers, ~id, ~uri, ~row=screen->Screen.row))
}

// OSC 8: `params;uri` opens a link and `;` closes it.
let setHyperlink = (state, data) =>
  switch data->String.indexOfOpt(";") {
  | None => true
  | Some(separator) =>
    let params = data->String.slice(~start=0, ~end=separator)->String.trim
    switch (params, data->String.slice(~start=separator + 1)) {
    | ("", "") =>
      state->setUrlId(0)
      true
    | (_, "") => false
    | (params, uri) =>
      state->openHyperlink(params, uri)
      true
    }
  }
