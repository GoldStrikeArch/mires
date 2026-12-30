// The state machine for escape sequences.
open TransitionTable

type csiHandler = Params.t => bool

type printHandler = (Int32Array.t, int, int) => unit

type t = {
  mutable print: printHandler,
  execute: Map.t<int, unit => unit>,
  csi: Map.t<int, array<csiHandler>>,
  esc: Map.t<int, unit => unit>,
  osc: OscParser.t,
  dcs: DcsParser.t,
  mutable state: state,
  params: Params.t,
  mutable collect: int,
  // The character that a combining character would join, if one was just printed.
  mutable preceding: CharProperties.properties,
}

// Prefix, intermediates and final byte of a sequence, one byte each.
let identifier = id => {
  let identifier = ref(0)
  for i in 0 to id->String.length - 1 {
    identifier := identifier.contents << 8 ||| id->String.charCodeAtUnsafe(i)
  }
  identifier.contents
}

let onEsc = (parser, id, handler) => parser.esc->Map.set(identifier(id), handler)

let onCsi = (parser, id, handler) => {
  let id = identifier(id)
  switch parser.csi->Map.get(id) {
  | Some(handlers) => handlers->Array.push(handler)
  | None => parser.csi->Map.set(id, [handler])
  }
}

let onExecute = (parser, code, handler) => parser.execute->Map.set(code, handler)

let onOsc = (parser, id, handler) => parser.osc->OscParser.register(id, handler)

let onDcs = (parser, id, handler) => parser.dcs->DcsParser.register(identifier(id), handler)

let setPrintHandler = (parser, handler) => parser.print = handler

let make = () => {
  let params = Params.make()
  params->Params.reset
  {
    print: (_, _, _) => (),
    execute: Map.make(),
    csi: Map.make(),
    esc: Map.make(),
    osc: OscParser.make(),
    dcs: DcsParser.make(),
    state: Ground,
    params,
    collect: 0,
    preceding: CharProperties.none,
  }
}

let clear = parser => {
  parser.params->Params.reset
  parser.collect = 0
}

let reset = parser => {
  parser.state = Ground
  parser.osc->OscParser.reset
  parser.dcs->DcsParser.reset
  parser->clear
  parser.preceding = CharProperties.none
}

// Runs the handlers of a control sequence, the newest first. Unknown sequences are ignored.
let dispatchCsi = (parser, identifier) =>
  parser.csi
  ->Map.get(identifier)
  ->Option.forEach(handlers => handlers->Array.findLast(handler => handler(parser.params))->ignore)

// Reads parameter characters from `start` on and returns where they end.
let readParams = (parser, data, start, length) => {
  let position = ref(start)
  let isParam = ref(true)
  while isParam.contents && position.contents < length {
    let code = data->Ints.get(position.contents)
    if code >= 0x30 && code <= 0x39 {
      parser.params->Params.addDigit(code - 0x30)
    } else if code === 0x3a {
      parser.params->Params.addSubParam(-1)
    } else if code === 0x3b {
      parser.params->Params.addParam(0)
    } else {
      isParam := false
    }
    if isParam.contents {
      position := position.contents + 1
    }
  }
  position.contents
}

let isC1 = code => code >= 0x80 && code < nonAsciiPrintable

let isPrintable = code => code >= 0x20 && (code <= 0x7e || code >= nonAsciiPrintable)

let can = 0x18
let sub = 0x1a
let esc = 0x1b

let continuesDcs = code => !(code === can || code === sub || code === esc || isC1(code))

let continuesOsc = code => code >= 0x20 && !isC1(code)

// Returns where a run of characters that starts before `start` ends.
let endOfRun = (data, start, length, continues) => {
  let end = ref(start)
  while end.contents < length && continues(data->Ints.get(end.contents)) {
    end := end.contents + 1
  }
  end.contents
}

let parse = (parser, data, length) => {
  let i = ref(0)
  while i.contents < length {
    let start = i.contents
    let code = data->Ints.get(start)
    let transition = vt500->lookup(parser.state, code)
    let next = ref(transition->state)
    let end = ref(start + 1)
    switch transition->action {
    | Print =>
      // Printable characters are handed over in runs.
      end := data->endOfRun(start + 1, length, isPrintable)
      parser.print(data, start, end.contents)
    | Execute =>
      parser.execute->Map.get(code)->Option.forEach(handler => handler())
      parser.preceding = CharProperties.none
    | Ignore | Invalid => ()
    | CsiDispatch =>
      parser->dispatchCsi(parser.collect << 8 ||| code)
      parser.preceding = CharProperties.none
    | Param => end := parser->readParams(data, start, length)
    | Collect => parser.collect = parser.collect << 8 ||| code
    | EscDispatch =>
      parser.esc->Map.get(parser.collect << 8 ||| code)->Option.forEach(handler => handler())
      parser.preceding = CharProperties.none
    | Clear => parser->clear
    | DcsHook => parser.dcs->DcsParser.hook(parser.collect << 8 ||| code, parser.params)
    | DcsPut =>
      end := data->endOfRun(start + 1, length, continuesDcs)
      parser.dcs->DcsParser.put(data, start, end.contents)
    | DcsUnhook =>
      parser.dcs->DcsParser.unhook(code !== can && code !== sub)
      if code === esc {
        next := Escape
      }
      parser->clear
      parser.preceding = CharProperties.none
    | OscStart => parser.osc->OscParser.start
    | OscPut =>
      end := data->endOfRun(start + 1, length, continuesOsc)
      parser.osc->OscParser.put(data, start, end.contents)
    | OscEnd =>
      parser.osc->OscParser.end(code !== can && code !== sub)
      if code === esc {
        next := Escape
      }
      parser->clear
      parser.preceding = CharProperties.none
    }
    parser.state = next.contents
    i := end.contents
  }
}
