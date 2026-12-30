// The terminal core: bytes in, a grid of cells out.

type t = {
  state: State.t,
  utf16: Decoders.Utf16.t,
  utf8: Decoders.Utf8.t,
  mutable parseBuffer: Int32Array.t,
}

// Code points decoded and parsed at a time.
let maxParseBufferLength = 131072

let minimumCols = 2
let minimumRows = 1

let make = (options, ~cols, ~rows, ~onReply) => {
  state: InputHandler.make(
    options,
    ~cols=Math.Int.max(cols, minimumCols),
    ~rows=Math.Int.max(rows, minimumRows),
    ~onReply,
  ),
  utf16: Decoders.Utf16.make(),
  utf8: Decoders.Utf8.make(),
  parseBuffer: Int32Array.fromLength(4096),
}

let parse = (terminal, length, decode) => {
  let {state} = terminal
  let needed = Math.Int.min(length, maxParseBufferLength)
  if terminal.parseBuffer->TypedArray.length < needed {
    terminal.parseBuffer = Int32Array.fromLength(needed)
  }
  let {parseBuffer} = terminal
  state.dirtyRows->DirtyRows.clear((state->State.screen).y)
  let start = ref(0)
  while start.contents < length {
    let end = Math.Int.min(start.contents + maxParseBufferLength, length)
    let size = decode(start.contents, end, parseBuffer)
    state.parser->Parser.parse(parseBuffer, size)
    start := end
  }
}

let writeText = (terminal, data) =>
  terminal->parse(data->String.length, (start, end, target) =>
    terminal.utf16->Decoders.Utf16.decode(data, start, end, target)
  )

let writeBytes = (terminal, data: Uint8Array.t) =>
  terminal->parse(data->TypedArray.length, (start, end, target) =>
    terminal.utf8->Decoders.Utf8.decode(data, start, end, target)
  )

let resize = ({state: {screens}}, cols, rows) =>
  if cols !== screens.cols || rows !== screens.rows {
    screens->Screens.resize(Math.Int.max(cols, minimumCols), Math.Int.max(rows, minimumRows))
  }
