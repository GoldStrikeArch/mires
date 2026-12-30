// The xterm.js 6.0.0 terminal core in ReScript, driven as libraries/xterm/program.mjs drives the npm
// package. This file is the boundary: the input and the result are plain JS objects, typed here.

// The variants of the input are matched here and never built.
@@warning("-37")

type encoding = | @as("utf8") Utf8 | @as("utf16") Utf16

type operation =
  | @as("log") Log
  | @as("frame") Frame
  | @as("unicode") Unicode
  | @as("long") Long
  | @as("fuzz") Fuzz

type input = {
  cols: int,
  rows: int,
  scrollback: int,
  reflowCursorLine: bool,
  encoding: encoding,
  writes: array<string>,
  split: int,
  repeat: int,
  sizes: array<(int, int)>,
  salt: int,
  schedule: array<operation>,
  bytes: int,
  chunk: int,
  resizeEvery: int,
  detail: bool,
}

type modes = {
  insert: bool,
  convertEol: bool,
  applicationCursor: bool,
  applicationKeypad: bool,
  bracketedPaste: bool,
  origin: bool,
  reverseWraparound: bool,
  sendFocus: bool,
  synchronizedOutput: bool,
  wraparound: bool,
  cursorHidden: bool,
  cursorBlink: bool,
  cursorShape: Modes.cursorShape,
  cursorShapeBlink: bool,
  mouse: Modes.mouseProtocol,
  mouseEncoding: Modes.mouseEncoding,
}

type output = {
  writes: int,
  bytes: int,
  resizes: int,
  cols: int,
  rows: int,
  screen: string,
  cursor: (int, int),
  base: int,
  lines: (int, int),
  title: string,
  links: int,
  replies: int,
  hash: int,
  // With `detail`.
  icon?: string,
  answers?: array<string>,
  modes?: modes,
  text?: array<string>,
}

let bytesOf = text => {
  let bytes = Uint8Array.fromLength(text->String.length)
  for i in 0 to text->String.length - 1 {
    bytes->TypedArray.set(i, text->String.charCodeAtUnsafe(i))
  }
  bytes
}

// Scripted writes: strings as they are (UTF-16), or one byte per character (UTF-8 input).
let script = (session, input) =>
  for _ in 1 to input.repeat {
    input.writes->Array.forEach(text => {
      let size = input.split > 0 ? input.split : Math.Int.max(text->String.length, 1)
      let start = ref(0)
      while start.contents < text->String.length {
        let part = text->String.slice(~start=start.contents, ~end=start.contents + size)
        switch input.encoding {
        | Utf16 => session->Session.writeText(part)
        | Utf8 => session->Session.writeBytes(bytesOf(part))
        }
        start := start.contents + size
      }
    })
    input.sizes->Array.forEach(((cols, rows)) => session->Session.resize(cols, rows))
  }

// Generated writes: operations in the order of `schedule` until `bytes` are produced, cut into chunks
// of random size that ignore sequence and character boundaries. Resizes fall between chunks, wherever
// the output happens to be cut.
let generate = (session: Session.t, input) =>
  if input.schedule->Array.length > 0 {
    let {screens} = session.terminal.state
    let {random, out} as generator = Generator.make(input.salt)
    let writeOut = (start, end) =>
      session->Session.writeBytes(out.bytes->TypedArray.subarray(~start, ~end))
    let produced = ref(0)
    let size = ref(1 + random->Random.below(input.chunk))
    let step = ref(0)
    while produced.contents < input.bytes {
      let before = out.length
      switch input.schedule->Array.getUnsafe(step.contents % input.schedule->Array.length) {
      | Log => generator->Generator.log
      | Frame => generator->Generator.frame(screens.cols, screens.rows)
      | Unicode => generator->Generator.unicode
      | Long => generator->Generator.long
      | Fuzz => generator->Fuzz.fuzz(screens.cols, screens.rows)
      }
      produced := produced.contents + out.length - before
      let start = ref(0)
      while out.length - start.contents >= size.contents {
        writeOut(start.contents, start.contents + size.contents)
        start := start.contents + size.contents
        size := 1 + random->Random.below(input.chunk)
      }
      out->Output.drop(start.contents)
      if input.resizeEvery > 0 && step.contents % input.resizeEvery === input.resizeEvery - 1 {
        // Widths in steps of 4: widening by one or two columns can throw in the reference
        // (CONTRACT.md).
        let cols = 4 + 4 * ((input.cols >> 3) + random->Random.below(input.cols >> 2))
        let rows = Math.Int.max(input.rows >> 1, 1) + random->Random.below(input.rows + 1)
        session->Session.resize(cols, rows)
      }
      step := step.contents + 1
    }
    if out.length > 0 {
      writeOut(0, out.length)
    }
  }

let modes = (state: State.t) => {
  let {modes} = state
  {
    insert: modes.insert,
    convertEol: state.convertEol,
    applicationCursor: modes.applicationCursorKeys,
    applicationKeypad: modes.applicationKeypad,
    bracketedPaste: modes.bracketedPaste,
    origin: modes.origin,
    reverseWraparound: modes.reverseWraparound,
    sendFocus: modes.sendFocus,
    synchronizedOutput: modes.synchronizedOutput,
    wraparound: modes.wraparound,
    cursorHidden: state.cursorHidden,
    cursorBlink: state.cursorBlink,
    cursorShape: modes.cursorShape,
    cursorShapeBlink: modes.cursorShapeBlink,
    mouse: state.mouseProtocol,
    mouseEncoding: state.mouseEncoding,
  }
}

let result = ({terminal: {state}, record, writes, bytes, resizes}: Session.t) => {
  let {normal, alternate, active, cols, rows} = state.screens
  let {x, y, ybase, lines} = state->State.screen
  let result = {
    writes,
    bytes,
    resizes,
    cols,
    rows,
    screen: switch active {
    | Normal => "normal"
    | Alternate => "alt"
    },
    cursor: (x, y),
    base: ybase,
    lines: (normal.lines.length, alternate.lines.length),
    title: state.windowTitle,
    links: state.links->Links.count,
    replies: record.replyCount,
    hash: record.hash,
  }
  if record.detail {
    // Not a spread: the compiler adds the new fields of one in reverse order, and their order counts.
    let {screen, cursor, base, lines: lineCounts, title, links, replies, hash} = result
    {
      writes,
      bytes,
      resizes,
      cols,
      rows,
      screen,
      cursor,
      base,
      lines: lineCounts,
      title,
      links,
      replies,
      hash,
      icon: state.iconName,
      answers: record.replies,
      modes: modes(state),
      text: Array.fromInitializer(~length=lines.length, i =>
        lines->CircularList.getOrThrow(i)->BufferLine.trimmedText
      ),
    }
  } else {
    result
  }
}

let run = input => {
  let {scrollback, reflowCursorLine, cols, rows, detail} = input
  let session = Session.make({scrollback, reflowCursorLine}, ~cols, ~rows, ~detail)
  session->script(input)
  session->generate(input)
  session->Session.finish
  result(session)
}
