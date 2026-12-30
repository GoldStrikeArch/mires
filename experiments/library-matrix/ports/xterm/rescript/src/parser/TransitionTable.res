// The transition table, after https://vt100.net/emu/dec_ansi_parser

type state =
  | @as(0) Ground
  | @as(1) Escape
  | @as(2) EscapeIntermediate
  | @as(3) CsiEntry
  | @as(4) CsiParam
  | @as(5) CsiIntermediate
  | @as(6) CsiIgnore
  | @as(7) SosPmApcString
  | @as(8) OscString
  | @as(9) DcsEntry
  | @as(10) DcsParam
  | @as(11) DcsIgnore
  | @as(12) DcsIntermediate
  | @as(13) DcsPassthrough

let states = [
  Ground,
  Escape,
  EscapeIntermediate,
  CsiEntry,
  CsiParam,
  CsiIntermediate,
  CsiIgnore,
  SosPmApcString,
  OscString,
  DcsEntry,
  DcsParam,
  DcsIgnore,
  DcsIntermediate,
  DcsPassthrough,
]

type action =
  | @as(0) Ignore
  | @as(1) Invalid
  | @as(2) Print
  | @as(3) Execute
  | @as(4) OscStart
  | @as(5) OscPut
  | @as(6) OscEnd
  | @as(7) CsiDispatch
  | @as(8) Param
  | @as(9) Collect
  | @as(10) EscDispatch
  | @as(11) Clear
  | @as(12) DcsHook
  | @as(13) DcsPut
  | @as(14) DcsUnhook

let actions = [
  Ignore,
  Invalid,
  Print,
  Execute,
  OscStart,
  OscPut,
  OscEnd,
  CsiDispatch,
  Param,
  Collect,
  EscDispatch,
  Clear,
  DcsHook,
  DcsPut,
  DcsUnhook,
]

// Stands for every printable character outside of ASCII.
let nonAsciiPrintable = 0xa0

// One entry per state and character: the action in the upper four bits, the next state below.
type t = Uint8Array.t

let entry = (action: action, next: state) => (action :> int) << 4 ||| (next :> int)

let add = (table: t, code, state: state, action, next) =>
  table->TypedArray.set((state :> int) << 8 ||| code, entry(action, next))

let addMany = (table, codes, state, action, next) =>
  codes->Array.forEach(code => table->add(code, state, action, next))

let lookup = (table: t, state: state, code) =>
  table->Ints.get((state :> int) << 8 ||| Math.Int.min(code, nonAsciiPrintable))

let action = transition => actions->Array.getUnsafe(transition >> 4)

let state = transition => states->Array.getUnsafe(transition &&& 15)

// Without the end.
let range = (start, end) => Array.fromInitializer(~length=end - start, i => start + i)

let vt500 = {
  let printables = range(0x20, 0x7f)
  let digits = range(0x30, 0x3c)
  let prefixes = range(0x3c, 0x40)
  let intermediates = range(0x20, 0x30)
  let finals = range(0x40, 0x7f)
  let executables = [...range(0x00, 0x18), 0x19, ...range(0x1c, 0x20)]

  let table = Uint8Array.fromLength(4095)->TypedArray.fillAll(entry(Invalid, Ground))
  table->addMany(printables, Ground, Print, Ground)
  states->Array.forEach(state => {
    table->addMany([0x18, 0x1a, 0x99, 0x9a], state, Execute, Ground)
    table->addMany(range(0x80, 0x90), state, Execute, Ground)
    table->addMany(range(0x90, 0x98), state, Execute, Ground)
    table->add(0x9c, state, Ignore, Ground)
    table->add(0x1b, state, Clear, Escape)
    table->add(0x9d, state, OscStart, OscString)
    table->addMany([0x98, 0x9e, 0x9f], state, Ignore, SosPmApcString)
    table->add(0x9b, state, Clear, CsiEntry)
    table->add(0x90, state, Clear, DcsEntry)
  })
  // Executables and DEL.
  table->addMany(executables, Ground, Execute, Ground)
  table->addMany(executables, Escape, Execute, Escape)
  table->add(0x7f, Escape, Ignore, Escape)
  table->addMany(executables, OscString, Ignore, OscString)
  table->addMany(executables, CsiEntry, Execute, CsiEntry)
  table->add(0x7f, CsiEntry, Ignore, CsiEntry)
  table->addMany(executables, CsiParam, Execute, CsiParam)
  table->add(0x7f, CsiParam, Ignore, CsiParam)
  table->addMany(executables, CsiIgnore, Execute, CsiIgnore)
  table->addMany(executables, CsiIntermediate, Execute, CsiIntermediate)
  table->add(0x7f, CsiIntermediate, Ignore, CsiIntermediate)
  table->addMany(executables, EscapeIntermediate, Execute, EscapeIntermediate)
  table->add(0x7f, EscapeIntermediate, Ignore, EscapeIntermediate)
  // OSC.
  table->add(0x5d, Escape, OscStart, OscString)
  table->addMany(printables, OscString, OscPut, OscString)
  table->add(0x7f, OscString, OscPut, OscString)
  table->addMany([0x9c, 0x1b, 0x18, 0x1a, 0x07], OscString, OscEnd, Ground)
  table->addMany(range(0x1c, 0x20), OscString, Ignore, OscString)
  // SOS, PM and APC do nothing.
  table->addMany([0x58, 0x5e, 0x5f], Escape, Ignore, SosPmApcString)
  table->addMany(printables, SosPmApcString, Ignore, SosPmApcString)
  table->addMany(executables, SosPmApcString, Ignore, SosPmApcString)
  table->add(0x9c, SosPmApcString, Ignore, Ground)
  table->add(0x7f, SosPmApcString, Ignore, SosPmApcString)
  // CSI.
  table->add(0x5b, Escape, Clear, CsiEntry)
  table->addMany(finals, CsiEntry, CsiDispatch, Ground)
  table->addMany(digits, CsiEntry, Param, CsiParam)
  table->addMany(prefixes, CsiEntry, Collect, CsiParam)
  table->addMany(digits, CsiParam, Param, CsiParam)
  table->addMany(finals, CsiParam, CsiDispatch, Ground)
  table->addMany(prefixes, CsiParam, Ignore, CsiIgnore)
  table->addMany(range(0x20, 0x40), CsiIgnore, Ignore, CsiIgnore)
  table->add(0x7f, CsiIgnore, Ignore, CsiIgnore)
  table->addMany(finals, CsiIgnore, Ignore, Ground)
  table->addMany(intermediates, CsiEntry, Collect, CsiIntermediate)
  table->addMany(intermediates, CsiIntermediate, Collect, CsiIntermediate)
  table->addMany(range(0x30, 0x40), CsiIntermediate, Ignore, CsiIgnore)
  table->addMany(finals, CsiIntermediate, CsiDispatch, Ground)
  table->addMany(intermediates, CsiParam, Collect, CsiIntermediate)
  // ESC.
  table->addMany(intermediates, Escape, Collect, EscapeIntermediate)
  table->addMany(intermediates, EscapeIntermediate, Collect, EscapeIntermediate)
  table->addMany(range(0x30, 0x7f), EscapeIntermediate, EscDispatch, Ground)
  table->addMany(range(0x30, 0x50), Escape, EscDispatch, Ground)
  table->addMany(range(0x51, 0x58), Escape, EscDispatch, Ground)
  table->addMany([0x59, 0x5a, 0x5c], Escape, EscDispatch, Ground)
  table->addMany(range(0x60, 0x7f), Escape, EscDispatch, Ground)
  // DCS.
  table->add(0x50, Escape, Clear, DcsEntry)
  table->addMany(executables, DcsEntry, Ignore, DcsEntry)
  table->add(0x7f, DcsEntry, Ignore, DcsEntry)
  table->addMany(range(0x1c, 0x20), DcsEntry, Ignore, DcsEntry)
  table->addMany(intermediates, DcsEntry, Collect, DcsIntermediate)
  table->addMany(digits, DcsEntry, Param, DcsParam)
  table->addMany(prefixes, DcsEntry, Collect, DcsParam)
  table->addMany(executables, DcsIgnore, Ignore, DcsIgnore)
  table->addMany(range(0x20, 0x80), DcsIgnore, Ignore, DcsIgnore)
  table->addMany(range(0x1c, 0x20), DcsIgnore, Ignore, DcsIgnore)
  table->addMany(executables, DcsParam, Ignore, DcsParam)
  table->add(0x7f, DcsParam, Ignore, DcsParam)
  table->addMany(range(0x1c, 0x20), DcsParam, Ignore, DcsParam)
  table->addMany(digits, DcsParam, Param, DcsParam)
  table->addMany(prefixes, DcsParam, Ignore, DcsIgnore)
  table->addMany(intermediates, DcsParam, Collect, DcsIntermediate)
  table->addMany(executables, DcsIntermediate, Ignore, DcsIntermediate)
  table->add(0x7f, DcsIntermediate, Ignore, DcsIntermediate)
  table->addMany(range(0x1c, 0x20), DcsIntermediate, Ignore, DcsIntermediate)
  table->addMany(intermediates, DcsIntermediate, Collect, DcsIntermediate)
  table->addMany(range(0x30, 0x40), DcsIntermediate, Ignore, DcsIgnore)
  table->addMany(finals, DcsIntermediate, DcsHook, DcsPassthrough)
  table->addMany(finals, DcsParam, DcsHook, DcsPassthrough)
  table->addMany(finals, DcsEntry, DcsHook, DcsPassthrough)
  table->addMany(executables, DcsPassthrough, DcsPut, DcsPassthrough)
  table->addMany(printables, DcsPassthrough, DcsPut, DcsPassthrough)
  table->add(0x7f, DcsPassthrough, Ignore, DcsPassthrough)
  table->addMany([0x1b, 0x9c, 0x18, 0x1a], DcsPassthrough, DcsUnhook, Ground)
  // Printable characters outside of ASCII.
  table->add(nonAsciiPrintable, Ground, Print, Ground)
  table->add(nonAsciiPrintable, OscString, OscPut, OscString)
  table->add(nonAsciiPrintable, CsiIgnore, Ignore, CsiIgnore)
  table->add(nonAsciiPrintable, DcsIgnore, Ignore, DcsIgnore)
  table->add(nonAsciiPrintable, DcsPassthrough, DcsPut, DcsPassthrough)
  table
}
