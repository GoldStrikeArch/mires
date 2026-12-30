// Bit layout of a cell: a content word and two attribute words, plus underline and link data that
// only some cells carry.

module Content = {
  let codepointMask = 0x1fffff
  let isCombined = 0x200000
  let hasContent = 0x3fffff
  let widthMask = 0xc00000
  let widthShift = 22
}

module Color = {
  let paletteMask = 0xff
  let rgbMask = 0xffffff
  let modeMask = 0x3000000
  let modeP16 = 0x1000000
  let modeP256 = 0x2000000
  let modeRgb = 0x3000000
  let mask = 0x3ffffff
}

module Fg = {
  let inverse = 0x4000000
  let bold = 0x8000000
  let underline = 0x10000000
  let blink = 0x20000000
  let invisible = 0x40000000
  let strikethrough = 1 << 31
}

module Bg = {
  let italic = 0x4000000
  let dim = 0x8000000
  let hasExtended = 0x10000000
  let protected = 0x20000000
  let overline = 0x40000000
}

type underlineStyle =
  | @as(0) NoUnderline
  | @as(1) Single
  | @as(2) Double
  | @as(3) Curly
  | @as(4) Dotted
  | @as(5) Dashed

// Underline style, underline colour and link of a cell. Lines share these values.
module Extended = {
  type t = {bits: int, urlId: int}

  let styleMask = 0x1c000000
  let styleShift = 26

  let none = {bits: 0, urlId: 0}

  let withUnderlineStyle = (t, style: underlineStyle) => {
    ...t,
    bits: t.bits &&& ~~~styleMask ||| (style :> int) << styleShift,
  }

  let withUnderlineColor = (t, color) => {
    ...t,
    bits: t.bits &&& ~~~Color.mask ||| color &&& Color.mask,
  }

  let underlineColor = t => t.bits &&& Color.mask

  let isEmpty = t => (t.bits &&& styleMask) === 0 && t.urlId === 0

  // The packed word; a linked cell reports a dashed underline.
  let packed = t => t.urlId === 0 ? t.bits : (t->withUnderlineStyle(Dashed)).bits
}

type t = {mutable fg: int, mutable bg: int, mutable extended: Extended.t}

let make = (~fg=0, ~bg=0) => {fg, bg, extended: Extended.none}

let copy = ({fg, bg, extended}) => {fg, bg, extended}

let isProtected = t => (t.bg &&& Bg.protected) !== 0
let hasExtended = t => (t.bg &&& Bg.hasExtended) !== 0

// Replaces the extended attributes and keeps the flag that announces them in step.
let updateExtended = (t, extended) => {
  t.extended = extended
  t.bg = extended->Extended.isEmpty ? t.bg &&& ~~~Bg.hasExtended : t.bg ||| Bg.hasExtended
}
