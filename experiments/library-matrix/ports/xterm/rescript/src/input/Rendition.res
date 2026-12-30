// SGR.
open Attributes

let paletteKeep = ~~~(Color.modeMask ||| Color.paletteMask)

let palette16 = (word, index) => word &&& paletteKeep ||| Color.modeP16 ||| index

// The mode is 2 for truecolor and 5 for the palette; anything else leaves the colour alone.
let updateColor = (word, mode, (c1, c2, c3)) =>
  switch mode {
  | 2 =>
    (word ||| Color.modeRgb) &&& ~~~Color.rgbMask |||
    (c1 &&& 0xff) << 16 |||
    (c2 &&& 0xff) << 8 |||
    c3 &&& 0xff
  | 5 => word &&& paletteKeep ||| Color.modeP256 ||| c1 &&& 0xff
  | _ => word
  }

let underline = (attributes, style) => {
  attributes.fg = switch style {
  | NoUnderline => attributes.fg &&& ~~~Fg.underline
  | _ => attributes.fg ||| Fg.underline
  }
  attributes->updateExtended(attributes.extended->Extended.withUnderlineStyle(style))
}

let underlineStyle = params =>
  switch params {
  | None | Some(1) => Single
  | Some(0) => NoUnderline
  | Some(2) => Double
  | Some(3) => Curly
  | Some(4) => Dotted
  | Some(5) => Dashed
  | Some(_) => Single
  }

let reset = attributes => {
  attributes.fg = 0
  attributes.bg = 0
  attributes->updateExtended(
    attributes.extended->Extended.withUnderlineStyle(NoUnderline)->Extended.withUnderlineColor(0),
  )
}

// Reads a colour from `38`, `48` or `58` on, in semicolon or colon form, and returns how many further
// parameters it took. The colours sit at 3 to 5; position 2 is the colour space, which only the colon
// form can have.
let extractColor = (attributes, params, position) => {
  let length = 6
  // One longer, since a sub-parameter can land just past the end.
  let accu = [0, 0, -1, 0, 0, 0, 0]
  let read = index => accu->Array.getUnsafe(index)
  let colorSpace = ref(0)
  let advance = ref(0)
  let isDone = ref(false)
  while !isDone.contents {
    let index = position + advance.contents
    accu[advance.contents + colorSpace.contents] = params->Params.get(index)
    if params->Params.hasSubParams(index) {
      let count = params->Params.subParamsCount(index)
      let i = ref(0)
      while (
        i.contents === 0 ||
          (i.contents < count && i.contents + advance.contents + 1 + colorSpace.contents < length)
      ) {
        if read(1) === 5 {
          colorSpace := 1
        }
        accu[
          advance.contents + i.contents + 1 + colorSpace.contents
        ] =
          params->Params.getSubParam(index, i.contents)
        i := i.contents + 1
      }
      isDone := true
    } else if (
      (read(1) === 5 && advance.contents + colorSpace.contents >= 2) ||
        (read(1) === 2 && advance.contents + colorSpace.contents >= 5)
    ) {
      isDone := true
    } else {
      if read(1) !== 0 {
        colorSpace := 1
      }
      advance := advance.contents + 1
      isDone :=
        position + advance.contents >= params.Params.length ||
          advance.contents + colorSpace.contents >= length
    }
  }

  let colors = (Math.Int.max(read(3), 0), Math.Int.max(read(4), 0), Math.Int.max(read(5), 0))
  switch read(0) {
  | 38 => attributes.fg = attributes.fg->updateColor(read(1), colors)
  | 48 => attributes.bg = attributes.bg->updateColor(read(1), colors)
  | 58 =>
    let color = attributes.extended->Extended.underlineColor->updateColor(read(1), colors)
    attributes.extended = attributes.extended->Extended.withUnderlineColor(color)
  | _ => ()
  }
  advance.contents
}

// Applies the attribute at a position and returns how many parameters it took.
let apply = (attributes, params, position) => {
  let taken = ref(1)
  switch params->Params.get(position) {
  | p if p >= 30 && p <= 37 => attributes.fg = attributes.fg->palette16(p - 30)
  | p if p >= 40 && p <= 47 => attributes.bg = attributes.bg->palette16(p - 40)
  | p if p >= 90 && p <= 97 => attributes.fg = attributes.fg->palette16(p - 90 ||| 8)
  | p if p >= 100 && p <= 107 => attributes.bg = attributes.bg->palette16(p - 100 ||| 8)
  | 0 => attributes->reset
  | 1 => attributes.fg = attributes.fg ||| Fg.bold
  | 2 => attributes.bg = attributes.bg ||| Bg.dim
  | 3 => attributes.bg = attributes.bg ||| Bg.italic
  | 4 =>
    let style =
      params->Params.hasSubParams(position) ? Some(params->Params.getSubParam(position, 0)) : None
    attributes->underline(underlineStyle(style))
  | 5 => attributes.fg = attributes.fg ||| Fg.blink
  | 7 => attributes.fg = attributes.fg ||| Fg.inverse
  | 8 => attributes.fg = attributes.fg ||| Fg.invisible
  | 9 => attributes.fg = attributes.fg ||| Fg.strikethrough
  | 21 => attributes->underline(Double)
  | 22 =>
    attributes.fg = attributes.fg &&& ~~~Fg.bold
    attributes.bg = attributes.bg &&& ~~~Bg.dim
  | 23 => attributes.bg = attributes.bg &&& ~~~Bg.italic
  | 24 => attributes->underline(NoUnderline)
  | 25 => attributes.fg = attributes.fg &&& ~~~Fg.blink
  | 27 => attributes.fg = attributes.fg &&& ~~~Fg.inverse
  | 28 => attributes.fg = attributes.fg &&& ~~~Fg.invisible
  | 29 => attributes.fg = attributes.fg &&& ~~~Fg.strikethrough
  | 39 => attributes.fg = attributes.fg &&& ~~~Color.mask
  | 49 => attributes.bg = attributes.bg &&& ~~~Color.mask
  | 38 | 48 | 58 => taken := 1 + attributes->extractColor(params, position)
  | 53 => attributes.bg = attributes.bg ||| Bg.overline
  | 55 => attributes.bg = attributes.bg &&& ~~~Bg.overline
  | 59 => attributes->updateExtended(attributes.extended->Extended.withUnderlineColor(-1))
  | _ => ()
  }
  taken.contents
}

let charAttributes = ({attributes}: State.t, params) => {
  let i = ref(0)
  while i.contents < params.Params.length {
    i := i.contents + attributes->apply(params, i.contents)
  }
}
