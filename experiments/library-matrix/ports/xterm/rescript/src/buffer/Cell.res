// A cell outside of a line.
open Attributes

type t = {
  mutable content: int,
  attributes: Attributes.t,
  // Text of a cell for which `isCombined` holds.
  mutable combined: string,
}

// Copies the attributes.
let make = (codepoint, attributes) => {
  content: codepoint ||| 1 << Content.widthShift,
  attributes: attributes->Attributes.copy,
  combined: "",
}

// An empty cell of width 1.
let empty = attributes => make(0, attributes)

let isCombined = t => (t.content &&& Content.isCombined) !== 0
