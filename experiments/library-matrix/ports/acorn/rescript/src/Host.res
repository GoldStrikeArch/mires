// The JavaScript built-ins the port uses.

let parseOctal = text => Float.parseInt(text, ~radix=8)

// The decimal digits of a BigInt literal without its suffix.
let bigIntDigits = literal => BigInt.fromStringOrThrow(literal)->BigInt.toString

// Whether the host accepts a literal that the validator accepted: it may know fewer flags and
// properties.
let isRegexp = (pattern, flags) =>
  switch RegExp.fromString(pattern, ~flags) {
  | _ => true
  | exception JsExn(_) => false
  }
