// The bytes generated so far, as a pty would hold them.
type t = {mutable bytes: Uint8Array.t, mutable length: int}

let make = () => {bytes: Uint8Array.fromLength(65536), length: 0}

let reserve = (out, count) =>
  if out.length + count > out.bytes->TypedArray.length {
    let grown = Uint8Array.fromLength(out.bytes->TypedArray.length * 2)
    grown->Ints.setAll(out.bytes)
    out.bytes = grown
  }

let byte = (out, value) => {
  out->reserve(1)
  out.bytes->TypedArray.set(out.length, value)
  out.length = out.length + 1
}

let word = (out, word) => {
  let length = word->TypedArray.length
  out->reserve(length)
  out.bytes->Ints.setAllAt(word, out.length)
  out.length = out.length + length
}

let ascii = (out, text) => {
  let length = text->String.length
  out->reserve(length)
  for i in 0 to length - 1 {
    out.bytes->TypedArray.set(out.length + i, text->String.charCodeAtUnsafe(i))
  }
  out.length = out.length + length
}

let rec number = (out, value) => {
  if value >= 10 {
    out->number(value / 10)
  }
  out->byte(48 + value % 10)
}

// CSI with one or two numbers and whatever follows them.
let csi = (out, value, end) => {
  out->ascii("\x1b[")
  out->number(value)
  out->ascii(end)
}

let csi2 = (out, first, second, end) => {
  out->ascii("\x1b[")
  out->number(first)
  out->byte(59)
  out->number(second)
  out->ascii(end)
}

let drop = (out, count) => {
  out.bytes->TypedArray.copyWithin(~target=0, ~start=count, ~end=out.length)->ignore
  out.length = out.length - count
}
