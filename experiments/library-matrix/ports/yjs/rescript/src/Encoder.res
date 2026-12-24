// lib0/encoding.js: a growing byte buffer, variable-length numbers and tagged plain values.

open Lib0

type t = {
  mutable cpos: int,
  mutable cbuf: Uint8Array.t,
  bufs: array<Uint8Array.t>,
}

let make = () => {cpos: 0, cbuf: Uint8Array.fromLength(100), bufs: []}

let length = encoder => {
  let len = ref(encoder.cpos)
  for i in 0 to Array.length(encoder.bufs) - 1 {
    len := len.contents + TypedArray.length(encoder.bufs->Array.getUnsafe(i))
  }
  len.contents
}

let written = encoder =>
  Uint8Array.fromBuffer(TypedArray.buffer(encoder.cbuf), ~byteOffset=0, ~length=encoder.cpos)

let toUint8Array = encoder => {
  let bytes = Uint8Array.fromLength(length(encoder))
  let pos = ref(0)
  for i in 0 to Array.length(encoder.bufs) - 1 {
    let buffer = encoder.bufs->Array.getUnsafe(i)
    bytes->setBytes(buffer, pos.contents)
    pos := pos.contents + TypedArray.length(buffer)
  }
  bytes->setBytes(written(encoder), pos.contents)
  bytes
}

/** Makes sure that `len` more bytes fit into the current buffer. */
let verifyLen = (encoder, len) => {
  let bufferLen = TypedArray.length(encoder.cbuf)
  if bufferLen - encoder.cpos < len {
    encoder.bufs->Array.push(written(encoder))
    encoder.cbuf = Uint8Array.fromLength(Math.Int.max(bufferLen, len) * 2)
    encoder.cpos = 0
  }
}

let write = (encoder, byte) => {
  let bufferLen = TypedArray.length(encoder.cbuf)
  if encoder.cpos === bufferLen {
    encoder.bufs->Array.push(encoder.cbuf)
    encoder.cbuf = Uint8Array.fromLength(bufferLen * 2)
    encoder.cpos = 0
  }
  let pos = encoder.cpos
  encoder.cbuf->setByte(pos, byte)
  encoder.cpos = pos + 1
}

let writeVarUint = (encoder, value) => {
  let num = ref(value)
  while num.contents > 127 {
    write(encoder, 128 ||| 127 &&& num.contents)
    num := num.contents >>> 7
  }
  write(encoder, 127 &&& num.contents)
}

let isNegativeZero = value => value !== 0. ? value < 0. : 1. /. value < 0.

/** `value` is an integer of at most 31 bits and a sign, which negative zero has too. */
let writeVarInt = (encoder, value) => {
  let isNegative = isNegativeZero(value)
  let num = Float.toInt(isNegative ? -.value : value)
  write(encoder, (num > 63 ? 128 : 0) ||| ((isNegative ? 64 : 0) ||| 63 &&& num))
  let num = ref(num >>> 6)
  while num.contents > 0 {
    write(encoder, (num.contents > 127 ? 128 : 0) ||| 127 &&& num.contents)
    num := num.contents >>> 7
  }
}

let writeUint8Array = (encoder, bytes) => {
  let bufferLen = TypedArray.length(encoder.cbuf)
  let cpos = encoder.cpos
  let length = TypedArray.length(bytes)
  let leftCopyLen = Math.Int.min(bufferLen - cpos, length)
  let rightCopyLen = length - leftCopyLen
  encoder.cbuf->setBytes(bytes->TypedArray.subarray(~start=0, ~end=leftCopyLen), cpos)
  encoder.cpos = cpos + leftCopyLen
  if rightCopyLen > 0 {
    encoder.bufs->Array.push(encoder.cbuf)
    encoder.cbuf = Uint8Array.fromLength(Math.Int.max(bufferLen * 2, rightCopyLen))
    encoder.cbuf->setBytes(bytes->TypedArray.subarray(~start=leftCopyLen), 0)
    encoder.cpos = rightCopyLen
  }
}

// Scratch space of `writeVarString`, as in lib0.
let stringBuffer = Uint8Array.fromLength(30000)

let writeVarString = (encoder, string) =>
  if String.length(string) < 10000 {
    let {written} = utf8Encoder->encodeInto(string, stringBuffer)
    writeVarUint(encoder, written)
    for i in 0 to written - 1 {
      write(encoder, stringBuffer->getByte(i))
    }
  } else {
    let bytes = utf8Encoder->encode(string)
    writeVarUint(encoder, TypedArray.length(bytes))
    writeUint8Array(encoder, bytes)
  }

let dataView = (encoder, len) => {
  verifyLen(encoder, len)
  let view = DataView.fromBuffer(
    TypedArray.buffer(encoder.cbuf),
    ~byteOffset=encoder.cpos,
    ~length=len,
  )
  encoder.cpos = encoder.cpos + len
  view
}

let floatTestBed = DataView.fromBuffer(ArrayBuffer.make(4))
let isFloat32 = num => {
  floatTestBed->DataView.setFloat32(0, num)
  floatTestBed->DataView.getFloat32(0) === num
}

let rec writeAny = (encoder, data) =>
  switch data {
  | String(string) =>
    write(encoder, 119)
    writeVarString(encoder, string)
  | Number(num) =>
    if Math.floor(num) === num && Math.abs(num) <= 2147483647. {
      write(encoder, 125)
      writeVarInt(encoder, num)
    } else if isFloat32(num) {
      write(encoder, 124)
      dataView(encoder, 4)->DataView.setFloat32(0, num, ~littleEndian=false)
    } else {
      write(encoder, 123)
      dataView(encoder, 8)->DataView.setFloat64(0, num, ~littleEndian=false)
    }
  | Null => write(encoder, 126)
  | Array(items) =>
    write(encoder, 117)
    writeVarUint(encoder, Array.length(items))
    for i in 0 to Array.length(items) - 1 {
      writeAny(encoder, items->Array.getUnsafe(i))
    }
  | Object(fields) =>
    write(encoder, 118)
    let keys = Dict.keysToArray(fields)
    writeVarUint(encoder, Array.length(keys))
    for i in 0 to Array.length(keys) - 1 {
      let key = keys->Array.getUnsafe(i)
      writeVarString(encoder, key)
      writeAny(encoder, fields->Dict.getUnsafe(key))
    }
  | Boolean(flag) => write(encoder, flag ? 120 : 121)
  | Undefined => write(encoder, 127)
  }
