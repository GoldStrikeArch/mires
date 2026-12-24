// lib0/decoding.js: the reader for what Encoder.res writes.

open Lib0

type t = {arr: Uint8Array.t, mutable pos: int}

let make = arr => {arr, pos: 0}

let readUint8 = decoder => {
  let pos = decoder.pos
  decoder.pos = pos + 1
  decoder.arr->getByte(pos)
}

/** The integers of this program are below 2^31: at most five groups of seven bits. */
let readGroups = (decoder, start, startShift) => {
  let num = ref(start)
  let shift = ref(startShift)
  let len = TypedArray.length(decoder.arr)
  let reading = ref(true)
  while reading.contents {
    if decoder.pos >= len {
      throw(Unexpected_end_of_array)
    }
    let r = readUint8(decoder)
    num := num.contents ||| (r &&& 127) << shift.contents
    shift := shift.contents + 7
    if r < 128 {
      reading := false
    } else if shift.contents > 28 {
      throw(Integer_out_of_range)
    }
  }
  num.contents
}

let readVarUint = decoder => readGroups(decoder, 0, 0)

/** Negative zero is a value of its own, hence a float. */
let readVarInt = decoder => {
  let r = readUint8(decoder)
  let sign = (r &&& 64) > 0 ? -1. : 1.
  let num = r &&& 63
  sign *. Int.toFloat((r &&& 128) === 0 ? num : readGroups(decoder, num, 6))
}

let checkLen = (decoder, len) =>
  if decoder.pos + len > TypedArray.length(decoder.arr) {
    throw(Unexpected_end_of_array)
  }

let readVarUint8Array = decoder => {
  let len = readVarUint(decoder)
  checkLen(decoder, len)
  let {arr, pos} = decoder
  decoder.pos = pos + len
  Uint8Array.fromBuffer(
    TypedArray.buffer(arr),
    ~byteOffset=TypedArray.byteOffset(arr) + pos,
    ~length=len,
  )
}

let readVarString = decoder => utf8Decoder->decode(readVarUint8Array(decoder))

let dataView = (decoder, len) => {
  checkLen(decoder, len)
  let {arr, pos} = decoder
  decoder.pos = pos + len
  DataView.fromBuffer(
    TypedArray.buffer(arr),
    ~byteOffset=TypedArray.byteOffset(arr) + pos,
    ~length=len,
  )
}

let rec readAny = decoder =>
  switch readUint8(decoder) {
  | 127 => Undefined
  | 126 => Null
  | 125 => Number(readVarInt(decoder))
  | 124 => Number(dataView(decoder, 4)->DataView.getFloat32(0, ~littleEndian=false))
  | 123 => Number(dataView(decoder, 8)->DataView.getFloat64(0, ~littleEndian=false))
  | 121 => Boolean(false)
  | 120 => Boolean(true)
  | 119 => String(readVarString(decoder))
  | 118 =>
    let len = readVarUint(decoder)
    let fields = Dict.make()
    for _ in 1 to len {
      let key = readVarString(decoder)
      fields->Dict.set(key, readAny(decoder))
    }
    Object(fields)
  | 117 =>
    let len = readVarUint(decoder)
    let items = []
    for _ in 1 to len {
      items->Array.push(readAny(decoder))
    }
    Array(items)
  | _ => throw(Unexpected_case)
  }
