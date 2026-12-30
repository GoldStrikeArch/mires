// Incremental decoders from UTF-16 and UTF-8 chunks to code points. Both keep a character that is
// cut at the end of a chunk and drop byte order marks. They return the number of code points written
// to `target`.

let byteOrderMark = 0xfeff

module Utf16 = {
  type t = {mutable interim: option<int>}

  let make = () => {interim: None}

  let isHighSurrogate = unit => unit >= 0xd800 && unit <= 0xdbff
  let isLowSurrogate = unit => unit >= 0xdc00 && unit <= 0xdfff

  let join = (high, low) => (high - 0xd800) * 0x400 + low - 0xdc00 + 0x10000

  // Unpaired surrogates pass through.
  let decode = (decoder, input, start, end, target) => {
    let size = ref(0)
    let i = ref(start)
    let put = codepoint => {
      target->TypedArray.set(size.contents, codepoint)
      size := size.contents + 1
    }
    let next = () => {
      let unit = input->String.charCodeAtUnsafe(i.contents)
      i := i.contents + 1
      unit
    }
    let putPair = (high, second) =>
      if isLowSurrogate(second) {
        put(join(high, second))
      } else {
        put(high)
        put(second)
      }

    switch decoder.interim {
    | Some(high) if start < end =>
      decoder.interim = None
      putPair(high, next())
    | _ => ()
    }
    while i.contents < end {
      let unit = next()
      if isHighSurrogate(unit) {
        if i.contents < end {
          putPair(unit, next())
        } else {
          decoder.interim = Some(unit)
        }
      } else if unit !== byteOrderMark {
        put(unit)
      }
    }
    size.contents
  }
}

module Utf8 = {
  type t = {interim: Uint8Array.t}

  let make = () => {interim: Uint8Array.fromLength(3)}

  let isContinuation = byte => (byte &&& 0xc0) === 0x80

  // The length of a sequence by its first byte; 4 for anything that is not 2 or 3.
  let sequenceLength = byte =>
    if (byte &&& 0xe0) === 0xc0 {
      2
    } else if (byte &&& 0xf0) === 0xe0 {
      3
    } else {
      4
    }

  // Whether a sequence of `length` bytes may encode the code point.
  let isValid = (codepoint, length) =>
    switch length {
    | 2 => codepoint >= 0x80
    | 3 =>
      codepoint >= 0x800 &&
      (codepoint < 0xd800 || codepoint > 0xdfff) &&
      codepoint !== byteOrderMark
    | _ => codepoint >= 0x10000 && codepoint <= 0x10ffff
    }

  let append = (codepoint, byte) => codepoint << 6 ||| byte &&& 0x3f

  // Malformed sequences are skipped.
  let decode = ({interim}, input: Uint8Array.t, start, end, target) => {
    let size = ref(0)
    let i = ref(start)
    let put = codepoint => {
      target->TypedArray.set(size.contents, codepoint)
      size := size.contents + 1
    }
    let isAscii = i => input->Ints.get(i) < 0x80
    let continues = () => i.contents < end && isContinuation(input->Ints.get(i.contents))
    let isCut = ref(false)

    let first = interim->Ints.get(0)
    if start < end && first !== 0 {
      let length = sequenceLength(first)
      let codepoint = ref(first &&& 0x7f >> length)
      // The original looks for the end of the kept bytes by their payload, so it also stops at a
      // continuation byte 0x80 and then expects one byte too many.
      let position = ref(1)
      while position.contents < 3 && (interim->Ints.get(position.contents) &&& 0x3f) !== 0 {
        codepoint := codepoint.contents->append(interim->Ints.get(position.contents))
        position := position.contents + 1
      }
      let missing = ref(length - position.contents)
      while missing.contents > 0 && continues() {
        let byte = input->Ints.get(i.contents)
        interim->TypedArray.set(position.contents, byte)
        codepoint := codepoint.contents->append(byte)
        position := position.contents + 1
        i := i.contents + 1
        missing := missing.contents - 1
      }
      if missing.contents > 0 && i.contents >= end {
        isCut := true
      } else {
        if missing.contents <= 0 {
          if isValid(codepoint.contents, length) {
            put(codepoint.contents)
          } else if length === 2 {
            i := i.contents - 1
          }
        }
        interim->TypedArray.fillAll(0)->ignore
      }
    }

    while !isCut.contents && i.contents < end {
      // ASCII, four at a time.
      while (
        i.contents < end - 4 &&
        isAscii(i.contents) &&
        isAscii(i.contents + 1) &&
        isAscii(i.contents + 2) &&
        isAscii(i.contents + 3)
      ) {
        for _ in 1 to 4 {
          put(input->Ints.get(i.contents))
          i := i.contents + 1
        }
      }
      let sequence = i.contents
      let first = input->Ints.get(sequence)
      i := i.contents + 1
      if first < 0x80 {
        put(first)
      } else if first >= 0xc0 && first < 0xf8 {
        let length = sequenceLength(first)
        let codepoint = ref(first &&& 0x7f >> length)
        while i.contents < sequence + length && continues() {
          codepoint := codepoint.contents->append(input->Ints.get(i.contents))
          i := i.contents + 1
        }
        if i.contents < sequence + length {
          // A sequence that ends early is skipped; one that is cut by the end of the chunk is kept.
          if i.contents >= end {
            interim->Ints.setAll(input->TypedArray.subarray(~start=sequence, ~end))
          }
        } else if isValid(codepoint.contents, length) {
          put(codepoint.contents)
        } else if length === 2 {
          i := i.contents - 1
        }
      }
    }
    size.contents
  }
}
