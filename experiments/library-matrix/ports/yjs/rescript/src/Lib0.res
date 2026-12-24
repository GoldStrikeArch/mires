// What the encoder and the decoder of lib0 share: plain values, bytes and the host's text codecs.

/** A plain value of a document. The variant is untagged: a value is the JS value itself. */
@unboxed
type rec any =
  | @as(undefined) Undefined
  | @as(null) Null
  | Boolean(bool)
  | Number(float)
  | String(string)
  | Array(array<any>)
  | Object(dict<any>)

@get_index external getByte: (Uint8Array.t, int) => int = ""
@set_index external setByte: (Uint8Array.t, int, int) => unit = ""
@send external setBytes: (Uint8Array.t, Uint8Array.t, int) => unit = "set"

exception Unexpected_end_of_array
exception Integer_out_of_range
exception Unexpected_case

// Host text codecs, as lib0 uses them.
type textEncoder
type encodeResult = {written: int}
@new external makeTextEncoder: unit => textEncoder = "TextEncoder"
@send external encode: (textEncoder, string) => Uint8Array.t = "encode"
@send external encodeInto: (textEncoder, string, Uint8Array.t) => encodeResult = "encodeInto"
type textDecoder
type textDecoderOptions = {fatal: bool, ignoreBOM: bool}
@new external makeTextDecoder: (string, textDecoderOptions) => textDecoder = "TextDecoder"
@send external decode: (textDecoder, Uint8Array.t) => string = "decode"

let utf8Encoder = makeTextEncoder()
let utf8Decoder = makeTextDecoder("utf-8", {fatal: true, ignoreBOM: true})
