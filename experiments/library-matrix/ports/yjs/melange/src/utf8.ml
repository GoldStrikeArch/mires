(* The host's UTF-8 codecs, as lib0 uses them. *)

type encoder
type decoder
type result = { written : int }
type options = { fatal : bool; ignoreBOM : bool }

external make_encoder : unit -> encoder = "TextEncoder" [@@mel.new]
external make_decoder : string -> options -> decoder = "TextDecoder" [@@mel.new]
external encode_with : encoder -> string -> Bytes_js.t = "encode" [@@mel.send]
external encode_into : encoder -> string -> Bytes_js.t -> result = "encodeInto" [@@mel.send]
external decode_with : decoder -> Bytes_js.t -> string = "decode" [@@mel.send]

let encoder = make_encoder ()
let decoder = make_decoder "utf-8" { fatal = true; ignoreBOM = true }
let encode string = encode_with encoder string

(* Returns the number of bytes written. *)
let into string bytes = (encode_into encoder string bytes).written
let decode bytes = decode_with decoder bytes
