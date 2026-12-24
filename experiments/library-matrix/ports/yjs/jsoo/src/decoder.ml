(* lib0/decoding.js: the reader for what [Encoder] writes. *)

open Js_of_ocaml

type t = { bytes : Byte_array.t; mutable pos : int }

let create bytes = { bytes; pos = 0 }

let read_uint8 decoder =
  let pos = decoder.pos in
  decoder.pos <- pos + 1;
  Byte_array.get decoder.bytes pos

(* The integers of this program are below 2^31: at most five groups of seven bits. *)
let read_groups decoder start start_shift =
  let num = ref start and shift = ref start_shift and reading = ref true in
  let length = Byte_array.length decoder.bytes in
  while !reading do
    if decoder.pos >= length then raise Value.Unexpected_end_of_array;
    let r = read_uint8 decoder in
    num := !num lor ((r land 127) lsl !shift);
    shift := !shift + 7;
    if r < 128 then reading := false else if !shift > 28 then raise Value.Integer_out_of_range
  done;
  !num

let read_var_uint decoder = read_groups decoder 0 0

(* Negative zero is a value of its own, hence a float. *)
let read_var_int decoder =
  let r = read_uint8 decoder in
  let sign = if r land 64 > 0 then -1. else 1. in
  let num = r land 63 in
  sign *. float_of_int (if r land 128 = 0 then num else read_groups decoder num 6)

(* The offset in the underlying buffer of the next [length] bytes, which are skipped. *)
let take decoder length =
  let pos = decoder.pos in
  if pos + length > Byte_array.length decoder.bytes then raise Value.Unexpected_end_of_array;
  decoder.pos <- pos + length;
  decoder.bytes##.byteOffset + pos

(* The arguments are read in this order; OCaml leaves the order of a call's arguments open. *)
let read_var_bytes decoder =
  let length = read_var_uint decoder in
  let offset = take decoder length in
  Byte_array.share decoder.bytes offset length

let read_var_string decoder = Byte_array.to_string (read_var_bytes decoder)
let read_var_text decoder : Value.text = Js.string (read_var_string decoder)

let view decoder length =
  let offset = take decoder length in
  Byte_array.view decoder.bytes offset length

let rec read_any decoder : Value.t =
  match read_uint8 decoder with
  | 127 -> Undefined
  | 126 -> Null
  | 125 -> Number (read_var_int decoder)
  | 124 -> Number (Byte_array.get_float32 (view decoder 4))
  | 123 -> Number (Byte_array.get_float64 (view decoder 8))
  | 121 -> Bool false
  | 120 -> Bool true
  | 119 -> String (read_var_text decoder)
  | 118 ->
      let length = read_var_uint decoder in
      let fields = Array.make length ("", Value.Undefined) in
      for i = 0 to length - 1 do
        let key = read_var_string decoder in
        let value = read_any decoder in
        fields.(i) <- (key, value)
      done;
      Object fields
  | 117 -> Array (read_anys decoder)
  | _ -> raise Value.Unexpected_case

and read_anys decoder =
  let length = read_var_uint decoder in
  let items = Array.make length Value.Undefined in
  for i = 0 to length - 1 do
    items.(i) <- read_any decoder
  done;
  items
