(* lib0/encoding.js: a growing byte buffer, variable-length numbers and tagged plain values. *)

open Js_of_ocaml

type t = { mutable cpos : int; mutable cbuf : Byte_array.t; bufs : Byte_array.t Vec.t }

let create () = { cpos = 0; cbuf = Byte_array.create 100; bufs = Vec.create () }
let max_int (a : int) b = if a > b then a else b
let min_int (a : int) b = if a < b then a else b

let length encoder =
  let length = ref encoder.cpos in
  for i = 0 to Vec.length encoder.bufs - 1 do
    length := !length + Byte_array.length (Vec.get encoder.bufs i)
  done;
  !length

let written encoder = Byte_array.share encoder.cbuf 0 encoder.cpos

let to_bytes encoder =
  let bytes = Byte_array.create (length encoder) in
  let pos = ref 0 in
  for i = 0 to Vec.length encoder.bufs - 1 do
    let buffer = Vec.get encoder.bufs i in
    Byte_array.blit bytes buffer !pos;
    pos := !pos + Byte_array.length buffer
  done;
  Byte_array.blit bytes (written encoder) !pos;
  bytes

(* Makes sure that [length] more bytes fit into the current buffer. *)
let verify_length encoder length =
  let buffer_length = Byte_array.length encoder.cbuf in
  if buffer_length - encoder.cpos < length then begin
    Vec.push encoder.bufs (written encoder);
    encoder.cbuf <- Byte_array.create (max_int buffer_length length * 2);
    encoder.cpos <- 0
  end

let write encoder byte =
  let buffer_length = Byte_array.length encoder.cbuf in
  if encoder.cpos = buffer_length then begin
    Vec.push encoder.bufs encoder.cbuf;
    encoder.cbuf <- Byte_array.create (buffer_length * 2);
    encoder.cpos <- 0
  end;
  let pos = encoder.cpos in
  Byte_array.set encoder.cbuf pos byte;
  encoder.cpos <- pos + 1

let write_var_uint encoder num =
  let num = ref num in
  while !num > 127 do
    write encoder (128 lor (127 land !num));
    num := !num lsr 7
  done;
  write encoder (127 land !num)

let is_negative_zero num = if num <> 0. then num < 0. else 1. /. num < 0.

(* [value] is an integer of at most 31 bits and a sign, which negative zero has too. *)
let write_var_int encoder value =
  let is_negative = is_negative_zero value in
  let num = int_of_float (if is_negative then -.value else value) in
  write encoder ((if num > 63 then 128 else 0) lor (if is_negative then 64 else 0) lor (63 land num));
  let num = ref (num lsr 6) in
  while !num > 0 do
    write encoder ((if !num > 127 then 128 else 0) lor (127 land !num));
    num := !num lsr 7
  done

let write_bytes encoder bytes =
  let buffer_length = Byte_array.length encoder.cbuf and cpos = encoder.cpos in
  let length = Byte_array.length bytes in
  let left = min_int (buffer_length - cpos) length in
  let right = length - left in
  Byte_array.blit encoder.cbuf (Byte_array.sub bytes 0 left) cpos;
  encoder.cpos <- cpos + left;
  if right > 0 then begin
    Vec.push encoder.bufs encoder.cbuf;
    encoder.cbuf <- Byte_array.create (max_int (buffer_length * 2) right);
    Byte_array.blit encoder.cbuf (Byte_array.sub bytes left length) 0;
    encoder.cpos <- right
  end

(* An OCaml string holds its UTF-8 bytes. *)
let write_var_string encoder string =
  let length = String.length string in
  write_var_uint encoder length;
  if length < 10000 then
    for i = 0 to length - 1 do
      write encoder (Char.code (String.unsafe_get string i))
    done
  else write_bytes encoder (Byte_array.of_string string)

let write_var_text encoder (text : Value.text) = write_var_string encoder (Js.to_string text)

let view encoder length =
  verify_length encoder length;
  let view = Byte_array.view encoder.cbuf encoder.cpos length in
  encoder.cpos <- encoder.cpos + length;
  view

let float_test_bed = Byte_array.view (Byte_array.create 4) 0 4

let is_float32 num =
  Byte_array.set_float32 float_test_bed num;
  Byte_array.get_float32 float_test_bed = num

let rec write_any encoder (data : Value.t) =
  match data with
  | String text ->
      write encoder 119;
      write_var_text encoder text
  | Number num ->
      if Float.floor num = num && Float.abs num <= 2147483647. then begin
        write encoder 125;
        write_var_int encoder num
      end
      else if is_float32 num then begin
        write encoder 124;
        Byte_array.set_float32 (view encoder 4) num
      end
      else begin
        write encoder 123;
        Byte_array.set_float64 (view encoder 8) num
      end
  | Null -> write encoder 126
  | Array items ->
      write encoder 117;
      let length = Array.length items in
      write_var_uint encoder length;
      for i = 0 to length - 1 do
        write_any encoder (Array.unsafe_get items i)
      done
  | Object fields ->
      write encoder 118;
      let length = Array.length fields in
      write_var_uint encoder length;
      for i = 0 to length - 1 do
        let key, value = Array.unsafe_get fields i in
        write_var_string encoder key;
        write_any encoder value
      done
  | Bool flag -> write encoder (if flag then 120 else 121)
  | Undefined -> write encoder 127
