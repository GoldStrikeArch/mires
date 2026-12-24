(* lib0/encoding.js: a growing byte buffer, variable-length numbers and tagged plain values. *)

module Bytes = Bytes_js

type t = { mutable cpos : int; mutable cbuf : Bytes.t; bufs : Bytes.t Vec.t }

let create () = { cpos = 0; cbuf = Bytes.create 100; bufs = Vec.create () }
let max_int (a : int) b = if a > b then a else b
let min_int (a : int) b = if a < b then a else b

let length encoder =
  let length = ref encoder.cpos in
  for i = 0 to Vec.length encoder.bufs - 1 do
    length := !length + Bytes.length (Vec.get encoder.bufs i)
  done;
  !length

let written encoder = Bytes.view (Bytes.buffer encoder.cbuf) 0 encoder.cpos

let to_bytes encoder =
  let bytes = Bytes.create (length encoder) in
  let pos = ref 0 in
  for i = 0 to Vec.length encoder.bufs - 1 do
    let buffer = Vec.get encoder.bufs i in
    Bytes.blit bytes buffer !pos;
    pos := !pos + Bytes.length buffer
  done;
  Bytes.blit bytes (written encoder) !pos;
  bytes

(* Makes sure that [length] more bytes fit into the current buffer. *)
let verify_length encoder length =
  let buffer_length = Bytes.length encoder.cbuf in
  if buffer_length - encoder.cpos < length then begin
    Vec.push encoder.bufs (written encoder);
    encoder.cbuf <- Bytes.create (max_int buffer_length length * 2);
    encoder.cpos <- 0
  end

let write encoder byte =
  let buffer_length = Bytes.length encoder.cbuf in
  if encoder.cpos = buffer_length then begin
    Vec.push encoder.bufs encoder.cbuf;
    encoder.cbuf <- Bytes.create (buffer_length * 2);
    encoder.cpos <- 0
  end;
  let pos = encoder.cpos in
  Bytes.set encoder.cbuf pos byte;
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
  let buffer_length = Bytes.length encoder.cbuf and cpos = encoder.cpos in
  let length = Bytes.length bytes in
  let left = min_int (buffer_length - cpos) length in
  let right = length - left in
  Bytes.blit encoder.cbuf (Bytes.sub bytes 0 left) cpos;
  encoder.cpos <- cpos + left;
  if right > 0 then begin
    Vec.push encoder.bufs encoder.cbuf;
    encoder.cbuf <- Bytes.create (max_int (buffer_length * 2) right);
    Bytes.blit encoder.cbuf (Bytes.sub bytes left length) 0;
    encoder.cpos <- right
  end

(* Scratch space of [write_var_string], as in lib0. *)
let string_buffer = Bytes.create 30000

let write_var_string encoder string =
  if String.length string < 10000 then begin
    let written = Utf8.into string string_buffer in
    write_var_uint encoder written;
    for i = 0 to written - 1 do
      write encoder (Bytes.get string_buffer i)
    done
  end
  else begin
    let bytes = Utf8.encode string in
    write_var_uint encoder (Bytes.length bytes);
    write_bytes encoder bytes
  end

let view encoder length =
  verify_length encoder length;
  let view = Bytes.View.create (Bytes.buffer encoder.cbuf) encoder.cpos length in
  encoder.cpos <- encoder.cpos + length;
  view

let float_test_bed = Bytes.View.create (Bytes.buffer (Bytes.create 4)) 0 4

let is_float32 num =
  Bytes.View.set_float32 float_test_bed 0 num false;
  Bytes.View.get_float32 float_test_bed 0 false = num

let rec write_any encoder (data : Value.t) =
  match data with
  | String string ->
      write encoder 119;
      write_var_string encoder string
  | Number num ->
      if Js.Math.floor_float num = num && Js.Math.abs_float num <= 2147483647. then begin
        write encoder 125;
        write_var_int encoder num
      end
      else if is_float32 num then begin
        write encoder 124;
        Bytes.View.set_float32 (view encoder 4) 0 num false
      end
      else begin
        write encoder 123;
        Bytes.View.set_float64 (view encoder 8) 0 num false
      end
  | Null -> write encoder 126
  | Array items ->
      write encoder 117;
      let length = Vec.length items in
      write_var_uint encoder length;
      for i = 0 to length - 1 do
        write_any encoder (Vec.get items i)
      done
  | Object fields ->
      write encoder 118;
      let length = Vec.length fields in
      write_var_uint encoder length;
      for i = 0 to length - 1 do
        let key, value = Vec.get fields i in
        write_var_string encoder key;
        write_any encoder value
      done
  | Bool flag -> write encoder (if flag then 120 else 121)
  | Undefined -> write encoder 127
