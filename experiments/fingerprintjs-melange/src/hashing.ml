(* MurmurHash3 x64 128 in pure Melange OCaml using 32-bit Int32 lanes, matching
   FingerprintJS 5.2.0 / murmurHash3.js without raw JS kernel code. *)

open Host

type uint8_array
type text_encoder

external new_u8 : int -> uint8_array = "Uint8Array" [@@mel.new]
external u8_length : uint8_array -> int = "length" [@@mel.get]
external u8_get : uint8_array -> int -> int = "" [@@mel.get_index]
external u8_set : uint8_array -> int -> int -> unit = "" [@@mel.set_index]
external new_text_encoder : unit -> text_encoder = "TextEncoder" [@@mel.new]
external encode_utf8 : text_encoder -> string -> uint8_array = "encode" [@@mel.send]

type x64 = {
  mutable high : int32;
  mutable low : int32;
}

let x64 high low = { high; low }

let get_utf8_bytes (input : string) : uint8_array =
  let len = string_length input in
  let result = new_u8 len in
  let rec loop i =
    if i >= len then result
    else
      let code = char_code_at input i in
      if code > 127 then encode_utf8 (new_text_encoder ()) input
      else (
        u8_set result i code;
        loop (i + 1))
  in
  loop 0

let add (m : x64) (n : x64) =
  let m0 = Int32.shift_right_logical m.high 16 in
  let m1 = Int32.logand m.high 0xffffl in
  let m2 = Int32.shift_right_logical m.low 16 in
  let m3 = Int32.logand m.low 0xffffl in
  let n0 = Int32.shift_right_logical n.high 16 in
  let n1 = Int32.logand n.high 0xffffl in
  let n2 = Int32.shift_right_logical n.low 16 in
  let n3 = Int32.logand n.low 0xffffl in
  let o3 = Int32.add m3 n3 in
  let o2 = Int32.add (Int32.shift_right_logical o3 16) (Int32.add m2 n2) in
  let o3 = Int32.logand o3 0xffffl in
  let o1 = Int32.add (Int32.shift_right_logical o2 16) (Int32.add m1 n1) in
  let o2 = Int32.logand o2 0xffffl in
  let o0 =
    Int32.logand
      (Int32.add (Int32.shift_right_logical o1 16) (Int32.add m0 n0))
      0xffffl
  in
  let o1 = Int32.logand o1 0xffffl in
  m.high <- Int32.logor (Int32.shift_left o0 16) o1;
  m.low <- Int32.logor (Int32.shift_left o2 16) o3

let multiply (m : x64) (n : x64) =
  let m0 = Int32.shift_right_logical m.high 16 in
  let m1 = Int32.logand m.high 0xffffl in
  let m2 = Int32.shift_right_logical m.low 16 in
  let m3 = Int32.logand m.low 0xffffl in
  let n0 = Int32.shift_right_logical n.high 16 in
  let n1 = Int32.logand n.high 0xffffl in
  let n2 = Int32.shift_right_logical n.low 16 in
  let n3 = Int32.logand n.low 0xffffl in
  let o3 = Int32.mul m3 n3 in
  let o2 = Int32.add (Int32.shift_right_logical o3 16) (Int32.mul m2 n3) in
  let o3 = Int32.logand o3 0xffffl in
  let o1 = Int32.shift_right_logical o2 16 in
  let o2 = Int32.add (Int32.logand o2 0xffffl) (Int32.mul m3 n2) in
  let o1 = Int32.add o1 (Int32.shift_right_logical o2 16) in
  let o2 = Int32.logand o2 0xffffl in
  let o1 = Int32.add o1 (Int32.mul m1 n3) in
  let o0 = Int32.shift_right_logical o1 16 in
  let o1 = Int32.add (Int32.logand o1 0xffffl) (Int32.mul m2 n2) in
  let o0 = Int32.add o0 (Int32.shift_right_logical o1 16) in
  let o1 = Int32.add (Int32.logand o1 0xffffl) (Int32.mul m3 n1) in
  let o0 = Int32.add o0 (Int32.shift_right_logical o1 16) in
  let o1 = Int32.logand o1 0xffffl in
  let o0 =
    Int32.logand
      (Int32.add o0
         (Int32.add (Int32.mul m0 n3)
            (Int32.add (Int32.mul m1 n2)
               (Int32.add (Int32.mul m2 n1) (Int32.mul m3 n0)))))
      0xffffl
  in
  m.high <- Int32.logor (Int32.shift_left o0 16) o1;
  m.low <- Int32.logor (Int32.shift_left o2 16) o3

let rotl (m : x64) (bits : int) =
  let bits = bits mod 64 in
  let m0 = m.high in
  if bits = 0 then ()
  else if bits = 32 then (
    m.high <- m.low;
    m.low <- m0)
  else if bits < 32 then (
    m.high <-
      Int32.logor (Int32.shift_left m0 bits)
        (Int32.shift_right_logical m.low (32 - bits));
    m.low <-
      Int32.logor (Int32.shift_left m.low bits)
        (Int32.shift_right_logical m0 (32 - bits)))
  else
    let bits = bits - 32 in
    m.high <-
      Int32.logor (Int32.shift_left m.low bits)
        (Int32.shift_right_logical m0 (32 - bits));
    m.low <-
      Int32.logor (Int32.shift_left m0 bits)
        (Int32.shift_right_logical m.low (32 - bits))

let xor (m : x64) (n : x64) =
  m.high <- Int32.logxor m.high n.high;
  m.low <- Int32.logxor m.low n.low

let xor_byte (m : x64) (byte : int) (shift : int) =
  let value = Int32.of_int byte in
  if shift < 32 then m.low <- Int32.logxor m.low (Int32.shift_left value shift)
  else m.high <- Int32.logxor m.high (Int32.shift_left value (shift - 32))

let f1 = x64 0xff51afd7l 0xed558ccdl
let f2 = x64 0xc4ceb9fel 0x1a85ec53l
let c1 = x64 0x87c37b91l 0x114253d5l
let c2 = x64 0x4cf5ad43l 0x2745937fl
let m5 = x64 0l 5l
let n1 = x64 0l 0x52dce729l
let n2 = x64 0l 0x38495ab5l

let fmix (h : x64) =
  let shifted = x64 0l (Int32.shift_right_logical h.high 1) in
  xor h shifted;
  multiply h f1;
  shifted.low <- Int32.shift_right_logical h.high 1;
  xor h shifted;
  multiply h f2;
  shifted.low <- Int32.shift_right_logical h.high 1;
  xor h shifted

let u32_le (key : uint8_array) (i : int) : int32 =
  Int32.logor
    (Int32.of_int (u8_get key i))
    (Int32.logor
       (Int32.shift_left (Int32.of_int (u8_get key (i + 1))) 8)
       (Int32.logor
          (Int32.shift_left (Int32.of_int (u8_get key (i + 2))) 16)
          (Int32.shift_left (Int32.of_int (u8_get key (i + 3))) 24)))

let hex_digits = "0123456789abcdef"

let nibble_str (n : int32) (shift : int) : string =
  let d = Int32.to_int (Int32.logand (Int32.shift_right_logical n shift) 0xfl) in
  string_slice2 hex_digits d (d + 1)

let hex32 (n : int32) : string =
  nibble_str n 28 ^ nibble_str n 24 ^ nibble_str n 20 ^ nibble_str n 16
  ^ nibble_str n 12 ^ nibble_str n 8 ^ nibble_str n 4 ^ nibble_str n 0

let x64hash128_seed32 (input : string) (seed : int32) : string =
  let key = get_utf8_bytes input in
  let len = u8_length key in
  let length_val = x64 0l (Int32.of_int len) in
  let remainder = len mod 16 in
  let bytes = len - remainder in
  let h1 = x64 0l seed in
  let h2 = x64 0l seed in
  let k1 = x64 0l 0l in
  let k2 = x64 0l 0l in
  let i = ref 0 in
  while !i < bytes do
    let idx = !i in
    k1.high <- u32_le key (idx + 4);
    k1.low <- u32_le key idx;
    k2.high <- u32_le key (idx + 12);
    k2.low <- u32_le key (idx + 8);
    multiply k1 c1;
    rotl k1 31;
    multiply k1 c2;
    xor h1 k1;
    rotl h1 27;
    add h1 h2;
    multiply h1 m5;
    add h1 n1;
    multiply k2 c2;
    rotl k2 33;
    multiply k2 c1;
    xor h2 k2;
    rotl h2 31;
    add h2 h1;
    multiply h2 m5;
    add h2 n2;
    i := idx + 16
  done;
  k1.high <- 0l;
  k1.low <- 0l;
  k2.high <- 0l;
  k2.low <- 0l;
  let tail_k1 = if remainder - 1 < 7 then remainder - 1 else 7 in
  for offset = 0 to tail_k1 do
    xor_byte k1 (u8_get key (bytes + offset)) (offset * 8)
  done;
  for offset = 0 to remainder - 9 do
    xor_byte k2 (u8_get key (bytes + 8 + offset)) (offset * 8)
  done;
  if remainder > 8 then (
    multiply k2 c2;
    rotl k2 33;
    multiply k2 c1;
    xor h2 k2);
  if remainder > 0 then (
    multiply k1 c1;
    rotl k1 31;
    multiply k1 c2;
    xor h1 k1);
  xor h1 length_val;
  xor h2 length_val;
  add h1 h2;
  add h2 h1;
  fmix h1;
  fmix h2;
  add h1 h2;
  add h2 h1;
  hex32 h1.high ^ hex32 h1.low ^ hex32 h2.high ^ hex32 h2.low

let x64hash128_seed (input : string) (seed : int) : string =
  x64hash128_seed32 input (Int32.of_int seed)

let x64hash128 (input : string) : string = x64hash128_seed32 input 0l

let murmur (input : js) (seed : js) : js =
  let s =
    if is_undefined seed || is_null seed then 0l
    else
      let f = to_float seed in
      if is_finite f then
        let wrapped = mod_float f 4294967296.0 in
        let signed =
          if wrapped >= 2147483648.0 then wrapped -. 4294967296.0
          else if wrapped < -2147483648.0 then wrapped +. 4294967296.0
          else wrapped
        in
        Int32.of_float signed
      else 0l
  in
  of_string (x64hash128_seed32 (to_string input) s)
