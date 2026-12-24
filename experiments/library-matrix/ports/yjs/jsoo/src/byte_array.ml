(* Byte arrays: [Uint8Array] and [DataView] through js_of_ocaml's typed bindings. [get] and [set]
   are unchecked, as in JS. *)

open Js_of_ocaml

type t = Typed_array.uint8Array Js.t

let create length : t = new%js Typed_array.uint8Array length
let of_array bytes : t = new%js Typed_array.uint8Array_fromArray (Js.array bytes)
let length (bytes : t) = bytes##.length
let get (bytes : t) index = Typed_array.unsafe_get bytes index
let set (bytes : t) index byte = Typed_array.set bytes index byte

(* [length] bytes of the memory of [bytes], from [offset] of its underlying buffer. *)
let share (bytes : t) offset length : t =
  new%js Typed_array.uint8Array_inBuffer bytes##.buffer offset length

let blit (target : t) (source : t) offset = target##set_fromTypedArray source offset
let sub (bytes : t) start stop : t = bytes##subarray start stop

(* The bytes of an OCaml string. *)
let of_string string : t = Typed_array.Bytes.to_uint8Array (Bytes.of_string string)
let to_string (bytes : t) = Typed_array.String.of_uint8Array bytes

type view = Typed_array.dataView Js.t

let view (bytes : t) offset length : view =
  new%js Typed_array.dataView_inBuffer bytes##.buffer offset length

let get_float32 (view : view) = Js.float_of_number (view##getFloat32_ 0 Js._false)
let get_float64 (view : view) = Js.float_of_number (view##getFloat64_ 0 Js._false)
let set_float32 (view : view) num = view##setFloat32_ 0 (Js.number_of_float num) Js._false
let set_float64 (view : view) num = view##setFloat64_ 0 (Js.number_of_float num) Js._false
