(* Text that positions count into, in UTF-16 units: a JS string, as OCaml's own strings hold UTF-8. *)

open Js_of_ocaml

type t = Js.js_string Js.t

let of_string = Js.string
let to_string = Js.to_string
let empty = of_string ""
let of_unit unit : t = Js.string_constr##fromCharCode unit
let length (text : t) = text##.length
let unit_at (text : t) i = int_of_float (Js.to_float (text##charCodeAt i))
let slice (text : t) start stop = text##slice start stop
let quote (text : t) = Js._JSON##stringify text
let equal (a : t) (b : t) = Js.strict_equals a b
let append (a : t) (b : t) = a##concat b
let concat separator (texts : t array) : t = (Js.array texts)##join separator
let is_empty text = length text = 0
let is_high_surrogate unit = unit land 0xfc00 = 0xd800
let is_low_surrogate unit = unit land 0xfc00 = 0xdc00
