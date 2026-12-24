(* The js_of_ocaml side of the boundary: the input is read in place through a class type, and the
   result is made of JS arrays, strings and numbers. *)

open Js_of_ocaml

class type input_js = object
  method seed : int Js.readonly_prop
  method salt : int Js.readonly_prop
  method rows : int Js.readonly_prop
  method pageSize : int Js.readonly_prop
  method repeat : int Js.readonly_prop
  method script : Js.js_string Js.t Js.js_array Js.t Js.readonly_prop
  method detail : bool Js.t Js.readonly_prop
end

type input = input_js Js.t

let seed (input : input) = input##.seed
let salt (input : input) = input##.salt
let rows (input : input) = input##.rows
let page_size (input : input) = input##.pageSize
let repeat (input : input) = input##.repeat
let script (input : input) = Array.map Js.to_string (Js.to_array input##.script)
let detail (input : input) = Js.to_bool input##.detail

type json = Js.Unsafe.any

let string text : json = Js.Unsafe.inject (Js.string text)
let int (number : int) : json = Js.Unsafe.inject number
let float number : json = Js.Unsafe.inject (Js.float number)
let null : json = Js.Unsafe.inject Js.null
let array (items : json Vec.t) : json = Js.Unsafe.inject (Js.array (Vec.to_array items))
