(* The js_of_ocaml side of the boundary: the input is read in place through a class type, and the
   result is a JS array of JS arrays. *)

open Js_of_ocaml

class type input_js = object
  method seed : int Js.readonly_prop
  method salt : int Js.readonly_prop
  method keyStyle : Js.js_string Js.t Js.readonly_prop
  method stride : int Js.readonly_prop
  method keys : int Js.readonly_prop
  method mapOps : int Js.readonly_prop
  method listOps : int Js.readonly_prop
  method keep : int Js.readonly_prop
  method detail : bool Js.t Js.readonly_prop
end

type input = input_js Js.t

let seed (input : input) = input##.seed
let salt (input : input) = input##.salt
let key_style (input : input) = Js.to_string input##.keyStyle
let stride (input : input) = input##.stride
let keys (input : input) = input##.keys
let map_ops (input : input) = input##.mapOps
let list_ops (input : input) = input##.listOps
let keep (input : input) = input##.keep
let detail (input : input) = Js.to_bool input##.detail

type result = int Js.js_array Js.t Js.js_array Js.t

let result (rows : int array list) : result = Js.array (Array.of_list (List.map Js.array rows))
