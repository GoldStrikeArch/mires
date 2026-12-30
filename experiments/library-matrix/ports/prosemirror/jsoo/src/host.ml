(* The js_of_ocaml side of the boundary: the input is read in place through a class type, and the result is built from
   JS arrays and objects. *)

module Js = Js_of_ocaml.Js

class type input_js = object
  method seed : int Js.readonly_prop
  method salt : int Js.readonly_prop
  method blocks : int Js.readonly_prop
  method edits : int Js.readonly_prop
  method undo : int Js.readonly_prop
  method rounds : int Js.readonly_prop
  method burst : int Js.readonly_prop
  method expressions : Js.js_string Js.t Js.js_array Js.t Js.readonly_prop
  method probe : bool Js.t Js.readonly_prop
  method detail : bool Js.t Js.readonly_prop
end

type input = input_js Js.t

let seed (input : input) = input##.seed
let salt (input : input) = input##.salt
let blocks (input : input) = input##.blocks
let edits (input : input) = input##.edits
let undo (input : input) = input##.undo
let rounds (input : input) = input##.rounds
let burst (input : input) = input##.burst
let expressions (input : input) = Array.map Js.to_string (Js.to_array input##.expressions)
let probe (input : input) = Js.to_bool input##.probe
let detail (input : input) = Js.to_bool input##.detail

type js = Js.Unsafe.any

let null : js = Js.Unsafe.inject Js.null
let int (value : int) : js = Js.Unsafe.inject value
let bool value : js = Js.Unsafe.inject (Js.bool value)
let text (value : Text.t) : js = Js.Unsafe.inject value
let array (values : js array) : js = Js.Unsafe.inject (Js.array values)
let obj fields : js = Js.Unsafe.obj (Array.of_list fields)

let rec json : Json.t -> js = function
  | Null -> null
  | Bool value -> bool value
  | Number value -> int value
  | String value -> text value
  | Array items -> array (Array.map json items)
  | Object fields -> Js.Unsafe.obj (Array.map (fun (name, value) -> (name, json value)) (Name_map.to_array fields))
