(* The js_of_ocaml side of the boundary: the input is read in place through a class type, and the
   result is built from JS arrays. *)

open Js_of_ocaml

class type input_js = object
  method seed : int Js.readonly_prop
  method salt : int Js.readonly_prop
  method peers : int Js.readonly_prop
  method edits : int Js.readonly_prop
  method syncEvery : int Js.readonly_prop
  method keys : int Js.readonly_prop
  method detail : bool Js.t Js.readonly_prop
end

type input = input_js Js.t

let seed (input : input) = input##.seed
let salt (input : input) = input##.salt
let peers (input : input) = input##.peers
let edits (input : input) = input##.edits
let sync_every (input : input) = input##.syncEvery
let keys (input : input) = input##.keys
let detail (input : input) = Js.to_bool input##.detail

type js = Js.Unsafe.any

let int (x : int) : js = Js.Unsafe.inject x
let text (x : Value.text) : js = Js.Unsafe.inject x
let string x = text (Js.string x)
let array (items : js array) : js = Js.Unsafe.inject (Js.array items)

let rec value : Value.t -> js = function
  | Undefined -> Js.Unsafe.inject Js.undefined
  | Null -> Js.Unsafe.inject Js.null
  | Bool flag -> Js.Unsafe.inject (Js.bool flag)
  | Number num -> Js.Unsafe.inject (Js.number_of_float num)
  | String string -> text string
  | Array items -> array (Array.map value items)
  | Object fields -> Js.Unsafe.obj (Array.map (fun (key, field) -> (key, value field)) fields)

type output = js Js.js_array Js.t

let output () : output = new%js Js.array_empty
let emit (output : output) row = ignore (output##push (array row))
