(* The js_of_ocaml side of the boundary: the input is read in place through a class type, and a
   result row is a JS array of numbers and booleans. *)

open Js_of_ocaml

class type input_js = object
  method seed : int Js.readonly_prop
  method salt : Js.number Js.t Js.readonly_prop
  method maxEntries : int Js.readonly_prop
  method world : Js.number Js.t Js.readonly_prop
  method size : Js.number Js.t Js.readonly_prop
  method loads : int Js.js_array Js.t Js.readonly_prop
  method rounds : int Js.readonly_prop
  method inserts : int Js.readonly_prop
  method removes : int Js.readonly_prop
  method searches : int Js.readonly_prop
  method collides : int Js.readonly_prop
  method query : Js.number Js.t Js.readonly_prop
  method detail : bool Js.t Js.readonly_prop
end

type input = input_js Js.t

let seed (input : input) = input##.seed
let salt (input : input) = Js.float_of_number input##.salt
let max_entries (input : input) = input##.maxEntries
let world (input : input) = Js.float_of_number input##.world
let size (input : input) = Js.float_of_number input##.size
let loads (input : input) = Js.to_array input##.loads
let rounds (input : input) = input##.rounds
let inserts (input : input) = input##.inserts
let removes (input : input) = input##.removes
let searches (input : input) = input##.searches
let collides (input : input) = input##.collides
let query (input : input) = Js.float_of_number input##.query
let detail (input : input) = Js.to_bool input##.detail

type value = Js.Unsafe.any

let int (x : int) : value = Js.Unsafe.inject x
let float x : value = Js.Unsafe.inject (Js.number_of_float x)
let bool x : value = Js.Unsafe.inject (Js.bool x)

type output = value Js.js_array Js.t Js.js_array Js.t

let output () : output = new%js Js.array_empty
let emit (output : output) row = ignore (output##push (Js.array row))
