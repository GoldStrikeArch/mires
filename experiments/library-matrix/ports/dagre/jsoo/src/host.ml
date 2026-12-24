(* The js_of_ocaml side of the boundary: the input is read in place through a class type, and the
   result is made of JS arrays. *)

open Js_of_ocaml

class type input_js = object
  method seed : int Js.readonly_prop
  method salt : int Js.readonly_prop
  method graphs : int Js.readonly_prop
  method nodes : int Js.readonly_prop
  method window : int Js.readonly_prop
  method dense : int Js.readonly_prop
  method labels : int Js.readonly_prop
  method rankdir : Js.js_string Js.t Js.readonly_prop
  method nodesep : Js.number Js.t Js.readonly_prop
  method ranksep : Js.number Js.t Js.readonly_prop
  method detail : bool Js.t Js.readonly_prop
end

type input = input_js Js.t

let seed (input : input) = input##.seed
let salt (input : input) = input##.salt
let graphs (input : input) = input##.graphs
let nodes (input : input) = input##.nodes
let window (input : input) = input##.window
let dense (input : input) = input##.dense
let labels (input : input) = input##.labels
let rankdir (input : input) = Js.to_string input##.rankdir
let nodesep (input : input) = Js.float_of_number input##.nodesep
let ranksep (input : input) = Js.float_of_number input##.ranksep
let detail (input : input) = Js.to_bool input##.detail

type value = Js.Unsafe.any

let int (x : int) : value = Js.Unsafe.inject x
let float x : value = Js.Unsafe.inject (Js.number_of_float x)
let string x : value = Js.Unsafe.inject (Js.string x)

let row (values : value Vec.t) : value =
  Js.Unsafe.inject (Js.array (Array.sub values.data 0 values.length))
