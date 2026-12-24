(* The Melange side of the boundary: the input is read in place through a [Js.t] object type, and
   the result is a JS array of int arrays. *)

type input =
  < seed : int
  ; salt : int
  ; keyStyle : string
  ; stride : int
  ; keys : int
  ; mapOps : int
  ; listOps : int
  ; keep : int
  ; detail : bool >
  Js.t

let seed (input : input) = input##seed
let salt (input : input) = input##salt
let key_style (input : input) = input##keyStyle
let stride (input : input) = input##stride
let keys (input : input) = input##keys
let map_ops (input : input) = input##mapOps
let list_ops (input : input) = input##listOps
let keep (input : input) = input##keep
let detail (input : input) = input##detail

type result = int array array

let result (rows : int array list) : result = Array.of_list rows
