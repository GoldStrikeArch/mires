(* The Melange side of the boundary: the input is read in place through a [Js.t] object type, and
   the result is made of JS arrays. *)

type input =
  < seed : int
  ; salt : int
  ; graphs : int
  ; nodes : int
  ; window : int
  ; dense : int
  ; labels : int
  ; rankdir : string
  ; nodesep : float
  ; ranksep : float
  ; detail : bool >
  Js.t

let seed (input : input) = input##seed
let salt (input : input) = input##salt
let graphs (input : input) = input##graphs
let nodes (input : input) = input##nodes
let window (input : input) = input##window
let dense (input : input) = input##dense
let labels (input : input) = input##labels
let rankdir (input : input) = input##rankdir
let nodesep (input : input) = input##nodesep
let ranksep (input : input) = input##ranksep
let detail (input : input) = input##detail

type value

external int : int -> value = "%identity"
external float : float -> value = "%identity"
external string : string -> value = "%identity"
external row : value Vec.t -> value = "%identity"
