(* The Melange side of the boundary: the input is read in place through a [Js.t] object type, and
   the result is made of JSON values. *)

type input =
  < seed : int
  ; salt : int
  ; rows : int
  ; pageSize : int
  ; repeat : int
  ; script : string array
  ; detail : bool >
  Js.t

let seed (input : input) = input##seed
let salt (input : input) = input##salt
let rows (input : input) = input##rows
let page_size (input : input) = input##pageSize
let repeat (input : input) = input##repeat
let script (input : input) = input##script
let detail (input : input) = input##detail

type json = Js.Json.t

external string : string -> json = "%identity"
external int : int -> json = "%identity"
external float : float -> json = "%identity"
external array : json Vec.t -> json = "%identity"

let null : json = Js.Json.null
