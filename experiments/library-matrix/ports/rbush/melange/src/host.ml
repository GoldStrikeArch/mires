(* The Melange side of the boundary: the input is read in place through a [Js.t] object type, and
   a result row is a JS array of numbers and booleans. *)

type input =
  < seed : int
  ; salt : float
  ; maxEntries : int
  ; world : float
  ; size : float
  ; loads : int array
  ; rounds : int
  ; inserts : int
  ; removes : int
  ; searches : int
  ; collides : int
  ; query : float
  ; detail : bool >
  Js.t

let seed (input : input) = input##seed
let salt (input : input) = input##salt
let max_entries (input : input) = input##maxEntries
let world (input : input) = input##world
let size (input : input) = input##size
let loads (input : input) = input##loads
let rounds (input : input) = input##rounds
let inserts (input : input) = input##inserts
let removes (input : input) = input##removes
let searches (input : input) = input##searches
let collides (input : input) = input##collides
let query (input : input) = input##query
let detail (input : input) = input##detail

type value

external int : int -> value = "%identity"
external float : float -> value = "%identity"
external bool : bool -> value = "%identity"

type output = value array Vec.t

let output () : output = Vec.create ()
let emit (output : output) row = Vec.push output row
