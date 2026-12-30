(* The Melange side of the boundary: the input is read in place through a [Js.t] object type, and the result is built
   from JS arrays and objects. *)

type input =
  < seed : int
  ; salt : int
  ; blocks : int
  ; edits : int
  ; undo : int
  ; rounds : int
  ; burst : int
  ; expressions : string array
  ; probe : bool
  ; detail : bool >
  Js.t

let seed (input : input) = input##seed
let salt (input : input) = input##salt
let blocks (input : input) = input##blocks
let edits (input : input) = input##edits
let undo (input : input) = input##undo
let rounds (input : input) = input##rounds
let burst (input : input) = input##burst
let expressions (input : input) = input##expressions
let probe (input : input) = input##probe
let detail (input : input) = input##detail

type js

external null : js = "null"
external int : int -> js = "%identity"
external bool : bool -> js = "%identity"
external text : Text.t -> js = "%identity"
external array : js array -> js = "%identity"
external of_dict : js Js.Dict.t -> js = "%identity"

let obj fields = of_dict (Js.Dict.fromList fields)

let rec json : Json.t -> js = function
  | Null -> null
  | Bool value -> bool value
  | Number value -> int value
  | String value -> text value
  | Array items -> array (Array.map json items)
  | Object fields ->
      of_dict (Js.Dict.fromArray (Array.map (fun (name, value) -> (name, json value)) (Name_map.to_array fields)))
