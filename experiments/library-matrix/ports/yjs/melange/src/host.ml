(* The Melange side of the boundary: the input is read in place through a [Js.t] object type, and
   the result is built from JS arrays. *)

type input =
  < seed : int
  ; salt : int
  ; peers : int
  ; edits : int
  ; syncEvery : int
  ; keys : int
  ; detail : bool >
  Js.t

let seed (input : input) = input##seed
let salt (input : input) = input##salt
let peers (input : input) = input##peers
let edits (input : input) = input##edits
let sync_every (input : input) = input##syncEvery
let keys (input : input) = input##keys
let detail (input : input) = input##detail

type js

external int : int -> js = "%identity"
external float : float -> js = "%identity"
external bool : bool -> js = "%identity"
external string : string -> js = "%identity"
external array : js Vec.t -> js = "%identity"
external dict : js Js.Dict.t -> js = "%identity"
external null : js = "null"
external undefined : js = "undefined"

let rec value : Value.t -> js = function
  | Undefined -> undefined
  | Null -> null
  | Bool flag -> bool flag
  | Number num -> float num
  | String text -> string text
  | Array items ->
      let result = Vec.create () in
      for i = 0 to Vec.length items - 1 do
        Vec.push result (value (Vec.get items i))
      done;
      array result
  | Object fields ->
      let result = Js.Dict.empty () in
      for i = 0 to Vec.length fields - 1 do
        let key, field = Vec.get fields i in
        Js.Dict.set result key (value field)
      done;
      dict result
