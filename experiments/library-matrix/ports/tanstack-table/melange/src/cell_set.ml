(* A set of defined and undefined values, for [uniqueCount]: the JS [Set] of the values that the
   cells hold, since it compares objects by identity. *)

type value
type t = value Js.Set.t

external text : string -> value = "%identity"
external number : float -> value = "%identity"
external undefined : value = "undefined"
external create : unit -> t = "Set" [@@mel.new]
external add : t -> value -> unit = "add" [@@mel.send]
external size : t -> int = "size" [@@mel.get]

let add set (cell : Cell.t) =
  add set
    (match cell with
    | Text value -> text value
    | Number value -> number value
    | Undefined | Unset -> undefined)
