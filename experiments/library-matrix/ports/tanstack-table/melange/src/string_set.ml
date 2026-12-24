(* The JS [Set] of strings. *)

type t = string Js.Set.t

external create : unit -> t = "Set" [@@mel.new]
external mem : t -> string -> bool = "has" [@@mel.send]
external add : t -> string -> unit = "add" [@@mel.send]
