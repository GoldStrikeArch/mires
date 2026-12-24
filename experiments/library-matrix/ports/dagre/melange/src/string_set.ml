(* The JS [Set] of strings. *)

type t = string Js.Set.t

external create : unit -> t = "Set" [@@mel.new]
external of_vec : string Vec.t -> t = "Set" [@@mel.new]
external mem : t -> string -> bool = "has" [@@mel.send]
external add : t -> string -> unit = "add" [@@mel.send]
external remove : t -> string -> unit = "delete" [@@mel.send]

let to_vec (set : t) : string Vec.t = Js.Set.toArray set
