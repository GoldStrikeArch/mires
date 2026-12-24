(* The JS [Map] with string keys. *)

type 'a t = (string, 'a) Js.Map.t

external create : unit -> 'a t = "Map" [@@mel.new]
external set : 'a t -> string -> 'a -> unit = "set" [@@mel.send]

external find_opt : 'a t -> string -> 'a option = "get"
[@@mel.send] [@@mel.return { undefined_to_opt }]

external size : 'a t -> int = "size" [@@mel.get]

let is_empty map = size map = 0
