(* A set in insertion order, of strings or of functions by identity: a JS [Set]. *)

type 'a t

external create : unit -> 'a t = "Set" [@@mel.new]
external of_array : 'a array -> 'a t = "Set" [@@mel.new]
external size : 'a t -> int = "size" [@@mel.get]
external add : 'a t -> 'a -> unit = "add" [@@mel.send]
external mem : 'a t -> 'a -> bool = "has" [@@mel.send]
external remove : 'a t -> 'a -> unit = "delete" [@@mel.send]
external iter : 'a t -> (('a -> unit)[@mel.uncurry]) -> unit = "forEach" [@@mel.send]
