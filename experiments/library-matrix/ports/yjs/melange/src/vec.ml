(* The growable array of the port: a JS array, through typed externals. [get] and [set] are
   unchecked: every caller's index is bounded by [length]. *)

type 'a t = 'a array

external create : unit -> 'a t = "Array" [@@mel.new]
external length : 'a t -> int = "length" [@@mel.get]
external set_length : 'a t -> int -> unit = "length" [@@mel.set]
external get : 'a t -> int -> 'a = "%array_unsafe_get"
external set : 'a t -> int -> 'a -> unit = "%array_unsafe_set"
external push : 'a t -> 'a -> unit = "push" [@@mel.send]

(* The callers pop only when the array has an element. *)
external pop : 'a t -> 'a = "pop" [@@mel.send]
external insert : 'a t -> int -> (_[@mel.as 0]) -> 'a -> unit = "splice" [@@mel.send]
external remove : 'a t -> int -> int -> unit = "splice" [@@mel.send]
external slice : 'a t -> int -> int -> 'a t = "slice" [@@mel.send]
external append : 'a t -> 'a t -> 'a t = "concat" [@@mel.send]
external sort : 'a t -> (('a -> 'a -> int)[@u]) -> unit = "sort" [@@mel.send]

let last v = get v (length v - 1)
