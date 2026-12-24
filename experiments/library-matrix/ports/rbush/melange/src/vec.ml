(* The growable array of the port: a JS array, through typed externals. [get] and [set] are
   unchecked: every caller's index is bounded by [length]. *)

type 'a t = 'a array

external create : unit -> 'a t = "Array" [@@mel.new]
external length : 'a t -> int = "length" [@@mel.get]
external get : 'a t -> int -> 'a = "%array_unsafe_get"
external set : 'a t -> int -> 'a -> unit = "%array_unsafe_set"
external push : 'a t -> 'a -> unit = "push" [@@mel.send]
external append : 'a t -> 'a array -> unit = "push" [@@mel.send] [@@mel.variadic]

(* The callers pop only when the array has an element. *)
external pop : 'a t -> 'a = "pop" [@@mel.send]
external slice : 'a t -> int -> int -> 'a t = "slice" [@@mel.send]
external copy : 'a t -> 'a t = "slice" [@@mel.send]

(* Removes and returns the tail. *)
external split_off : 'a t -> int -> 'a t = "splice" [@@mel.send]
external splice : 'a t -> int -> int -> unit = "splice" [@@mel.send]

(* By identity, -1 when absent. *)
external index_of : 'a t -> 'a -> int = "indexOf" [@@mel.send]
external sort : 'a t -> (('a -> 'a -> float)[@u]) -> unit = "sort" [@@mel.send]

let is_empty v = length v = 0
let last v = get v (length v - 1)
let sub v start count = slice v start (start + count)
let remove v index = splice v index 1
