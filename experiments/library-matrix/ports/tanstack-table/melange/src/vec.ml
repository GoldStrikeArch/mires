(* The growable array of the port: a JS array, through typed externals. [get] and [set] are
   unchecked: every caller's index is bounded by [length]. *)

type 'a t = 'a array

external create : unit -> 'a t = "Array" [@@mel.new]
external length : 'a t -> int = "length" [@@mel.get]
external get : 'a t -> int -> 'a = "%array_unsafe_get"
external set : 'a t -> int -> 'a -> unit = "%array_unsafe_set"
external push : 'a t -> 'a -> unit = "push" [@@mel.send]
external slice : 'a t -> int -> int -> 'a t = "slice" [@@mel.send]
external copy : 'a t -> 'a t = "slice" [@@mel.send]
external sort : 'a t -> (('a -> 'a -> int)[@mel.uncurry]) -> unit = "sort" [@@mel.send]
external iter : 'a t -> (('a -> unit)[@mel.uncurry]) -> unit = "forEach" [@@mel.send]
external exists : 'a t -> (('a -> bool)[@mel.uncurry]) -> bool = "some" [@@mel.send]

let singleton x : 'a t = [| x |]
let is_empty v = length v = 0
