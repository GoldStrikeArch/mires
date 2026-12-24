(* A set of records by identity, or of keys: a JS [Set]. *)

type 'a t

external create : unit -> 'a t = "Set" [@@mel.new]
external add : 'a t -> 'a -> unit = "add" [@@mel.send]
external mem : 'a t -> 'a -> bool = "has" [@@mel.send]
external clear : 'a t -> unit = "clear" [@@mel.send]
external iter : 'a t -> (('a -> unit)[@mel.uncurry]) -> unit = "forEach" [@@mel.send]
external to_vec : 'a t -> 'a Vec.t = "from" [@@mel.scope "Array"]
