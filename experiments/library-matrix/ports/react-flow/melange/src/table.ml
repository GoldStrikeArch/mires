(* The hash map of the port: a JS [Map], which iterates in insertion order. No value is
   [undefined], so an absent one reads as [None]. *)

type 'v t

external create : unit -> 'v t = "Map" [@@mel.new]
external copy : 'v t -> 'v t = "Map" [@@mel.new]
external size : 'v t -> int = "size" [@@mel.get]
external find : 'v t -> string -> 'v option = "get" [@@mel.send]
external mem : 'v t -> string -> bool = "has" [@@mel.send]
external set : 'v t -> string -> 'v -> unit = "set" [@@mel.send]
external remove : 'v t -> string -> unit = "delete" [@@mel.send]
external clear : 'v t -> unit = "clear" [@@mel.send]
external iter : 'v t -> (('v -> string -> unit)[@mel.uncurry]) -> unit = "forEach" [@@mel.send]
external iter_values : 'v t -> (('v -> unit)[@mel.uncurry]) -> unit = "forEach" [@@mel.send]
external keys_iterator : 'v t -> string Js.iterator = "keys" [@@mel.send]
external array_of : string Js.iterator -> string array = "from" [@@mel.scope "Array"]

let keys table = array_of (keys_iterator table)
