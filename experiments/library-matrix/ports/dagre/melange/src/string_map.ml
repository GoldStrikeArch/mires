(* A map with string keys in insertion order, where a key that is removed and added again moves to
   the end: the JS [Map]. It stands for the null-prototype objects of graphlib and dagre and for
   their [Map]s; none of their keys looks like an array index. *)

type 'a t = (string, 'a) Js.Map.t

external create : unit -> 'a t = "Map" [@@mel.new]
external mem : 'a t -> string -> bool = "has" [@@mel.send]

(* The key is known to be present. *)
external find : 'a t -> string -> 'a = "get" [@@mel.send]

external find_opt : 'a t -> string -> 'a option = "get"
[@@mel.send] [@@mel.return { undefined_to_opt }]

external set : 'a t -> string -> 'a -> unit = "set" [@@mel.send]
external remove : 'a t -> string -> unit = "delete" [@@mel.send]
external iter : 'a t -> (('a -> string -> unit)[@mel.uncurry]) -> unit = "forEach" [@@mel.send]

let find_or map key default = match find_opt map key with Some value -> value | None -> default
let keys map : string Vec.t = Js.Iterator.toArray (Js.Map.keys map)
let values map : 'a Vec.t = Js.Iterator.toArray (Js.Map.values map)

(* [mapValues] of util.ts. *)
let map source f =
  let result = create () in
  iter source (fun value key -> set result key (f value));
  result
