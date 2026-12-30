(* Weak collections. The keys of [Js.WeakMap] are dictionaries only. *)

module Map = struct
  type ('key, 'value) t

  external make : unit -> ('key, 'value) t = "WeakMap" [@@mel.new]
  external set : ('key, 'value) t -> 'key -> 'value -> unit = "set" [@@mel.send]

  external get : ('key, 'value) t -> 'key -> 'value option = "get"
  [@@mel.send] [@@mel.return undefined_to_opt]
end

module Set = struct
  type 'value t

  external make : unit -> 'value t = "WeakSet" [@@mel.new]
  external add : 'value t -> 'value -> unit = "add" [@@mel.send]
  external has : 'value t -> 'value -> bool = "has" [@@mel.send]
end
