(* Attaches data to values by identity. The keys are records, which are objects to JS. *)

type ('k, 'v) t

external create : unit -> ('k, 'v) t = "WeakMap" [@@mel.new]
external find_opt : ('k, 'v) t -> 'k -> 'v option = "get" [@@mel.send] [@@mel.return undefined_to_opt]
external set : ('k, 'v) t -> 'k -> 'v -> unit = "set" [@@mel.send]
