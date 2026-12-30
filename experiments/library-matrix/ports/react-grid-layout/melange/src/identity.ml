(* Collections keyed by the identity of an object. *)
type ('k, 'v) t = ('k, 'v) Js.Map.t

let create () : ('k, 'v) t = Js.Map.make ()
let mem (map : ('k, 'v) t) key = Js.Map.has ~key map
let find_opt (map : ('k, 'v) t) key = Js.Map.get ~key map
let replace (map : ('k, 'v) t) key value = ignore (Js.Map.set ~key ~value map)
let remove (map : ('k, 'v) t) key = ignore (Js.Map.delete ~key map)

(* [Js.WeakSet] is limited to dictionaries. *)
module Weak_set = struct
  type 'a t

  external create : unit -> 'a t = "WeakSet" [@@mel.new]
  external add : 'a t -> 'a -> unit = "add" [@@mel.send]
  external mem : 'a t -> 'a -> bool = "has" [@@mel.send]
end
