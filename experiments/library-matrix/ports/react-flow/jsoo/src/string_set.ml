(* A set of strings in insertion order. *)

type t = unit Table.t

let create () : t = Table.create ()
let add (set : t) key = Table.set set key ()
let mem : t -> string -> bool = Table.mem
let remove : t -> string -> unit = Table.remove
let iter (set : t) f = Table.iter set (fun () key -> f key)

let of_vec keys =
  let set = create () in
  Vec.iter keys (fun key -> add set key);
  set
