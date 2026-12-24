(* A set of strings in insertion order. *)

type t = unit String_map.t

let create () : t = String_map.create ()
let mem : t -> string -> bool = String_map.mem
let add (set : t) v = String_map.set set v ()
let remove : t -> string -> unit = String_map.remove

let of_vec vs =
  let set = create () in
  Vec.iter vs (fun v -> add set v);
  set

let to_vec : t -> string Vec.t = String_map.keys
