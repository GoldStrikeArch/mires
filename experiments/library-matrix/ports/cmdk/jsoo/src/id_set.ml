(* A set of ids: a hash table without values. *)
type t = unit Table.t

let create () : t = Table.create 16
let length (set : t) = Table.length set
let mem (set : t) id = Table.mem set id
let add (set : t) id = Table.replace set id ()
let remove (set : t) id = Table.remove set id
let iter f (set : t) = Table.iter (fun id () -> f id) set
let map_to_array f (set : t) = Array.of_seq (Seq.map f (Table.to_seq_keys set))

(* Stops at the first member that passes. *)
let exists test (set : t) = Seq.exists test (Table.to_seq_keys set)
