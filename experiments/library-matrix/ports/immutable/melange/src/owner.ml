(* [OwnerID]: an identity, compared with [==]. *)

type t = { mutable session : unit }

let make () = { session = () }

(* The owner of nodes that no [with_mutations] session may change in place. *)
let none = make ()
let is_owned owner node_owner = owner != none && owner == node_owner
