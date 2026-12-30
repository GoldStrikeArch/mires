(* Values of different types in one tree of components: each travels with the identity of its type. *)

type t = Dynamic : 'a Type.Id.t * 'a -> t

exception Type_mismatch

let project (type a) (id : a Type.Id.t) (Dynamic (known, value)) : a =
  match Type.Id.provably_equal id known with
  | Some Type.Equal -> value
  | None -> raise Type_mismatch
