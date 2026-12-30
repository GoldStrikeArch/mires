(* The listeners of a store. React keeps its subscription as long as [subscribe] is the same function. *)
type listener = unit -> unit
type t = { members : listener Js.Set.t; subscribe : listener -> unit -> unit }

external use_sync_external_store : (listener -> unit -> unit) -> (unit -> 'a) -> (unit -> 'a) -> 'a
  = "useSyncExternalStore"
[@@mel.module "react"]

let create () =
  let members = Js.Set.make () in
  let subscribe value =
    ignore (Js.Set.add ~value members);
    let unsubscribe () = ignore (Js.Set.delete ~value members) in
    unsubscribe
  in
  { members; subscribe }

let call { members; _ } = Js.Set.forEach ~f:(fun listener -> listener ()) members
let use_snapshot { subscribe; _ } snapshot = use_sync_external_store subscribe snapshot snapshot

(* An option of a flag or a text is a JavaScript primitive already. *)
let use_optional_snapshot : t -> (unit -> 'a option) -> 'a option = use_snapshot
