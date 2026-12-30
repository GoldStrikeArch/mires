(* The listeners of a store. They are JS functions, which only JavaScript's own [Set] can tell apart. *)
open Js_of_ocaml

type listener = (unit -> unit) Js.callback

class type members = object
  method add : listener -> unit Js.meth
  method delete : listener -> unit Js.meth
  method forEach : (listener -> unit) Js.callback -> unit Js.meth
end

(* React keeps its subscription as long as [subscribe] is the same function. *)
type t = { members : members Js.t; subscribe : (listener -> (unit -> unit) Js.callback) Js.callback }

let new_set : members Js.t Js.constr = Js.Unsafe.global##._Set

let create () =
  let members = new%js new_set in
  let subscribe listener =
    members##add listener;
    Js.wrap_callback (fun () -> members##delete listener)
  in
  { members; subscribe = Js.wrap_callback subscribe }

let call { members; _ } =
  members##forEach (Js.wrap_callback (fun listener -> Js.Unsafe.fun_call listener [||]))

let use_snapshot { subscribe; _ } snapshot = React.use_sync_external_store subscribe snapshot

(* React compares snapshots, and [Some] is a new block each time. *)
let use_optional_snapshot listeners snapshot =
  Js.Optdef.to_option (use_snapshot listeners (fun () -> Js.Optdef.option (snapshot ())))
