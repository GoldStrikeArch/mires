(* zustand's vanilla store, and store/pubsub.ts of @xyflow/react. *)
open Js_of_ocaml

type 'state t = { mutable state : 'state; listeners : Listeners.t; subscribe : React.subscribe }

let make initial =
  let listeners = Listeners.create () in
  let subscribe listener =
    let entry = Listeners.add listeners listener in
    React.callback (fun () -> Listeners.remove listeners entry)
  in
  { state = initial; listeners; subscribe = Js.wrap_callback subscribe }

let state store = store.state

let subscribe store (listener : React.callback) : React.callback =
  Js.Unsafe.fun_call store.subscribe [| React.any listener |]

let set store next =
  store.state <- next;
  Listeners.notify store.listeners

(* Listeners by element id. *)
type subscribers = Listeners.t Table.t

let subscribe_to (listeners : subscribers) id listener =
  let set =
    match Table.find listeners id with
    | Entry { value = set; _ } -> set
    | Absent ->
      let set = Listeners.create () in
      Table.set listeners id set;
      set
  in
  let entry = Listeners.add set listener in
  React.callback (fun () ->
      Listeners.remove set entry;
      if Listeners.size set = 0 then Table.remove listeners id)

let publish (listeners : subscribers) ids =
  String_set.iter ids (fun id ->
      match Table.find listeners id with Entry { value = set; _ } -> Listeners.notify set | Absent -> ())
