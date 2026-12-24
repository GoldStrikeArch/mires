(* zustand's vanilla store, and store/pubsub.ts of @xyflow/react. *)
type 'state t = {
  get_state : (unit -> 'state[@u]);
  set_state : ('state -> unit[@u]);
  subscribe : React.subscribe;
}

let make initial =
  let state = ref initial in
  let listeners : React.callback Collection.t = Collection.create () in
  { get_state = (fun [@u] () -> !state);
    set_state =
      (fun [@u] next ->
        state := next;
        Collection.iter listeners (fun listener -> listener () [@u]));
    subscribe =
      (fun [@u] listener ->
        Collection.add listeners listener;
        fun [@u] () -> Collection.remove listeners listener) }

(* Listeners by element id. *)
type subscribers = React.callback Collection.t Table.t

let subscribe_to (listeners : subscribers) id listener : React.callback =
  let set =
    match Table.find listeners id with
    | Some set -> set
    | None ->
      let set = Collection.create () in
      Table.set listeners id set;
      set
  in
  Collection.add set listener;
  fun [@u] () ->
    Collection.remove set listener;
    if Collection.size set = 0 then Table.remove listeners id

let publish (listeners : subscribers) ids =
  Collection.iter ids (fun id ->
      match Table.find listeners id with
      | Some set -> Collection.iter set (fun listener -> listener () [@u])
      | None -> ())
