(* The contexts and hooks of @xyflow/react. *)
open Js_of_ocaml
open Model
open Stores

type handle_config = { rf_id : string; no_pan_class_name : string }

let store_context : Stores.t React.context = React.create_context ()
let handle_config_context : handle_config React.context = React.create_context ()
let node_id_context : string React.context = React.create_context ()
let use_stores () = React.use_context store_context

let use_snapshot (subscribe : React.callback -> React.callback) (get_snapshot : unit -> 'a) =
  React.use_sync_external_store (Js.wrap_callback subscribe) (Js.wrap_callback get_snapshot)

let use_store (store : 'state Store.t) (selector : 'state -> 'a) =
  let get_snapshot =
    React.use_callback
      (Js.wrap_callback (fun () -> selector (Store.state store)))
      [| React.any store; React.any selector |]
  in
  React.use_sync_external_store store.subscribe get_snapshot

let same_ids (a : string Vec.t) (b : string Vec.t) =
  let rec same i = i = Vec.length a || (String.equal (Vec.get a i) (Vec.get b i) && same (i + 1)) in
  Vec.length a = Vec.length b && same 0

let use_shallow_ids (selector : 'state -> string Vec.t) =
  let previous = React.use_ref None in
  fun state ->
    let next = selector state in
    match previous##.current with
    | Some ids when same_ids ids next -> ids
    | _ ->
      previous##.current := Some next;
      next

(* The value itself, or undefined. *)
let lookup table id =
  match Table.find table id with Entry { value; _ } -> Js.def value | Absent -> Js.undefined

let use_internal_node id : internal_node Js.optdef =
  let { nodes_store; pub_sub; _ } = use_stores () in
  use_snapshot
    (fun listener -> Store.subscribe_to pub_sub.on_node id listener)
    (fun () -> lookup (Store.state nodes_store).node_lookup id)

let use_edge id : edge Js.optdef =
  let { edges_store; pub_sub; _ } = use_stores () in
  use_snapshot
    (fun listener -> Store.subscribe_to pub_sub.on_edge id listener)
    (fun () -> lookup (Store.state edges_store).edge_lookup id)

let use_state_if condition store = use_store store (fun s -> if condition then Js.def s else Js.undefined)

let use_visible_node_ids only_visible =
  let { viewport_store; nodes_store; _ } = use_stores () in
  let viewport = use_state_if only_visible viewport_store in
  use_store nodes_store
    (use_shallow_ids (fun (s : nodes_state) ->
         match Js.Optdef.to_option viewport with
         | Some { transform; view_width; view_height } ->
           Vec.map
             (Geometry.get_nodes_inside ~partially:true s.node_lookup
                { left = 0.; top = 0.; rect_width = view_width; rect_height = view_height }
                transform)
             (fun (node : internal_node) -> node.id)
         | None -> Table.keys s.node_lookup))

let use_visible_edge_ids only_visible =
  let { viewport_store; nodes_store; edges_store; _ } = use_stores () in
  let viewport = use_state_if only_visible viewport_store in
  let nodes = use_state_if only_visible nodes_store in
  use_store edges_store
    (use_shallow_ids (fun (s : edges_state) ->
         match (Js.Optdef.to_option viewport, Js.Optdef.to_option nodes) with
         | Some { transform; view_width; view_height }, Some { node_lookup; _ } ->
           let ids = Vec.create () in
           Vec.iter s.edges (fun (edge : edge) ->
               match (Table.find node_lookup edge.source, Table.find node_lookup edge.target) with
               | Entry { value = source_node; _ }, Entry { value = target_node; _ } ->
                 if Geometry.is_edge_visible source_node target_node view_width view_height transform then
                   Vec.push ids edge.id
               | _ -> ());
           ids
         | _ -> Vec.map s.edges (fun (edge : edge) -> edge.id)))
