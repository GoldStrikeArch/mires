(* The contexts and hooks of @xyflow/react. *)
open Model
open Stores

type handle_config = { rf_id : string; no_pan_class_name : string }

let store_context : Stores.t React.context = React.create_context Js.null
let handle_config_context : handle_config React.context = React.create_context Js.null
let node_id_context : string React.context = React.create_context Js.null
let use_stores () = React.use_context store_context
let use_snapshot subscribe get_snapshot = React.use_sync_external_store subscribe get_snapshot get_snapshot

let use_store (store : 'state Store.t) (selector : ('state -> 'a)[@u]) =
  let get_snapshot = React.use_callback (fun [@u] () -> selector (state store) [@u]) (store, selector) in
  use_snapshot store.subscribe get_snapshot

let same_ids (a : string array) (b : string array) =
  Array.length a = Array.length b
  &&
  let i = ref 0 in
  while !i < Array.length a && String.equal (Array.unsafe_get a !i) (Array.unsafe_get b !i) do
    incr i
  done;
  !i = Array.length a

let use_shallow_ids (selector : ('state -> string array)[@u]) =
  let previous = React.use_ref None in
  fun [@u] state ->
    let next = (selector state [@u]) in
    match previous.current with
    | Some ids when same_ids ids next -> ids
    | _ ->
      previous.current <- Some next;
      next

let use_internal_node id =
  let { nodes_store; pub_sub; _ } = use_stores () in
  use_snapshot
    (fun [@u] listener -> Store.subscribe_to pub_sub.on_node id listener)
    (fun [@u] () -> Table.find (state nodes_store).node_lookup id)

let use_edge id =
  let { edges_store; pub_sub; _ } = use_stores () in
  use_snapshot
    (fun [@u] listener -> Store.subscribe_to pub_sub.on_edge id listener)
    (fun [@u] () -> Table.find (state edges_store).edge_lookup id)

let use_visible_node_ids only_visible =
  let { viewport_store; nodes_store; _ } = use_stores () in
  let viewport = use_store viewport_store (fun [@u] s -> if only_visible then Some s else None) in
  use_store nodes_store
    (use_shallow_ids (fun [@u] (s : nodes_state) ->
         match viewport with
         | Some { transform; view_width; view_height } ->
           Js.Array.map
             ~f:(fun (node : internal_node) -> node.id)
             (Geometry.get_nodes_inside ~partially:true s.node_lookup
                { left = 0.; top = 0.; rect_width = view_width; rect_height = view_height }
                transform)
         | None -> Table.keys s.node_lookup))

let use_visible_edge_ids only_visible =
  let { viewport_store; nodes_store; edges_store; _ } = use_stores () in
  let viewport = use_store viewport_store (fun [@u] s -> if only_visible then Some s else None) in
  let nodes = use_store nodes_store (fun [@u] s -> if only_visible then Some s else None) in
  use_store edges_store
    (use_shallow_ids (fun [@u] (s : edges_state) ->
         match (viewport, nodes) with
         | Some { transform; view_width; view_height }, Some { node_lookup; _ } ->
           let ids = [||] in
           Js.Array.forEach
             ~f:(fun (edge : edge) ->
               match (Table.find node_lookup edge.source, Table.find node_lookup edge.target) with
               | Some source_node, Some target_node
                 when Geometry.is_edge_visible source_node target_node view_width view_height transform ->
                 ignore (Js.Array.push ~value:edge.id ids)
               | _ -> ())
             s.edges;
           ids
         | _ -> Js.Array.map ~f:(fun (edge : edge) -> edge.id) s.edges))
