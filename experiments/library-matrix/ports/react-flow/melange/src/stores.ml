(* store/index.ts of @xyflow/react: the five stores and their actions. *)
open Model

type viewport = { transform : transform; view_width : float; view_height : float }

type nodes_state = {
  nodes : node array;
  node_lookup : node_lookup;
  parent_lookup : node_lookup Table.t;
  nodes_initialized : bool;
}

type edges_state = { edges : edge array; edge_lookup : edge_lookup; connection_lookup : connection_lookup }
type connection_handle = { node_id : string; side : handle_type }

type connection_state = {
  from_handle : connection_handle option;
  to_handle : connection_handle option;
  in_progress : bool;
}

type drag_item = { drag_position : xy }

type options = {
  rf_id : string;
  no_pan_class_name : string;
  nodes_draggable : bool;
  nodes_connectable : bool;
  elements_selectable : bool;
  nodes_focusable : bool;
  edges_focusable : bool;
  connection_mode : connection_mode;
  on_nodes_change : (node Changeset.t -> unit[@u]) option;
  on_edges_change : (edge Changeset.t -> unit[@u]) option;
  set_nodes : (node array -> unit[@u]);
  set_edges : (edge array -> unit[@u]);
  update_node_positions : (drag_item Table.t -> bool -> unit[@u]);
  add_selected_nodes : (string array -> unit[@u]);
  add_selected_edges : (string array -> unit[@u]);
}

type pub_sub = { on_node : Store.subscribers; on_edge : Store.subscribers; on_handle : Store.subscribers }

type t = {
  options_store : options Store.t;
  viewport_store : viewport Store.t;
  nodes_store : nodes_state Store.t;
  edges_store : edges_state Store.t;
  connection_store : connection_state Store.t;
  pub_sub : pub_sub;
}

let state (store : 'state Store.t) = (store.get_state () [@u])
let set (store : 'state Store.t) next = (store.set_state next [@u])

let make (viewport : viewport) =
  let viewport_store = Store.make viewport in
  let nodes_store =
    Store.make
      { nodes = [||]; node_lookup = Table.create (); parent_lookup = Table.create (); nodes_initialized = false }
  in
  let edges_store =
    Store.make { edges = [||]; edge_lookup = Table.create (); connection_lookup = Table.create () }
  in
  let connection_store = Store.make { from_handle = None; to_handle = None; in_progress = false } in
  let pub_sub = { on_node = Table.create (); on_edge = Table.create (); on_handle = Table.create () } in

  (* The actions below are part of the options store's own state. *)
  let self = ref None in
  let options () = match !self with Some store -> state store | None -> raise Not_found in
  let emit_node_changes changes =
    if Array.length changes > 0 then
      match (options ()).on_nodes_change with
      | Some on_nodes_change -> on_nodes_change (Changeset.make changes) [@u]
      | None -> ()
  in
  let emit_edge_changes changes =
    if Array.length changes > 0 then
      match (options ()).on_edges_change with
      | Some on_edges_change -> on_edges_change (Changeset.make changes) [@u]
      | None -> ()
  in
  let options_store =
    Store.make
      { rf_id = "1";
        no_pan_class_name = "nopan";
        nodes_draggable = true;
        nodes_connectable = true;
        elements_selectable = true;
        nodes_focusable = true;
        edges_focusable = true;
        connection_mode = Strict;
        on_nodes_change = None;
        on_edges_change = None;
        set_nodes =
          (fun [@u] nodes ->
            let { node_lookup; parent_lookup; _ } = state nodes_store in
            let { nodes_initialized; updated_nodes; _ } : Adopt.adopted =
              Adopt.adopt_user_nodes nodes node_lookup parent_lookup
                { node_origin = Some (0., 0.);
                  node_extent = Some Geometry.infinite_extent;
                  elevate_nodes_on_select = Some true;
                  check_equality = Some true;
                  z_index_mode = Some Basic }
            in
            set nodes_store { (state nodes_store) with nodes; nodes_initialized };
            Store.publish pub_sub.on_node updated_nodes);
        set_edges =
          (fun [@u] edges ->
            let { connection_lookup; edge_lookup; _ } = state edges_store in
            let updated_edges = Connections.update_connection_lookup connection_lookup edge_lookup edges in
            set edges_store { (state edges_store) with edges };
            Store.publish pub_sub.on_edge updated_edges);
        update_node_positions =
          (fun [@u] drag_items dragging ->
            let changes = [||] in
            Table.iter drag_items (fun { drag_position } id ->
                ignore
                  (Js.Array.push
                     ~value:(Changeset.Position { id; position = Some drag_position; dragging = Some dragging })
                     changes));
            emit_node_changes changes);
        add_selected_nodes =
          (fun [@u] ids ->
            emit_node_changes
              (Changeset.get_node_selection_changes (state nodes_store).node_lookup (Collection.of_array ids));
            emit_edge_changes
              (Changeset.get_edge_selection_changes (state edges_store).edge_lookup (Collection.create ())));
        add_selected_edges =
          (fun [@u] ids ->
            emit_edge_changes
              (Changeset.get_edge_selection_changes (state edges_store).edge_lookup (Collection.of_array ids));
            emit_node_changes
              (Changeset.get_node_selection_changes (state nodes_store).node_lookup (Collection.create ()))) }
  in
  self := Some options_store;
  { options_store; viewport_store; nodes_store; edges_store; connection_store; pub_sub }
