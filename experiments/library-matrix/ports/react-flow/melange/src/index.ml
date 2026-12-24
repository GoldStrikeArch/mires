(* The rendering core of React Flow: the driver of libraries/react-flow/reference.mjs. The system
   functions are in Geometry, Adopt, Connections and Changeset, the React layer in Hooks and
   Components. *)
open Model
open Components

type input = {
  seed : int;
  salt : int;
  nodes : int; [@mel.as "nodes"]
  extra_edges : int; [@mel.as "extraEdges"]
  width : float;
  height : float;
  visible_only : bool; [@mel.as "visibleOnly"]
  steps : int;
  ticks : int;
  script : string array;
  detail : bool;
}

type entry

external entry : 'a -> entry = "%identity"

let zooms = [| 0.5; 0.75; 1.; 1.25 |]
let push array value = ignore (Js.Array.push ~value array)

let run (input : input) =
  let random = Random.mulberry32 input.seed in
  let float n = Js.Math.floor_float ((random () [@u]) *. n) in
  let int n = int_of_float (float (float_of_int n)) in
  let content = Random.mulberry32 (input.seed + input.salt) in
  let jitter n = Js.Math.floor_float ((content () [@u]) *. n) in
  let columns = int_of_float (Js.Math.ceil_float (sqrt (float_of_int input.nodes))) in

  let node_id i = "n" ^ string_of_int i in
  let make_node i : node =
    let width = 100. +. jitter 80. in
    let height = 36. +. jitter 20. in
    let x = float_of_int (i mod columns * 220) +. jitter 40. in
    let y = float_of_int (i / columns * 130) +. jitter 40. in
    let handle handle_type handle_position handle_y =
      { handle_type;
        handle_position;
        handle_x = (width /. 2.) -. 3.;
        handle_y;
        handle_width = Some 6.;
        handle_height = Some 6.;
        handle_id = None }
    in
    { id = node_id i;
      position = { x; y };
      data = { label = "Node " ^ string_of_int i };
      width = Some width;
      height = Some height;
      handles = Some [| handle Target Top (-3.); handle Source Bottom (height -. 3.) |];
      selected = None;
      dragging = None;
      draggable = None;
      selectable = None;
      connectable = None;
      focusable = None;
      hidden = None;
      z_index = None;
      initial_width = None;
      initial_height = None;
      origin = None;
      extent = None;
      parent_id = None;
      measured = None }
  in
  let make_edge i source target : edge =
    { id = "e" ^ string_of_int i;
      source;
      target;
      source_handle = None;
      target_handle = None;
      selected = None;
      selectable = None;
      focusable = None;
      z_index = None;
      interaction_width = None }
  in

  let initial_nodes = Array.init input.nodes make_node in
  let initial_edges = [||] in
  let connect source target =
    push initial_edges (make_edge (Array.length initial_edges) (node_id source) (node_id target))
  in
  for i = 1 to input.nodes - 1 do
    connect (Js.Math.max_int 0 (i - 1 - int (columns + 1))) i;
    if int 100 < input.extra_edges then connect (int i) i
  done;
  let node_count = ref (Array.length initial_nodes) in
  let edge_count = ref (Array.length initial_edges) in
  let next count =
    let i = !count in
    count := i + 1;
    i
  in

  let stores =
    Stores.make { transform = (0., 0., 1.); view_width = input.width; view_height = input.height }
  in
  let ({ options_store; viewport_store; nodes_store; edges_store; _ } : Stores.t) = stores in
  let handle = ref None in
  let app_state () = match !handle with Some state -> state | None -> raise Not_found in
  let host = Dom.create "div" in
  Dom.append Dom.body host;
  let root = Dom.create_root host in
  let click node =
    Dom.flush_sync (fun [@u] () -> Dom.dispatch node (Dom.mouse_event "click" [%mel.obj { bubbles = true }]))
  in
  (* Fun.protect needs a backtrace primitive Melange does not provide. *)
  let finish () =
    Dom.flush_sync (fun [@u] () -> Dom.unmount root);
    Dom.remove host
  in
  let out = [||] in
  try
    Dom.flush_sync (fun [@u] () ->
        Dom.render root
          (React.jsx app
             { initial_nodes; initial_edges; handle; stores; only_render_visible_elements = input.visible_only }));
    let viewport = Dom.query host ".react-flow__viewport" in
    let child layer index = Array.unsafe_get (Dom.children layer) index in
    let edge_layer = child viewport 0 in
    let node_layer = child viewport 1 in
    let transform_of node = Dom.transform (Dom.style node) in
    let hash = ref 0 in
    let look op =
      let node_total = Dom.child_count node_layer in
      let edge_total = Dom.child_count edge_layer in
      if node_total > 0 then hash := Random.hash_string !hash (transform_of (child node_layer (int node_total)));
      if edge_total > 0 then
        hash :=
          Random.hash_string !hash (Dom.attribute (Dom.query (child edge_layer (int edge_total)) "path") "d");
      let { nodes; node_lookup; _ } : Stores.nodes_state = Stores.state nodes_store in
      let { edges; connection_lookup; _ } : Stores.edges_state = Stores.state edges_store in
      push out
        (entry
           ( op,
             Array.length nodes,
             Table.size node_lookup,
             Array.length edges,
             Table.size connection_lookup,
             node_total,
             edge_total,
             transform_of viewport,
             !hash ));
      if input.detail then push out (entry (Dom.inner_html host))
    in
    let pick (nodes : node array) = (Array.unsafe_get nodes (int (Array.length nodes))).id in
    let set_transform transform =
      Dom.flush_sync (fun [@u] () ->
          Stores.set viewport_store { (Stores.state viewport_store) with transform })
    in

    look "mount";
    for step = 0 to input.steps - 1 do
      let op = Array.unsafe_get input.script (step mod Array.length input.script) in
      (match op with
      | "drag" ->
        (* The selected nodes, or a random visible one, follow the pointer. *)
        let { node_lookup; _ } : Stores.nodes_state = Stores.state nodes_store in
        let items : Stores.drag_item Table.t = Table.create () in
        Table.iter_values node_lookup (fun node ->
            if get node.selected false then Table.set items node.id { drag_position = node.position });
        if Table.size items = 0 && Dom.child_count node_layer > 0 then begin
          let id = Dom.attribute (child node_layer (int (Dom.child_count node_layer))) "data-id" in
          match Table.find node_lookup id with
          | Some node -> Table.set items id { drag_position = node.position }
          | None -> raise Not_found
        end;
        for tick = input.ticks downto 0 do
          let dx = float 21. -. 8. in
          let dy = float 17. -. 6. in
          Table.iter items (fun { drag_position = { x; y } } id ->
              Table.set items id { drag_position = { x = x +. dx; y = y +. dy } });
          Dom.flush_sync (fun [@u] () ->
              (Stores.state options_store).update_node_positions items (tick > 0) [@u])
        done
      | "select" ->
        let count = Dom.child_count node_layer in
        if count > 0 then click (child node_layer (int count))
      | "edge" ->
        let count = Dom.child_count edge_layer in
        if count > 0 then click (Dom.query (child edge_layer (int count)) ".react-flow__edge-interaction")
      | "pan" ->
        for _ = 1 to input.ticks do
          let x, y, zoom = (Stores.state viewport_store).transform in
          let x = x -. float 60. +. 20. in
          let y = y -. float 40. +. 12. in
          set_transform (x, y, zoom)
        done
      | "zoom" ->
        let zoom = Array.unsafe_get zooms (int 4) in
        let span = float_of_int (columns * 130) *. zoom in
        let x = -.float span in
        let y = -.float span in
        set_transform (x, y, zoom)
      | "label" ->
        let changes = [||] in
        let { nodes; _ } : app_state = app_state () in
        if Array.length nodes > 0 then
          for _ = 1 to 5 do
            let id = pick nodes in
            let new_label = Some ("Renamed " ^ id ^ " " ^ Js.Float.toString (jitter 1000.)) in
            push changes (Changeset.Data { id; data = { new_label } })
          done;
        Dom.flush_sync (fun [@u] () ->
            (app_state ()).set_nodes
              (fun [@u] current -> Changeset.apply_to_nodes (Changeset.make changes) current) [@u])
      | "add" ->
        let { nodes; _ } : app_state = app_state () in
        let added = [||] in
        let edges = [||] in
        for _ = 1 to 5 do
          let node = make_node (next node_count) in
          let source = if Array.length nodes > 0 then pick nodes else node.id in
          push added (Changeset.Add { id = node.id; item = node });
          push edges (make_edge (next edge_count) source node.id)
        done;
        Dom.flush_sync (fun [@u] () ->
            (app_state ()).set_nodes
              (fun [@u] current -> Changeset.apply_to_nodes (Changeset.make added) current) [@u];
            (app_state ()).set_edges (fun [@u] current -> Js.Array.concat ~other:edges current) [@u])
      | "remove" ->
        let { nodes; _ } : app_state = app_state () in
        if Array.length nodes > 1 then begin
          let id = pick nodes in
          Dom.flush_sync (fun [@u] () ->
              (app_state ()).set_nodes
                (fun [@u] current ->
                  Changeset.apply_to_nodes (Changeset.make [| Changeset.Remove { id } |]) current) [@u];
              (app_state ()).set_edges
                (fun [@u] current ->
                  Js.Array.filter
                    ~f:(fun (edge : edge) ->
                      not (String.equal edge.source id || String.equal edge.target id))
                    current) [@u])
        end
      | _ -> ());
      look op
    done;
    finish ();
    out
  with error ->
    finish ();
    raise error
