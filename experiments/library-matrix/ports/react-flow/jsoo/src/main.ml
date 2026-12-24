(* The rendering core of React Flow: the driver of libraries/react-flow/reference.mjs. The system
   functions are in Geometry, Adopt, Connections and Changeset, the React layer in Hooks and
   Components. *)
open Js_of_ocaml
open Model
open Components

class type input = object
  method seed : int Js.readonly_prop
  method salt : int Js.readonly_prop
  method nodes : int Js.readonly_prop
  method extraEdges : int Js.readonly_prop
  method width : float Js.readonly_prop
  method height : float Js.readonly_prop
  method visibleOnly : bool Js.t Js.readonly_prop
  method steps : int Js.readonly_prop
  method ticks : int Js.readonly_prop
  method script : Js.js_string Js.t Js.js_array Js.t Js.readonly_prop
  method detail : bool Js.t Js.readonly_prop
end

let any = React.any
let query node selector = Js.Opt.get (node##querySelector (Js.string selector)) (fun () -> raise Not_found)
let child_count (node : Dom_html.element Js.t) : int = (Js.Unsafe.coerce node)##.childElementCount
let child (node : Dom_html.element Js.t) index : Dom_html.element Js.t =
  Js.Unsafe.get (Js.Unsafe.coerce node)##.children index
let attribute (node : Dom_html.element Js.t) name =
  Js.to_string (Js.Opt.get (node##getAttribute (Js.string name)) (fun () -> raise Not_found))
let transform_of (node : Dom_html.element Js.t) : Js.js_string Js.t = (Js.Unsafe.coerce node##.style)##.transform

let zooms = [| 0.5; 0.75; 1.; 1.25 |]

let run (input : input Js.t) =
  let detail = Js.to_bool input##.detail in
  let script = Array.map Js.to_string (Js.to_array input##.script) in
  let random = Random.mulberry32 input##.seed in
  let float n = Float.floor ((random ()) *. n) in
  let int n = int_of_float (float (float_of_int n)) in
  let content = Random.mulberry32 (input##.seed + input##.salt) in
  let jitter n = Float.floor ((content ()) *. n) in
  let columns = int_of_float (Float.ceil (sqrt (float_of_int input##.nodes))) in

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

  let initial_nodes = Vec.of_array (Array.init input##.nodes make_node) in
  let initial_edges = Vec.create () in
  let connect source target =
    Vec.push initial_edges (make_edge (Vec.length initial_edges) (node_id source) (node_id target))
  in
  for i = 1 to input##.nodes - 1 do
    connect (Int.max 0 (i - 1 - int (columns + 1))) i;
    if int 100 < input##.extraEdges then connect (int i) i
  done;
  let node_count = ref (Vec.length initial_nodes) in
  let edge_count = ref (Vec.length initial_edges) in
  let next count =
    let i = !count in
    count := i + 1;
    i
  in

  let stores =
    Stores.make { transform = (0., 0., 1.); view_width = input##.width; view_height = input##.height }
  in
  let ({ options_store; viewport_store; nodes_store; edges_store; _ } : Stores.t) = stores in
  let handle : app_state option ref = ref None in
  let app_state () = match !handle with Some state -> state | None -> raise Not_found in
  let document = Dom_html.document in
  let host = Dom_html.createDiv document in
  Dom.appendChild document##.body host;
  let root = React.create_root host in
  let click (node : Dom_html.element Js.t) =
    React.flush_sync (fun () ->
        let options = object%js val bubbles = Js._true end in
        let event = Js.Unsafe.new_obj (Js.Unsafe.global##.MouseEvent) [| React.str "click"; any options |] in
        ignore ((Js.Unsafe.coerce node)##dispatchEvent event))
  in
  Fun.protect
    ~finally:(fun () ->
      React.flush_sync (fun () -> React.unmount root);
      Dom.removeChild document##.body host)
  @@ fun () ->
    let out = new%js Js.array_empty in
    let push value = ignore (out##push (any value)) in
    React.flush_sync (fun () ->
        React.render root
          (React.jsx app
             (object%js
                val initialNodes = initial_nodes
                val initialEdges = initial_edges
                val handle = handle
                val stores = stores
                val onlyRenderVisibleElements = Js.to_bool input##.visibleOnly
             end)));
    let viewport = query host ".react-flow__viewport" in
    let edge_layer = child viewport 0 in
    let node_layer = child viewport 1 in
    let hash = ref 0 in
    let look op =
      let node_total = child_count node_layer in
      let edge_total = child_count edge_layer in
      if node_total > 0 then hash := Random.hash_string !hash (Js.to_string (transform_of (child node_layer (int node_total))));
      if edge_total > 0 then
        hash :=
          Random.hash_string !hash (attribute (query (child edge_layer (int edge_total)) "path") "d");
      let { nodes; node_lookup; _ } : Stores.nodes_state = Store.state nodes_store in
      let { edges; connection_lookup; _ } : Stores.edges_state = Store.state edges_store in
      push
        (Js.array
           [| React.str op;
              any (Vec.length nodes);
              any (Table.size node_lookup);
              any (Vec.length edges);
              any (Table.size connection_lookup);
              any node_total;
              any edge_total;
              any (transform_of viewport);
              any !hash |]);
      if detail then push host##.innerHTML
    in
    let pick (nodes : node Vec.t) = (Vec.get nodes (int (Vec.length nodes))).id in
    let set_transform transform =
      React.flush_sync (fun () ->
          Store.set viewport_store { (Store.state viewport_store) with transform })
    in

    look "mount";
    for step = 0 to input##.steps - 1 do
      let op = script.(step mod Array.length script) in
      (match op with
      | "drag" ->
        (* The selected nodes, or a random visible one, follow the pointer. *)
        let { node_lookup; _ } : Stores.nodes_state = Store.state nodes_store in
        let items : Stores.drag_item Table.t = Table.create () in
        Table.iter_values node_lookup (fun node ->
            if get node.selected false then Table.set items node.id { drag_position = node.position });
        if Table.size items = 0 && child_count node_layer > 0 then begin
          let id = attribute (child node_layer (int (child_count node_layer))) "data-id" in
          match Table.find node_lookup id with
          | Entry { value = node; _ } -> Table.set items id { drag_position = node.position }
          | Absent -> raise Not_found
        end;
        for tick = input##.ticks downto 0 do
          let dx = float 21. -. 8. in
          let dy = float 17. -. 6. in
          Table.iter items (fun { drag_position = { x; y } } id ->
              Table.set items id { drag_position = { x = x +. dx; y = y +. dy } });
          React.flush_sync (fun () ->
              (Store.state options_store).update_node_positions items (tick > 0))
        done
      | "select" ->
        let count = child_count node_layer in
        if count > 0 then click (child node_layer (int count))
      | "edge" ->
        let count = child_count edge_layer in
        if count > 0 then click (query (child edge_layer (int count)) ".react-flow__edge-interaction")
      | "pan" ->
        for _ = 1 to input##.ticks do
          let x, y, zoom = (Store.state viewport_store).transform in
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
        let changes = Vec.create () in
        let { nodes; _ } : app_state = app_state () in
        if Vec.length nodes > 0 then
          for _ = 1 to 5 do
            let id = pick nodes in
            let new_label = Some ("Renamed " ^ id ^ " " ^ Geometry.text (jitter 1000.)) in
            Vec.push changes (Changeset.Data { id; data = { new_label } })
          done;
        React.flush_sync (fun () ->
            (app_state ()).set_nodes
              (fun current -> Changeset.apply_to_nodes (Changeset.make changes) current))
      | "add" ->
        let { nodes; _ } : app_state = app_state () in
        let added = Vec.create () in
        let edges = Vec.create () in
        for _ = 1 to 5 do
          let node = make_node (next node_count) in
          let source = if Vec.length nodes > 0 then pick nodes else node.id in
          Vec.push added (Changeset.Add { id = node.id; item = node });
          Vec.push edges (make_edge (next edge_count) source node.id)
        done;
        React.flush_sync (fun () ->
            (app_state ()).set_nodes
              (fun current -> Changeset.apply_to_nodes (Changeset.make added) current);
            (app_state ()).set_edges (fun current -> Vec.concat current edges))
      | "remove" ->
        let { nodes; _ } : app_state = app_state () in
        if Vec.length nodes > 1 then begin
          let id = pick nodes in
          React.flush_sync (fun () ->
              (app_state ()).set_nodes
                (fun current ->
                  Changeset.apply_to_nodes (Changeset.make (Vec.of_array [| Changeset.Remove { id } |])) current);
              (app_state ()).set_edges
                (fun current ->
                  Vec.filter current (fun (edge : edge) ->
                      not (String.equal edge.source id || String.equal edge.target id))))
        end
      | _ -> ());
      look op
    done;
    out

let () = Js.export "run" (Js.wrap_callback run)
