(* The components of @xyflow/react's rendering core, with the reference's memo boundaries. *)
open Model
open Hooks

type children = { children : React.element array }
type handle_props = { side : handle_type; position : position; is_connectable : bool }

let handle =
  React.memo (fun { side; position; is_connectable } ->
      let { connection_store; pub_sub; _ } : Stores.t = use_stores () in
      let { rf_id; no_pan_class_name } = React.use_context handle_config_context in
      let node_id = React.use_context node_id_context in
      let { from_handle; to_handle; in_progress } : Stores.connection_state =
        use_snapshot
          (fun [@u] listener ->
            Store.subscribe_to pub_sub.on_handle (node_id ^ "-null-" ^ type_name side) listener)
          (fun [@u] () -> Stores.state connection_store)
      in
      let is_this (handle : Stores.connection_handle option) =
        match handle with Some handle -> String.equal handle.node_id node_id && handle.side = side | None -> false
      in
      let is_end = match from_handle with Some handle -> handle.side <> side | None -> true in
      Elements.handle
        { data_handle_id = Js.null;
          data_node_id = node_id;
          data_handle_position = position_name position;
          data_id = rf_id ^ "-" ^ node_id ^ "-null-" ^ type_name side;
          class_name =
            Elements.classes
              [| "react-flow__handle";
                 "react-flow__handle-" ^ position_name position;
                 "nodrag";
                 no_pan_class_name;
                 (if side = Target then "target" else "source");
                 (if is_connectable then "connectable" else "");
                 "connectablestart";
                 "connectableend";
                 (if is_this from_handle then "connectingfrom" else "");
                 (if is_this to_handle then "connectingto" else "");
                 (if is_connectable && ((not in_progress) || is_end) then "connectionindicator" else "") |] })

type default_node_props = {
  id : string;
  data : data;
  node_type : string;
  position_absolute_x : float;
  position_absolute_y : float;
  selected : bool;
  selectable : bool;
  draggable : bool;
  is_connectable : bool;
  dragging : bool;
  z_index : float;
  width : float;
  height : float;
}

let default_node =
  React.component (fun { data; is_connectable; _ } ->
      React.jsxs React.fragment
        { children =
            [| React.jsx handle { side = Target; position = Top; is_connectable };
               React.text data.label;
               React.jsx handle { side = Source; position = Bottom; is_connectable } |] })

type node_wrapper_props = {
  id : string;
  no_pan_class_name : string;
  rf_id : string;
  nodes_draggable : bool;
  nodes_connectable : bool;
  nodes_focusable : bool;
  elements_selectable : bool;
}

let node_wrapper =
  React.memo
    (fun { id; no_pan_class_name; rf_id; nodes_draggable; nodes_connectable; nodes_focusable; elements_selectable } ->
      let node = match use_internal_node id with Some node -> node | None -> raise Not_found in
      let internals = node.internals in
      let { options_store; nodes_store; _ } : Stores.t = use_stores () in
      let node_ref = React.use_ref Js.Nullable.null in
      let is_draggable = get node.draggable nodes_draggable in
      let is_selectable = get node.selectable elements_selectable in
      let is_connectable = get node.connectable nodes_connectable in
      let is_focusable = get node.focusable nodes_focusable in
      let selected = get node.selected false in
      let dragging = get node.dragging false in
      let { x; y } = internals.position_absolute in
      let { width; height } : dimensions = Geometry.get_node_dimensions node in
      let on_click =
       fun [@u] () ->
        if is_selectable then
          match Table.find (Stores.state nodes_store).node_lookup id with
          | Some { selected = Some true; _ } -> ()
          | _ -> (Stores.state options_store).add_selected_nodes [| id |] [@u]
      in
      Elements.node
        { class_name =
            Elements.classes
              [| "react-flow__node";
                 "react-flow__node-default";
                 (if is_draggable then no_pan_class_name else "");
                 (if selected then "selected" else "");
                 (if is_selectable then "selectable" else "");
                 (if is_draggable then "draggable" else "");
                 (if dragging then "dragging" else "") |];
          ref = node_ref;
          style =
            { z_index = internals.z;
              transform = "translate(" ^ Geometry.text x ^ "px," ^ Geometry.text y ^ "px)";
              pointer_events = (if is_selectable || is_draggable then "all" else "none");
              visibility = (if Geometry.node_has_dimensions node then "visible" else "hidden");
              width = node.width;
              height = node.height };
          data_id = id;
          data_test_id = "rf__node-" ^ id;
          on_click;
          tab_index = (if is_focusable then Some 0 else None);
          role = (if is_focusable then Some "group" else None);
          aria_role_description = "node";
          aria_described_by = "react-flow__node-desc-" ^ rf_id;
          children =
            React.jsx
              (React.provider node_id_context)
              { value = id;
                children =
                  React.jsx default_node
                    { id;
                      data = node.data;
                      node_type = "default";
                      position_absolute_x = x;
                      position_absolute_y = y;
                      selected;
                      selectable = is_selectable;
                      draggable = is_draggable;
                      is_connectable;
                      dragging;
                      z_index = internals.z;
                      width;
                      height } } })

type visibility_props = { only_render_visible_elements : bool }

let node_renderer =
  React.memo (fun { only_render_visible_elements } ->
      let { options_store; _ } : Stores.t = use_stores () in
      let rf_id = use_store options_store (fun [@u] s -> s.rf_id) in
      let no_pan_class_name = use_store options_store (fun [@u] s -> s.no_pan_class_name) in
      let nodes_draggable = use_store options_store (fun [@u] s -> s.nodes_draggable) in
      let nodes_connectable = use_store options_store (fun [@u] s -> s.nodes_connectable) in
      let nodes_focusable = use_store options_store (fun [@u] s -> s.nodes_focusable) in
      let elements_selectable = use_store options_store (fun [@u] s -> s.elements_selectable) in
      let node_ids = use_visible_node_ids only_render_visible_elements in
      Elements.node_layer
        { class_name = "react-flow__nodes";
          style = { position = "absolute"; width = "100%"; height = "100%"; top = 0; left = 0 };
          children =
            React.array
              (Js.Array.map
                 ~f:(fun id ->
                   React.jsx_keyed node_wrapper
                     { id;
                       no_pan_class_name;
                       rf_id;
                       nodes_draggable;
                       nodes_connectable;
                       nodes_focusable;
                       elements_selectable }
                     id)
                 node_ids) })

type bezier_edge_props = {
  id : string;
  source : string;
  target : string;
  selected : bool option;
  selectable : bool;
  source_x : float;
  source_y : float;
  target_x : float;
  target_y : float;
  source_position : position;
  target_position : position;
  interaction_width : float option;
}

let bezier_edge =
  React.memo
    (fun { source_x; source_y; target_x; target_y; source_position; target_position; interaction_width; _ } ->
      let d, _, _, _, _ =
        Geometry.get_bezier_path source_x source_y source_position target_x target_y target_position
      in
      React.jsxs React.fragment
        { children =
            [| Elements.path { d; fill = "none"; class_name = "react-flow__edge-path" };
               Elements.interaction
                 { d;
                   fill = "none";
                   stroke_opacity = 0;
                   stroke_width = get interaction_width 20.;
                   class_name = "react-flow__edge-interaction" } |] })

type edge_wrapper_props = {
  id : string;
  edges_focusable : bool;
  elements_selectable : bool;
  no_pan_class_name : string;
  rf_id : string;
  connection_mode : connection_mode;
}

type geometry = {
  source_x : float;
  source_y : float;
  target_x : float;
  target_y : float;
  source_position : position;
  target_position : position;
  z_index : float;
}

let edge_wrapper =
  React.memo (fun { id; edges_focusable; elements_selectable; no_pan_class_name; rf_id; connection_mode } ->
      let edge = match use_edge id with Some edge -> edge | None -> raise Not_found in
      let is_focusable = get edge.focusable edges_focusable in
      let is_selectable = get edge.selectable elements_selectable in
      let edge_ref = React.use_ref Js.Nullable.null in
      let { options_store; _ } : Stores.t = use_stores () in
      let source_node = use_internal_node edge.source in
      let target_node = use_internal_node edge.target in
      let geometry =
        React.use_memo
          (fun [@u] () ->
            match (source_node, target_node) with
            | Some source_node, Some target_node -> (
              let position = Geometry.get_edge_position source_node target_node None None connection_mode in
              let z_index =
                Geometry.get_elevated_edge_z_index ?selected:edge.selected ?z_index:edge.z_index
                  ~elevate_on_select:true ~mode:Basic source_node target_node
              in
              match position with
              | Some { source_x; source_y; target_x; target_y; source_position; target_position } ->
                Some { source_x; source_y; target_x; target_y; source_position; target_position; z_index }
              | None -> None)
            | _ -> None)
          (source_node, target_node, edge, id, connection_mode)
      in
      match geometry with
      | None -> React.null
      | Some { z_index; source_x; source_y; target_x; target_y; source_position; target_position } ->
        Elements.svg
          { style = { z_index };
            children =
              Elements.edge
                { class_name =
                    Elements.classes
                      [| "react-flow__edge";
                         "react-flow__edge-default";
                         no_pan_class_name;
                         (if get edge.selected false then "selected" else "");
                         (if is_selectable then "selectable" else "") |];
                  on_click =
                    (fun [@u] () ->
                      if is_selectable then (Stores.state options_store).add_selected_edges [| id |] [@u]);
                  tab_index = (if is_focusable then Some 0 else None);
                  role = (if is_focusable then "group" else "img");
                  aria_role_description = "edge";
                  data_id = id;
                  data_test_id = "rf__edge-" ^ id;
                  aria_label = "Edge from " ^ edge.source ^ " to " ^ edge.target;
                  aria_described_by = (if is_focusable then Some ("react-flow__edge-desc-" ^ rf_id) else None);
                  ref = edge_ref;
                  children =
                    React.jsx bezier_edge
                      { id;
                        source = edge.source;
                        target = edge.target;
                        selected = edge.selected;
                        selectable = is_selectable;
                        source_x;
                        source_y;
                        target_x;
                        target_y;
                        source_position;
                        target_position;
                        interaction_width = edge.interaction_width } } })

let edge_renderer =
  React.memo (fun { only_render_visible_elements } ->
      let { options_store; _ } : Stores.t = use_stores () in
      let rf_id = use_store options_store (fun [@u] s -> s.rf_id) in
      let no_pan_class_name = use_store options_store (fun [@u] s -> s.no_pan_class_name) in
      let edges_focusable = use_store options_store (fun [@u] s -> s.edges_focusable) in
      let elements_selectable = use_store options_store (fun [@u] s -> s.elements_selectable) in
      let connection_mode = use_store options_store (fun [@u] s -> s.connection_mode) in
      let edge_ids = use_visible_edge_ids only_render_visible_elements in
      Elements.edge_layer
        { class_name = "react-flow__edges";
          children =
            React.array
              (Js.Array.map
                 ~f:(fun id ->
                   React.jsx_keyed edge_wrapper
                     { id; edges_focusable; elements_selectable; no_pan_class_name; rf_id; connection_mode }
                     id)
                 edge_ids) })

let to_transform_string ((x, y, zoom) : transform) =
  "translate(" ^ Geometry.text x ^ "px," ^ Geometry.text y ^ "px) scale(" ^ Geometry.text zoom ^ ")"

(* Writes the transform to the DOM, so panning alone does not render. *)
let viewport =
  React.component (fun { children } ->
      let { viewport_store; _ } : Stores.t = use_stores () in
      let viewport_ref = React.use_ref Js.Nullable.null in
      let initial_transform, _ = React.use_state (fun [@u] () -> (Stores.state viewport_store).transform) in
      React.use_layout_effect
        (fun [@u] () ->
          let previous = ref None in
          let apply =
           fun [@u] () ->
            let transform = (Stores.state viewport_store).transform in
            let same =
              match (!previous, transform) with
              | Some ((px : float), (py : float), (pzoom : float)), (x, y, zoom) -> x = px && y = py && zoom = pzoom
              | None, _ -> false
            in
            if not same then begin
              previous := Some transform;
              match Js.Nullable.toOption viewport_ref.React.current with
              | Some node -> Dom.set_transform (Dom.style node) (to_transform_string transform)
              | None -> ()
            end
          in
          apply () [@u];
          Some (viewport_store.subscribe apply [@u]))
        [| viewport_store |];
      Elements.viewport
        { ref = viewport_ref;
          class_name = "react-flow__viewport";
          style = { transform = to_transform_string initial_transform };
          children = React.array children })

type controlled = {
  nodes : node array;
  edges : edge array;
  on_nodes_change : (node Changeset.t -> unit[@u]);
  on_edges_change : (edge Changeset.t -> unit[@u]);
}

let store_updater =
  React.component (fun { nodes; edges; on_nodes_change; on_edges_change } ->
      let { options_store; _ } : Stores.t = use_stores () in
      let previous = React.use_ref None in
      React.use_effect
        (fun [@u] () ->
          let { set_nodes; set_edges; _ } : Stores.options = Stores.state options_store in
          let changed same = match previous.current with Some previous -> not (same previous) | None -> true in
          if changed (fun previous -> previous.nodes == nodes) then set_nodes nodes [@u];
          if changed (fun previous -> previous.edges == edges) then set_edges edges [@u];
          if changed (fun previous -> previous.on_nodes_change == on_nodes_change) then
            Stores.set options_store
              { (Stores.state options_store) with on_nodes_change = Some on_nodes_change };
          if changed (fun previous -> previous.on_edges_change == on_edges_change) then
            Stores.set options_store
              { (Stores.state options_store) with on_edges_change = Some on_edges_change };
          previous.current <- Some { nodes; edges; on_nodes_change; on_edges_change };
          None)
        (nodes, edges, on_nodes_change, on_edges_change);
      React.null)

let graph_view =
  React.memo (fun { only_render_visible_elements } ->
      let { options_store; _ } : Stores.t = use_stores () in
      let rf_id = use_store options_store (fun [@u] s -> s.rf_id) in
      let no_pan_class_name = use_store options_store (fun [@u] s -> s.no_pan_class_name) in
      let config = React.use_memo (fun [@u] () -> { rf_id; no_pan_class_name }) (rf_id, no_pan_class_name) in
      React.jsx
        (React.provider handle_config_context)
        { value = config;
          children =
            React.jsxs viewport
              { children =
                  [| React.jsx edge_renderer { only_render_visible_elements };
                     React.jsx node_renderer { only_render_visible_elements } |] } })

type div_props = { class_name : string; [@mel.as "className"] children : React.element }

type react_flow_props = {
  stores : Stores.t;
  nodes : node array;
  edges : edge array;
  on_nodes_change : (node Changeset.t -> unit[@u]);
  on_edges_change : (edge Changeset.t -> unit[@u]);
  only_render_visible_elements : bool;
}

let react_flow =
  React.component
    (fun { stores; nodes; edges; on_nodes_change; on_edges_change; only_render_visible_elements } ->
      React.jsxs
        (React.provider store_context)
        { value = stores;
          children =
            React.array
              [| React.jsx store_updater { nodes; edges; on_nodes_change; on_edges_change };
                 React.tag "div"
                   { class_name = "react-flow"; children = React.jsx graph_view { only_render_visible_elements } } |] })

(* The application's controlled state, for the driver. *)
type app_state = {
  nodes : node array;
  edges : edge array;
  set_nodes : node array React.set_state;
  set_edges : edge array React.set_state;
}

type app_props = {
  initial_nodes : node array;
  initial_edges : edge array;
  handle : app_state option ref;
  stores : Stores.t;
  only_render_visible_elements : bool;
}

let app =
  React.component (fun { initial_nodes; initial_edges; handle; stores; only_render_visible_elements } ->
      let nodes, set_nodes = React.use_state (fun [@u] () -> initial_nodes) in
      let edges, set_edges = React.use_state (fun [@u] () -> initial_edges) in
      let on_nodes_change =
        React.use_callback
          (fun [@u] changes -> set_nodes (fun [@u] current -> Changeset.apply_to_nodes changes current) [@u])
          [||]
      in
      let on_edges_change =
        React.use_callback
          (fun [@u] changes -> set_edges (fun [@u] current -> Changeset.apply_to_edges changes current) [@u])
          [||]
      in
      handle := Some { nodes; edges; set_nodes; set_edges };
      React.jsx react_flow { stores; nodes; edges; on_nodes_change; on_edges_change; only_render_visible_elements })
