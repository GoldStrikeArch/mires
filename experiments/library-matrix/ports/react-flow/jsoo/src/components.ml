(* The components of @xyflow/react's rendering core, with the reference's memo boundaries. *)
open Js_of_ocaml
open Model
open Hooks
open Elements

(* The records and strings in component props are OCaml's own values. *)
class type handle_props = object
  method side : handle_type Js.readonly_prop
  method position : position Js.readonly_prop
  method isConnectable : bool Js.readonly_prop
end

let handle =
  React.memo (fun (props : handle_props Js.t) ->
      let side = props##.side and position = props##.position and is_connectable = props##.isConnectable in
      let { connection_store; pub_sub; _ } : Stores.t = use_stores () in
      let { rf_id; no_pan_class_name } = React.use_context handle_config_context in
      let node_id = React.use_context node_id_context in
      let { from_handle; to_handle; in_progress } : Stores.connection_state =
        use_snapshot
          (fun listener -> Store.subscribe_to pub_sub.on_handle (node_id ^ "-null-" ^ type_name side) listener)
          (fun () -> Store.state connection_store)
      in
      let is_this (handle : Stores.connection_handle option) =
        match handle with Some handle -> String.equal handle.node_id node_id && handle.side == side | None -> false
      in
      let is_end = match from_handle with Some handle -> handle.side != side | None -> true in
      React.tag "div"
        (obj
           [| ("data-handleid", any Js.null);
              ("data-nodeid", str node_id);
              ("data-handlepos", str (position_name position));
              ("data-id", str (rf_id ^ "-" ^ node_id ^ "-null-" ^ type_name side));
              ( "className",
                any
                  (classes
                     [| "react-flow__handle";
                        "react-flow__handle-" ^ position_name position;
                        "nodrag";
                        no_pan_class_name;
                        (match side with Target -> "target" | Source -> "source");
                        (if is_connectable then "connectable" else "");
                        "connectablestart";
                        "connectableend";
                        (if is_this from_handle then "connectingfrom" else "");
                        (if is_this to_handle then "connectingto" else "");
                        (if is_connectable && ((not in_progress) || is_end) then "connectionindicator" else "") |]) )
           |]))

class type default_node_props = object
  method id : string Js.readonly_prop
  method data : data Js.readonly_prop
  method _type : string Js.readonly_prop
  method positionAbsoluteX : float Js.readonly_prop
  method positionAbsoluteY : float Js.readonly_prop
  method selected : bool Js.readonly_prop
  method selectable : bool Js.readonly_prop
  method draggable : bool Js.readonly_prop
  method isConnectable : bool Js.readonly_prop
  method dragging : bool Js.readonly_prop
  method zIndex : float Js.readonly_prop
  method width : float Js.readonly_prop
  method height : float Js.readonly_prop
end

let default_node =
  React.component (fun (props : default_node_props Js.t) ->
      let data = props##.data in
      let handle side position =
        React.jsx handle
          (object%js
             val side = side
             val position = position
             val isConnectable = props##.isConnectable
          end)
      in
      let target = handle Target Top in
      let source = handle Source Bottom in
      React.jsxs React.fragment
        (object%js
           val children = any (Js.array [| target; str data.label; source |])
        end))

class type node_wrapper_props = object
  method id : string Js.readonly_prop
  method noPanClassName : string Js.readonly_prop
  method rfId : string Js.readonly_prop
  method nodesDraggable : bool Js.readonly_prop
  method nodesConnectable : bool Js.readonly_prop
  method nodesFocusable : bool Js.readonly_prop
  method elementsSelectable : bool Js.readonly_prop
end

let found value = Js.Optdef.get value (fun () -> raise Not_found)

let node_wrapper =
  React.memo (fun (props : node_wrapper_props Js.t) ->
      let id = props##.id in
      let node = found (use_internal_node id) in
      let internals = node.internals in
      let { options_store; nodes_store; _ } : Stores.t = use_stores () in
      let node_ref = React.use_ref Js.null in
      let is_draggable = get node.draggable props##.nodesDraggable in
      let is_selectable = get node.selectable props##.elementsSelectable in
      let is_connectable = get node.connectable props##.nodesConnectable in
      let is_focusable = get node.focusable props##.nodesFocusable in
      let selected = get node.selected false in
      let dragging = get node.dragging false in
      let { x; y } = internals.position_absolute in
      let { width; height } : dimensions = Geometry.get_node_dimensions node in
      let on_click () =
        if is_selectable then
          match Table.find (Store.state nodes_store).node_lookup id with
          | Entry { value = { selected = Some true; _ }; _ } -> ()
          | _ -> (Store.state options_store).add_selected_nodes (Vec.of_array [| id |])
      in
      React.tag "div"
        (obj
           [| ( "className",
                any
                  (classes
                     [| "react-flow__node";
                        "react-flow__node-default";
                        (if is_draggable then props##.noPanClassName else "");
                        (if selected then "selected" else "");
                        (if is_selectable then "selectable" else "");
                        (if is_draggable then "draggable" else "");
                        (if dragging then "dragging" else "") |]) );
              ("ref", any node_ref);
              ( "style",
                any
                  (object%js
                     val zIndex = internals.z
                     val transform = Js.string ("translate(" ^ Geometry.text x ^ "px," ^ Geometry.text y ^ "px)")
                     val pointerEvents = Js.string (if is_selectable || is_draggable then "all" else "none")
                     val visibility = Js.string (if Geometry.node_has_dimensions node then "visible" else "hidden")
                     val width = optional node.width
                     val height = optional node.height
                  end) );
              ("data-id", str id);
              ("data-testid", str ("rf__node-" ^ id));
              ("onClick", any (React.callback on_click));
              ("tabIndex", if is_focusable then any 0 else any Js.undefined);
              ("role", if is_focusable then str "group" else any Js.undefined);
              ("aria-roledescription", str "node");
              ("aria-describedby", str ("react-flow__node-desc-" ^ props##.rfId));
              ( "children",
                React.provide node_id_context id
                  (React.jsx default_node
                     (object%js
                        val id = id
                        val data = node.data
                        val _type = "default"
                        val positionAbsoluteX = x
                        val positionAbsoluteY = y
                        val selected = selected
                        val selectable = is_selectable
                        val draggable = is_draggable
                        val isConnectable = is_connectable
                        val dragging = dragging
                        val zIndex = internals.z
                        val width = width
                        val height = height
                     end)) )
           |]))

class type visibility_props = object
  method onlyRenderVisibleElements : bool Js.readonly_prop
end

let elements ids f = any (Js.array (Array.init (Vec.length ids) (fun i -> f (Vec.get ids i))))

let node_renderer =
  React.memo (fun (props : visibility_props Js.t) ->
      let { options_store; _ } : Stores.t = use_stores () in
      let rf_id = use_store options_store (fun s -> s.rf_id) in
      let no_pan_class_name = use_store options_store (fun s -> s.no_pan_class_name) in
      let nodes_draggable = use_store options_store (fun s -> s.nodes_draggable) in
      let nodes_connectable = use_store options_store (fun s -> s.nodes_connectable) in
      let nodes_focusable = use_store options_store (fun s -> s.nodes_focusable) in
      let elements_selectable = use_store options_store (fun s -> s.elements_selectable) in
      let node_ids = use_visible_node_ids props##.onlyRenderVisibleElements in
      React.tag "div"
        (object%js
           val className = Js.string "react-flow__nodes"

           val style =
             object%js
               val position = Js.string "absolute"
               val width = Js.string "100%"
               val height = Js.string "100%"
               val top = 0
               val left = 0
             end

           val children =
             elements node_ids (fun id ->
                 React.jsx_keyed node_wrapper
                   (object%js
                      val id = id
                      val noPanClassName = no_pan_class_name
                      val rfId = rf_id
                      val nodesDraggable = nodes_draggable
                      val nodesConnectable = nodes_connectable
                      val nodesFocusable = nodes_focusable
                      val elementsSelectable = elements_selectable
                   end)
                   id)
        end))

class type bezier_edge_props = object
  method id : string Js.readonly_prop
  method source : string Js.readonly_prop
  method target : string Js.readonly_prop
  method selected : bool Js.optdef Js.readonly_prop
  method selectable : bool Js.readonly_prop
  method sourceX : float Js.readonly_prop
  method sourceY : float Js.readonly_prop
  method targetX : float Js.readonly_prop
  method targetY : float Js.readonly_prop
  method sourcePosition : position Js.readonly_prop
  method targetPosition : position Js.readonly_prop
  method interactionWidth : float Js.optdef Js.readonly_prop
end

let bezier_edge =
  React.memo (fun (props : bezier_edge_props Js.t) ->
      let d, _, _, _, _ =
        Geometry.get_bezier_path props##.sourceX props##.sourceY props##.sourcePosition props##.targetX props##.targetY
          props##.targetPosition
      in
      let d = Js.string d in
      let path =
        React.tag "path"
          (object%js
             val d = d
             val fill = Js.string "none"
             val className = Js.string "react-flow__edge-path"
          end)
      in
      let interaction =
        React.tag "path"
          (object%js
             val d = d
             val fill = Js.string "none"
             val strokeOpacity = 0
             val strokeWidth = Js.Optdef.get props##.interactionWidth (fun () -> 20.)
             val className = Js.string "react-flow__edge-interaction"
          end)
      in
      React.jsxs React.fragment (object%js val children = any (Js.array [| path; interaction |]) end))

class type edge_wrapper_props = object
  method id : string Js.readonly_prop
  method edgesFocusable : bool Js.readonly_prop
  method elementsSelectable : bool Js.readonly_prop
  method noPanClassName : string Js.readonly_prop
  method rfId : string Js.readonly_prop
  method connectionMode : connection_mode Js.readonly_prop
end

type geometry = { place : Geometry.edge_position; edge_z : float }

let edge_wrapper =
  React.memo (fun (props : edge_wrapper_props Js.t) ->
      let id = props##.id and connection_mode = props##.connectionMode in
      let edge = found (use_edge id) in
      let is_focusable = get edge.focusable props##.edgesFocusable in
      let is_selectable = get edge.selectable props##.elementsSelectable in
      let edge_ref = React.use_ref Js.null in
      let { options_store; _ } : Stores.t = use_stores () in
      let source_node = use_internal_node edge.source in
      let target_node = use_internal_node edge.target in
      let geometry =
        React.use_memo
          (fun () ->
            match (Js.Optdef.to_option source_node, Js.Optdef.to_option target_node) with
            | Some source_node, Some target_node -> (
              let position = Geometry.get_edge_position source_node target_node None None connection_mode in
              let edge_z =
                Geometry.get_elevated_edge_z_index ?selected:edge.selected ?z_index:edge.z_index
                  ~elevate_on_select:true ~mode:Basic source_node target_node
              in
              match position with Some place -> Some { place; edge_z } | None -> None)
            | _ -> None)
          [| any source_node; any target_node; any edge; any id; any connection_mode |]
      in
      match geometry with
      | None -> React.null
      | Some { place; edge_z } ->
        let on_click () =
          if is_selectable then (Store.state options_store).add_selected_edges (Vec.of_array [| id |])
        in
        React.tag "svg"
          (object%js
             val style = object%js val zIndex = edge_z end

             val children =
               React.tag "g"
                 (obj
                    [| ( "className",
                         any
                           (classes
                              [| "react-flow__edge";
                                 "react-flow__edge-default";
                                 props##.noPanClassName;
                                 (if get edge.selected false then "selected" else "");
                                 (if is_selectable then "selectable" else "") |]) );
                       ("onClick", any (React.callback on_click));
                       ("tabIndex", if is_focusable then any 0 else any Js.undefined);
                       ("role", str (if is_focusable then "group" else "img"));
                       ("aria-roledescription", str "edge");
                       ("data-id", str id);
                       ("data-testid", str ("rf__edge-" ^ id));
                       ("aria-label", str ("Edge from " ^ edge.source ^ " to " ^ edge.target));
                       ( "aria-describedby",
                         if is_focusable then str ("react-flow__edge-desc-" ^ props##.rfId) else any Js.undefined );
                       ("ref", any edge_ref);
                       ( "children",
                         React.jsx bezier_edge
                           (object%js
                              val id = id
                              val source = edge.source
                              val target = edge.target
                              val selected = Js.Optdef.option edge.selected
                              val selectable = is_selectable
                              val sourceX = place.source_x
                              val sourceY = place.source_y
                              val targetX = place.target_x
                              val targetY = place.target_y
                              val sourcePosition = place.source_position
                              val targetPosition = place.target_position
                              val interactionWidth = Js.Optdef.option edge.interaction_width
                           end) )
                    |])
          end))

let edge_renderer =
  React.memo (fun (props : visibility_props Js.t) ->
      let { options_store; _ } : Stores.t = use_stores () in
      let rf_id = use_store options_store (fun s -> s.rf_id) in
      let no_pan_class_name = use_store options_store (fun s -> s.no_pan_class_name) in
      let edges_focusable = use_store options_store (fun s -> s.edges_focusable) in
      let elements_selectable = use_store options_store (fun s -> s.elements_selectable) in
      let connection_mode = use_store options_store (fun s -> s.connection_mode) in
      let edge_ids = use_visible_edge_ids props##.onlyRenderVisibleElements in
      React.tag "div"
        (object%js
           val className = Js.string "react-flow__edges"

           val children =
             elements edge_ids (fun id ->
                 React.jsx_keyed edge_wrapper
                   (object%js
                      val id = id
                      val edgesFocusable = edges_focusable
                      val elementsSelectable = elements_selectable
                      val noPanClassName = no_pan_class_name
                      val rfId = rf_id
                      val connectionMode = connection_mode
                   end)
                   id)
        end))

let to_transform_string ((x, y, zoom) : transform) =
  Js.string ("translate(" ^ Geometry.text x ^ "px," ^ Geometry.text y ^ "px) scale(" ^ Geometry.text zoom ^ ")")

(* Writes the transform to the DOM, so panning alone does not render. *)
let viewport =
  React.component (fun (props : React.children Js.t) ->
      let { viewport_store; _ } : Stores.t = use_stores () in
      let viewport_ref : Dom_html.element Js.t Js.opt React.react_ref Js.t = React.use_ref Js.null in
      let initial_transform, _ = React.use_state (fun () -> (Store.state viewport_store).transform) in
      React.use_layout_effect
        (fun () ->
          let previous = ref None in
          let apply () =
            let transform = (Store.state viewport_store).transform in
            let same =
              match (!previous, transform) with
              | Some ((px : float), (py : float), (pzoom : float)), (x, y, zoom) -> x = px && y = py && zoom = pzoom
              | None, _ -> false
            in
            if not same then begin
              previous := Some transform;
              Js.Opt.iter viewport_ref##.current (fun node ->
                  (Js.Unsafe.coerce node##.style)##.transform := to_transform_string transform)
            end
          in
          apply ();
          Store.subscribe viewport_store (React.callback apply))
        [| any viewport_store |];
      React.tag "div"
        (object%js
           val ref = viewport_ref
           val className = Js.string "react-flow__viewport"
           val style = object%js val transform = to_transform_string initial_transform end
           val children = props##.children
        end))

class type store_updater_props = object
  method nodes : node Vec.t Js.readonly_prop
  method edges : edge Vec.t Js.readonly_prop
  method onNodesChange : (node Changeset.t -> unit) Js.callback Js.readonly_prop
  method onEdgesChange : (edge Changeset.t -> unit) Js.callback Js.readonly_prop
end

type controlled = {
  nodes : node Vec.t;
  edges : edge Vec.t;
  on_nodes_change : (node Changeset.t -> unit) Js.callback;
  on_edges_change : (edge Changeset.t -> unit) Js.callback;
}

let store_updater =
  React.component (fun (props : store_updater_props Js.t) ->
      let nodes = props##.nodes and edges = props##.edges in
      let on_nodes_change = props##.onNodesChange and on_edges_change = props##.onEdgesChange in
      let { options_store; _ } : Stores.t = use_stores () in
      let previous = React.use_ref None in
      React.use_effect
        (fun () ->
          let { set_nodes; set_edges; _ } : Stores.options = Store.state options_store in
          let changed same = match previous##.current with Some previous -> not (same previous) | None -> true in
          if changed (fun previous -> previous.nodes == nodes) then set_nodes nodes;
          if changed (fun previous -> previous.edges == edges) then set_edges edges;
          if changed (fun previous -> previous.on_nodes_change == on_nodes_change) then
            Store.set options_store { (Store.state options_store) with on_nodes_change = Some on_nodes_change };
          if changed (fun previous -> previous.on_edges_change == on_edges_change) then
            Store.set options_store { (Store.state options_store) with on_edges_change = Some on_edges_change };
          previous##.current := Some { nodes; edges; on_nodes_change; on_edges_change })
        [| any nodes; any edges; any on_nodes_change; any on_edges_change |];
      React.null)

let graph_view =
  React.memo (fun (props : visibility_props Js.t) ->
      let { options_store; _ } : Stores.t = use_stores () in
      let rf_id = use_store options_store (fun s -> s.rf_id) in
      let no_pan_class_name = use_store options_store (fun s -> s.no_pan_class_name) in
      let config = React.use_memo (fun () -> { rf_id; no_pan_class_name }) [| any rf_id; any no_pan_class_name |] in
      let layer kind =
        React.jsx kind (object%js val onlyRenderVisibleElements = props##.onlyRenderVisibleElements end)
      in
      let edges = layer edge_renderer in
      let nodes = layer node_renderer in
      React.provide handle_config_context config
        (React.jsxs viewport (object%js val children = any (Js.array [| edges; nodes |]) end)))

class type react_flow_props = object
  method stores : Stores.t Js.readonly_prop
  method nodes : node Vec.t Js.readonly_prop
  method edges : edge Vec.t Js.readonly_prop
  method onNodesChange : (node Changeset.t -> unit) Js.callback Js.readonly_prop
  method onEdgesChange : (edge Changeset.t -> unit) Js.callback Js.readonly_prop
  method onlyRenderVisibleElements : bool Js.readonly_prop
end

let react_flow =
  React.component (fun (props : react_flow_props Js.t) ->
      let updater =
        React.jsx store_updater
          (object%js
             val nodes = props##.nodes
             val edges = props##.edges
             val onNodesChange = props##.onNodesChange
             val onEdgesChange = props##.onEdgesChange
          end)
      in
      let view =
        React.tag "div"
          (object%js
             val className = Js.string "react-flow"

             val children =
               React.jsx graph_view
                 (object%js val onlyRenderVisibleElements = props##.onlyRenderVisibleElements end)
          end)
      in
      React.provide_all store_context props##.stores [| updater; view |])

(* The application's controlled state, for the driver. *)
type app_state = {
  nodes : node Vec.t;
  edges : edge Vec.t;
  set_nodes : (node Vec.t -> node Vec.t) -> unit;
  set_edges : (edge Vec.t -> edge Vec.t) -> unit;
}

class type app_props = object
  method initialNodes : node Vec.t Js.readonly_prop
  method initialEdges : edge Vec.t Js.readonly_prop
  method handle : app_state option ref Js.readonly_prop
  method stores : Stores.t Js.readonly_prop
  method onlyRenderVisibleElements : bool Js.readonly_prop
end

let app =
  React.component (fun (props : app_props Js.t) ->
      let nodes, set_nodes = React.use_state (fun () -> props##.initialNodes) in
      let edges, set_edges = React.use_state (fun () -> props##.initialEdges) in
      let on_nodes_change =
        React.use_callback
          (Js.wrap_callback (fun changes -> set_nodes (fun current -> Changeset.apply_to_nodes changes current)))
          [||]
      in
      let on_edges_change =
        React.use_callback
          (Js.wrap_callback (fun changes -> set_edges (fun current -> Changeset.apply_to_edges changes current)))
          [||]
      in
      let handle = props##.handle in
      handle := Some { nodes; edges; set_nodes; set_edges };
      React.jsx react_flow
        (object%js
           val stores = props##.stores
           val nodes = nodes
           val edges = edges
           val onNodesChange = on_nodes_change
           val onEdgesChange = on_edges_change
           val onlyRenderVisibleElements = props##.onlyRenderVisibleElements
        end))
