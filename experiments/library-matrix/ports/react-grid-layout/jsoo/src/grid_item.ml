(* react/components/GridItem. *)
open Model
open Positions

type gesture = { event : Page.event; node : Page.element }
type drag_handler = string -> float -> float -> gesture -> unit
type resize_handler = string -> float -> float -> gesture -> handle -> unit

type handlers = {
  on_drag_start : drag_handler;
  on_drag : drag_handler;
  on_drag_stop : drag_handler;
  on_resize_start : resize_handler;
  on_resize : resize_handler;
  on_resize_stop : resize_handler;
}

type props = {
  geometry : geometry;
  item : layout_item;  (** What the constraints see. *)
  (* The item's geometry as it was when the grid rendered: the item itself may move. *)
  x : float;
  y : float;
  w : float;
  h : float;
  class_name : string;
  handlers : handlers option;  (** The placeholder has none. *)
  is_draggable : bool;
  is_resizable : bool;
  is_bounded : bool;
  css_transforms : bool;
  strategy : Style.strategy;
  drag_threshold : float;
  resize_handles : handle array;
  constraints : grid_constraint array;
  child : React.element;
}

(* A press that has not moved far enough to be a drag. *)
type pending = { from_x : float; from_y : float; mutable dx : float; mutable dy : float }

let no_rect : rect = { top = 0.; left = 0.; width = 0.; height = 0. }

let handle_label = function
  | N -> "Resize north"
  | S -> "Resize south"
  | E -> "Resize east"
  | W -> "Resize west"
  | NE -> "Resize northeast"
  | NW -> "Resize northwest"
  | SE -> "Resize southeast"
  | SW -> "Resize southwest"

let key_delta key handle =
  let across = if is_east handle then 1. else if is_west handle then -1. else 0. in
  let down = if is_south handle then 1. else if is_north handle then -1. else 0. in
  match key with
  | "ArrowRight" -> (across, 0.)
  | "ArrowLeft" -> (-.across, 0.)
  | "ArrowDown" -> (0., down)
  | "ArrowUp" -> (0., -.down)
  | _ -> (0., 0.)

let render props =
  let { geometry; item; x; y; w; h; handlers; is_draggable; is_resizable; constraints; strategy; _ } = props in
  let { container_width; row_height; margin = margin_x, margin_y; _ } = geometry in
  let i = item.i in
  let min_w = Constraints.or_one item.min_w and max_w = Constraints.or_infinity item.max_w in
  let min_h = Constraints.or_one item.min_h and max_h = Constraints.or_infinity item.max_h in
  let dragging, set_dragging = React.use_state (fun () -> false) in
  let resizing, set_resizing = React.use_state (fun () -> false) in
  let element_ref = Page.use_node_ref () in
  let drag_position = React.use_ref ({ left = 0.; top = 0. } : point) in
  let resize_position = React.use_ref no_rect in
  let painted = React.use_ref None in
  let pending = React.use_ref None in
  let edge_scroll = React.use_ref None in
  let stop_edge_scroll () =
    Option.iter (fun (controller : Edge_scroll.t) -> controller.stop ()) (React.current edge_scroll);
    React.set_current edge_scroll None
  in
  React.use_effect (fun () -> Some stop_edge_scroll) [||];
  let constraint_context node =
    { cols = geometry.cols;
      max_rows = geometry.max_rows;
      container_width;
      row_height;
      margin = geometry.margin;
      container_height =
        (fun () -> Option.fold (Option.bind node Page.offset_parent) ~none:0. ~some:Page.client_height) }
  in
  let constrained_cell position =
    Constraints.apply_position constraints item (cell_at geometry position ~w) (constraint_context None)
  in
  let rect_of live = item_rect geometry x y w h live in
  let paint live =
    Option.iter
      (fun element ->
        let style = strategy.calc_style (rect_of live) in
        let tracked =
          match React.current painted with
          | Some tracked -> tracked
          | None ->
            let tracked = Table.Names.create 8 in
            React.set_current painted (Some tracked);
            tracked
        in
        Style.paint element style tracked)
      (Page.node_of element_ref)
  in

  let start handlers event node position =
    let { x; y } : cell = constrained_cell position in
    handlers.on_drag_start i x y { event; node }
  in
  let on_drag_start event ({ node; _ } : Draggable_core.data) =
    match (handlers, Page.offset_parent node) with
    | Some handlers, Some offset_parent ->
      let { scale; calc_drag_position; _ } : Style.strategy = strategy in
      let parent = Page.rect_of offset_parent in
      let rect = Page.rect_of node in
      let client : point = { left = Page.client_x event; top = Page.client_y event } in
      let at : point =
        match calc_drag_position with
        | Some calc ->
          calc ~client ~offset:{ left = client.left -. rect.left; top = client.top -. rect.top }
        | None -> { left = rect.left /. scale; top = rect.top /. scale }
      in
      let position : point =
        { left =
            at.left -. (parent.left /. scale) +. Page.scroll_left offset_parent -. Page.client_left offset_parent;
          top = at.top -. (parent.top /. scale) +. Page.scroll_top offset_parent -. Page.client_top offset_parent }
      in
      React.set_current drag_position position;
      stop_edge_scroll ();
      React.set_current edge_scroll (Some (Edge_scroll.make node));
      set_dragging (fun _ -> true);
      if props.drag_threshold > 0. then
        React.set_current pending (Some { from_x = client.left; from_y = client.top; dx = 0.; dy = 0. })
      else start handlers event node position
    | _ -> ()
  in
  (* Follows the pointer by a distance, once the press has become a drag. *)
  let follow handlers event node dx dy =
    Option.iter
      (fun (controller : Edge_scroll.t) -> controller.feed (Page.client_x event) (Page.client_y event))
      (React.current edge_scroll);
    let { left; top } : point = React.current drag_position in
    let left = left +. dx and top = top +. dy in
    let position : point =
      match Page.offset_parent node with
      | Some offset_parent when props.is_bounded ->
        let height = units_to_pixels h row_height margin_y in
        let width = units_to_pixels w (column_width geometry) margin_x in
        { top = clamp top 0. (Page.client_height offset_parent -. height);
          left = clamp left 0. (container_width -. width) }
      | _ -> { left; top }
    in
    React.set_current drag_position position;
    paint (Dragged position);
    let { x; y } : cell = constrained_cell position in
    handlers.on_drag i x y { event; node }
  in
  let on_drag event ({ node; delta_x; delta_y } : Draggable_core.data) =
    match handlers with
    | Some handlers when dragging -> (
      match React.current pending with
      | None -> follow handlers event node delta_x delta_y
      | Some press ->
        press.dx <- press.dx +. delta_x;
        press.dy <- press.dy +. delta_y;
        let travelled = Num.hypot (Page.client_x event -. press.from_x) (Page.client_y event -. press.from_y) in
        if travelled >= props.drag_threshold then begin
          React.set_current pending None;
          let { left; top; _ } : rect = rect_of Resting in
          React.set_current drag_position { left; top };
          start handlers event node { left; top };
          follow handlers event node press.dx press.dy
        end)
    | _ -> ()
  in
  let on_drag_stop event ({ node; _ } : Draggable_core.data) =
    stop_edge_scroll ();
    match handlers with
    | Some handlers when dragging ->
      let was_pending = Option.is_some (React.current pending) in
      React.set_current pending None;
      let position = React.current drag_position in
      set_dragging (fun _ -> false);
      React.set_current drag_position { left = 0.; top = 0. };
      if not was_pending then begin
        let { x; y } : cell = constrained_cell position in
        handlers.on_drag_stop i x y { event; node }
      end
    | _ -> ()
  in

  let is_rtl = geometry.direction = Rtl in
  let logical handle = if is_rtl then mirror handle else handle in
  let own_event event = Option.value (Page.native_event event) ~default:event in
  let on_resize_event phase event ({ node; size; handle } : Resizable.data) =
    (match (phase : Resizable.phase) with
    | Start -> set_resizing (fun _ -> true)
    | Resize -> ()
    | Stop ->
      set_resizing (fun _ -> false);
      React.set_current resize_position no_rect);
    Option.iter
      (fun handlers ->
        let rect = resize_in_direction handle (rect_of Resting) size container_width in
        React.set_current resize_position rect;
        if phase = Resize && resizing then paint (Resized rect);
        let handle = logical handle in
        let { w; h } : size =
          Constraints.apply_size constraints item (size_of geometry rect) handle (constraint_context (Some node))
        in
        let handler =
          match phase with
          | Start -> handlers.on_resize_start
          | Resize -> handlers.on_resize
          | Stop -> handlers.on_resize_stop
        in
        handler i w h { event = own_event event; node } handle)
      handlers
  in

  let rect =
    rect_of
      (if dragging && Option.is_none (React.current pending) then Dragged (React.current drag_position)
       else if resizing then Resized (React.current resize_position)
       else Resting)
  in
  React.use_layout_effect
    (fun () ->
      if dragging && Option.is_none (React.current edge_scroll) then
        Option.iter
          (fun element -> React.set_current edge_scroll (Some (Edge_scroll.make element)))
          (Page.node_of element_ref);
      None)
    [| React.dep dragging |];
  (* Rendering has caught up with the painted style. *)
  React.use_layout_effect_always (fun () ->
      (match (React.current painted, Page.node_of element_ref) with
      | Some tracked, Some element ->
        React.set_current painted None;
        Style.paint element (strategy.calc_style rect) tracked
      | _ -> ());
      None);
  let col_width = column_width geometry in
  let limits w h = (units_to_pixels w col_width margin_x, units_to_pixels h row_height margin_y) in
  let limit_deps w h = React.[| dep w; dep h; dep col_width; dep row_height; dep geometry.margin |] in
  let min_constraints = React.use_memo (fun () -> limits min_w min_h) (limit_deps min_w min_h) in
  let max_constraints = React.use_memo (fun () -> limits max_w max_h) (limit_deps max_w max_h) in

  let draggable_opts =
    React.use_memo (fun () : Resizable.draggable_opts -> { disabled = not is_resizable }) [| React.dep is_resizable |]
  in

  let on_key_down event handle =
    let is_modified = Page.ctrl_key event || Page.meta_key event || Page.alt_key event in
    if is_resizable && not (resizing || dragging || Page.default_prevented event || is_modified) then begin
      let dw, dh = key_delta (Page.key event) handle in
      if dw <> 0. || dh <> 0. then begin
        Page.prevent_default event;
        Page.stop_propagation event;
        let node = Page.current_target event in
        let handle = logical handle in
        let size =
          Constraints.apply_size constraints item
            { w = clamp (w +. dw) min_w max_w; h = clamp (h +. dh) min_h max_h }
            handle
            (constraint_context (Some (Option.value (Page.node_of element_ref) ~default:node)))
        in
        if size.w <> w || size.h <> h then
          Option.iter
            (fun handlers ->
              let gesture = { event = own_event event; node } in
              handlers.on_resize_start i w h gesture handle;
              handlers.on_resize i size.w size.h gesture handle;
              handlers.on_resize_stop i size.w size.h gesture handle)
            handlers
      end
    end
  in
  let render_handle handle node_ref =
    let is_vertical = match handle with N | S -> true | _ -> false in
    let value_max = if is_vertical then max_h else max_w in
    Elements.handle
      { ref = node_ref;
        class_name = "react-resizable-handle react-resizable-handle-" ^ handle_name handle;
        tab_index = 0;
        role = "slider";
        label = handle_label handle;
        orientation = (match handle with N | S -> Some "vertical" | E | W -> Some "horizontal" | _ -> None);
        value_min = (if is_vertical then min_h else min_w);
        value_max = (if Float.is_finite value_max then Some value_max else None);
        value_now = (if is_vertical then h else w);
        value_text = Num.text w ^ " by " ^ Num.text h;
        on_key_down = (fun event -> on_key_down event handle) }
  in

  let child = React.Children.only props.child in
  let class_name =
    Elements.classes
      [ "react-grid-item";
        Elements.class_name_of child;
        props.class_name;
        (if item.static then "static" else "");
        (if resizing then "resizing" else "");
        (if is_draggable then "react-draggable" else "");
        (if dragging then "react-draggable-dragging" else "");
        (if props.css_transforms then "cssTransforms" else "") ]
  in
  React.jsx Draggable_core.component
    { disabled = not is_draggable;
      on_start = on_drag_start;
      on_drag;
      on_stop = on_drag_stop;
      cancel = Some ".react-resizable-handle";
      scale = strategy.scale;
      node_ref = element_ref;
      child =
        React.jsx Resizable.component
          { draggable_opts;
            class_name = (if is_resizable then "" else "react-resizable-hide");
            width = rect.width;
            height = rect.height;
            min_constraints;
            max_constraints;
            on_resize_start = on_resize_event Start;
            on_resize = on_resize_event Resize;
            on_resize_stop = on_resize_event Stop;
            transform_scale = strategy.scale;
            resize_handles =
              (if is_rtl then Array.map mirror props.resize_handles else props.resize_handles);
            render_handle = (if is_resizable then Some render_handle else None);
            child =
              Elements.with_geometry child ~ref:element_ref ~class_name ~style:(strategy.calc_style rect) } }

let is_same_geometry a b =
  a.cols = b.cols && a.row_height = b.row_height
  && a.container_width = b.container_width
  && a.max_rows = b.max_rows && a.margin == b.margin
  && a.container_padding == b.container_padding
  && a.direction = b.direction

let is_same_limits (a : layout_item) (b : layout_item) =
  Constraints.is_same_limit a.min_w b.min_w
  && Constraints.is_same_limit a.max_w b.max_w
  && Constraints.is_same_limit a.min_h b.min_h
  && Constraints.is_same_limit a.max_h b.max_h

let is_same_handlers a b =
  match (a, b) with
  | Some a, Some b ->
    a.on_drag == b.on_drag && a.on_drag_stop == b.on_drag_stop && a.on_resize == b.on_resize
    && a.on_resize_stop == b.on_resize_stop
  | None, None -> true
  | Some _, None | None, Some _ -> false

let component =
  React.memo render (fun a b ->
      a.x = b.x && a.y = b.y && a.w = b.w && a.h = b.h
      && is_same_limits a.item b.item
      && is_same_geometry a.geometry b.geometry
      && a.child == b.child
      && a.strategy.scale = b.strategy.scale
      && a.is_draggable = b.is_draggable
      && a.is_resizable = b.is_resizable
      && a.is_bounded = b.is_bounded
      && a.css_transforms = b.css_transforms
      && is_same_handlers a.handlers b.handlers)
