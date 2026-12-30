(* react-resizable's Resizable: handles on a child, each one a [Draggable_core]. *)
open Model

type phase = Start | Resize | Stop
type data = { node : Page.element; size : extent; handle : handle }
type handler = Page.event -> data -> unit

(* What every handle's [Draggable_core] gets. *)
type draggable_opts = { disabled : bool }

type props = {
  draggable_opts : draggable_opts;
  class_name : string;
  width : float;
  height : float;
  min_constraints : float * float;
  max_constraints : float * float;
  on_resize_start : handler;
  on_resize : handler;
  on_resize_stop : handler;
  transform_scale : float;
  resize_handles : handle array;
  render_handle : (handle -> Page.node_ref -> React.element) option;
  child : React.element;
}

type instance = {
  mutable props : props;
  mutable handle_rect : Page.dom_rect option;
  mutable slack : float * float;  (** What the constraints have held back so far. *)
  mutable size : extent option;
  refs : Page.node_ref Table.Names.t;
  handlers : Draggable_core.handler Table.Names.t;
}

let create props =
  { props;
    handle_rect = None;
    slack = (0., 0.);
    size = None;
    refs = Table.Names.create 8;
    handlers = Table.Names.create 8 }

let reset self =
  self.handle_rect <- None;
  self.slack <- (0., 0.);
  self.size <- None

let constrained self width height : extent =
  let min_w, min_h = self.props.min_constraints in
  let max_w, max_h = self.props.max_constraints in
  let slack_w, slack_h = self.slack in
  let fit_w = Num.min max_w (Num.max min_w (width +. slack_w)) in
  let fit_h = Num.min max_h (Num.max min_h (height +. slack_h)) in
  self.slack <- (slack_w +. (width -. fit_w), slack_h +. (height -. fit_h));
  { width = fit_w; height = fit_h }

(* West and north handles move with the item's edge. *)
let edge_movement self axis node =
  let rect = Page.rect_of node in
  let movement =
    match self.handle_rect with
    | Some last ->
      ( (if is_west axis then rect.left -. last.left else 0.),
        if is_north axis then rect.top -. last.top else 0. )
    | None -> (0., 0.)
  in
  self.handle_rect <- Some rect;
  movement

let handle self phase axis event ({ node; delta_x; delta_y } : Draggable_core.data) =
  if phase = Start then reset self;
  let moved_x, moved_y = if is_west axis || is_north axis then edge_movement self axis node else (0., 0.) in
  let delta_x = delta_x +. moved_x in
  let delta_y = delta_y +. moved_y in
  let delta_x = if is_west axis then -.delta_x else delta_x in
  let delta_y = if is_north axis then -.delta_y else delta_y in
  let { width; height; transform_scale; _ } = self.props in
  let base = Option.value self.size ~default:{ width; height } in
  let across = match axis with N | S -> 0. | _ -> delta_x /. transform_scale in
  let down = match axis with E | W -> 0. | _ -> delta_y /. transform_scale in
  let size = constrained self (base.width +. across) (base.height +. down) in
  match phase with
  | Start ->
    self.size <- Some size;
    self.props.on_resize_start event { node; size; handle = axis }
  | Resize ->
    self.size <- Some size;
    if size.width <> base.width || size.height <> base.height then
      self.props.on_resize event { node; size; handle = axis }
  | Stop ->
    let size = Option.value self.size ~default:size in
    self.props.on_resize_stop event { node; size; handle = axis };
    reset self

let remember table key make =
  match Table.Names.find_opt table key with
  | Some value -> value
  | None ->
    let value = make () in
    Table.Names.replace table key value;
    value

let phase_name = function Start -> "start" | Resize -> "resize" | Stop -> "stop"

let handler_of self phase axis =
  remember self.handlers
    (phase_name phase ^ ":" ^ handle_name axis)
    (fun () event data -> handle self phase axis event data)

let component =
  Elements.draggable_component (fun props mouse ->
      let self, _ = React.use_state (fun () -> create props) in
      self.props <- props;
      React.use_layout_effect (fun () -> Some (fun () -> reset self)) [||];
      let handles =
        Array.map
          (fun axis ->
            let name = handle_name axis in
            let node_ref = remember self.refs name Page.create_ref in
            let child =
              match props.render_handle with
              | Some render -> render axis node_ref
              | None ->
                Elements.plain_handle ~ref:node_ref
                  ~class_name:("react-resizable-handle react-resizable-handle-" ^ name)
            in
            React.jsx_keyed Draggable_core.component
              { disabled = props.draggable_opts.disabled;
                on_start = handler_of self Start axis;
                on_drag = handler_of self Resize axis;
                on_stop = handler_of self Stop axis;
                cancel = None;
                scale = 1.;
                node_ref;
                child }
              ("resizableHandle-" ^ name))
          props.resize_handles
      in
      let class_name =
        Elements.classes [ Elements.class_name_of props.child; props.class_name; "react-resizable" ]
      in
      Elements.with_handles props.child ~class_name mouse handles)
