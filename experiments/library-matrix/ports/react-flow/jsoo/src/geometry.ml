(* utils/general.ts, utils/graph.ts and utils/edges/*.ts of @xyflow/system. *)
open Js_of_ocaml
open Model

type rect = { left : float; top : float; rect_width : float; rect_height : float }
type box = { x1 : float; y1 : float; mutable x2 : float; mutable y2 : float }

let max (a : float) b = if a > b then a else b
let min (a : float) b = if a < b then a else b
let infinite_extent : coordinate_extent = ((neg_infinity, neg_infinity), (infinity, infinity))
let clamp value low high = min (max value low) high

let clamp_position position (((min_x, min_y), (max_x, max_y)) : coordinate_extent) (size : dimensions) =
  { x = clamp position.x min_x (max_x -. size.width); y = clamp position.y min_y (max_y -. size.height) }

(* The measured size, else the one the user set, else the initial one. *)
let first_size measured set initial =
  match measured with
  | Some size -> size
  | None -> ( match set with Some size -> size | None -> ( match initial with Some size -> size | None -> 0. ))

let user_node_dimensions (node : node) : dimensions =
  let measured_width, measured_height =
    match node.measured with
    | Some { measured_width; measured_height } -> (measured_width, measured_height)
    | None -> (None, None)
  in
  { width = first_size measured_width node.width node.initial_width;
    height = first_size measured_height node.height node.initial_height }

let node_width (node : internal_node) = first_size node.measured.measured_width node.width node.initial_width
let node_height (node : internal_node) = first_size node.measured.measured_height node.height node.initial_height
let get_node_dimensions node : dimensions = { width = node_width node; height = node_height node }

let known measured set initial =
  match (measured, set, initial) with None, None, None -> false | _ -> true

let node_has_dimensions (node : internal_node) =
  known node.measured.measured_width node.width node.initial_width
  && known node.measured.measured_height node.height node.initial_height

let get_node_position_with_origin (node : node) node_origin =
  let { width; height } : dimensions = user_node_dimensions node in
  let origin_x, origin_y = get node.origin node_origin in
  let offset_x = width *. origin_x in
  let offset_y = height *. origin_y in
  { x = node.position.x -. offset_x; y = node.position.y -. offset_y }

let get_bounds_of_boxes a b =
  { x1 = min a.x1 b.x1; y1 = min a.y1 b.y1; x2 = max a.x2 b.x2; y2 = max a.y2 b.y2 }

let box_to_rect { x1; y1; x2; y2 } = { left = x1; top = y1; rect_width = x2 -. x1; rect_height = y2 -. y1 }

let node_to_box node =
  let { x; y } = node.internals.position_absolute in
  { x1 = x; y1 = y; x2 = x +. node_width node; y2 = y +. node_height node }

let get_rects_overlapping_area a_x a_y a_width a_height b_x b_y b_width b_height =
  let x_overlap = max 0. (min (a_x +. a_width) (b_x +. b_width) -. max a_x b_x) in
  let y_overlap = max 0. (min (a_y +. a_height) (b_y +. b_height) -. max a_y b_y) in
  Float.ceil (x_overlap *. y_overlap)

let get_overlapping_area a b =
  get_rects_overlapping_area a.left a.top a.rect_width a.rect_height b.left b.top b.rect_width b.rect_height

let get_nodes_inside ?(partially = false) ?(exclude_non_selectable_nodes = false) (nodes : node_lookup) rect
    ((tx, ty, scale) : transform) =
  let pane_x = (rect.left -. tx) /. scale in
  let pane_y = (rect.top -. ty) /. scale in
  let pane_width = rect.rect_width /. scale in
  let pane_height = rect.rect_height /. scale in
  let visible_nodes = Vec.create () in
  Table.iter_values nodes (fun node ->
      let selectable = get node.selectable true in
      let hidden = get node.hidden false in
      if not ((exclude_non_selectable_nodes && not selectable) || hidden) then begin
        let width = node_width node in
        let height = node_height node in
        let { x; y } = node.internals.position_absolute in
        let overlapping_area = get_rects_overlapping_area pane_x pane_y pane_width pane_height x y width height in
        let area = width *. height in
        let partially_visible = partially && overlapping_area > 0. in
        let force_initial_render = Option.is_none node.internals.handle_bounds in
        if force_initial_render || partially_visible || overlapping_area >= area || get node.dragging false then
          Vec.push visible_nodes node
      end);
  visible_nodes

let is_edge_visible source_node target_node width height ((tx, ty, scale) : transform) =
  let edge_box = get_bounds_of_boxes (node_to_box source_node) (node_to_box target_node) in
  if edge_box.x1 = edge_box.x2 then edge_box.x2 <- edge_box.x2 +. 1.;
  if edge_box.y1 = edge_box.y2 then edge_box.y2 <- edge_box.y2 +. 1.;
  let view_rect =
    { left = -.tx /. scale; top = -.ty /. scale; rect_width = width /. scale; rect_height = height /. scale }
  in
  get_overlapping_area view_rect (box_to_rect edge_box) > 0.

let raised elevate_on_select (node : internal_node) =
  if Option.is_some node.parent_id || (elevate_on_select && get node.selected false) then node.internals.z else 0.

let get_elevated_edge_z_index ?(selected = false) ?(z_index = 0.) ?(elevate_on_select = false) ?(mode = Basic)
    source_node target_node =
  match mode with
  | Manual -> z_index
  | Auto | Basic ->
    let edge_z = if elevate_on_select && selected then z_index +. 1000. else z_index in
    edge_z +. max (raised elevate_on_select source_node) (raised elevate_on_select target_node)

type edge_position = {
  source_x : float;
  source_y : float;
  target_x : float;
  target_y : float;
  source_position : position;
  target_position : position;
}

let non_zero size = match size with Some size -> size <> 0. | None -> false

let is_node_initialized (node : internal_node) =
  (Option.is_some node.internals.handle_bounds || match node.handles with Some handles -> Array.length handles > 0 | None -> false)
  && (non_zero node.measured.measured_width || non_zero node.width || non_zero node.initial_width)

let get_handle bounds handle_id =
  match handle_id with
  | None | Some "" -> if Vec.length bounds > 0 then Some (Vec.get bounds 0) else None
  | Some id ->
    let rec find i =
      if i = Vec.length bounds then None
      else
        let bound = Vec.get bounds i in
        match bound.bounds_id with Some other when String.equal other id -> Some bound | _ -> find (i + 1)
    in
    find 0

let get_handle_position node handle =
  let x = handle.bounds_x +. node.internals.position_absolute.x in
  let y = handle.bounds_y +. node.internals.position_absolute.y in
  let width = handle.bounds_width and height = handle.bounds_height in
  match handle.bounds_position with
  | Top -> { x = x +. (width /. 2.); y }
  | Right -> { x = x +. width; y = y +. (height /. 2.) }
  | Bottom -> { x = x +. (width /. 2.); y = y +. height }
  | Left -> { x; y = y +. (height /. 2.) }

let get_edge_position source_node target_node source_handle target_handle connection_mode =
  if (not (is_node_initialized source_node)) || not (is_node_initialized target_node) then None
  else
    let source_bounds =
      match source_node.internals.handle_bounds with Some { sources; _ } -> sources | None -> Vec.create ()
    in
    let target_bounds =
      match target_node.internals.handle_bounds with
      | Some { sources; targets } -> (
        match connection_mode with Strict -> targets | Loose -> Vec.concat targets sources)
      | None -> Vec.create ()
    in
    match (get_handle source_bounds source_handle, get_handle target_bounds target_handle) with
    | Some source_handle, Some target_handle ->
      let source = get_handle_position source_node source_handle in
      let target = get_handle_position target_node target_handle in
      Some
        { source_x = source.x;
          source_y = source.y;
          target_x = target.x;
          target_y = target.y;
          source_position = source_handle.bounds_position;
          target_position = target_handle.bounds_position }
    | _ -> None

let calculate_control_offset distance curvature =
  if distance >= 0. then 0.5 *. distance else curvature *. 25. *. sqrt (-.distance)

let get_control_with_curvature pos x1 y1 x2 y2 c =
  match pos with
  | Left -> (x1 -. calculate_control_offset (x1 -. x2) c, y1)
  | Right -> (x1 +. calculate_control_offset (x2 -. x1) c, y1)
  | Top -> (x1, y1 -. calculate_control_offset (y1 -. y2) c)
  | Bottom -> (x1, y1 +. calculate_control_offset (y2 -. y1) c)

let get_bezier_edge_center source_x source_y target_x target_y source_control_x source_control_y target_control_x
    target_control_y =
  let center_x =
    (source_x *. 0.125) +. (source_control_x *. 0.375) +. (target_control_x *. 0.375) +. (target_x *. 0.125)
  in
  let center_y =
    (source_y *. 0.125) +. (source_control_y *. 0.375) +. (target_control_y *. 0.375) +. (target_y *. 0.125)
  in
  (center_x, center_y, Float.abs (center_x -. source_x), Float.abs (center_y -. source_y))

(* As JavaScript prints numbers. *)
let text (x : float) = Js.to_bytestring (Js.float x)##toString

let get_bezier_path ?(curvature = 0.25) source_x source_y source_position target_x target_y target_position =
  let source_control_x, source_control_y =
    get_control_with_curvature source_position source_x source_y target_x target_y curvature
  in
  let target_control_x, target_control_y =
    get_control_with_curvature target_position target_x target_y source_x source_y curvature
  in
  let label_x, label_y, offset_x, offset_y =
    get_bezier_edge_center source_x source_y target_x target_y source_control_x source_control_y target_control_x
      target_control_y
  in
  ( "M" ^ text source_x ^ "," ^ text source_y ^ " C" ^ text source_control_x ^ "," ^ text source_control_y ^ " "
    ^ text target_control_x ^ "," ^ text target_control_y ^ " " ^ text target_x ^ "," ^ text target_y,
    label_x,
    label_y,
    offset_x,
    offset_y )
