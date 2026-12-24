(* The types of @xyflow/system that the rendering core uses, for flat graphs. *)

type position = Top | Right | Bottom | Left
type handle_type = Source | Target
type connection_mode = Strict | Loose
type z_index_mode = Auto | Basic | Manual

type xy = { x : float; y : float }
type dimensions = { width : float; height : float }
type measured = { measured_width : float option; measured_height : float option }
type coordinate_extent = (float * float) * (float * float)
type extent = Parent | Bounds of coordinate_extent
type transform = float * float * float

type handle = {
  handle_type : handle_type;
  handle_position : position;
  handle_x : float;
  handle_y : float;
  handle_width : float option;
  handle_height : float option;
  handle_id : string option;
}

type handle_bounds = {
  bounds_id : string option;
  bounds_width : float;
  bounds_height : float;
  bounds_node_id : string;
  bounds_x : float;
  bounds_y : float;
  bounds_position : position;
  bounds_type : handle_type;
}

type node_handle_bounds = { sources : handle_bounds Vec.t; targets : handle_bounds Vec.t }
type data = { label : string }

type node = {
  id : string;
  position : xy;
  data : data;
  width : float option;
  height : float option;
  handles : handle array option;
  selected : bool option;
  dragging : bool option;
  draggable : bool option;
  selectable : bool option;
  connectable : bool option;
  focusable : bool option;
  hidden : bool option;
  z_index : float option;
  initial_width : float option;
  initial_height : float option;
  origin : (float * float) option;
  extent : extent option;
  parent_id : string option;
  measured : measured option;
}

type internals = {
  position_absolute : xy;
  handle_bounds : node_handle_bounds option;
  z : float;
  user_node : node;
  is_parent : bool;
}

(* The user's fields, the measured size and the internals. *)
type internal_node = {
  id : string;
  position : xy;
  data : data;
  width : float option;
  height : float option;
  handles : handle array option;
  selected : bool option;
  dragging : bool option;
  draggable : bool option;
  selectable : bool option;
  connectable : bool option;
  focusable : bool option;
  hidden : bool option;
  z_index : float option;
  initial_width : float option;
  initial_height : float option;
  origin : (float * float) option;
  extent : extent option;
  parent_id : string option;
  measured : measured;
  internals : internals;
}

type edge = {
  id : string;
  source : string;
  target : string;
  source_handle : string option;
  target_handle : string option;
  selected : bool option;
  selectable : bool option;
  focusable : bool option;
  z_index : float option;
  interaction_width : float option;
}

type connection = {
  edge_id : string;
  from_node : string;
  to_node : string;
  from_handle : string option;
  to_handle : string option;
}

type node_lookup = internal_node Table.t
type edge_lookup = edge Table.t
type connection_lookup = connection Table.t Table.t

let position_name = function Top -> "top" | Right -> "right" | Bottom -> "bottom" | Left -> "left"
let type_name = function Source -> "source" | Target -> "target"
let get option default = match option with Some value -> value | None -> default
