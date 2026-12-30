(* The types of react-grid-layout. Grid units are floats: [y] may be infinite and authored geometry
   may be fractional. *)
type handle = N | S | E | W | NE | NW | SE | SW

let is_north = function N | NE | NW -> true | S | E | W | SE | SW -> false
let is_south = function S | SE | SW -> true | N | E | W | NE | NW -> false
let is_east = function E | NE | SE -> true | N | S | W | NW | SW -> false
let is_west = function W | NW | SW -> true | N | S | E | NE | SE -> false
let mirror = function N -> N | S -> S | E -> W | W -> E | NE -> NW | NW -> NE | SE -> SW | SW -> SE

let handle_name = function
  | N -> "n"
  | S -> "s"
  | E -> "e"
  | W -> "w"
  | NE -> "ne"
  | NW -> "nw"
  | SE -> "se"
  | SW -> "sw"

type cell = { x : float; y : float }
type size = { w : float; h : float }
type placeholder = { i : string; x : float; y : float; w : float; h : float }

(* The [data-grid] prop of a child. *)
type data_grid = {
  x : float;
  y : float;
  w : float;
  h : float;
  min_w : float option;
  max_w : float option;
  min_h : float option;
  max_h : float option;
}

(* Shared and mutable, as in the original: compaction moves the items of its input. *)
type layout_item = {
  i : string;
  mutable x : float;
  mutable y : float;
  mutable w : float;
  mutable h : float;
  min_w : float option;
  max_w : float option;
  min_h : float option;
  max_h : float option;
  mutable moved : bool;
  static : bool;
  is_draggable : bool option;
  is_resizable : bool option;
  resize_handles : handle array option;
  constraints : grid_constraint array option;
  is_bounded : bool option;
}

and grid_constraint = {
  name : string;
  constrain_position : (constraint_context -> layout_item -> cell -> cell) option;
  constrain_size : (constraint_context -> layout_item -> handle -> size -> size) option;
}

and constraint_context = {
  cols : float;
  max_rows : float;
  container_width : float;
  container_height : unit -> float;
  row_height : float;
  margin : float * float;
}

type layout = layout_item array

let new_item i ~x ~y ~w ~h =
  { i;
    x;
    y;
    w;
    h;
    min_w = None;
    max_w = None;
    min_h = None;
    max_h = None;
    moved = false;
    static = false;
    is_draggable = None;
    is_resizable = None;
    resize_handles = None;
    constraints = None;
    is_bounded = None }

type compact_type = Vertical | Horizontal | Free

type compactor = {
  compact_type : compact_type;
  allow_overlap : bool;
  prevent_collision : bool;
  compact : layout -> cols:float -> layout;
}

type direction = Ltr | Rtl

type geometry = {
  cols : float;
  margin : float * float;
  max_rows : float;
  row_height : float;
  container_width : float;
  container_padding : float * float;
  direction : direction;
}

(* Pixels. *)
type point = { left : float; top : float }
type extent = { width : float; height : float }
type rect = { left : float; top : float; width : float; height : float }
