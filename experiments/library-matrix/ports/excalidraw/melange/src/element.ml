(* Elements, and the two ways to change one: in place, and as a new version. *)

type kind = Rectangle | Diamond | Ellipse | Line | Arrow | Freedraw | Selection
type stroke_style = Solid | Dashed | Dotted
type roundness = Sharp | Proportional | Adaptive

type t = {
  id : string;
  kind : kind;
  mutable x : float;
  mutable y : float;
  mutable width : float;
  mutable height : float;
  mutable angle : float;
  stroke_color : string;
  background_color : string;
  fill_style : string;
  stroke_width : int;
  stroke_style : stroke_style;
  roughness : int;
  opacity : int;
  roundness : roundness;
  group_ids : string array;
  mutable index : string option;
  seed : int;
  mutable version : int;
  mutable version_nonce : int;
  is_deleted : bool;
  mutable points : Point.t array;  (** relative to the position; empty for boxes *)
}

let make ~id ~kind ~x ~y ~width ~height ?(angle = 0.) ?(background_color = "transparent") ?(stroke_width = 2)
    ?(stroke_style = Solid) ?(roughness = 1) ?(roundness = Sharp) ?(points = [||]) () =
  {
    id;
    kind;
    x;
    y;
    width;
    height;
    angle;
    stroke_color = "#1e1e1e";
    background_color;
    fill_style = "solid";
    stroke_width;
    stroke_style;
    roughness;
    opacity = 100;
    roundness;
    group_ids = [||];
    index = None;
    seed = Seeded.integer ();
    version = 1;
    version_nonce = 0;
    is_deleted = false;
    points;
  }

let kind_name = function
  | Rectangle -> "rectangle"
  | Diamond -> "diamond"
  | Ellipse -> "ellipse"
  | Line -> "line"
  | Arrow -> "arrow"
  | Freedraw -> "freedraw"
  | Selection -> "selection"

let stroke_style_name = function Solid -> "solid" | Dashed -> "dashed" | Dotted -> "dotted"

(* The package's roundness types, and 0 for its null. *)
let roundness_code = function Sharp -> 0 | Proportional -> 2 | Adaptive -> 3
let position { x; y; _ } = { Point.x; y }
let is_linear element = match element.kind with Line | Arrow -> true | _ -> false
let has_points element = match element.kind with Line | Arrow | Freedraw -> true | _ -> false
let is_in_group group_id element = Array.exists (String.equal group_id) element.group_ids

let is_transparent color =
  match String.length color with
  | 5 when color.[4] = '0' -> true
  | 9 when String.ends_with ~suffix:"00" color -> true
  | _ -> String.equal color "transparent"

let size_of_points points =
  let box = Box.of_points points in
  (Box.width box, Box.height box)

(* A copy that shares no array with the element. *)
let deep_copy element =
  {
    element with
    group_ids = Array.copy element.group_ids;
    points = Array.map (fun { Point.x; y } -> { Point.x; y }) element.points;
  }

let to_map elements =
  let map = Ordered_map.create () in
  Array.iter (fun element -> Ordered_map.set map element.id element) elements;
  map
