(* An element as line segments and curves, for hit tests: element/utils.ts and the collision part of
   element/shape.ts. Boxes are in their unrotated position, and elements with points in their rotated
   one. *)

type t = { lines : Segment.t array; curves : Curve.t array }

let proportional_radius = 0.25
let adaptive_radius = 32.

let corner_radius size (element : Element.t) =
  match element.roundness with
  | Sharp -> 0.
  | Adaptive when size > adaptive_radius /. proportional_radius -> adaptive_radius
  | Proportional | Adaptive -> size *. proportional_radius

(* Are the first and the last point close enough to close the path? *)
let is_loop points =
  let count = Array.length points in
  count >= 3 && Point.distance points.(0) points.(count - 1) <= 8.

let distance_squared (a : Point.t) (b : Point.t) = ((a.x -. b.x) ** 2.) +. ((a.y -. b.y) ** 2.)

let distance_to_segment_squared (p : Point.t) (v : Point.t) (w : Point.t) =
  let length = distance_squared v w in
  if length = 0. then distance_squared p v
  else
    let t = (((p.x -. v.x) *. (w.x -. v.x)) +. ((p.y -. v.y) *. (w.y -. v.y))) /. length in
    let t = Float.max 0. (Float.min 1. t) in
    distance_squared p { x = v.x +. ((w.x -. v.x) *. t); y = v.y +. ((w.y -. v.y) *. t) }

(* Ramer–Douglas–Peucker, from points-on-curve. *)
let simplify points epsilon =
  let kept = Dynarray.of_array [| points.(0) |] in
  let rec go start stop =
    let first = points.(start) and last = points.(stop - 1) in
    let most = ref 0. and farthest = ref 1 in
    for i = start + 1 to stop - 2 do
      let distance = distance_to_segment_squared points.(i) first last in
      if distance > !most then begin
        most := distance;
        farthest := i
      end
    done;
    if sqrt !most > epsilon then begin
      go start (!farthest + 1);
      go !farthest stop
    end
    else Dynarray.add_last kept last
  in
  go 0 (Array.length points);
  Dynarray.to_array kept

(* The path of an element with points, rotated but still relative to its position. *)
let collision_ops (element : Element.t) =
  let { Element.angle; points; _ } = element in
  let position = Element.position element in
  let center = Box.center (Box.of_points (Array.map (Point.add position) points)) in
  let rotated p = Point.subtract (Point.rotate (Point.add position p) center angle) position in
  let curve through =
    let options =
      {
        Rough.seed = element.seed;
        random = Seeded.create element.seed;
        roughness = 0.;
        multi_stroke = false;
        preserve_vertices = true;
        fill = false;
      }
    in
    let ops = Rough.path_ops (Rough.curve through options) in
    Arrays.slice ops 0 (min (Array.length ops) (Array.length points))
    |> Array.map (function
      | Rough.Move p -> Rough.Move (rotated p)
      | Line_to p -> Line_to (rotated p)
      | Curve_to (a, b, p) -> Curve_to (rotated a, rotated b, rotated p))
  in
  match (element.kind, element.roundness) with
  | Freedraw, _ -> curve (simplify points 0.75)
  | _, Sharp ->
      Array.mapi (fun i p -> if i = 0 then Rough.Move (rotated p) else Line_to (rotated p)) points
  | _ -> curve points

let of_path (element : Element.t) =
  let placed = Point.add (Element.position element) in
  let lines = Dynarray.create () and curves = Dynarray.create () in
  let trace previous = function
    | Rough.Move p -> p
    | Line_to p ->
        Dynarray.add_last lines (Segment.make (placed previous) (placed p));
        p
    | Curve_to (a, b, p) ->
        Dynarray.add_last curves
          { Curve.first = placed previous; control1 = placed a; control2 = placed b; last = placed p };
        p
  in
  ignore (Array.fold_left trace Point.origin (collision_ops element));
  { lines = Dynarray.to_array lines; curves = Dynarray.to_array curves }

(* The sides that join four corner curves, which are in order around the shape. *)
let with_sides (a : Curve.t) (b : Curve.t) (c : Curve.t) (d : Curve.t) =
  {
    lines =
      [|
        Segment.make a.last b.first;
        Segment.make b.last c.first;
        Segment.make c.last d.first;
        Segment.make d.last a.first;
      |];
    curves = [| a; b; c; d |];
  }

let of_rectangle (element : Element.t) =
  let radius = corner_radius (Float.min element.width element.height) element in
  let radius = if radius = 0. then 0.01 else radius in
  let left = element.x and top = element.y in
  let right = left +. element.width and bottom = top +. element.height in
  (* From one end of a corner two thirds of the way to its vertex. *)
  let corner (x1, y1) (x, y) (x2, y2) =
    let towards px py = { Point.x = px +. (2. /. 3. *. (x -. px)); y = py +. (2. /. 3. *. (y -. py)) } in
    {
      Curve.first = { x = x1; y = y1 };
      control1 = towards x1 y1;
      control2 = towards x2 y2;
      last = { x = x2; y = y2 };
    }
  in
  with_sides
    (corner (left, top +. radius) (left, top) (left +. radius, top))
    (corner (right -. radius, top) (right, top) (right, top +. radius))
    (corner (right, bottom -. radius) (right, bottom) (right -. radius, bottom))
    (corner (left +. radius, bottom) (left, bottom) (left, bottom -. radius))

let of_diamond (element : Element.t) =
  let { Element.x; y; width; height; roundness; _ } = element in
  (* One more, because roughjs could not draw a 0. *)
  let top_x = Float.floor (width /. 2.) +. 1. in
  let right_y = Float.floor (height /. 2.) +. 1. in
  let radius side = if roundness = Sharp then side *. 0.01 else corner_radius (Float.abs side) element in
  let vertical = radius top_x and horizontal = radius right_y in
  let corner (x, y) (from_x, from_y) (to_x, to_y) =
    let vertex = { Point.x; y } in
    {
      Curve.first = { x = x +. from_x; y = y +. from_y };
      control1 = vertex;
      control2 = vertex;
      last = { x = x +. to_x; y = y +. to_y };
    }
  in
  with_sides
    (corner (x +. width, y +. right_y) (-.vertical, -.horizontal) (-.vertical, horizontal))
    (corner (x +. top_x, y +. height) (vertical, -.horizontal) (-.vertical, -.horizontal))
    (corner (x +. 0., y +. right_y) (vertical, horizontal) (vertical, -.horizontal))
    (corner (x +. top_x, y +. 0.) (-.vertical, horizontal) (vertical, horizontal))

let cache : (Element.t, int * t) Weak_map.t = Weak_map.create ()

(* Computes a shape once for each version of an element. *)
let cached compute (element : Element.t) =
  match Weak_map.find_opt cache element with
  | Some (version, shape) when version = element.version -> shape
  | _ ->
      let shape = compute element in
      Weak_map.set cache element (element.version, shape);
      shape

let path = cached of_path
let rectangle = cached of_rectangle
let diamond = cached of_diamond
