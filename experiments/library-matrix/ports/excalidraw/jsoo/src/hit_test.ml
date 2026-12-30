(* element/collision.ts and element/distance.ts: is a point on or in an element? *)

let distance_to_shape { Shape.lines; curves } point =
  let distances =
    Array.append
      (Array.map (fun line -> Segment.distance line point) lines)
      (Array.map (fun curve -> Curve.distance curve point) curves)
  in
  Array.fold_left Float.min infinity distances

let oval (element : Element.t) =
  {
    Oval.center = Element_bounds.center element;
    half_width = element.width /. 2.;
    half_height = element.height /. 2.;
  }

(* From the point to the outline. A box stays unrotated and the point turns the other way. *)
let distance (element : Element.t) point =
  let unrotated () = Point.rotate point (Element_bounds.center element) (-.element.angle) in
  match element.kind with
  | Rectangle | Selection -> distance_to_shape (Shape.rectangle element) (unrotated ())
  | Diamond -> distance_to_shape (Shape.diamond element) (unrotated ())
  | Ellipse -> Oval.distance (oval element) (unrotated ())
  | Line | Arrow | Freedraw -> distance_to_shape (Shape.path element) point

let intersect_shape { Shape.lines; curves } segment =
  let on_lines = Arrays.filter_map (fun line -> Segment.intersection line segment) lines in
  let segment_bounds = Segment.bounds segment in
  let on_curve curve =
    (* The bounds are the cheap check. *)
    if Box.intersects (Curve.bounds curve) segment_bounds then Curve.intersect_segment curve segment
    else None
  in
  Array.append on_lines (Arrays.filter_map on_curve curves)

let intersections (element : Element.t) (segment : Segment.t) =
  if not (Box.intersects (Segment.bounds segment) (Element_bounds.get element)) then [||]
  else
    let unrotated intersect =
      let center = Element_bounds.center element in
      let turn point = Point.rotate point center (-.element.angle) in
      Segment.make (turn segment.first) (turn segment.last)
      |> intersect
      |> Array.map (fun point -> Point.rotate point center element.angle)
    in
    match element.kind with
    | Rectangle | Selection -> unrotated (intersect_shape (Shape.rectangle element))
    | Diamond -> unrotated (intersect_shape (Shape.diamond element))
    | Ellipse -> unrotated (Oval.intersect_segment (oval element))
    | Line | Arrow | Freedraw -> intersect_shape (Shape.path element) segment

let find_index test array =
  let rec go i = if test array.(i) then i else go (i + 1) in
  go 0

(* Counts how often a ray from the point crosses the outline: an odd number means inside. *)
let is_inside (element : Element.t) point =
  let is_open = Element.has_points element && not (Shape.is_loop element.points) in
  let box = Element_bounds.get element in
  if is_open || not (Box.contains box point) then false
  else
    let center = Box.middle box in
    let from_center = Point.subtract point center in
    let direction =
      if Point.magnitude_squared from_center < 0.1 *. 0.1 then { Point.x = 0.; y = 1. } else from_center
    in
    let reach = Float.max element.width element.height *. 2. in
    let away = Point.add (Point.scale (Point.normalize direction) reach) center in
    let hits = intersections element (Segment.make point away) in
    let is_first i hit = find_index (fun other -> Point.is_near other hit) hits = i in
    let distinct = Seq.length (Seq.filter (fun (i, hit) -> is_first i hit) (Array.to_seqi hits)) in
    distinct mod 2 = 1

(* Is the element filled, so that a hit inside counts? *)
let tests_inside (element : Element.t) =
  element.kind <> Arrow
  && (not (Element.is_transparent element.background_color))
  && ((not (Element.has_points element)) || Shape.is_loop element.points)

let hits (element : Element.t) point ~threshold =
  let box = Element_bounds.unrotated element in
  let margin =
    {
      Box.min_x = box.min_x -. threshold;
      min_y = box.min_y -. threshold;
      max_x = box.max_x +. threshold;
      max_y = box.max_y +. threshold;
    }
  in
  (* The box rules out almost every element before the exact test. *)
  Box.contains margin (Point.rotate point (Box.center box) (-.element.angle))
  && ((tests_inside element && is_inside element point) || distance element point <= threshold)
