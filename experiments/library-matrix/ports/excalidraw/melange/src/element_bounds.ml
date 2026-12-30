(* element/bounds.ts: where an element is, with and without its rotation. *)

(* [getElementAbsoluteCoords]: the box before rotation, and the point that it rotates around. *)
let coords (element : Element.t) =
  let { Element.x; y; width; height; points; _ } = element in
  if Element.has_points element then
    let box = Box.translate (Box.of_points points) x y in
    (box, Box.middle box)
  else
    ( { Box.min_x = x; min_y = y; max_x = x +. width; max_y = y +. height },
      { Point.x = x +. (width /. 2.); y = y +. (height /. 2.) } )

let rough_options (element : Element.t) =
  let { Element.width; height; points; _ } = element in
  let max_size = Float.max width height and min_size = Float.min width height in
  let roughness = float_of_int element.roughness in
  (* Small elements get less roughness. *)
  let keeps =
    (min_size >= 20. && max_size >= 50.)
    || (min_size >= 15. && element.roundness <> Sharp && element.kind = Line)
    || max_size >= 50.
  in
  {
    Rough.seed = element.seed;
    random = Seeded.create element.seed;
    roughness =
      (if keeps then roughness else Float.min (roughness /. if max_size < 10. then 3. else 2.) 2.5);
    multi_stroke = element.stroke_style = Solid;
    preserve_vertices = element.roughness < 2;
    fill =
      element.kind = Line && Shape.is_loop points
      && not (String.equal element.background_color "transparent");
  }

(* The bounds of the curves in a path. *)
let ops_bounds transform ops =
  let extend (box, current) = function
    | Rough.Move p -> (box, p)
    | Line_to _ -> (box, current)
    | Curve_to (control1, control2, last) ->
        let curve =
          {
            Curve.first = transform current;
            control1 = transform control1;
            control2 = transform control2;
            last = transform last;
          }
        in
        (Box.union box (Curve.bounds curve), last)
  in
  fst (Array.fold_left extend (Box.empty, Point.origin) ops)

let linear_bounds (element : Element.t) center angle =
  let { Element.points; roundness; _ } = element in
  let options = rough_options element in
  let drawing =
    if roundness <> Sharp then Rough.curve points options
    else if options.fill then Rough.polygon points options
    else Rough.linear_path points options
  in
  let placed = Point.add (Element.position element) in
  ops_bounds (fun p -> Point.rotate (placed p) center angle) (Rough.path_ops drawing)

let calculate (element : Element.t) angle =
  let { Box.min_x; min_y; max_x; max_y }, center = coords element in
  let rotated x y = Point.rotate { x; y } center angle in
  match element.kind with
  | Freedraw ->
      let pivot = Point.subtract center (Element.position element) in
      let box = Box.of_points (Array.map (fun p -> Point.rotate p pivot angle) element.points) in
      Box.translate box element.x element.y
  | Line | Arrow -> linear_bounds element center angle
  | Diamond ->
      Box.of_points
        [| rotated center.x min_y; rotated center.x max_y; rotated min_x center.y; rotated max_x center.y |]
  | Ellipse ->
      let w = (max_x -. min_x) /. 2. and h = (max_y -. min_y) /. 2. in
      let cos = cos angle and sin = sin angle in
      let half_width = Platform.hypot (w *. cos) (h *. sin) in
      let half_height = Platform.hypot (h *. cos) (w *. sin) in
      {
        min_x = center.x -. half_width;
        min_y = center.y -. half_height;
        max_x = center.x +. half_width;
        max_y = center.y +. half_height;
      }
  | Rectangle | Selection ->
      Box.of_points [| rotated min_x min_y; rotated min_x max_y; rotated max_x max_y; rotated max_x min_y |]

type cache = (Element.t, int * Box.t) Weak_map.t

let rotated_cache : cache = Weak_map.create ()
let unrotated_cache : cache = Weak_map.create ()

(* The bounds are kept for each version of an element. *)
let cached cache (element : Element.t) angle =
  match Weak_map.find_opt cache element with
  | Some (version, box) when version = element.version -> box
  | _ ->
      let box = calculate element angle in
      Weak_map.set cache element (element.version, box);
      box

let get (element : Element.t) = cached rotated_cache element element.angle

let unrotated (element : Element.t) =
  if element.angle = 0. then get element else cached unrotated_cache element 0.

let center element = Box.center (get element)

let common elements =
  if Arrays.is_empty elements then { Box.min_x = 0.; min_y = 0.; max_x = 0.; max_y = 0. }
  else Array.fold_left (fun box element -> Box.union box (get element)) Box.empty elements
