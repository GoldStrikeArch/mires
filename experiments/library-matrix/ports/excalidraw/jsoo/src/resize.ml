(* The single-element half of element/resizeElements.ts. *)

let rescale points size ~normalize ~get ~set =
  let least = Array.fold_left (fun least p -> Float.min least (get p)) infinity points in
  let most = Array.fold_left (fun most p -> Float.max most (get p)) neg_infinity points in
  let extent = most -. least in
  let scale = if extent = 0. then 1. else size /. extent in
  let next_least = ref infinity in
  let scaled =
    Array.map
      (fun p ->
        let value = get p *. scale in
        if value < !next_least then next_least := value;
        set p value)
      points
  in
  (* Lines of two points stay where they are. *)
  if (not normalize) || Array.length scaled = 2 then scaled
  else
    let translation = least -. !next_least in
    Array.map (fun p -> set p (get p +. translation)) scaled

let rescaled_points (element : Element.t) width height ~normalize =
  let points =
    rescale element.points height ~normalize ~get:(fun p -> p.Point.y) ~set:(fun p y -> { p with y })
  in
  rescale points width ~normalize ~get:(fun p -> p.Point.x) ~set:(fun p x -> { p with x })

(* The bounds that an element would have with another size, without its rotation. *)
let resized_coords (element : Element.t) width height =
  let { Element.x; y; _ } = element in
  if not (Element.has_points element) then
    { Box.min_x = x; min_y = y; max_x = x +. width; max_y = y +. height }
  else
    let points = rescaled_points element width height ~normalize:true in
    let box =
      if element.kind = Freedraw then Box.of_points points
      else
        let options = Element_bounds.rough_options element in
        let draw = if element.roundness = Sharp then Rough.linear_path else Rough.curve in
        Element_bounds.ops_bounds Fun.id (Rough.path_ops (draw points options))
    in
    Box.translate box x y

type anchor =
  | Top_left
  | Top_right
  | Bottom_left
  | Bottom_right
  | Center
  | East_side
  | West_side
  | North_side
  | South_side

let anchor_of (handle : Handle.t) { Handle.from_center; keep_ratio; _ } =
  if from_center then Center
  else
    match handle with
    | N -> if keep_ratio then South_side else Bottom_right
    | E -> if keep_ratio then West_side else Top_left
    | S -> if keep_ratio then North_side else Top_left
    | W -> if keep_ratio then East_side else Bottom_right
    | Ne -> Bottom_left
    | Nw -> Bottom_right
    | Se -> Top_left
    | Sw -> Top_right

(* Where the corner of a rotated element goes, so that the anchor stays in place. *)
let resized_origin anchor { Point.x; y } (old_w, old_h) (new_w, new_h) angle =
  let sin = sin angle and cos = cos angle in
  match anchor with
  | Top_left ->
      {
        Point.x =
          x +. ((old_w -. new_w) /. 2.) +. ((new_w -. old_w) /. 2. *. cos) +. ((old_h -. new_h) /. 2. *. sin);
        y = y +. ((old_h -. new_h) /. 2.) +. ((new_w -. old_w) /. 2. *. sin) +. ((new_h -. old_h) /. 2. *. cos);
      }
  | Top_right ->
      {
        x = x +. ((old_w -. new_w) /. 2. *. (cos +. 1.)) +. ((old_h -. new_h) /. 2. *. sin);
        y = y +. ((old_h -. new_h) /. 2.) +. ((old_w -. new_w) /. 2. *. sin) +. ((new_h -. old_h) /. 2. *. cos);
      }
  | Bottom_left ->
      {
        x = x +. ((old_w -. new_w) /. 2. *. (1. -. cos)) +. ((new_h -. old_h) /. 2. *. sin);
        y = y +. ((old_h -. new_h) /. 2. *. (cos +. 1.)) +. ((new_w -. old_w) /. 2. *. sin);
      }
  | Bottom_right ->
      {
        x = x +. ((old_w -. new_w) /. 2. *. (cos +. 1.)) +. ((new_h -. old_h) /. 2. *. sin);
        y = y +. ((old_h -. new_h) /. 2. *. (cos +. 1.)) +. ((old_w -. new_w) /. 2. *. sin);
      }
  | Center -> { x = x -. ((new_w -. old_w) /. 2.); y = y -. ((new_h -. old_h) /. 2.) }
  | East_side ->
      {
        x = x +. ((old_w -. new_w) /. 2. *. (cos +. 1.));
        y = y +. ((old_w -. new_w) /. 2. *. sin) +. ((old_h -. new_h) /. 2.);
      }
  | West_side ->
      {
        x = x +. ((old_w -. new_w) /. 2. *. (1. -. cos));
        y = y +. ((new_w -. old_w) /. 2. *. sin) +. ((old_h -. new_h) /. 2.);
      }
  | North_side ->
      {
        x = x +. ((old_w -. new_w) /. 2.) +. ((old_h -. new_h) /. 2. *. sin);
        y = y +. ((new_h -. old_h) /. 2. *. (cos -. 1.));
      }
  | South_side ->
      {
        x = x +. ((old_w -. new_w) /. 2.) +. ((new_h -. old_h) /. 2. *. sin);
        y = y +. ((old_h -. new_h) /. 2. *. (cos +. 1.));
      }

(* The size that puts the dragged edge under the pointer. *)
let size_at_pointer (latest : Element.t) (original : Element.t) handle pointer options =
  let start = resized_coords original original.width original.height in
  let { Point.x; y } = Point.rotate pointer (Box.middle start) (-.original.angle) in
  let current = resized_coords latest latest.width latest.height in
  let next_width =
    if Handle.moves_west handle then start.max_x -. x
    else if Handle.moves_east handle then x -. start.min_x
    else Box.width start
  in
  let next_height =
    if Handle.moves_north handle then start.max_y -. y
    else if Handle.moves_south handle then y -. start.min_y
    else Box.height start
  in
  let width = latest.width *. (next_width /. Box.width current) in
  let height = latest.height *. (next_height /. Box.height current) in
  let width, height =
    if options.Handle.from_center then ((2. *. width) -. original.width, (2. *. height) -. original.height)
    else (width, height)
  in
  if not options.keep_ratio then (width, height)
  else
    let width_ratio = Float.abs width /. original.width in
    let height_ratio = Float.abs height /. original.height in
    if Handle.is_corner handle then
      let ratio = Float.max width_ratio height_ratio in
      (original.width *. ratio *. Point.sign width, original.height *. ratio *. Point.sign height)
    else (width *. height_ratio, height *. width_ratio)

let one scene (latest : Element.t) (original : Element.t) handle pointer options =
  let width, height = size_at_pointer latest original handle pointer options in
  let position = Element.position original in
  let is_linear = Element.is_linear original in
  let corner = if is_linear then Box.top_left (Element_bounds.get original) else position in
  let origin =
    resized_origin (anchor_of handle options) corner (original.width, original.height) (width, height)
      original.angle
  in
  let origin, points =
    if not (Element.has_points original) then (origin, None)
    else
      let points = rescaled_points original width height ~normalize:true in
      if not is_linear then (origin, Some points)
      else
        (* Lines keep their first point at the position. *)
        let first = points.(0) in
        ( Point.add (Point.add origin (Point.subtract position corner)) first,
          Some (Array.map (fun p -> Point.subtract p first) points) )
  in
  let x = if width < 0. then origin.x +. width else origin.x in
  let y = if height < 0. then origin.y +. height else origin.y in
  if width <> 0. && height <> 0. && Float.is_finite x && Float.is_finite y then
    Scene.mutate scene latest
      {
        Update.none with
        x = Some x;
        y = Some y;
        width = Some (Float.abs width);
        height = Some (Float.abs height);
        points;
      }
