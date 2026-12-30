(* The other half of element/resizeElements.ts: resizes a whole selection. *)

(* The point on the other side of the selection, which does not move. *)
let fixed_point box handle { Handle.from_center; _ } =
  if from_center then Box.middle box
  else
    let center = Box.center box in
    {
      Point.x =
        (if Handle.moves_east handle then box.min_x
         else if Handle.moves_west handle then box.max_x
         else center.x);
      y =
        (if Handle.moves_south handle then box.min_y
         else if Handle.moves_north handle then box.max_y
         else center.y);
    }

(* The size of the whole selection under the pointer. *)
let size_at_pointer box handle pointer anchor { Handle.from_center; keep_ratio; _ } =
  let factor = if from_center then 2. else 1. in
  let reach = Point.subtract pointer anchor in
  let reach_x = Float.abs reach.x and reach_y = Float.abs reach.y in
  if keep_ratio then
    let scale = Float.max (reach_x /. Box.width box) (reach_y /. Box.height box) *. factor in
    (Box.width box *. scale *. Point.sign reach.x, Box.height box *. scale *. Point.sign reach.y)
  else
    ( (if Handle.is_horizontal handle then reach_x *. factor else Box.width box),
      if Handle.is_vertical handle then reach_y *. factor else Box.height box )

(* The factors for both sides. Rotated and grouped elements keep their ratio. *)
let scales targets handle keep_ratio ratio_x ratio_y =
  let must_keep ((latest : Element.t), _) = latest.angle <> 0. || not (Arrays.is_empty latest.group_ids) in
  if keep_ratio || Array.exists must_keep targets then
    let scale =
      if Handle.is_corner handle then Float.max ratio_x ratio_y
      else if Handle.is_horizontal handle then ratio_x
      else ratio_y
    in
    (scale, scale)
  else
    ( (if Handle.is_horizontal handle then ratio_x else 1.),
      if Handle.is_vertical handle then ratio_y else 1. )

let many scene elements originals handle pointer options =
  let targets = Drag.with_originals elements originals in
  let box = Element_bounds.common (Array.map snd targets) in
  let anchor = fixed_point box handle options in
  let next_width, next_height = size_at_pointer box handle pointer anchor options in
  if next_width <> 0. && next_height <> 0. then begin
    let width = Box.width box and height = Box.height box in
    let next_width =
      if options.keep_ratio && Float.abs ((next_width /. next_height) -. (width /. height)) > 0.001 then
        next_height *. (width /. height)
      else next_width
    in
    let ratio_x = Float.abs next_width /. width and ratio_y = Float.abs next_height /. height in
    let scale_x, scale_y = scales targets handle options.keep_ratio ratio_x ratio_y in
    let flip_x =
      (Handle.moves_east handle && pointer.x < anchor.x) || (Handle.moves_west handle && pointer.x > anchor.x)
    in
    let flip_y =
      (Handle.moves_south handle && pointer.y < anchor.y)
      || (Handle.moves_north handle && pointer.y > anchor.y)
    in
    let factor_x = if flip_x then -1. else 1. and factor_y = if flip_y then -1. else 1. in
    let update (original : Element.t) =
      let width = original.width *. scale_x and height = original.height *. scale_y in
      let has_points = Element.has_points original in
      (* A box has its position at the other corner once it is mirrored. *)
      let shift_x = if flip_x && not has_points then width else 0. in
      let shift_y = if flip_y && not has_points then height else 0. in
      let points =
        if has_points then
          Some (Resize.rescaled_points original (width *. factor_x) (height *. factor_y) ~normalize:false)
        else None
      in
      {
        Update.none with
        x = Some (anchor.x +. (factor_x *. (((original.x -. anchor.x) *. scale_x) +. shift_x)));
        y = Some (anchor.y +. (factor_y *. (((original.y -. anchor.y) *. scale_y) +. shift_y)));
        width = Some width;
        height = Some height;
        angle = Some (Point.normalize_angle (original.angle *. factor_x *. factor_y));
        points;
      }
    in
    Array.map (fun (latest, original) -> (latest, update original)) targets
    |> Array.iter (fun (latest, update) -> Scene.mutate scene latest update);
    Scene.trigger_update scene
  end

let resize scene elements originals handle pointer options =
  match elements with
  | [| (latest : Element.t) |] ->
      Option.iter
        (fun original -> Resize.one scene latest original handle pointer options)
        (Ordered_map.find_opt originals latest.id)
  | _ -> many scene elements originals handle pointer options
