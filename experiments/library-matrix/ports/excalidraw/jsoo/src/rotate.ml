(* The rotation in element/resizeElements.ts. *)

let discrete_step = Float.pi /. 12.

let angle_to (pointer : Point.t) (center : Point.t) { Handle.discrete_angle; _ } =
  let angle = (5. *. Float.pi /. 2.) +. Float.atan2 (pointer.y -. center.y) (pointer.x -. center.x) in
  if discrete_angle then
    let angle = angle +. (discrete_step /. 2.) in
    angle -. Float.rem angle discrete_step
  else angle

let coords_center element = Box.middle (fst (Element_bounds.coords element))

let rotate scene elements originals pointer center options =
  match elements with
  | [| element |] ->
      let angle = angle_to pointer (coords_center element) options in
      Scene.mutate scene element { Update.none with angle = Some (Point.normalize_angle angle) }
  | _ ->
      let center_angle = angle_to pointer center options in
      let rotate_one (element : Element.t) =
        let from = coords_center element in
        let original_angle =
          match Ordered_map.find_opt originals element.id with
          | Some (original : Element.t) -> original.angle
          | None -> element.angle
        in
        let target = Point.rotate from center (center_angle +. original_angle -. element.angle) in
        Scene.mutate scene element
          {
            Update.none with
            x = Some (element.x +. (target.x -. from.x));
            y = Some (element.y +. (target.y -. from.y));
            angle = Some (Point.normalize_angle (center_angle +. original_angle));
          }
      in
      Array.iter rotate_one elements;
      Scene.trigger_update scene
