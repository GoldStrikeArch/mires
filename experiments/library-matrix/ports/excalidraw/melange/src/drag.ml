(* element/dragElements.ts without snapping. *)

(* [Math.round], which rounds a half up where [Float.round] rounds it away from zero. *)
let round_half_up value =
  let floor = Float.floor value in
  if value -. floor >= 0.5 then floor +. 1. else floor

let to_grid value = function Some size -> round_half_up (value /. size) *. size | None -> value

(* The elements with what they were when the gesture began. *)
let with_originals elements originals =
  Arrays.filter_map
    (fun (element : Element.t) ->
      Option.map (fun original -> (element, original)) (Ordered_map.find_opt originals element.id))
    elements

(* Moves the elements by an offset from where the gesture found them. *)
let move scene elements originals { Point.x; y } grid_size =
  let placed = with_originals elements originals in
  let { Box.min_x; min_y; _ } = Element_bounds.common (Array.map snd placed) in
  let dx = to_grid (min_x +. x) grid_size -. min_x in
  let dy = to_grid (min_y +. y) grid_size -. min_y in
  Array.iter
    (fun (element, (original : Element.t)) ->
      Scene.mutate scene element
        { Update.none with x = Some (original.x +. dx); y = Some (original.y +. dy) })
    placed
