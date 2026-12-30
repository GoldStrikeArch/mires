(* Makes the elements a person draws: boxes, closed and open lines, arrows and pencil strokes. *)

type t = { random : Random.t; prefix : string; spread : float; mutable created : int }

let create random ~prefix ~spread = { random; prefix; spread; created = 0 }
let colors = [| "transparent"; "#a5d8ff"; "#ffec99"; "#b2f2bb80"; "#ffffff00" |]
let kinds = Element.[| Rectangle; Rectangle; Diamond; Ellipse; Line; Line; Arrow; Freedraw |]
let stroke_styles = Element.[| Solid; Dashed; Dotted |]
let roundness_of = function Element.Rectangle -> Element.Adaptive | _ -> Proportional

let path random count reach ~closed =
  let points = Dynarray.of_array [| Point.origin |] in
  for i = 0 to count - 2 do
    let { Point.x; y } = Dynarray.get points i in
    let dx = (Random.next random -. 0.5) *. reach in
    let dy = (Random.next random -. 0.5) *. reach in
    Dynarray.add_last points { Point.x = x +. dx; y = y +. dy }
  done;
  if closed then Dynarray.add_last points Point.origin;
  Dynarray.to_array points

let element generator =
  let { random; spread; prefix; created } = generator in
  let kind = Random.pick random kinds in
  let id = prefix ^ string_of_int created in
  generator.created <- created + 1;
  let x = Random.next random *. spread in
  let y = Random.next random *. spread in
  let angle = if Random.is_one_in random 3 then Random.next random *. Float.pi *. 2. else 0. in
  let background_color = Random.pick random colors in
  let stroke_width = 1 + Random.below random 3 in
  let stroke_style = Random.pick random stroke_styles in
  let roughness = Random.below random 3 in
  let roundness = if Random.is_one_in random 2 then roundness_of kind else Sharp in
  let make width height points =
    Element.make ~id ~kind ~x ~y ~width ~height ~angle ~background_color ~stroke_width ~stroke_style
      ~roughness ~roundness ~points ()
  in
  let of_points points =
    let width, height = Element.size_of_points points in
    make width height points
  in
  match kind with
  | Line ->
      let closed = Random.is_one_in random 2 in
      let count = (if closed then 3 else 2) + Random.below random 4 in
      of_points (path random count 160. ~closed)
  | Arrow ->
      let count = 2 + Random.below random 3 in
      of_points (path random count 240. ~closed:false)
  | Freedraw ->
      let count = 8 + Random.below random 24 in
      let closed = Random.is_one_in random 2 in
      of_points (path random count 24. ~closed)
  | Rectangle | Diamond | Ellipse | Selection ->
      let width = 10. +. (Random.next random *. 190.) in
      let height = 10. +. (Random.next random *. 190.) in
      make width height [||]
