(* The parts of roughjs 4.6 that the package gets curve geometry from: the paths of lines, polygons
   and curves with their solid fill. The generator is read in the order of roughjs, so the numbers are
   bound one by one: OCaml evaluates the fields of a record in any order. *)

type op = Move of Point.t | Line_to of Point.t | Curve_to of Point.t * Point.t * Point.t
type op_set = Path of op array | Fill_path of op array

type options = {
  seed : int;
  random : Seeded.t;
  roughness : float;
  multi_stroke : bool;
  preserve_vertices : bool;
  fill : bool;
}

let max_randomness_offset = 2.
let bowing = 1.
let curve_tightness = 0.
let fill_shape_roughness_gain = 0.8

let offset ?(gain = 1.) o x = o.roughness *. gain *. ((Seeded.next o.random *. (x -. -.x)) +. -.x)

let line o { Point.x = x1; y = y1 } { Point.x = x2; y = y2 } ~overlay =
  let length_squared = ((x1 -. x2) ** 2.) +. ((y1 -. y2) ** 2.) in
  let length = sqrt length_squared in
  let gain =
    if length < 200. then 1. else if length > 500. then 0.4 else (-0.0016668 *. length) +. 1.233334
  in
  let full =
    if max_randomness_offset *. max_randomness_offset *. 100. > length_squared then length /. 10.
    else max_randomness_offset
  in
  let reach = if overlay then full /. 2. else full in
  let jitter () = offset o reach ~gain in
  let vertex_jitter () = if o.preserve_vertices then 0. else jitter () in
  let diverge = 0.2 +. (Seeded.next o.random *. 0.2) in
  let bend_x = offset o (bowing *. max_randomness_offset *. (y2 -. y1) /. 200.) ~gain in
  let bend_y = offset o (bowing *. max_randomness_offset *. (x1 -. x2) /. 200.) ~gain in
  let start_x = x1 +. vertex_jitter () in
  let start_y = y1 +. vertex_jitter () in
  let x3 = bend_x +. x1 +. ((x2 -. x1) *. diverge) +. jitter () in
  let y3 = bend_y +. y1 +. ((y2 -. y1) *. diverge) +. jitter () in
  let x4 = bend_x +. x1 +. (2. *. (x2 -. x1) *. diverge) +. jitter () in
  let y4 = bend_y +. y1 +. (2. *. (y2 -. y1) *. diverge) +. jitter () in
  let end_x = x2 +. vertex_jitter () in
  let end_y = y2 +. vertex_jitter () in
  [|
    Move { x = start_x; y = start_y };
    Curve_to ({ x = x3; y = y3 }, { x = x4; y = y4 }, { x = end_x; y = end_y });
  |]

let double_line o a b =
  let first = line o a b ~overlay:false in
  if o.multi_stroke then Array.append first (line o a b ~overlay:true) else first

let linear_ops points ~close o =
  let count = Array.length points in
  let ops = Dynarray.create () in
  for i = 0 to count - 2 do
    Dynarray.append_array ops (double_line o points.(i) points.(i + 1))
  done;
  if close && count > 2 then Dynarray.append_array ops (double_line o points.(count - 1) points.(0));
  Dynarray.to_array ops

(* A curve through all but the first and the last point. *)
let spline_ops points =
  let s = 1. -. curve_tightness in
  let ops = Dynarray.of_array [| Move points.(1) |] in
  for i = 1 to Array.length points - 3 do
    let { Point.x; y } = points.(i) in
    let previous = points.(i - 1) and next = points.(i + 1) and after_next = points.(i + 2) in
    Dynarray.add_last ops
      (Curve_to
         ( {
             x = x +. (((s *. next.x) -. (s *. previous.x)) /. 6.);
             y = y +. (((s *. next.y) -. (s *. previous.y)) /. 6.);
           },
           {
             x = next.x +. (((s *. x) -. (s *. after_next.x)) /. 6.);
             y = next.y +. (((s *. y) -. (s *. after_next.y)) /. 6.);
           },
           next ))
  done;
  Dynarray.to_array ops

let jittered o reach { Point.x; y } =
  let x = x +. offset o reach in
  let y = y +. offset o reach in
  { Point.x; y }

let curve_with_offset points reach o =
  let last = Array.length points - 1 in
  let spline = Dynarray.create () in
  let add point = Dynarray.add_last spline (jittered o reach point) in
  add points.(0);
  add points.(0);
  for i = 1 to last do
    add points.(i);
    if i = last then add points.(i)
  done;
  spline_ops (Dynarray.to_array spline)

let curve_ops points o =
  let first = curve_with_offset points (1. *. (1. +. (o.roughness *. 0.2))) o in
  if not o.multi_stroke then first
  else
    let seed = o.seed + 1 in
    let second = { o with seed; random = Seeded.create seed } in
    Array.append first (curve_with_offset points (1.5 *. (1. +. (o.roughness *. 0.22))) second)

let solid_fill points o =
  let corner = jittered o max_randomness_offset in
  Array.mapi (fun i point -> if i = 0 then Move (corner point) else Line_to (corner point)) points

let merge_shape ops =
  Array.to_seqi ops
  |> Seq.filter_map (function i, Move _ when i > 0 -> None | _, op -> Some op)
  |> Array.of_seq

let linear_path points o = [ Path (linear_ops points ~close:false o) ]

let polygon points o =
  let outline = linear_ops points ~close:true o in
  if o.fill then
    let fill = solid_fill points o in
    [ Fill_path fill; Path outline ]
  else [ Path outline ]

let curve points o =
  let outline = curve_ops points o in
  if o.fill && Array.length points >= 3 then
    let roughness = if o.roughness = 0. then 0. else o.roughness +. fill_shape_roughness_gain in
    let fill = merge_shape (curve_ops points { o with multi_stroke = false; roughness }) in
    [ Fill_path fill; Path outline ]
  else [ Path outline ]

(* The outline of a drawing. *)
let path_ops sets =
  Option.value ~default:[||] (List.find_map (function Path ops -> Some ops | Fill_path _ -> None) sets)
