(* Cubic Bézier curves of @excalidraw/math, and their bounds from element/bounds.ts. *)

type t = { first : Point.t; control1 : Point.t; control2 : Point.t; last : Point.t }

let blend t a b c d =
  (((1. -. t) ** 3.) *. a)
  +. (3. *. ((1. -. t) ** 2.) *. t *. b)
  +. (3. *. (1. -. t) *. (t ** 2.) *. c)
  +. ((t ** 3.) *. d)

let at { first; control1; control2; last } t =
  {
    Point.x = blend t first.x control1.x control2.x last.x;
    y = blend t first.y control1.y control2.y last.y;
  }

(* The partial derivatives of [f], by central differences. *)
let gradient f t s =
  let delta = 1e-6 in
  ( (f (t +. delta) s -. f (t -. delta) s) /. (2. *. delta),
    (f t (s +. delta) -. f t (s -. delta)) /. (2. *. delta) )

(* Newton's method for a zero of [f] near [(t, s)]. *)
let solve f t s =
  let rec go t s iteration =
    if iteration = 10 then None
    else
      let { Point.x; y } = f t s in
      let xt, xs = gradient (fun t s -> (f t s).Point.x) t s in
      let yt, ys = gradient (fun t s -> (f t s).Point.y) t s in
      let det = (xt *. ys) -. (xs *. yt) in
      if det = 0. then None
      else
        let t = t +. ((ys /. det *. -.x) +. (-.xs /. det *. -.y)) in
        let s = s +. ((-.yt /. det *. -.x) +. (xt /. det *. -.y)) in
        let { Point.x; y } = f t s in
        if Float.max (Float.abs x) (Float.abs y) >= 1e-3 then go t s (iteration + 1) else Some (t, s)
  in
  go t s 0

(* The first point that the search finds, if any. *)
let intersect_segment curve { Segment.first; last } =
  let direction = Point.subtract last first in
  let difference t s = Point.subtract (at curve t) (Point.add first (Point.scale direction s)) in
  List.find_map
    (fun guess ->
      match solve difference guess 0. with
      | Some (t, s) when t >= 0. && t <= 1. && s >= 0. && s <= 1. -> Some (at curve t)
      | _ -> None)
    [ 0.5; 0.2; 0.8 ]

let closest_point curve point =
  let tolerance = 1e-3 and max_steps = 30 in
  let distance_at t = Point.distance point (at curve t) in
  let portion step = float_of_int step /. float_of_int max_steps in
  let closest = ref 0 and least = ref infinity in
  for step = 0 to max_steps - 1 do
    let distance = distance_at (portion step) in
    if distance < !least then begin
      least := distance;
      closest := step
    end
  done;
  (* A binary search for the minimum between the neighbors of the closest step. *)
  let rec search low high middle =
    if high -. low > tolerance then
      let middle = (high +. low) /. 2. in
      if distance_at (middle -. tolerance) < distance_at (middle +. tolerance) then search low middle middle
      else search middle high middle
    else middle
  in
  let low = Float.max (portion (!closest - 1)) 0. in
  at curve (search low (Float.min (portion (!closest + 1)) 1.) low)

let distance curve point = Point.distance point (closest_point curve point)

(* The values of one coordinate at its turning points. *)
let extremes p0 p1 p2 p3 =
  let i = p1 -. p0 and j = p2 -. p1 and k = p3 -. p2 in
  let a = (3. *. i) -. (6. *. j) +. (3. *. k) in
  let b = (6. *. j) -. (6. *. i) in
  let c = 3. *. i in
  let discriminant = (b *. b) -. (4. *. a *. c) in
  let value_at t = if t >= 0. && t <= 1. then Some (blend t p0 p1 p2 p3) else None in
  if discriminant < 0. then (None, None)
  else if a = 0. then
    let value = value_at (-.c /. b) in
    (value, value)
  else
    ( value_at ((-.b +. sqrt discriminant) /. (2. *. a)),
      value_at ((-.b -. sqrt discriminant) /. (2. *. a)) )

let range p0 p1 p2 p3 =
  let widen value (low, high) =
    match value with Some value -> (Float.min low value, Float.max high value) | None -> (low, high)
  in
  let first, second = extremes p0 p1 p2 p3 in
  (Float.min p0 p3, Float.max p0 p3) |> widen first |> widen second

let bounds { first; control1; control2; last } =
  let min_x, max_x = range first.x control1.x control2.x last.x in
  let min_y, max_y = range first.y control1.y control2.y last.y in
  { Box.min_x; min_y; max_x; max_y }
