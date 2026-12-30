(* Ellipses of @excalidraw/math. *)

type t = { center : Point.t; half_width : float; half_height : float }

let distance { center; half_width = a; half_height = b } point =
  let translated = Point.add point (Point.scale center (-1.)) in
  let px = Float.abs translated.x and py = Float.abs translated.y in
  let unit_interval value = Float.min 1. (Float.max 0. value) in
  let rec approach tx ty = function
    | 0 -> (tx, ty)
    | steps ->
        let ex = ((a *. a) -. (b *. b)) *. (tx ** 3.) /. a in
        let ey = ((b *. b) -. (a *. a)) *. (ty ** 3.) /. b in
        let r = Platform.hypot ((b *. ty) -. ey) ((a *. tx) -. ex) in
        let qx = px -. ex and qy = py -. ey in
        let q = Platform.hypot qy qx in
        let x = unit_interval (((qx *. r /. q) +. ex) /. a) in
        let y = unit_interval (((qy *. r /. q) +. ey) /. b) in
        let t = Platform.hypot y x in
        approach (x /. t) (y /. t) (steps - 1)
  in
  let tx, ty = approach 0.707 0.707 3 in
  Point.distance translated
    { x = a *. tx *. Point.sign translated.x; y = b *. ty *. Point.sign translated.y }

let intersect_segment { center; half_width = rx; half_height = ry } { Segment.first; last } =
  let direction = Point.subtract last first in
  let offset = Point.subtract first center in
  let scaled { Point.x; y } = { Point.x = x /. (rx *. rx); y = y /. (ry *. ry) } in
  let a = Point.dot direction (scaled direction) in
  let b = Point.dot direction (scaled offset) in
  let c = Point.dot offset (scaled offset) -. 1. in
  let d = (b *. b) -. (a *. c) in
  let hit_at t = if 0. <= t && t <= 1. then [| Point.add first (Point.scale direction t) |] else [||] in
  if d > 0. then Array.append (hit_at ((-.b -. sqrt d) /. a)) (hit_at ((-.b +. sqrt d) /. a))
  else if d = 0. then hit_at (-.b /. a)
  else [||]
