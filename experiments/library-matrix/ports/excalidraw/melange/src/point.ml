(* Points and vectors of @excalidraw/math. *)

type t = { x : float; y : float }

let precision = 10e-5
let origin = { x = 0.; y = 0. }
let add a b = { x = a.x +. b.x; y = a.y +. b.y }
let subtract a b = { x = a.x -. b.x; y = a.y -. b.y }
let scale v factor = { x = v.x *. factor; y = v.y *. factor }
let dot a b = (a.x *. b.x) +. (a.y *. b.y)
let magnitude_squared v = dot v v
let center a b = { x = (a.x +. b.x) /. 2.; y = (a.y +. b.y) /. 2. }

let normalize v =
  let magnitude = sqrt (magnitude_squared v) in
  if magnitude = 0. then origin else { x = v.x /. magnitude; y = v.y /. magnitude }

let rotate { x; y } { x = cx; y = cy } angle =
  {
    x = ((x -. cx) *. cos angle) -. ((y -. cy) *. sin angle) +. cx;
    y = ((x -. cx) *. sin angle) +. ((y -. cy) *. cos angle) +. cy;
  }

let distance a b = Platform.hypot (b.x -. a.x) (b.y -. a.y)
let is_near a b = Float.abs (a.x -. b.x) < precision && Float.abs (a.y -. b.y) < precision
let equal a b = a.x = b.x && a.y = b.y

let normalize_angle angle =
  let full_turn = 2. *. Float.pi in
  if angle < 0. then Float.rem angle full_turn +. full_turn else Float.rem angle full_turn

(* [Math.sign] *)
let sign value = if value > 0. then 1. else if value < 0. then -1. else 0.
