(* Line segments of @excalidraw/math. *)

type t = { first : Point.t; last : Point.t }

let make first last = { first; last }

let bounds { first; last } =
  {
    Box.min_x = Float.min first.x last.x;
    min_y = Float.min first.y last.y;
    max_x = Float.max first.x last.x;
    max_y = Float.max first.y last.y;
  }

let distance { first; last } point =
  let direction = Point.subtract last first in
  let length_squared = Point.magnitude_squared direction in
  let along =
    if length_squared = 0. then -1. else Point.dot (Point.subtract point first) direction /. length_squared
  in
  let nearest =
    if along < 0. then first
    else if along > 1. then last
    else Point.add first (Point.scale direction along)
  in
  sqrt (Point.magnitude_squared (Point.subtract point nearest))

(* Where the infinite lines through two segments meet. *)
let line_intersection a b =
  let a1 = a.last.y -. a.first.y and b1 = a.first.x -. a.last.x in
  let a2 = b.last.y -. b.first.y and b2 = b.first.x -. b.last.x in
  let d = (a1 *. b2) -. (a2 *. b1) in
  if d = 0. then None
  else
    let c1 = (a1 *. a.first.x) +. (b1 *. a.first.y) in
    let c2 = (a2 *. b.first.x) +. (b2 *. b.first.y) in
    Some { Point.x = ((c1 *. b2) -. (c2 *. b1)) /. d; y = ((a1 *. c2) -. (a2 *. c1)) /. d }

let passes segment point = distance segment point < Point.precision

let intersection a b =
  match line_intersection a b with
  | Some point as found when passes b point && passes a point -> found
  | _ -> None
