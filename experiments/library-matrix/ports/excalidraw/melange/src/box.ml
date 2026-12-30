(* Axis-aligned boxes. *)

type t = { min_x : float; min_y : float; max_x : float; max_y : float }

let empty = { min_x = infinity; min_y = infinity; max_x = neg_infinity; max_y = neg_infinity }

let extend box { Point.x; y } =
  {
    min_x = Float.min box.min_x x;
    min_y = Float.min box.min_y y;
    max_x = Float.max box.max_x x;
    max_y = Float.max box.max_y y;
  }

let union a b =
  {
    min_x = Float.min a.min_x b.min_x;
    min_y = Float.min a.min_y b.min_y;
    max_x = Float.max a.max_x b.max_x;
    max_y = Float.max a.max_y b.max_y;
  }

let of_points points = Array.fold_left extend empty points
let translate box x y = { min_x = box.min_x +. x; min_y = box.min_y +. y; max_x = box.max_x +. x; max_y = box.max_y +. y }
let width box = box.max_x -. box.min_x
let height box = box.max_y -. box.min_y
let top_left box = { Point.x = box.min_x; y = box.min_y }
let bottom_right box = { Point.x = box.max_x; y = box.max_y }

(* The center as the package computes it from bounds, and the one from two corners, which rounds
   differently. *)
let center box = { Point.x = box.min_x +. (width box /. 2.); y = box.min_y +. (height box /. 2.) }
let middle box = Point.center (top_left box) (bottom_right box)

let contains box { Point.x; y } = x <= box.max_x && x >= box.min_x && y <= box.max_y && y >= box.min_y
let intersects a b = a.min_x < b.max_x && a.max_x > b.min_x && a.min_y < b.max_y && a.max_y > b.min_y
