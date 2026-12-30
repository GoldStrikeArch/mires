(* The eight handles around a selection, and the modifier keys. *)

type t = N | S | E | W | Ne | Nw | Se | Sw
type options = { discrete_angle : bool; from_center : bool; keep_ratio : bool }

let moves_east = function E | Ne | Se -> true | _ -> false
let moves_west = function W | Nw | Sw -> true | _ -> false
let moves_north = function N | Ne | Nw -> true | _ -> false
let moves_south = function S | Se | Sw -> true | _ -> false
let is_horizontal handle = moves_east handle || moves_west handle
let is_vertical handle = moves_north handle || moves_south handle
let is_corner handle = is_horizontal handle && is_vertical handle
