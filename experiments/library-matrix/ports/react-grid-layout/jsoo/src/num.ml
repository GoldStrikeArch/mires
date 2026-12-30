(* JavaScript's rounding, extrema and number formatting. *)
open Js_of_ocaml

let round value = Js.to_float (Js.math##round (Js.float value))
let max a b = Js.to_float (Js.math##max (Js.float a) (Js.float b))
let min a b = Js.to_float (Js.math##min (Js.float a) (Js.float b))
let log2 = Float.log2
let hypot = Float.hypot
let text value = Js.to_string (Js.float value)##toString
