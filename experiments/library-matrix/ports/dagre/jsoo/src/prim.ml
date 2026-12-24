(* [Math.min] and [Math.max] for the numbers of a layout, which are never nan, and
   [toLowerCase]. *)

let min (a : float) b = if b < a then b else a
let max (a : float) b = if b > a then b else a
let lowercase = String.lowercase_ascii
