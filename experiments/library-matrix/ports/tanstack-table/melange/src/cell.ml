(* The value of a cell. [Unset] marks a cache slot that has not been filled yet and never leaves the
   caches. *)
type t = Unset | Undefined | Text of string | Number of float

(* A cache with one empty slot per column. *)
let slots count = Array.make count Unset

(* [String(value)] *)
let to_string = function
  | Text text -> text
  | Number number -> Text.of_float number
  | Undefined | Unset -> "undefined"

(* [Number(value)], [nan] for a value that is not a number *)
let to_number = function
  | Number number -> number
  | Text text -> Text.to_float text
  | Undefined | Unset -> Float.nan
