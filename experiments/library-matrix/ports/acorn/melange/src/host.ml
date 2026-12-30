(* The JavaScript built-ins the port uses. *)

type big_int
type regexp

external parse_int : string -> int -> float = "parseInt"
external big_int_of_string : string -> big_int = "BigInt"
external big_int_to_string : big_int -> string = "toString" [@@mel.send]
external make_regexp : string -> string -> regexp = "RegExp" [@@mel.new]
external number_to_string : float -> string = "String"

let parse_octal text = parse_int text 8
let parse_float = Js.Float.fromString

(* The decimal digits of a BigInt literal without its suffix. *)
let big_int_digits literal = big_int_to_string (big_int_of_string literal)

(* Whether the host accepts a literal that the validator accepted: it may know fewer flags and
   properties. *)
let is_regexp pattern flags =
  match make_regexp pattern flags with
  | (_ : regexp) -> true
  | exception Js.Exn.Error _ -> false
