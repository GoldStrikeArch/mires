(* The plain values of a document. The fields of an object keep their insertion order. *)

type t =
  | Undefined
  | Null
  | Bool of bool
  | Number of float
  | String of string
  | Array of t Vec.t
  | Object of (string * t) Vec.t

exception Unexpected_case
exception Unexpected_end_of_array
exception Integer_out_of_range
