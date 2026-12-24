(* The plain values of a document. The strings of a document are JS strings, because its positions
   count UTF-16 units; keys are OCaml strings (UTF-8). The fields of an object keep their
   insertion order. *)

open Js_of_ocaml

type text = Js.js_string Js.t

type t =
  | Undefined
  | Null
  | Bool of bool
  | Number of float
  | String of text
  | Array of t array
  | Object of (string * t) array

exception Unexpected_case
exception Unexpected_end_of_array
exception Integer_out_of_range
