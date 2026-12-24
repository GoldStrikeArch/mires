(* The string functions of JavaScript that the original calls. An OCaml string is a JS string at
   run time. *)

open Js_of_ocaml

let[@inline] code_at text index = Char.code (String.unsafe_get text index)
let lowercase text = Js.to_string (Js.string text)##toLowerCase
let includes text search = (Js.string text)##indexOf (Js.string search) >= 0
let starts_with text prefix = String.starts_with ~prefix text

(* [String(number)] *)
let of_float number = Js.to_string (Js.float number)##toString

(* [parseFloat], [nan] without a number *)
let to_float text = Js.to_float (Js.parseFloat (Js.string text))
