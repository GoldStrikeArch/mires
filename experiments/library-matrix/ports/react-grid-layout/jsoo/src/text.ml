(* Text in UTF-16, as JavaScript hashes it. *)
open Js_of_ocaml

type t = Js.js_string Js.t

(* Js.string decodes a leading U+FEFF as a BOM. Keep it inside the decoded text. *)
let of_string text =
  if String.starts_with ~prefix:"\u{FEFF}" text then (Js.string (" " ^ text))##substring_toEnd 1
  else Js.string text

let titles = [| "Revenue"; "Größe"; "売上"; "Traffic 📈"; "Обзор"; "Errors & <alerts>"; "Latency"; "Café" |]
