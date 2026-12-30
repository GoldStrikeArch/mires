(* Floor port (js_of_ocaml): the boundary alone, a JS string to an OCaml UTF-8 string and back. *)
open Js_of_ocaml

class type input = object
  method text : Js.js_string Js.t Js.readonly_prop
end

(* Js.string decodes a leading U+FEFF as a BOM. Keep it inside the decoded text. *)
let js_string text =
  if String.starts_with ~prefix:"\u{FEFF}" text then (Js.string (" " ^ text))##substring_toEnd 1
  else Js.string text

let run (input : input Js.t) = js_string (Js.to_string input##.text)

let () = Js.export "run" (Js.wrap_callback run)
