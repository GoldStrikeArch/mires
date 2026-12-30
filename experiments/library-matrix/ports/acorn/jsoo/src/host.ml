(* The JavaScript built-ins the port uses, and the conversion of strings. *)

open Js_of_ocaml

(* Strings. The conversions of js_of_ocaml replace lone surrogates, so text with any goes unit by
   unit. *)

class type unicode_string = object
  inherit Js.js_string
  method isWellFormed : bool Js.t Js.meth
end

let text_of_js (value : Js.js_string Js.t) =
  let unicode : unicode_string Js.t = Js.Unsafe.coerce value in
  if Js.to_bool unicode##isWellFormed then Js.to_string value
  else
    let builder = Text.builder () in
    for index = 0 to value##.length - 1 do
      Text.add_code builder (int_of_float (Js.float_of_number (value##charCodeAt index)))
    done;
    Text.contents builder

let js_of_text text =
  (* Js.string consumes a leading U+FEFF as a BOM. Preserve it via the same unit conversion. *)
  if not (String.starts_with ~prefix:"\u{FEFF}" text || Text.has_lone_surrogate text) then Js.string text
  else
    let units = new%js Js.array_empty in
    let add unit = ignore (units##push (Js.string_constr##fromCharCode unit)) in
    Text.iter_units add text;
    units##join (Js.string "")

(* Numbers *)

let number_to_string value = Js.to_string (Js.number_of_float value)##toString

let parse_octal text =
  let arguments = [| Js.Unsafe.inject (Js.string text); Js.Unsafe.inject 8 |] in
  Js.float_of_number (Js.Unsafe.fun_call Js.Unsafe.global##.parseInt arguments)

let parse_float = float_of_string

(* The decimal digits of a BigInt literal without its suffix. *)
let big_int_digits literal =
  let value = Js.Unsafe.fun_call Js.Unsafe.global##._BigInt [| Js.Unsafe.inject (Js.string literal) |] in
  Js.to_string (Js.Unsafe.meth_call value "toString" [||])

(* Whether the host accepts a literal that the validator accepted: it may know fewer flags and
   properties. *)
let is_regexp pattern flags =
  match new%js Js.regExp_withFlags (js_of_text pattern) (js_of_text flags) with
  | (_ : Js.regExp Js.t) -> true
  | exception Js_error.Exn _ -> false
