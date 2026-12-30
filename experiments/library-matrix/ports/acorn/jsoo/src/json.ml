(* Builds the JavaScript values that [run] returns. *)

open Js_of_ocaml

type t = Js.Unsafe.any

let null = Js.Unsafe.inject Js.null
let int (value : int) = Js.Unsafe.inject value
let float value = Js.Unsafe.inject (Js.number_of_float value)
let bool value = Js.Unsafe.inject (Js.bool value)
let string value = Js.Unsafe.inject (Host.js_of_text value)
let arr items = Js.Unsafe.inject (Js.array (Array.of_list items))
let obj fields = Js.Unsafe.obj (Array.of_list fields)
