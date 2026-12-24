(* Helpers for host elements. Their props are JS objects in the reference's attribute order. *)
open Js_of_ocaml

let obj = Js.Unsafe.obj
let str = React.str
let any = React.any
let optional value = any (Js.Optdef.option value)

(* The names that are not empty, separated by spaces. *)
let classes names =
  Js.string
    (Array.fold_left
       (fun joined name ->
         if String.equal name "" then joined else if String.equal joined "" then name else joined ^ " " ^ name)
       "" names)
