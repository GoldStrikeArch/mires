(* Builds the JavaScript values that [run] returns. *)

type t = Js.Json.t

let null = Js.Json.null
let int value = Js.Json.number (float_of_int value)
let float = Js.Json.number
let bool = Js.Json.boolean
let string = Js.Json.string
let arr items = Js.Json.array (Array.of_list items)
let obj fields = Js.Json.object_ (Js.Dict.fromList fields)
