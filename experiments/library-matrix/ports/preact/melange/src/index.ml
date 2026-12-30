(* Preact's renderer and hooks in OCaml, with the app and driver of libraries/preact. *)
type js

external number : int -> js = "%identity"
external text : string -> js = "%identity"
external array : js array -> js = "%identity"

let rec to_js : Driver.entry -> js = function
  | Number value -> number value
  | Text value -> text value
  | List entries -> array (Array.of_list (List.map to_js entries))

let run (input : Driver.input) = Array.of_list (List.map to_js (Driver.run input))
