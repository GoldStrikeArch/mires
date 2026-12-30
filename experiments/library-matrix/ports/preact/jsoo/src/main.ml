(* Preact's renderer and hooks in OCaml, with the app and driver of libraries/preact. *)
open Js_of_ocaml

class type input = object
  method seed : int Js.readonly_prop
  method salt : int Js.readonly_prop
  method rows : int Js.readonly_prop
  method depth : int Js.readonly_prop
  method breadth : int Js.readonly_prop
  method text : Js.js_string Js.t Js.readonly_prop
  method repeat : int Js.readonly_prop
  method script : Js.js_string Js.t Js.js_array Js.t Js.readonly_prop
  method detail : bool Js.t Js.readonly_prop
end

let decode (input : input Js.t) : Driver.input =
  {
    seed = input##.seed;
    salt = input##.salt;
    rows = input##.rows;
    depth = input##.depth;
    breadth = input##.breadth;
    text = Js.to_string input##.text;
    repeat = input##.repeat;
    script = Array.map Js.to_string (Js.to_array input##.script);
    detail = Js.to_bool input##.detail;
  }

let rec to_js : Driver.entry -> Js.Unsafe.any = function
  | Number value -> Js.Unsafe.inject value
  | Text value -> Js.Unsafe.inject value
  | List entries -> Js.Unsafe.inject (array entries)

and array entries = Js.array (Array.of_list (List.map to_js entries))

let run input = array (Driver.run (decode input))
let () = Js.export "run" (Js.wrap_callback run)
