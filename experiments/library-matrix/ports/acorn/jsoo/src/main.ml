(* The entry of the js_of_ocaml port: reads the input object. *)

open Js_of_ocaml

class type input = object
  method sources : Js.js_string Js.t Js.js_array Js.t Js.readonly_prop
  method sourceType : Js.js_string Js.t Js.readonly_prop
  method ecmaVersion : int Js.readonly_prop
  method locations : bool Js.t Js.readonly_prop
  method ranges : bool Js.t Js.readonly_prop
  method comments : bool Js.t Js.readonly_prop
  method detail : bool Js.t Js.readonly_prop
end

let run (input : input Js.t) =
  Program.run
    {
      sources = List.map Host.text_of_js (Array.to_list (Js.to_array input##.sources));
      options =
        {
          ecma_version = Program.ecma_version input##.ecmaVersion;
          in_module = String.equal (Js.to_string input##.sourceType) "module";
          locations = Js.to_bool input##.locations;
          ranges = Js.to_bool input##.ranges;
          comments = Js.to_bool input##.comments;
        };
      detail = Js.to_bool input##.detail;
    }

let () = Js.export "run" (Js.wrap_callback run)
