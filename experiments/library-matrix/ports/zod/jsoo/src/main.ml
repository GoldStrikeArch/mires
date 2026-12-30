(* Zod 4.6.7's core parsing. [run] does what libraries/zod/program.mjs does. *)

open Js_of_ocaml

class type input = object
  method schema : Value.t Js.readonly_prop
  method defs : Value.fields Js.t Js.optdef Js.readonly_prop
  method values : Value.t Js.js_array Js.t Js.readonly_prop
  method repeat : int Js.optdef Js.readonly_prop
  method salt : int Js.optdef Js.readonly_prop
  method detail : bool Js.t Js.optdef Js.readonly_prop
end

let given value default = Js.Optdef.get value (fun () -> default)

let run (input : input Js.t) =
  let schema = Build.all input##.schema (Js.Optdef.get input##.defs Value.new_object) in
  let detail = Js.to_bool (given input##.detail Js._false) in
  let results = new%js Js.array_empty in
  let show result = if detail then ignore (results##push (result ())) in
  let valid = ref 0 and invalid = ref 0 and issue_count = ref 0 in
  let data = ref (Digest.mix (-2128831035) (given input##.salt 0)) in
  let errors = ref !data in
  let values = input##.values in
  for _ = 1 to given input##.repeat 1 do
    for index = 0 to values##.length - 1 do
      match Schema.safe_parse schema (Value.item values index) with
      | Ok value ->
          incr valid;
          data := Digest.mix_value !data value;
          show (fun () -> Digest.success value)
      | Error issues ->
          incr invalid;
          issue_count := !issue_count + Array.length issues;
          errors := Digest.mix_issues !errors issues;
          show (fun () -> Digest.failure issues)
    done
  done;
  let summary =
    [
      ("valid", Value.of_int !valid);
      ("invalid", Value.of_int !invalid);
      ("issues", Value.of_int !issue_count);
      ("data", Value.of_int !data);
      ("errors", Value.of_int !errors);
    ]
  in
  Digest.record (if detail then summary @ [ ("results", Value.of_array results) ] else summary)

let () = Js.export "run" (Js.wrap_callback run)
