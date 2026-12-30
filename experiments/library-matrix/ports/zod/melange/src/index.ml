(* Zod 4.6.7's core parsing. [run] does what libraries/zod/program.mjs does. *)

type input =
  < schema : Value.t
  ; defs : Value.t Js.Dict.t Js.undefined
  ; values : Value.t array
  ; repeat : int Js.undefined
  ; salt : int Js.undefined
  ; detail : bool Js.undefined >
  Js.t

let given value ~default = Option.value (Js.Undefined.toOption value) ~default

let run (input : input) =
  let schema = Build.all input##schema (given input##defs ~default:(Js.Dict.empty ())) in
  let detail = given input##detail ~default:false in
  let results = [||] in
  let show result = if detail then ignore (Js.Array.push ~value:(result ()) results) in
  let valid = ref 0 and invalid = ref 0 and issue_count = ref 0 in
  let data = ref (Digest.mix (-2128831035) (given input##salt ~default:0)) in
  let errors = ref !data in
  for _ = 1 to given input##repeat ~default:1 do
    Js.Array.forEach input##values ~f:(fun value ->
        match Schema.safe_parse schema value with
        | Ok value ->
            incr valid;
            data := Digest.mix_value !data value;
            show (fun () -> Digest.success value)
        | Error issues ->
            incr invalid;
            issue_count := !issue_count + Array.length issues;
            errors := Digest.mix_issues !errors issues;
            show (fun () -> Digest.failure issues))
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
  Js.Dict.fromList (if detail then summary @ [ ("results", Value.of_array results) ] else summary)
