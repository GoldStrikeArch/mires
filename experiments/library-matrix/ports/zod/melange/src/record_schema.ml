(* Zod's record parser. *)
open Types

let numeric = Value.regexp {|^-?\d+(?:\.\d+)?$|} ()

let make (key_schema : schema) (value_schema : schema) params checks =
  let invalid_key payload (result : payload) key input =
    let issues = Js.Array.map ~f:Issue.finalize result.issues in
    Issue.push payload (Issue.make (Invalid_key issues) input ~inst:params ~path:[| key |])
  in
  (* Parses the value of [name] and stores it under the key the key schema gave. *)
  let store payload output input context output_key name path =
    let output_key = Value.as_text output_key in
    if output_key <> "__proto__" then (
      let result = value_schema.run (Issue.payload (Js.Dict.unsafeGet input name)) context in
      if Issue.has_issues result then Issue.adopt payload path result.issues;
      Js.Dict.set output output_key result.value)
  in
  (* The key schema lists its keys, so each must be there and no other may. *)
  let listed_keys payload output input context values =
    let known = Js.Set.make () in
    let parse_key key name path =
      ignore (Js.Set.add ~value:name known);
      if name <> "__proto__" then
        let result = key_schema.run (Issue.payload key) context in
        if Issue.has_issues result then invalid_key payload result path key
        else store payload output input context result.value name path
    in
    Js.Set.forEach values ~f:(fun key ->
        match Value.view key with
        | String name -> parse_key key name (Name name)
        | Number number -> parse_key key (Value.number_text number) (Index number)
        | _ -> ());
    let unrecognized =
      Js.Array.filter ~f:(fun key -> not (Js.Set.has ~value:key known)) (Js.Dict.keys input)
    in
    Object_schema.unrecognized_keys payload unrecognized input params
  in
  let open_keys payload output input context =
    Value.own_keys input
    |> Js.Array.forEach ~f:(fun key ->
           if key <> "__proto__" && Value.is_enumerable input key then
             let first = key_schema.run (Issue.payload (Value.of_string key)) context in
             let result =
               if Js.Re.test ~str:key numeric && Issue.has_issues first then
                 let number = Value.as_number (Value.of_string key) in
                 let retry = key_schema.run (Issue.payload (Value.of_float number)) context in
                 if Issue.has_issues retry then first else retry
               else first
             in
             if Issue.has_issues result then
               invalid_key payload result (Name key) (Value.of_string key)
             else store payload output input context result.value key (Name key));
    payload
  in
  Schema.make ~params ~checks ~parts:(Schemas [| key_schema; value_schema |])
    (fun payload context ->
      match Value.view payload.value with
      | Object input when Value.is_plain_object input -> (
          let values = Lazy_prop.get key_schema.values in
          let output = Value.new_object () in
          payload.value <- Memo.alloc payload.value (Value.of_dict output);
          match values with
          | Some values -> listed_keys payload output input context values
          | None -> open_keys payload output input context)
      | _ -> Issue.invalid_type payload "record" params)
  |> Memo.attach
