(* Zod's record parser. *)
open Js_of_ocaml
open Types

let numeric = Value.regexp (Js.string {|^-?\d+(?:\.\d+)?$|}) (Js.string "")

let make (key_schema : schema) (value_schema : schema) params checks =
  let invalid_key payload (result : payload) key input =
    let issues = Issue.finalize_all result.issues in
    Issue.push payload (Issue.make (Invalid_key issues) input ~inst:params ~path:[ key ])
  in
  (* Parses the value of [name] and stores it under the key the key schema gave. *)
  let store payload output input context output_key name path =
    let output_key = Value.as_text output_key in
    if output_key != Object_schema.proto then (
      let result = value_schema.run (Issue.payload (Value.get input name)) context in
      if Issue.has_issues result then Issue.adopt payload path result.issues;
      Value.set output output_key result.value)
  in
  (* The key schema lists its keys, so each must be there and no other may. *)
  let listed_keys payload output input context values =
    let known = Names.create () in
    let parse_key key name path =
      Names.replace known name ();
      if name != Object_schema.proto then
        let result = key_schema.run (Issue.payload key) context in
        if Issue.has_issues result then invalid_key payload result path key
        else store payload output input context result.value name path
    in
    values
    |> Literals.iter (fun literal () ->
        let key = Literals.value literal in
        match literal with
        | Text name -> parse_key key name (Name name)
        | Number number -> parse_key key (Value.number_text number) (Index number)
        | _ -> ());
    let unrecognized =
      List.filter (fun key -> not (Names.mem known key)) (Array.to_list (Value.keys input))
    in
    Object_schema.unrecognized_keys payload unrecognized input params
  in
  let open_keys payload output input context =
    Value.own_keys input
    |> Array.iter (fun key ->
           if key != Object_schema.proto && Value.is_enumerable input key then
             let first = key_schema.run (Issue.payload (Value.of_text key)) context in
             let result =
               if Value.test numeric key && Issue.has_issues first then
                 let number = Value.as_number (Value.of_text key) in
                 let retry = key_schema.run (Issue.payload (Value.of_float number)) context in
                 if Issue.has_issues retry then first else retry
               else first
             in
             if Issue.has_issues result then
               invalid_key payload result (Name key) (Value.of_text key)
             else store payload output input context result.value key (Name key));
    payload
  in
  Schema.make ~params ~checks ~parts:(Schemas [ key_schema; value_schema ])
    (fun payload context ->
      match Value.view payload.value with
      | Object input when Value.is_plain_object input -> (
          let values = Lazy_prop.get key_schema.values in
          let output = Value.new_object () in
          payload.value <- Memo.alloc payload.value (Value.of_fields output);
          match values with
          | Some values -> listed_keys payload output input context values
          | None -> open_keys payload output input context)
      | _ -> Issue.invalid_type payload "record" params)
  |> Memo.attach
