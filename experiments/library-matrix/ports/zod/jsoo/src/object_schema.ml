(* Zod's interpreted object parser. *)
open Js_of_ocaml
open Types

let proto = Js.string "__proto__"

let handle_property payload output key input optin optional_out (result : payload) =
  let present = Value.has input key in
  let failed = Issue.has_issues result in
  let absent_optional = (not present) && optional_out in
  if not (absent_optional && (optin = Optional || (failed && optin <> Required))) then (
    if failed then Issue.adopt payload (Name key) result.issues;
    if (not present) && optin = Required then (
      if not failed then
        let details = Invalid_type { expected = "nonoptional"; received = None; format = None } in
        Issue.push payload (Issue.make details Value.undefined ~path:[ Name key ]))
    else if
      result.value != Value.undefined || present || (optin = Defaulted && not optional_out)
    then Value.set output key result.value)

let unrecognized_keys payload keys input inst =
  if not (List.is_empty keys) then
    Issue.push payload
      (Issue.make (Unrecognized_keys keys) (Value.of_fields input) ~inst ~resume:true);
  payload

let handle_catchall payload output input context key_set (catchall : schema) params =
  let unrecognized = Dynarray.create () in
  let optin = Lazy_prop.get catchall.optin in
  let optional_out = Lazy_prop.get catchall.optional_out in
  let strict = match catchall.parts with Never -> true | _ -> false in
  Value.keys input
  |> Array.iter (fun key ->
         if not (Names.mem key_set key) then
           if strict then Dynarray.add_last unrecognized key
           else if key != proto then
             let result = catchall.run (Issue.payload (Value.get input key)) context in
             handle_property payload output key input optin optional_out result);
  unrecognized_keys payload (Dynarray.to_list unrecognized) input params

let prop_values shape =
  let props = Names.create () in
  shape
  |> Names.iter (fun key (field : schema) ->
         Lazy_prop.get field.values
         |> Option.iter (fun values ->
                let known = Literals.of_list (Literals.to_list values) in
                if Lazy_prop.get field.optin <> Required then
                  Literals.add known Undefined;
                Names.replace props key known));
  Some props

let make (shape : schema Names.t) catchall params checks =
  let normalized =
    lazy
      (let fields = Array.of_list (Names.to_list shape) in
       (fields, Names.set_of_array (Array.map fst fields)))
  in
  Schema.make ~params ~checks
    ~parts:(Shape (shape, catchall))
    ~prop_values:(Lazy_prop.make None (fun () -> prop_values shape))
    (fun payload context ->
      match Value.view payload.value with
      | Object input -> (
          let fields, key_set = Lazy.force normalized in
          let output = Value.new_object () in
          payload.value <- Memo.alloc payload.value (Value.of_fields output);
          fields
          |> Array.iter (fun (key, (field : schema)) ->
              if key != proto then
                let optin = Lazy_prop.get field.optin in
                let optional_out = Lazy_prop.get field.optional_out in
                let result = field.run (Issue.payload (Value.get input key)) context in
                handle_property payload output key input optin optional_out result);
          match catchall with
          | Some catchall -> handle_catchall payload output input context key_set catchall params
          | None -> payload)
      | _ -> Issue.invalid_type payload "object" params)
  |> Memo.attach
