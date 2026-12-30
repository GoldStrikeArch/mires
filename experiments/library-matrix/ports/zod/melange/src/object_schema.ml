(* Zod's interpreted object parser. *)
open Types

let handle_property payload output key input optin optional_out (result : payload) =
  let present = Value.has input key in
  let failed = Issue.has_issues result in
  let absent_optional = (not present) && optional_out in
  if not (absent_optional && (optin = Optional || (failed && optin <> Required))) then (
    if failed then Issue.adopt payload (Name key) result.issues;
    if (not present) && optin = Required then (
      if not failed then
        let details = Invalid_type { expected = "nonoptional"; received = None; format = None } in
        Issue.push payload (Issue.make details Value.undefined ~path:[| Name key |]))
    else if
      result.value != Value.undefined || present || (optin = Defaulted && not optional_out)
    then Js.Dict.set output key result.value)

let unrecognized_keys payload keys input inst =
  if Array.length keys > 0 then
    Issue.push payload
      (Issue.make (Unrecognized_keys keys) (Value.of_dict input) ~inst ~resume:true);
  payload

let handle_catchall payload output input context key_set (catchall : schema) params =
  let unrecognized = [||] in
  let optin = Lazy_prop.get catchall.optin in
  let optional_out = Lazy_prop.get catchall.optional_out in
  let strict = match catchall.parts with Never -> true | _ -> false in
  Js.Dict.keys input
  |> Js.Array.forEach ~f:(fun key ->
         if not (Js.Set.has ~value:key key_set) then
           if strict then ignore (Js.Array.push ~value:key unrecognized)
           else if key <> "__proto__" then
             let result = catchall.run (Issue.payload (Js.Dict.unsafeGet input key)) context in
             handle_property payload output key input optin optional_out result);
  unrecognized_keys payload unrecognized input params

let prop_values shape =
  let props = Js.Map.make () in
  Js.Dict.entries shape
  |> Js.Array.forEach ~f:(fun (key, (field : schema)) ->
         Lazy_prop.get field.values
         |> Option.iter (fun values ->
                let known = Js.Set.fromArray (Js.Set.toArray values) in
                if Lazy_prop.get field.optin <> Required then
                  ignore (Js.Set.add ~value:Value.undefined known);
                ignore (Js.Map.set ~key ~value:known props)));
  Some props

let make (shape : schema Js.Dict.t) catchall params checks =
  let normalized =
    lazy
      (let keys = Js.Dict.keys shape in
       (keys, Js.Set.fromArray keys))
  in
  Schema.make ~params ~checks
    ~parts:(Shape (shape, catchall))
    ~prop_values:(Lazy_prop.make None (fun () -> prop_values shape))
    (fun payload context ->
      match Value.view payload.value with
      | Object input -> (
          let keys, key_set = Lazy.force normalized in
          let output = Value.new_object () in
          payload.value <- Memo.alloc payload.value (Value.of_dict output);
          Js.Array.forEach keys ~f:(fun key ->
              if key <> "__proto__" then
                let field = Js.Dict.unsafeGet shape key in
                let optin = Lazy_prop.get field.optin in
                let optional_out = Lazy_prop.get field.optional_out in
                let result = field.run (Issue.payload (Js.Dict.unsafeGet input key)) context in
                handle_property payload output key input optin optional_out result);
          match catchall with
          | Some catchall -> handle_catchall payload output input context key_set catchall params
          | None -> payload)
      | _ -> Issue.invalid_type payload "object" params)
  |> Memo.attach
