(* Unions, plain and discriminated. *)
open Types

(* No option matched. One that only failed checks which do not abort still gives the result. *)
let handle_results (payload : payload) results params =
  match Js.Array.filter ~f:(fun result -> not (Issue.is_aborted result)) results with
  | [| only |] -> only
  | _ ->
      let finalized (result : payload) = Js.Array.map ~f:Issue.finalize result.issues in
      let errors = Js.Array.map ~f:finalized results in
      Issue.fail payload (Issue.make (Invalid_union errors) payload.value ~inst:params)

let optin options =
  let has holds = Js.Array.some ~f:(fun (option : schema) -> holds (Lazy_prop.get option.optin)) options in
  if has (fun optin -> optin = Defaulted) then Defaulted
  else if has (fun optin -> optin <> Required) then Optional
  else Required

let values options =
  let sets = Js.Array.map ~f:(fun (option : schema) -> Lazy_prop.get option.values) options in
  if Js.Array.every ~f:Option.is_some sets then
    let values set = Option.fold set ~none:[||] ~some:Js.Set.toArray in
    Some (Js.Set.fromArray (Js.Array.concatMany ~arrays:(Js.Array.map ~f:values sets) [||]))
  else None

let make ?prop_values (options : schema array) params checks parse =
  let is_optional (option : schema) = Lazy_prop.get option.optional_out in
  Schema.make ~params ~checks ~parts:(Schemas options)
    ~optin:(Lazy_prop.make Required (fun () -> optin options))
    ~optional_out:(Lazy_prop.make false (fun () -> Js.Array.some ~f:is_optional options))
    ~values:(Lazy_prop.make None (fun () -> values options))
    ?prop_values parse

let union options params checks =
  make options params checks (fun payload context ->
      match options with
      | [| only |] -> only.run payload context
      | _ ->
          let results = [||] in
          let rec attempt index =
            if index = Array.length options then handle_results payload results params
            else
              let result = options.(index).run (Issue.payload payload.value) context in
              if Issue.has_issues result then (
                ignore (Js.Array.push ~value:result results);
                attempt (index + 1))
              else result
          in
          attempt 0)

let invalid_option index =
  let index = string_of_int index in
  failwith {j|Invalid discriminated union option at index "$index"|j}

(* Zod's [discriminatorMap]. [None] marks a value that more than one option claims. *)
let options_by_value discriminator options =
  let map : (Value.t, schema option) Js.Map.t = Js.Map.make () in
  let set key value = ignore (Js.Map.set ~key ~value map) in
  let claim option value =
    if not (Js.Map.has ~key:value map) then set value (Some option)
    else if value == Value.undefined then set value None
    else
      let text = Value.as_text value in
      failwith {j|Duplicate discriminator value "$text"|j}
  in
  Array.iteri
    (fun index (option : schema) ->
      let props = Lazy_prop.get option.prop_values in
      match Option.bind props (Js.Map.get ~key:discriminator) with
      | Some values when Js.Set.size values > 0 -> Js.Set.forEach ~f:(claim option) values
      | _ -> invalid_option index)
    options;
  map

let prop_values discriminator options =
  let props = Js.Map.make () in
  let omittable = ref 0 in
  let known key =
    match Js.Map.get ~key props with
    | Some known -> known
    | None ->
        let known = Js.Set.make () in
        ignore (Js.Map.set ~key ~value:known props);
        known
  in
  let merge values key _ =
    let known = known key in
    Js.Set.forEach ~f:(fun value -> ignore (Js.Set.add ~value known)) values
  in
  Array.iteri
    (fun index (option : schema) ->
      match Lazy_prop.get option.prop_values with
      | Some values when Js.Map.size values > 0 ->
          (match Js.Map.get ~key:discriminator values with
          | Some values when Js.Set.has ~value:Value.undefined values -> incr omittable
          | _ -> ());
          Js.Map.forEach ~f:merge values
      | _ -> invalid_option index)
    options;
  if !omittable > 1 then
    Js.Map.get ~key:discriminator props
    |> Option.iter (fun values -> ignore (Js.Set.delete ~value:Value.undefined values));
  Some props

let discriminated discriminator (options : schema array) params checks =
  Array.iteri
    (fun index (option : schema) ->
      match option.parts with
      | Shape (shape, _) when Option.is_none (Js.Dict.get shape discriminator) -> invalid_option index
      | _ -> ())
    options;
  let by_value = lazy (options_by_value discriminator options) in
  let prop_values = Lazy_prop.make None (fun () -> prop_values discriminator options) in
  make ~prop_values options params checks (fun payload context ->
      match Value.view payload.value with
      | Object input -> (
          let map = Lazy.force by_value in
          match Js.Map.get ~key:(Js.Dict.unsafeGet input discriminator) map with
          | Some (Some option) -> option.run payload context
          | _ ->
              let options =
                Js.Map.toArray map
                |> Js.Array.filter ~f:(fun (_, option) -> Option.is_some option)
                |> Js.Array.map ~f:fst
              in
              let details = No_matching_discriminator { discriminator; options } in
              Issue.fail payload
                (Issue.make details payload.value ~inst:params ~path:[| Name discriminator |]))
      | _ -> Issue.invalid_type payload "object" params)
