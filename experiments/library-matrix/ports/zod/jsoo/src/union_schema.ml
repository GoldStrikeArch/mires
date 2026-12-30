(* Unions, plain and discriminated. *)
open Types

(* No option matched. One that only failed checks which do not abort still gives the result. *)
let handle_results (payload : payload) results params =
  match List.filter (fun result -> not (Issue.is_aborted result)) results with
  | [ only ] -> only
  | _ ->
      let errors = List.map (fun (result : payload) -> Issue.finalize_all result.issues) results in
      Issue.fail payload (Issue.make (Invalid_union errors) payload.value ~inst:params)

let optin options =
  let has holds = List.exists (fun (option : schema) -> holds (Lazy_prop.get option.optin)) options in
  if has (fun optin -> optin = Defaulted) then Defaulted
  else if has (fun optin -> optin <> Required) then Optional
  else Required

let values options =
  let sets = List.filter_map (fun (option : schema) -> Lazy_prop.get option.values) options in
  if List.compare_lengths sets options = 0 then
    Some (Literals.of_list (List.concat_map Literals.to_list sets))
  else None

let make ?prop_values (options : schema list) params checks parse =
  let is_optional (option : schema) = Lazy_prop.get option.optional_out in
  Schema.make ~params ~checks ~parts:(Schemas options)
    ~optin:(Lazy_prop.make Required (fun () -> optin options))
    ~optional_out:(Lazy_prop.make false (fun () -> List.exists is_optional options))
    ~values:(Lazy_prop.make None (fun () -> values options))
    ?prop_values parse

let union options params checks =
  make options params checks (fun payload context ->
      match options with
      | [ only ] -> only.run payload context
      | _ ->
          let results = Dynarray.create () in
          let rec attempt : schema list -> payload = function
            | [] -> handle_results payload (Dynarray.to_list results) params
            | option :: rest ->
                let result = option.run (Issue.payload payload.value) context in
                if Issue.has_issues result then (
                  Dynarray.add_last results result;
                  attempt rest)
                else result
          in
          attempt options)

let invalid_option index =
  failwith ("Invalid discriminated union option at index \"" ^ string_of_int index ^ "\"")

(* Zod's [discriminatorMap]. [None] marks a value that more than one option claims. *)
let options_by_value discriminator options =
  let map = Literals.create () in
  let claim option (value : Literals.literal) () =
    match value with
    | _ when not (Literals.mem map value) -> Literals.replace map value (Some option)
    | Undefined -> Literals.replace map value None
    | _ -> failwith ("Duplicate discriminator value \"" ^ Messages.plain value ^ "\"")
  in
  List.iteri
    (fun index (option : schema) ->
      let props = Lazy_prop.get option.prop_values in
      match Option.bind props (fun props -> Names.find_opt props discriminator) with
      | Some values when Literals.length values > 0 -> Literals.iter (claim option) values
      | _ -> invalid_option index)
    options;
  map

let prop_values discriminator options =
  let props = Names.create () in
  let omittable = ref 0 in
  let known key =
    match Names.find_opt props key with
    | Some known -> known
    | None ->
        let known = Literals.create () in
        Names.replace props key known;
        known
  in
  let merge key values = Literals.iter (Literals.replace (known key)) values in
  List.iteri
    (fun index (option : schema) ->
      match Lazy_prop.get option.prop_values with
      | Some values when Names.length values > 0 ->
          (match Names.find_opt values discriminator with
          | Some values when Literals.mem values Undefined -> incr omittable
          | _ -> ());
          Names.iter merge values
      | _ -> invalid_option index)
    options;
  if !omittable > 1 then
    Names.find_opt props discriminator
    |> Option.iter (fun values ->
           let defined = List.filter (fun (value, ()) -> value <> Literals.Undefined) (Literals.to_list values) in
           Names.replace props discriminator (Literals.of_list defined));
  Some props

let discriminated discriminator (options : schema list) params checks =
  List.iteri
    (fun index (option : schema) ->
      match option.parts with
      | Shape (shape, _) when not (Names.mem shape discriminator) -> invalid_option index
      | _ -> ())
    options;
  let by_value = lazy (options_by_value discriminator options) in
  let prop_values = Lazy_prop.make None (fun () -> prop_values discriminator options) in
  make ~prop_values options params checks (fun payload context ->
      match Value.view payload.value with
      | Object input -> (
          let map = Lazy.force by_value in
          let value = Literals.read (Value.get input discriminator) in
          match Option.bind value (Literals.find_opt map) with
          | Some (Some option) -> option.run payload context
          | _ ->
              let options =
                Literals.to_list map
                |> List.filter (fun (_, option) -> Option.is_some option)
                |> List.map fst
              in
              let details = No_matching_discriminator { discriminator; options } in
              Issue.fail payload
                (Issue.make details payload.value ~inst:params ~path:[ Name discriminator ]))
      | _ -> Issue.invalid_type payload "object" params)
