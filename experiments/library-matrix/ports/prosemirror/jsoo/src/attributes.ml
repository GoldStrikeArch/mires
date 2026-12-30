(* The attributes that a node or mark type declares, by name. *)

type attribute = { default : Json.t option; types : string array option }
type t = attribute Name_map.t

let of_specs (specs : Spec.attribute Name_map.t) : t =
  let split types = Array.of_list (String.split_on_char '|' types) in
  Name_map.map (fun _ { Spec.default; validate } -> { default; types = Option.map split validate }) specs

let has_required (attributes : t) =
  Array.exists (fun attribute -> Option.is_none attribute.default) (Name_map.values attributes)

(* The values that all nodes without attributes of their own share. None if one is required. *)
let defaults (attributes : t) : Json.fields option =
  let add values name { default; _ } =
    Option.bind values (fun values -> Option.map (fun value -> Name_map.set name value values) default)
  in
  Name_map.fold add (Some Name_map.empty) attributes

let validate ~owner name { types; _ } value =
  let found = Json.type_name value in
  match types with
  | Some types when not (Array.exists (String.equal found) types) ->
      Error.validation "Expected value of type %s for attribute %s on type %s, got %s"
        (String.concat "," (Array.to_list types))
        name owner found
  | _ -> ()

(* Without any values, every attribute is null, which only a validation can reject. *)
let compute ~owner (attributes : t) values : Json.fields =
  let value name attribute =
    match Option.fold values ~none:(Some Json.Null) ~some:(Name_map.find name) with
    | Some given ->
        validate ~owner name attribute given;
        given
    | None -> (
        match attribute.default with
        | Some default -> default
        | None -> Error.range "No value supplied for attribute %s" name)
  in
  Name_map.map value attributes

(* Raises when [values] has other attributes, or values of the wrong type. *)
let check ~owner ~kind (attributes : t) (values : Json.fields) =
  let check_name name _ =
    if not (Name_map.mem name attributes) then
      Error.range "Unsupported attribute %s for %s of type %s" name kind owner
  in
  let check_value name attribute =
    validate ~owner name attribute (Option.value (Name_map.find name values) ~default:Json.Null)
  in
  Name_map.iter check_name values;
  Name_map.iter check_value attributes
