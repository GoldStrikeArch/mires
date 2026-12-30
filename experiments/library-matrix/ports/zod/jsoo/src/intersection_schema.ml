(* Zod's intersection, with [mergeValues]. *)
open Js_of_ocaml
open Types

(* The merged value, or the path at which the two sides differ. *)
let rec merge_values a b =
  if a == b then Ok a
  else
    match (Value.view a, Value.view b) with
    | Object x, Object y when Value.is_plain_object x && Value.is_plain_object y ->
        merge_objects x y
    | Array x, Array y when x##.length = y##.length ->
        let merged = new%js Js.array_empty in
        let rec from index =
          if index = x##.length then Ok (Value.of_array merged)
          else
            match merge_values (Value.item x index) (Value.item y index) with
            | Ok value ->
                ignore (merged##push value);
                from (index + 1)
            | Error path -> Error (Value.of_int index :: path)
        in
        from 0
    | _ -> Error []

and merge_objects a b =
  let keys fields =
    List.filter (fun key -> key != Object_schema.proto) (Array.to_list (Value.keys fields))
  in
  let b_keys = keys b in
  let shared = List.filter (fun key -> List.memq key b_keys) (keys a) in
  let merged = Value.new_object () in
  let copy source key = Value.set merged key (Value.get source key) in
  List.iter (copy a) (keys a);
  List.iter (copy b) b_keys;
  let rec from = function
    | [] -> Ok (Value.of_fields merged)
    | key :: rest -> (
        match merge_values (Value.get a key) (Value.get b key) with
        | Ok value ->
            Value.set merged key value;
            from rest
        | Error path -> Error (Value.of_text key :: path))
  in
  from shared

(* Which sides rejected a key. It counts as rejected only when both did. *)
type rejected = { mutable left : bool; mutable right : bool }

let handle_results payload (left : payload) (right : payload) =
  let rejections = Names.create () in
  let unrecognized = ref None in
  let key_issues = Names.create () in
  let rejected key =
    match Names.find_opt rejections key with
    | Some rejected -> rejected
    | None ->
        let rejected = { left = false; right = false } in
        Names.replace rejections key rejected;
        rejected
  in
  let collect reject (issue : issue) =
    match (issue.details, Option.value issue.path ~default:[]) with
    | Unrecognized_keys keys, [] ->
        if Option.is_none !unrecognized then unrecognized := Some (issue, keys);
        List.iter (fun key -> reject (rejected key)) keys
    | Invalid_key _, [ key ] ->
        let key = match key with Name name -> name | Index number -> Value.number_text number in
        if not (Names.mem key_issues key) then Names.replace key_issues key issue;
        reject (rejected key)
    | _ -> Issue.push payload issue
  in
  Dynarray.iter (collect (fun rejected -> rejected.left <- true)) left.issues;
  Dynarray.iter (collect (fun rejected -> rejected.right <- true)) right.issues;
  let both =
    Names.to_list rejections
    |> List.filter (fun (_, { left; right }) -> left && right)
    |> List.map fst
  in
  let aggregated =
    match !unrecognized with
    | None -> []
    | Some ((issue : issue), known) ->
        let keys = List.filter (fun key -> List.memq key known) both in
        if not (List.is_empty keys) then
          Issue.push payload { issue with details = Unrecognized_keys keys };
        keys
  in
  List.iter
    (fun key ->
      if not (List.memq key aggregated) then
        Option.iter (Issue.push payload) (Names.find_opt key_issues key))
    both;
  (match merge_values left.value right.value with
  | Ok value -> payload.value <- value
  | Error _ when Issue.is_aborted payload -> ()
  | Error path ->

      let path = Js._JSON##stringify (Js.array (Array.of_list path)) in
      failwith ("Unmergable intersection. Error path: " ^ Js.to_string path));
  payload

let make (left : schema) (right : schema) checks =
  Schema.make ~checks ~parts:(Schemas [ left; right ]) (fun payload context ->
      let input = payload.value in
      let left_result = left.run (Issue.payload input) context in
      let right_result = right.run (Issue.payload input) context in
      handle_results payload left_result right_result)
