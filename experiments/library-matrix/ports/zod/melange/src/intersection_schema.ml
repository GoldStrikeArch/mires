(* Zod's intersection, with [mergeValues]. *)
open Types

(* The merged value, or the path at which the two sides differ. *)
let rec merge_values a b =
  if a == b then Ok a
  else
    match (Value.view a, Value.view b) with
    | Object x, Object y when Value.is_plain_object x && Value.is_plain_object y ->
        merge_objects x y
    | Array x, Array y when Array.length x = Array.length y ->
        let merged = [||] in
        let rec from index =
          if index = Array.length x then Ok (Value.of_array merged)
          else
            match merge_values x.(index) y.(index) with
            | Ok value ->
                ignore (Js.Array.push ~value merged);
                from (index + 1)
            | Error path -> Error (Value.of_int index :: path)
        in
        from 0
    | _ -> Error []

and merge_objects a b =
  let keys fields = Js.Array.filter ~f:(fun key -> key <> "__proto__") (Js.Dict.keys fields) in
  let b_keys = keys b in
  let shared = Js.Array.filter ~f:(fun key -> Js.Array.indexOf ~value:key b_keys <> -1) (keys a) in
  let merged = Value.new_object () in
  let copy source key = Js.Dict.set merged key (Js.Dict.unsafeGet source key) in
  Array.iter (copy a) (keys a);
  Array.iter (copy b) b_keys;
  let rec from index =
    if index = Array.length shared then Ok (Value.of_dict merged)
    else
      let key = shared.(index) in
      match merge_values (Js.Dict.unsafeGet a key) (Js.Dict.unsafeGet b key) with
      | Ok value ->
          Js.Dict.set merged key value;
          from (index + 1)
      | Error path -> Error (Value.of_string key :: path)
  in
  from 0

(* Which sides rejected a key. It counts as rejected only when both did. *)
type rejected = { mutable left : bool; mutable right : bool }

let handle_results payload (left : payload) (right : payload) =
  let rejections = Js.Map.make () in
  let unrecognized = ref None in
  let key_issues = Js.Map.make () in
  let rejected key =
    match Js.Map.get ~key rejections with
    | Some rejected -> rejected
    | None ->
        let rejected = { left = false; right = false } in
        ignore (Js.Map.set ~key ~value:rejected rejections);
        rejected
  in
  let collect reject (issue : issue) =
    match (issue.details, Option.value issue.path ~default:[||]) with
    | Unrecognized_keys keys, [||] ->
        if Option.is_none !unrecognized then unrecognized := Some (issue, keys);
        Array.iter (fun key -> reject (rejected key)) keys
    | Invalid_key _, [| key |] ->
        let key = match key with Name name -> name | Index number -> Value.number_text number in
        if not (Js.Map.has ~key key_issues) then
          ignore (Js.Map.set ~key ~value:issue key_issues);
        reject (rejected key)
    | _ -> Issue.push payload issue
  in
  Js.Array.forEach ~f:(collect (fun rejected -> rejected.left <- true)) left.issues;
  Js.Array.forEach ~f:(collect (fun rejected -> rejected.right <- true)) right.issues;
  let both =
    Js.Map.toArray rejections
    |> Js.Array.filter ~f:(fun (_, { left; right }) -> left && right)
    |> Js.Array.map ~f:fst
  in
  let aggregated =
    match !unrecognized with
    | None -> [||]
    | Some ((issue : issue), known) ->
        let keys = Js.Array.filter ~f:(fun value -> Js.Array.includes ~value known) both in
        if Array.length keys > 0 then
          Issue.push payload { issue with details = Unrecognized_keys keys };
        keys
  in
  Js.Array.forEach both ~f:(fun key ->
      if not (Js.Array.includes ~value:key aggregated) then
        Option.iter (Issue.push payload) (Js.Map.get ~key key_issues));
  (match merge_values left.value right.value with
  | Ok value -> payload.value <- value
  | Error _ when Issue.is_aborted payload -> ()
  | Error path ->
      failwith ("Unmergable intersection. Error path: " ^ Value.path_json (Array.of_list path)));
  payload

let make (left : schema) (right : schema) checks =
  Schema.make ~checks ~parts:(Schemas [| left; right |]) (fun payload context ->
      let input = payload.value in
      let left_result = left.run (Issue.payload input) context in
      let right_result = right.run (Issue.payload input) context in
      handle_results payload left_result right_result)
