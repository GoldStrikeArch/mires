(* Arrays and tuples. *)
open Types

let store_item payload output index (result : payload) =
  if Issue.has_issues result then
    Issue.adopt payload (Index (float_of_int index)) result.issues;
  Js.Array.unsafe_set output index result.value

(* Zod's [sizeCaps]: the leading length checks. A later check may rewrite the value. *)
let size_caps checks =
  let leading = Js.Array.findIndex ~f:(fun { applies; _ } -> Option.is_none applies) checks in
  let checks = if leading < 0 then checks else Js.Array.slice ~start:0 ~end_:leading checks in
  Js.Array.filter ~f:(fun { cap; _ } -> Option.is_some cap) checks

(* Zod's [capSize]: an oversized array fails its size check before any element is parsed. *)
let cap_size schema =
  let caps = size_caps schema.checks in
  if Array.length caps > 0 then (
    let limit check = Option.value check.cap ~default:infinity in
    let cap = Array.fold_left (fun least check -> Float.min least (limit check)) infinity caps in
    let parse = schema.parse in
    let capped (payload : payload) context =
      let length =
        match Value.view payload.value with
        | Array items -> float_of_int (Array.length items)
        | _ -> -1.0
      in
      let failed =
        if length > cap then
          Js.Array.find ~f:(fun check -> length > limit check) (size_caps schema.checks)
        else None
      in
      match failed with
      | Some check ->
          let start = Array.length payload.issues in
          check.run payload;
          if Array.length payload.issues > start then
            payload.issues.(start).resume <- Some false;
          Issue.attach_schema payload start schema.params;
          payload
      | None -> parse payload context
    in
    if schema.run == parse then schema.run <- capped;
    schema.parse <- capped);
  schema

let array (element : schema) params checks =
  Schema.make ~params ~checks ~parts:(Schemas [| element |]) (fun payload context ->
      match Value.view payload.value with
      | Array items ->
          let output = Value.array_of_length (Array.length items) in
          payload.value <- Memo.alloc payload.value (Value.of_array output);
          for index = 0 to Array.length items - 1 do
            let result = element.run (Issue.payload (Js.Array.unsafe_get items index)) context in
            store_item payload output index result
          done;
          payload
      | _ -> Issue.invalid_type payload "array" params)
  |> cap_size |> Memo.attach

(* The first index from which every item may be absent. *)
let optional_start items omittable =
  let rec from index =
    if index >= 0 && omittable items.(index) then from (index - 1) else index + 1
  in
  from (Array.length items - 1)

(* Zod's [handleTupleResults]: an absent optional tail is cut off instead of filled. *)
let finish_tuple payload output results (items : schema array) length optout_start =
  let rec store index =
    if index < Array.length items then
      let result = results.(index) in
      let absent_tail = index >= length && index >= optout_start in
      if absent_tail && (Lazy_prop.get items.(index).optin = Optional || Issue.has_issues result)
      then Value.set_length output index
      else (
        store_item payload output index result;
        store (index + 1))
  in
  store 0;
  let rec trim index =
    if
      index >= length
      && Lazy_prop.get items.(index).optional_out
      && output.(index) == Value.undefined
    then (
      Value.set_length output index;
      trim (index - 1))
  in
  trim (Array.length output - 1);
  payload

let tuple (items : schema array) (rest : schema option) params checks =
  let count = Array.length items in
  let parts = Schemas (Array.append items (Option.fold rest ~none:[||] ~some:(fun rest -> [| rest |]))) in
  let bound limit =
    { origin = "array"; limit = float_of_int limit; inclusive = true; exact = false; note = None }
  in
  Schema.make ~params ~checks ~parts (fun payload context ->
      let input = payload.value in
      match Value.view input with
      | Array values ->
          let output = [||] in
          payload.value <- Memo.alloc input (Value.of_array output);
          let length = Array.length values in
          let optin_start = optional_start items (fun item -> Lazy_prop.get item.optin <> Required) in
          let optout_start = optional_start items (fun item -> Lazy_prop.get item.optional_out) in
          if Option.is_none rest && length < optin_start then
            Issue.fail payload (Issue.make (Too_small (bound optin_start)) input ~inst:params)
          else (
            if Option.is_none rest && length > count then
              Issue.push payload (Issue.make (Too_big (bound count)) input ~inst:params);
            let run (item : schema) value = item.run (Issue.payload value) context in
            let results =
              Js.Array.mapi items ~f:(fun item index -> run item (Js.Array.unsafe_get values index))
            in
            rest
            |> Option.iter (fun rest ->
                   for index = count to length - 1 do
                     store_item payload output index (run rest values.(index))
                   done);
            finish_tuple payload output results items length optout_start)
      | _ -> Issue.invalid_type payload "tuple" params)
  |> Memo.attach
