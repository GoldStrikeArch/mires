(* Schemas around another schema. *)
open Types

let at_least_optional (inner : schema) =
  Lazy_prop.make Required (fun () ->
      if Lazy_prop.get inner.optin = Defaulted then Defaulted else Optional)

let with_value (inner : schema) extra =
  Lazy_prop.make None (fun () ->
      Lazy_prop.get inner.values
      |> Option.map (fun values ->
             let values = Literals.of_list (Literals.to_list values) in
             Literals.add values extra;
             values))

let optional (inner : schema) checks =
  Schema.make ~checks ~parts:(Schemas [ inner ]) ~optin:(at_least_optional inner)
    ~optional_out:(Lazy_prop.known true)
    ~values:(with_value inner Undefined)
    (fun payload context ->
      if payload.value != Value.undefined then inner.run payload context
      else (
        if Lazy_prop.get inner.optin = Defaulted then (
          let result = inner.run (Issue.payload payload.value) context in
          payload.value <- (if Issue.has_issues result then Value.undefined else result.value));
        payload))

let nullable (inner : schema) checks =
  Schema.make ~checks ~parts:(Schemas [ inner ]) ~optin:inner.optin
    ~optional_out:inner.optional_out ~values:(with_value inner Null) (fun payload context ->
      if payload.value == Value.null then payload else inner.run payload context)

let default (inner : schema) value checks =
  Schema.make ~checks ~parts:(Schemas [ inner ]) ~optin:(Lazy_prop.known Defaulted)
    ~values:inner.values (fun payload context ->
      let result =
        if payload.value == Value.undefined then payload else inner.run payload context
      in
      if result.value == Value.undefined then result.value <- Value.shallow_clone value;
      result)

(* [catch_value] gets the finished issues, as in Zod. *)
let catch (inner : schema) catch_value checks =
  Schema.make ~checks ~parts:(Schemas [ inner ]) ~optin:(at_least_optional inner)
    ~optional_out:inner.optional_out ~values:inner.values (fun payload context ->
      let result = inner.run (Issue.payload payload.value) context in
      if Issue.has_issues result then
        payload.value <- catch_value (Issue.finalize_all result.issues)
      else (
        payload.value <- result.value;
        if result.memo then payload.memo <- true);
      payload)

let transform change checks =
  Schema.make ~checks ~optin:(Lazy_prop.known Optional) (fun payload context ->
      Memo.guard context payload.value;
      payload.value <- change payload.value payload;
      payload)

let pipe (from : schema) (into : schema) checks =
  let stops (issue : issue) =
    match issue.details with Unrecognized_keys _ -> false | _ -> true
  in
  Schema.make ~checks
    ~parts:(Schemas [ from; into ])
    ~optin:from.optin ~optional_out:into.optional_out ~values:from.values
    ~prop_values:from.prop_values
    (fun payload context ->
      let left = from.run payload context in
      if Dynarray.exists stops left.issues then (
        left.aborted <- true;
        left)
      else into.run { left with aborted = false; memo = false } context)

let lazy_ getter checks =
  let parts = Lazy { getter; cached = None } in
  let resolve () =
    match parts with
    | Lazy { cached = Some schema; _ } -> schema
    | Lazy inner ->
        let schema = inner.getter () in
        inner.cached <- Some schema;
        schema
    | _ -> assert false
  in
  Schema.make ~checks ~parts
    ~optin:(Lazy_prop.make Required (fun () -> Lazy_prop.get (resolve ()).optin))
    ~optional_out:(Lazy_prop.make false (fun () -> Lazy_prop.get (resolve ()).optional_out))
    ~prop_values:(Lazy_prop.make None (fun () -> Lazy_prop.get (resolve ()).prop_values))
    (fun payload context -> (resolve ()).run payload context)
