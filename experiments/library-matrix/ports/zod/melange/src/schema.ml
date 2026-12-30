(* What all schemas share: construction, [run] with its checks, and [safeParse]. *)
open Types

let none = { error = None; abort = false }

let run_checks { checks; params; _ } (payload : payload) =
  if not payload.memo then (
    let aborted = ref (Issue.is_aborted payload) in
    Js.Array.forEach checks ~f:(fun (check : check) ->
        let runs =
          match check.applies with
          | Some applies -> (not (Issue.is_explicitly_aborted payload)) && applies payload
          | None -> not !aborted
        in
        if runs then (
          let start = Array.length payload.issues in
          check.run payload;
          if Array.length payload.issues <> start then (
            Issue.attach_schema payload start params;
            aborted := !aborted || Issue.is_aborted payload ~start))));
  payload

let make ?(params = none) ?(checks = [||]) ?(parts = Leaf) ?(optin = Lazy_prop.known Required)
    ?(optional_out = Lazy_prop.known false) ?(values = Lazy_prop.known None)
    ?(prop_values = Lazy_prop.known None) parse =
  let schema = { params; checks; parts; parse; run = parse; optin; optional_out; values; prop_values } in
  if Array.length checks > 0 then
    schema.run <- (fun payload context -> run_checks schema (schema.parse payload context));
  schema

let safe_parse (schema : schema) value =
  let result = schema.run (Issue.payload value) { buckets = None; back_edges = None } in
  if Issue.has_issues result then Error (Js.Array.map ~f:Issue.finalize result.issues)
  else Ok result.value
