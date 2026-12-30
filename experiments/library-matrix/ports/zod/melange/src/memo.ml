(* Zod's memoizer: a recursive container parses each input object once per call, which is what lets
   cyclic input end. A container that is not recursive takes its memo out on the first parse. *)
open Types

(* How sure the walk is that a schema contains itself; the surest answer of the parts wins. *)
type recursion = Not_recursive | Assumed | Proven

let rank = function Not_recursive -> 0 | Assumed -> 1 | Proven -> 2
let recursive : (schema, bool) Weak.Map.t = Weak.Map.make ()

(* Zod's [isRecursive]: whether the schema's parts lead back to it. *)
let rec is_recursive schema stack =
  match Weak.Map.get recursive schema with
  | Some true -> Proven
  | Some false -> Not_recursive
  | None when Js.Set.has ~value:schema stack -> Proven
  | None ->
      ignore (Js.Set.add ~value:schema stack);
      let result = ref Not_recursive in
      let check part =
        if !result <> Proven then
          let answer = is_recursive part stack in
          if rank answer > rank !result then result := answer
      in
      (match schema.parts with
      | Leaf | Never -> ()
      | Shape (shape, catchall) ->
          Array.iter check (Js.Dict.values shape);
          Option.iter check catchall
      | Schemas parts -> Array.iter check parts
      | Lazy { cached = Some inner; _ } -> check inner
      | Lazy { cached = None; _ } -> result := Assumed);
      ignore (Js.Set.delete ~value:schema stack);
      (* An assumed answer must not outlive the resolution that settles it. *)
      if !result <> Assumed then Weak.Map.set recursive schema (!result = Proven);
      !result

let clone_issues issues =
  Js.Array.map issues ~f:(fun (issue : issue) ->
      { issue with path = Option.map Js.Array.copy issue.path })

(* Set right before a container parses and cleared right after, so that [alloc] registers only for
   the visit in progress. *)
let handoff : bucket option ref = ref None
let opened : entry array = [||]

(* Registers the empty output of the container that is being parsed. *)
let alloc input output =
  (match !handoff with
  | Some bucket ->
      handoff := None;
      let entry = { output; finished = None } in
      Weak.Map.set bucket input entry;
      ignore (Js.Array.push ~value:entry opened)
  | None -> ());
  output

let bucket_for context schema : bucket =
  let buckets =
    match context.buckets with
    | Some buckets -> buckets
    | None ->
        let buckets = Weak.Map.make () in
        context.buckets <- Some buckets;
        buckets
  in
  match Weak.Map.get buckets schema with
  | Some bucket -> bucket
  | None ->
      let bucket = Weak.Map.make () in
      Weak.Map.set buckets schema bucket;
      bucket

let recall (payload : payload) context entry =
  payload.value <- entry.output;
  (match entry.finished with
  | Some issues -> ignore (Js.Array.pushMany ~values:(clone_issues issues) payload.issues)
  | None ->
      payload.memo <- true;
      let edges =
        match context.back_edges with
        | Some edges -> edges
        | None ->
            let edges = Weak.Set.make () in
            context.back_edges <- Some edges;
            edges
      in
      Weak.Set.add edges entry.output);
  payload

(* Wraps the parser of a container. *)
let attach schema =
  let base = schema.parse in
  let known = ref false in
  let rechecked = ref false in
  let last = ref None in
  let bucket context =
    match !last with
    | Some (known, bucket) when known == context -> bucket
    | _ ->
        let bucket = bucket_for context schema in
        last := Some (context, bucket);
        bucket
  in
  let visit (payload : payload) context =
    let input = payload.value in
    match Value.view input with
    | Object _ | Array _ -> (
        let bucket = bucket context in
        match Weak.Map.get bucket input with
        | Some entry -> recall payload context entry
        | None ->
            handoff := Some bucket;
            let depth = Array.length opened in
            let result = base payload context in
            handoff := None;
            (* A container that rejected its input outright allocated nothing. *)
            if Array.length opened > depth then
              Js.Array.pop opened
              |> Option.iter (fun entry -> entry.finished <- Some (clone_issues result.issues));
            result)
    | _ -> base payload context
  in
  let rec wrapped payload context =
    if !known then visit payload context
    else
      match is_recursive schema (Js.Set.make ()) with
      | Not_recursive ->
          schema.parse <- base;
          if schema.run == wrapped then schema.run <- base;
          base payload context
      | Assumed when not !rechecked ->
          rechecked := true;
          visit payload context
      | Assumed | Proven ->
          known := true;
          visit payload context
  in
  schema.parse <- wrapped;
  if schema.run == base then schema.run <- wrapped;
  schema

(* Stops a transform that would read a container before it is finished. *)
let guard context value =
  match (context.back_edges, Value.view value) with
  | Some edges, (Object _ | Array _) when Weak.Set.has edges value ->
      failwith "Cannot parse a reference cycle that closes through a transform"
  | _ -> ()
