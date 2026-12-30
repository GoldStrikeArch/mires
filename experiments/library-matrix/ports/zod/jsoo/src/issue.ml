(* Zod's helpers for issues and payloads. *)
open Types

let make ?inst ?path ?message ?resume details input : issue =
  { details; input; path; message; inst; schema = None; resume }

let payload value = { value; issues = Dynarray.create (); aborted = false; memo = false }
let push (payload : payload) issue = Dynarray.add_last payload.issues issue

let fail payload issue =
  push payload issue;
  payload

let invalid_type (payload : payload) expected inst =
  let details = Invalid_type { expected; received = None; format = None } in
  fail payload (make details payload.value ~inst)

let has_issues (payload : payload) = not (Dynarray.is_empty payload.issues)

let is_aborted ?(start = 0) (payload : payload) =
  let rec from index =
    index < Dynarray.length payload.issues
    && match (Dynarray.get payload.issues index).resume with Some true -> from (index + 1) | _ -> true
  in
  payload.aborted || from start

let is_explicitly_aborted (payload : payload) =
  let stops (issue : issue) = match issue.resume with Some false -> true | _ -> false in
  payload.aborted || Dynarray.exists stops payload.issues

(* Takes over the issues of a child at [key]: [push(...prefixIssues(key, issues))]. *)
let adopt payload key issues =
  Dynarray.iter
    (fun (issue : issue) ->
      issue.path <- Some (key :: Option.value issue.path ~default:[]);
      push payload issue)
    issues

let attach_schema (payload : payload) start params =
  for index = start to Dynarray.length payload.issues - 1 do
    let issue = Dynarray.get payload.issues index in
    if Option.is_none issue.schema then issue.schema <- Some params
  done

let error_of params = Option.bind params (fun { error; _ } -> error)

(* Zod's [finalizeIssue]. *)
let finalize (issue : issue) : zod_issue =
  let message =
    match (issue.message, error_of issue.inst, error_of issue.schema) with
    | Some message, _, _ when message <> "" -> message
    | _, Some error, _ | _, None, Some error -> error
    | _, None, None -> Messages.english issue
  in
  { details = issue.details; path = Option.value issue.path ~default:[]; message }

let finalize_all issues = Array.map finalize (Dynarray.to_array issues)
