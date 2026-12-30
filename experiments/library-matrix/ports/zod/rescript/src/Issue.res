// Zod's helpers for issues and payloads.
open Types

let make = (details, input, ~inst=?, ~path=?, ~message=?, ~resume=?): issue => {
  details,
  input,
  path,
  message,
  inst,
  schema: None,
  resume,
}

let payload = value => {value, issues: [], aborted: false, memo: false}

let fail = (payload: payload, issue) => {
  payload.issues->Array.push(issue)
  payload
}

let invalidType = (payload, expected, params) =>
  payload->fail(make(InvalidType({expected, received: None, format: None}), payload.value, ~inst=params))

let isAborted = (payload: payload, ~start=0) => {
  let {issues} = payload
  let rec from = index =>
    index < Array.length(issues) &&
      ((issues->Array.getUnsafe(index)).resume != Some(true) || from(index + 1))
  payload.aborted || from(start)
}

let isExplicitlyAborted = (payload: payload) =>
  payload.aborted || payload.issues->Array.some(issue => issue.resume == Some(false))

// Takes over the issues of a child at `key`: `push(...prefixIssues(key, issues))`.
let adopt = (payload: payload, key, issues) =>
  issues->Array.forEach((issue: issue) => {
    switch issue.path {
    | Some(path) => path->Array.unshift(key)
    | None => issue.path = Some([key])
    }
    payload.issues->Array.push(issue)
  })

let attachSchema = (payload: payload, start, params) =>
  for index in start to Array.length(payload.issues) - 1 {
    let issue = payload.issues->Array.getUnsafe(index)
    if issue.schema == None {
      issue.schema = Some(params)
    }
  }

let errorOf = (params: option<params>) => params->Option.flatMap(({error}) => error)

// Zod's `finalizeIssue`.
let finalize = (issue: issue): zodIssue => {
  let message = switch (issue.message, errorOf(issue.inst), errorOf(issue.schema)) {
  | (Some(message), _, _) if message != "" => message
  | (_, Some(error), _) | (_, None, Some(error)) => error
  | (_, None, None) => Messages.english(issue)
  }
  {details: issue.details, path: issue.path->Option.getOr([]), message}
}
