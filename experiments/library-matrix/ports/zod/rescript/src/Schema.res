// What all schemas share: construction, `run` with its checks, and `safeParse`.
open Types

let none = {error: None, abort: false}

let runChecks = (payload, {checks, params}) => {
  if !payload.memo {
    let aborted = ref(Issue.isAborted(payload))
    checks->Array.forEach(check => {
      let runs = switch check.applies {
      | Some(applies) => !Issue.isExplicitlyAborted(payload) && applies(payload)
      | None => !aborted.contents
      }
      if runs {
        let start = Array.length(payload.issues)
        check.run(payload)
        if Array.length(payload.issues) != start {
          payload->Issue.attachSchema(start, params)
          aborted := aborted.contents || Issue.isAborted(payload, ~start)
        }
      }
    })
  }
  payload
}

let make = (
  ~params=none,
  ~checks=[],
  ~parts=Leaf,
  ~optin=LazyProp.known(Required),
  ~optionalOut=LazyProp.known(false),
  ~values=LazyProp.known(None),
  ~propValues=LazyProp.known(None),
  parse,
) => {
  let schema = {params, checks, parts, parse, run: parse, optin, optionalOut, values, propValues}
  if Array.length(checks) > 0 {
    schema.run = (payload, context) => schema.parse(payload, context)->runChecks(schema)
  }
  schema
}

let safeParse = (schema, value) => {
  let result = schema.run(Issue.payload(value), {buckets: None, backEdges: None})
  switch result.issues {
  | [] => Ok(result.value)
  | issues => Error(issues->Array.map(Issue.finalize))
  }
}
