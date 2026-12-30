// Zod's intersection, with `mergeValues`.
open Types

// The merged value, or the path at which the two sides differ.
let rec mergeValues = (a, b) =>
  switch (a, b) {
  | _ if a === b => Ok(a)
  | (Value.Object(x), Value.Object(y)) if Value.isPlainObject(x) && Value.isPlainObject(y) => mergeObjects(x, y)
  | (Array(x), Array(y)) if Array.length(x) == Array.length(y) =>
    let merged = []
    let rec from = index =>
      if index == Array.length(x) {
        Ok(Value.Array(merged))
      } else {
        switch mergeValues(x->Array.getUnsafe(index), y->Array.getUnsafe(index)) {
        | Ok(value) =>
          merged->Array.push(value)
          from(index + 1)
        | Error(path) => Error([Index(Int.toFloat(index)), ...path])
        }
      }
    from(0)
  | _ => Error([])
  }

and mergeObjects = (a, b) => {
  let keys = object => object->Dict.keysToArray->Array.filter(key => key != "__proto__")
  let bKeys = keys(b)
  let shared = keys(a)->Array.filter(key => bKeys->Array.indexOf(key) != -1)
  let merged = dict{}
  keys(a)->Array.forEach(key => merged->Dict.set(key, a->Dict.getUnsafe(key)))
  bKeys->Array.forEach(key => merged->Dict.set(key, b->Dict.getUnsafe(key)))
  let rec from = index =>
    switch shared->Array.get(index) {
    | None => Ok(Value.Object(merged))
    | Some(key) =>
      switch mergeValues(a->Dict.getUnsafe(key), b->Dict.getUnsafe(key)) {
      | Ok(value) =>
        merged->Dict.set(key, value)
        from(index + 1)
      | Error(path) => Error([Name(key), ...path])
      }
    }
  from(0)
}

// Which sides rejected a key. It counts as rejected only when both did.
type rejected = {mutable left: bool, mutable right: bool}

let handleResults = (payload, left: payload, right: payload) => {
  let rejections: Map.t<string, rejected> = Map.make()
  let unrecognized = ref(None)
  let keyIssues: Map.t<string, issue> = Map.make()

  let collect = (issue: issue, reject) => {
    let keys = switch (issue.details, issue.path->Option.getOr([])) {
    | (UnrecognizedKeys(keys), []) =>
      if unrecognized.contents->Option.isNone {
        unrecognized := Some((issue, keys))
      }
      keys
    | (InvalidKey(_), [key]) =>
      let key = switch key {
      | Name(name) => name
      | Index(number) => Float.toString(number)
      }
      if !(keyIssues->Map.has(key)) {
        keyIssues->Map.set(key, issue)
      }
      [key]
    | _ =>
      payload->Issue.fail(issue)->ignore
      []
    }
    keys->Array.forEach(key =>
      switch rejections->Map.get(key) {
      | Some(rejected) => reject(rejected)
      | None =>
        let rejected = {left: false, right: false}
        rejections->Map.set(key, rejected)
        reject(rejected)
      }
    )
  }
  left.issues->Array.forEach(issue => collect(issue, rejected => rejected.left = true))
  right.issues->Array.forEach(issue => collect(issue, rejected => rejected.right = true))

  let both =
    rejections->Map.entries->Iterator.toArray->Array.filterMap(((key, {left, right})) => left && right ? Some(key) : None)
  let aggregated = switch unrecognized.contents {
  | None => []
  | Some((issue, known)) =>
    let keys = both->Array.filter(key => known->Array.includes(key))
    if Array.length(keys) > 0 {
      payload->Issue.fail({...issue, details: UnrecognizedKeys(keys)})->ignore
    }
    keys
  }
  both->Array.forEach(key =>
    if !(aggregated->Array.includes(key)) {
      keyIssues->Map.get(key)->Option.forEach(issue => payload->Issue.fail(issue)->ignore)
    }
  )

  switch mergeValues(left.value, right.value) {
  | Ok(value) => payload.value = value
  | Error(_) if Issue.isAborted(payload) => ()
  | Error(path) =>
    let path = path->JSON.stringifyAny->Option.getOr("")
    JsError.throwWithMessage(`Unmergable intersection. Error path: ${path}`)
  }
  payload
}

let make = (left: schema, right: schema, checks) =>
  Schema.make(~checks, ~parts=Schemas([left, right]), (payload, context) => {
    let input = payload.value
    let leftResult = left.run(Issue.payload(input), context)
    let rightResult = right.run(Issue.payload(input), context)
    payload->handleResults(leftResult, rightResult)
  })
