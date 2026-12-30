// Arrays and tuples.
open Types

let storeItem = (payload, output, index, result: payload) => {
  if Array.length(result.issues) > 0 {
    payload->Issue.adopt(Index(Int.toFloat(index)), result.issues)
  }
  output->Array.setUnsafe(index, result.value)
}

// Zod's `sizeCaps`: the leading length checks. A later check may rewrite the value.
let sizeCaps = checks => {
  let end = checks->Array.findIndex(({applies}) => applies->Option.isNone)
  checks
  ->Array.slice(~start=0, ~end=end < 0 ? Array.length(checks) : end)
  ->Array.filterMap(check => check.cap->Option.map(cap => (cap, check)))
}

// Zod's `capSize`: an oversized array fails its size check before any element is parsed.
let capSize = schema => {
  let caps = sizeCaps(schema.checks)
  if Array.length(caps) > 0 {
    let smallest = caps->Array.reduce(Float.Constants.positiveInfinity, (least, (cap, _)) => Math.min(least, cap))
    let parse = schema.parse
    let capped = (payload, context) => {
      let length = switch payload.value {
      | Array(items) => Array.length(items)->Int.toFloat
      | _ => -1.0
      }
      switch length > smallest ? sizeCaps(schema.checks)->Array.find(((cap, _)) => length > cap) : None {
      | Some((_, check)) =>
        let start = Array.length(payload.issues)
        check.run(payload)
        payload.issues->Array.get(start)->Option.forEach(issue => issue.resume = Some(false))
        payload->Issue.attachSchema(start, schema.params)
        payload
      | None => parse(payload, context)
      }
    }
    if schema.run === parse {
      schema.run = capped
    }
    schema.parse = capped
  }
  schema
}

let array = (element: schema, params, checks) =>
  Schema.make(~params, ~checks, ~parts=Schemas([element]), (payload, context) =>
    switch payload.value {
    | Array(items) as input =>
      let output = Value.arrayOfLength(Array.length(items))
      payload.value = Memo.alloc(input, Array(output))
      for index in 0 to Array.length(items) - 1 {
        let result = element.run(Issue.payload(items->Array.getUnsafe(index)), context)
        payload->storeItem(output, index, result)
      }
      payload
    | _ => payload->Issue.invalidType("array", params)
    }
  )
  ->capSize
  ->Memo.attach

// The first index from which every item may be absent.
let optionalStart = (items, omittable) => {
  let rec from = index => index >= 0 && omittable(items->Array.getUnsafe(index)) ? from(index - 1) : index + 1
  from(Array.length(items) - 1)
}

// Zod's `handleTupleResults`: an absent optional tail is cut off instead of filled.
let finishTuple = (payload, output, results, items, length, optoutStart) => {
  let rec store = index =>
    if index < Array.length(items) {
      let result: payload = results->Array.getUnsafe(index)
      let item: schema = items->Array.getUnsafe(index)
      let absentTail = index >= length && index >= optoutStart
      if absentTail && (LazyProp.get(item.optin) == Optional || Array.length(result.issues) > 0) {
        output->Value.setLength(index)
      } else {
        payload->storeItem(output, index, result)
        store(index + 1)
      }
    }
  store(0)
  let rec trim = index =>
    if index >= length {
      let item = items->Array.getUnsafe(index)
      if LazyProp.get(item.optionalOut) && output->Array.getUnsafe(index) === Value.Undefined {
        output->Value.setLength(index)
        trim(index - 1)
      }
    }
  trim(Array.length(output) - 1)
  payload
}

let tuple = (items: array<schema>, rest: option<schema>, params, checks) => {
  let count = Array.length(items)
  let parts = Schemas([...items, ...rest->Option.mapOr([], rest => [rest])])
  Schema.make(~params, ~checks, ~parts, (payload, context) =>
    switch payload.value {
    | Array(values) as input =>
      let output = []
      payload.value = Memo.alloc(input, Array(output))
      let length = Array.length(values)
      let optinStart = optionalStart(items, item => LazyProp.get(item.optin) != Required)
      let optoutStart = optionalStart(items, item => LazyProp.get(item.optionalOut))
      let bound = limit => {origin: "array", limit: Int.toFloat(limit), inclusive: true, exact: false, note: None}
      if rest->Option.isNone && length < optinStart {
        payload->Issue.fail(Issue.make(TooSmall(bound(optinStart)), input, ~inst=params))
      } else {
        if rest->Option.isNone && length > count {
          payload->Issue.fail(Issue.make(TooBig(bound(count)), input, ~inst=params))->ignore
        }
        let results =
          items->Array.mapWithIndex((item, index) => item.run(Issue.payload(values->Array.getUnsafe(index)), context))
        rest->Option.forEach(rest =>
          values
          ->Array.slice(~start=count)
          ->Array.forEachWithIndex((value, offset) =>
            payload->storeItem(output, count + offset, rest.run(Issue.payload(value), context))
          )
        )
        payload->finishTuple(output, results, items, length, optoutStart)
      }
    | _ => payload->Issue.invalidType("tuple", params)
    }
  )->Memo.attach
}
