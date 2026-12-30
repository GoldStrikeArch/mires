// Zod's interpreted object parser.
open Types

let handleProperty = (payload, output, key, input, optin, optionalOut, result: payload) => {
  let present = input->Dict.has(key)
  let failed = Array.length(result.issues) > 0
  let absentOptional = !present && optionalOut
  let ignored = absentOptional && (optin == Optional || (failed && optin != Required))
  if !ignored {
    if failed {
      payload->Issue.adopt(Name(key), result.issues)
    }
    if !present && optin == Required {
      if !failed {
        let details = InvalidType({expected: "nonoptional", received: None, format: None})
        payload->Issue.fail(Issue.make(details, Undefined, ~path=[Name(key)]))->ignore
      }
    } else if result.value !== Undefined || present || (optin == Defaulted && !optionalOut) {
      output->Dict.set(key, result.value)
    }
  }
}

let handleCatchall = (payload, output, input, context, keySet, catchall: schema, params) => {
  let unrecognized = []
  let optin = LazyProp.get(catchall.optin)
  let optionalOut = LazyProp.get(catchall.optionalOut)
  let strict = switch catchall.parts {
  | Never => true
  | _ => false
  }
  input
  ->Dict.keysToArray
  ->Array.forEach(key =>
    if !(keySet->Set.has(key)) {
      if strict {
        unrecognized->Array.push(key)
      } else if key != "__proto__" {
        let result = catchall.run(Issue.payload(input->Dict.getUnsafe(key)), context)
        payload->handleProperty(output, key, input, optin, optionalOut, result)
      }
    }
  )
  Array.length(unrecognized) > 0
    ? payload->Issue.fail(Issue.make(UnrecognizedKeys(unrecognized), Object(input), ~inst=params, ~resume=true))
    : payload
}

let propValues = (shape: dict<schema>) => {
  let props = Map.make()
  shape->Dict.forEachWithKey((field, key) =>
    LazyProp.get(field.values)->Option.forEach(values => {
      let known = Set.make()
      values->Set.forEach(value => known->Set.add(value))
      if LazyProp.get(field.optin) != Required {
        known->Set.add(Value.Undefined)
      }
      props->Map.set(key, known)
    })
  )
  Some(props)
}

let make = (shape: dict<schema>, catchall, params, checks) => {
  let normalized = Lazy.make(() => {
    let keys = shape->Dict.keysToArray
    (keys, Set.fromArray(keys))
  })
  Schema.make(
    ~params,
    ~checks,
    ~parts=Shape(shape, catchall),
    ~propValues=LazyProp.make(None, () => propValues(shape)),
    (payload, context) =>
      switch payload.value {
      | Object(input) as value =>
        let (keys, keySet) = Lazy.get(normalized)
        let output = dict{}
        payload.value = Memo.alloc(value, Object(output))
        keys->Array.forEach(key =>
          if key != "__proto__" {
            let field = shape->Dict.getUnsafe(key)
            let optin = LazyProp.get(field.optin)
            let optionalOut = LazyProp.get(field.optionalOut)
            let result = field.run(Issue.payload(input->Dict.getUnsafe(key)), context)
            payload->handleProperty(output, key, input, optin, optionalOut, result)
          }
        )
        switch catchall {
        | Some(catchall) => payload->handleCatchall(output, input, context, keySet, catchall, params)
        | None => payload
        }
      | _ => payload->Issue.invalidType("object", params)
      },
  )->Memo.attach
}
