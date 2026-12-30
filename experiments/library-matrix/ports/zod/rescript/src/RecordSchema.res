// Zod's record parser.
open Types

let numeric = Value.regExp("^-?\\d+(?:\\.\\d+)?$")

let make = (keySchema: schema, valueSchema: schema, params, checks) => {
  let invalidKey = (payload, result: payload, key, input) => {
    let issues = result.issues->Array.map(Issue.finalize)
    payload->Issue.fail(Issue.make(InvalidKey(issues), input, ~inst=params, ~path=[key]))->ignore
  }

  // Parses the value of `name` and stores it under the key the key schema gave.
  let store = (payload, output, input, context, outputKey, name, path) => {
    let outputKey = Value.toText(outputKey)
    if outputKey != "__proto__" {
      let result = valueSchema.run(Issue.payload(input->Dict.getUnsafe(name)), context)
      if Array.length(result.issues) > 0 {
        payload->Issue.adopt(path, result.issues)
      }
      output->Dict.set(outputKey, result.value)
    }
  }

  // The key schema lists its keys, so each must be there and no other may.
  let listedKeys = (payload, output, input, context, values) => {
    let known = Set.make()
    let parseKey = (key, name, path) => {
      known->Set.add(name)
      if name != "__proto__" {
        let result = keySchema.run(Issue.payload(key), context)
        if Array.length(result.issues) > 0 {
          payload->invalidKey(result, path, key)
        } else {
          payload->store(output, input, context, result.value, name, path)
        }
      }
    }
    values->Set.forEach(key =>
      switch key {
      | Value.String(name) => parseKey(key, name, Name(name))
      | Number(number) => parseKey(key, Float.toString(number), Index(number))
      | _ => ()
      }
    )
    let unrecognized = input->Dict.keysToArray->Array.filter(key => !(known->Set.has(key)))
    Array.length(unrecognized) > 0
      ? payload->Issue.fail(Issue.make(UnrecognizedKeys(unrecognized), Object(input), ~inst=params, ~resume=true))
      : payload
  }

  let openKeys = (payload, output, input, context) => {
    input
    ->Value.ownKeys
    ->Array.forEach(key =>
      if key != "__proto__" && input->Value.isEnumerable(key) {
        let first = keySchema.run(Issue.payload(String(key)), context)
        let result = if numeric->RegExp.test(key) && Array.length(first.issues) > 0 {
          let retry = keySchema.run(Issue.payload(Number(Value.toNumber(String(key)))), context)
          Array.length(retry.issues) == 0 ? retry : first
        } else {
          first
        }
        if Array.length(result.issues) > 0 {
          payload->invalidKey(result, Name(key), String(key))
        } else {
          payload->store(output, input, context, result.value, key, Name(key))
        }
      }
    )
    payload
  }

  Schema.make(~params, ~checks, ~parts=Schemas([keySchema, valueSchema]), (payload, context) =>
    switch payload.value {
    | Object(input) as value if Value.isPlainObject(input) =>
      let values = LazyProp.get(keySchema.values)
      let output = dict{}
      payload.value = Memo.alloc(value, Object(output))
      switch values {
      | Some(values) => payload->listedKeys(output, input, context, values)
      | None => payload->openKeys(output, input, context)
      }
    | _ => payload->Issue.invalidType("record", params)
    }
  )->Memo.attach
}
