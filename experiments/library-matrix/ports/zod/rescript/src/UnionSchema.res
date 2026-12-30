// Unions, plain and discriminated.
open Types

// No option matched. One that only failed checks which do not abort still gives the result.
let handleResults = (payload, results: array<payload>, params) =>
  switch results->Array.filter(result => !Issue.isAborted(result)) {
  | [only] => only
  | _ =>
    let errors = results->Array.map(result => result.issues->Array.map(Issue.finalize))
    payload->Issue.fail(Issue.make(InvalidUnion(errors), payload.value, ~inst=params))
  }

let optin = (options: array<schema>) =>
  if options->Array.some(option => LazyProp.get(option.optin) == Defaulted) {
    Defaulted
  } else if options->Array.some(option => LazyProp.get(option.optin) != Required) {
    Optional
  } else {
    Required
  }

let values = (options: array<schema>) => {
  let sets = options->Array.filterMap(option => LazyProp.get(option.values))
  if Array.length(sets) == Array.length(options) {
    Some(sets->Array.flatMap(set => set->Set.values->Iterator.toArray)->Set.fromArray)
  } else {
    None
  }
}

let make = (~propValues=?, options: array<schema>, params, checks, parse) =>
  Schema.make(
    ~params,
    ~checks,
    ~parts=Schemas(options),
    ~optin=LazyProp.make(Required, () => optin(options)),
    ~optionalOut=LazyProp.make(false, () => options->Array.some(option => LazyProp.get(option.optionalOut))),
    ~values=LazyProp.make(None, () => values(options)),
    ~propValues?,
    parse,
  )

let union = (options, params, checks) =>
  make(options, params, checks, (payload, context) =>
    switch options {
    | [only] => only.run(payload, context)
    | _ =>
      let results = []
      let rec attempt = index =>
        if index == Array.length(options) {
          payload->handleResults(results, params)
        } else {
          let option = options->Array.getUnsafe(index)
          let result = option.run(Issue.payload(payload.value), context)
          if Array.length(result.issues) == 0 {
            result
          } else {
            results->Array.push(result)
            attempt(index + 1)
          }
        }
      attempt(0)
    }
  )

let invalidOption = index =>
  JsError.throwWithMessage(`Invalid discriminated union option at index "${Int.toString(index)}"`)

// Zod's `discriminatorMap`. `None` marks a value that more than one option claims.
let optionsByValue = (discriminator, options: array<schema>) => {
  let map: Map.t<Value.t, option<schema>> = Map.make()
  options->Array.forEachWithIndex((option, index) =>
    switch LazyProp.get(option.propValues)->Option.flatMap(props => props->Map.get(discriminator)) {
    | Some(values) if Set.size(values) > 0 =>
      values->Set.forEach(value =>
        if !(map->Map.has(value)) {
          map->Map.set(value, Some(option))
        } else if value === Undefined {
          map->Map.set(value, None)
        } else {
          JsError.throwWithMessage(`Duplicate discriminator value "${Value.toText(value)}"`)
        }
      )
    | _ => invalidOption(index)
    }
  )
  map
}

let propValues = (discriminator, options: array<schema>) => {
  let props = Map.make()
  let omittable = ref(0)
  options->Array.forEachWithIndex((option, index) =>
    switch LazyProp.get(option.propValues) {
    | Some(values) if Map.size(values) > 0 =>
      if values->Map.get(discriminator)->Option.mapOr(false, values => values->Set.has(Value.Undefined)) {
        omittable := omittable.contents + 1
      }
      values->Map.forEachWithKey((values, key) => {
        let known = switch props->Map.get(key) {
        | Some(known) => known
        | None =>
          let known = Set.make()
          props->Map.set(key, known)
          known
        }
        values->Set.forEach(value => known->Set.add(value))
      })
    | _ => invalidOption(index)
    }
  )
  if omittable.contents > 1 {
    props->Map.get(discriminator)->Option.forEach(values => values->Set.delete(Value.Undefined)->ignore)
  }
  Some(props)
}

let discriminated = (discriminator, options: array<schema>, params, checks) => {
  options->Array.forEachWithIndex((option, index) =>
    switch option.parts {
    | Shape(shape, _) if shape->Dict.get(discriminator)->Option.isNone => invalidOption(index)
    | _ => ()
    }
  )
  let byValue = Lazy.make(() => optionsByValue(discriminator, options))
  let propValues = LazyProp.make(None, () => propValues(discriminator, options))
  make(~propValues, options, params, checks, (payload, context) =>
    switch payload.value {
    | Object(input) =>
      let map = Lazy.get(byValue)
      switch map->Map.get(input->Dict.getUnsafe(discriminator)) {
      | Some(Some(option)) => option.run(payload, context)
      | _ =>
        let options =
          map->Map.entries->Iterator.toArray->Array.filter(((_, option)) => option->Option.isSome)->Array.map(((value, _)) => value)
        let details = NoMatchingDiscriminator({discriminator, options})
        payload->Issue.fail(Issue.make(details, payload.value, ~inst=params, ~path=[Name(discriminator)]))
      }
    | _ => payload->Issue.invalidType("object", params)
    }
  )
}
