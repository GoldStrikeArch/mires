// Schemas without parts.
open Types

// An object without a primitive value makes `convert` throw, and stays as it is.
let coerceWith = (payload, convert) =>
  try payload.value = convert(payload.value) catch {
  | _ => ()
  }

let string = (~coerce=false, params, checks) =>
  Schema.make(~params, ~checks, (payload, _) => {
    if coerce {
      payload->coerceWith(value => String(Value.toText(value)))
    }
    switch payload.value {
    | String(_) => payload
    | _ => payload->Issue.invalidType("string", params)
    }
  })

let number = (~coerce=false, params, checks) =>
  Schema.make(~params, ~checks, (payload, _) => {
    if coerce {
      payload->coerceWith(value => Number(Value.toNumber(value)))
    }
    switch payload.value {
    | Number(number) if Float.isFinite(number) => payload
    | input =>
      let received = switch input {
      | Number(number) => Some(Float.toString(number))
      | _ => None
      }
      payload->Issue.fail(Issue.make(InvalidType({expected: "number", received, format: None}), input, ~inst=params))
    }
  })

let boolean = (~coerce=false, params, checks) =>
  Schema.make(~params, ~checks, (payload, _) => {
    if coerce {
      payload->coerceWith(value => Boolean(Value.toBoolean(value)))
    }
    switch payload.value {
    | Boolean(_) => payload
    | _ => payload->Issue.invalidType("boolean", params)
    }
  })

// A format is a schema and a check at once: its own check runs before the others.
let int = (params, checks) => number(params, [Check.safeInteger(params), ...checks])

let email = (params, checks) => {
  let pattern = Value.regExp(
    "^(?:[A-Za-z0-9_'+\\-]+\\.)*[A-Za-z0-9_'+\\-]*[A-Za-z0-9_+-]@(?:[A-Za-z0-9][A-Za-z0-9\\-]*\\.)+[A-Za-z]{2,}$",
  )
  string(params, [Check.format("email", "email address", pattern, params), ...checks])
}

let uuid = (params, checks) => {
  let pattern = Value.regExp(
    "^([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-8][0-9a-fA-F]{3}-[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}|00000000-0000-0000-0000-000000000000|ffffffff-ffff-ffff-ffff-ffffffffffff)$",
  )
  string(params, [Check.format("uuid", "UUID", pattern, params), ...checks])
}

let url = (params, checks) => string(params, [Check.url(params), ...checks])

let only = value => LazyProp.known(Some(Set.fromArray([value])))

let null = (params, checks) =>
  Schema.make(~params, ~checks, ~values=only(Value.Null), (payload, _) =>
    payload.value === Value.Null ? payload : payload->Issue.invalidType("null", params)
  )

let undefined = (params, checks) =>
  Schema.make(~params, ~checks, ~values=only(Value.Undefined), (payload, _) =>
    payload.value === Value.Undefined ? payload : payload->Issue.invalidType("undefined", params)
  )

// Both `any` and `unknown`.
let any = checks => Schema.make(~checks, (payload, _) => payload)

let never = (params, checks) =>
  Schema.make(~params, ~checks, ~parts=Never, (payload, _) => payload->Issue.invalidType("never", params))

let literal = (values, params, checks) => {
  let set = Set.fromArray(values)
  Schema.make(~params, ~checks, ~values=LazyProp.known(Some(set)), (payload, _) =>
    set->Set.has(payload.value)
      ? payload
      : payload->Issue.fail(Issue.make(InvalidValue(values), payload.value, ~inst=params))
  )
}

// `z.enum` makes an object from the list, whose order puts integer names first.
let enum = (names, params, checks) => {
  let entries = names->Array.map(name => (name, Value.String(name)))->Dict.fromArray
  literal(entries->Dict.valuesToArray, params, checks)
}
