// The attributes that a node or mark type declares, and the values that nodes and marks have.

type values = dict<JSON.t>

type attribute = {default: option<JSON.t>, types: option<array<string>>}
type t = dict<attribute>

let fromSpecs = (specs: option<dict<Spec.attribute>>): t =>
  specs
  ->Option.getOr(dict{})
  ->Dict.mapValues(({?default, ?validate}) => {
    default,
    types: validate->Option.map(String.split(_, "|")),
  })

let hasRequired = (attributes: t) =>
  attributes->Dict.valuesToArray->Array.some(({default}) => default->Option.isNone)

/** The values that all nodes without attributes of their own share. None if one is required. */
let defaults = (attributes: t): option<values> =>
  attributes
  ->Dict.toArray
  ->Array.map(((name, {default})) => default->Option.map(value => (name, value)))
  ->Option.all
  ->Option.map(Dict.fromArray)

let typeName = (value: JSON.t) =>
  switch value {
  | Null => "null"
  | Boolean(_) => "boolean"
  | Number(_) => "number"
  | String(_) => "string"
  | Object(_) | Array(_) => "object"
  }

let validate = ({types}, name, value, ~owner) => {
  let found = typeName(value)
  switch types {
  | Some(types) if !(types->Array.includes(found)) =>
    let expected = types->Array.join(",")
    throw(
      Errors.ValidationError(
        `Expected value of type ${expected} for attribute ${name} on type ${owner}, got ${found}`,
      ),
    )
  | _ => ()
  }
}

/** Without any values, every attribute is null, which only a validation can reject. */
let compute = (attributes: t, values: option<values>, ~owner): values => {
  let value = (name, attribute) => {
    let given = switch values {
    | Some(values) => values->Dict.get(name)
    | None => Some(JSON.Null)
    }
    switch (given, attribute.default) {
    | (Some(given), _) =>
      attribute->validate(name, given, ~owner)
      given
    | (None, Some(default)) => default
    | (None, None) => Errors.range(`No value supplied for attribute ${name}`)
    }
  }
  attributes
  ->Dict.toArray
  ->Array.map(((name, attribute)) => (name, value(name, attribute)))
  ->Dict.fromArray
}

/** Throws when `values` has other attributes, or values of the wrong type. */
let check = (attributes: t, values: values, ~owner, ~kind) => {
  values
  ->Dict.keysToArray
  ->Array.forEach(name =>
    if attributes->Dict.get(name)->Option.isNone {
      Errors.range(`Unsupported attribute ${name} for ${kind} of type ${owner}`)
    }
  )
  attributes
  ->Dict.toArray
  ->Array.forEach(((name, attribute)) =>
    attribute->validate(name, values->Dict.get(name)->Option.getOr(Null), ~owner)
  )
}

let isEmpty = (values: values) => values->Dict.isEmpty

let rec equalJson = (a: JSON.t, b: JSON.t) =>
  a === b ||
    switch (a, b) {
    | (Array(a), Array(b)) => a->Array.equal(b, equalJson)
    | (Object(a), Object(b)) => equal(a, b)
    | _ => false
    }

and equal = (a: values, b: values) =>
  a === b || {
      let names = a->Dict.keysToArray
      names->Array.length == b->Dict.size &&
        names->Array.every(name =>
          switch (a->Dict.get(name), b->Dict.get(name)) {
          | (Some(a), Some(b)) => equalJson(a, b)
          | _ => false
          }
        )
    }
