// Builds the described schema with the combinators, as libraries/zod/program.mjs does.

type check = {
  check: string,
  value?: Value.t,
  message?: string,
  abort?: bool,
  path?: array<Types.pathKey>,
  pattern?: string,
  flags?: string,
  name?: string,
}

type rec description = {
  @as("type") kind: string,
  message?: string,
  abort?: bool,
  checks?: array<check>,
  coerce?: bool,
  values?: array<Value.t>,
  element?: description,
  items?: array<description>,
  rest?: description,
  shape?: dict<description>,
  mode?: string,
  catchall?: description,
  key?: description,
  options?: array<description>,
  discriminator?: string,
  left?: description,
  right?: description,
  inner?: description,
  // A description for a record, any value for a default or a catch.
  value?: Value.t,
  name?: string,
  @as("in") from?: description,
  @as("out") to?: description,
}

external asDescription: Value.t => description = "%identity"

let required = (field, name) =>
  switch field {
  | Some(value) => value
  | None => JsError.throwWithMessage(`the description has no ${name}`)
  }

let buildCheck = (d: check) => {
  let params: Types.params = {error: d.message, abort: d.abort->Option.getOr(false)}
  let name = d.name->Option.getOr("")
  switch (d.check, d.value->Option.getOr(Undefined)) {
  | ("minLength", Number(limit)) => Check.minLength(limit, params)
  | ("maxLength", Number(limit)) => Check.maxLength(limit, params)
  | ("length", Number(limit)) => Check.length(limit, params)
  | ("regex", _) => Check.regex(Value.regExp(d.pattern->required("pattern"), ~flags=?d.flags), params)
  | ("startsWith", String(prefix)) => Check.startsWith(prefix, params)
  | ("endsWith", String(suffix)) => Check.endsWith(suffix, params)
  | ("includes", String(part)) => Check.includes(part, params)
  | ("trim", _) => Check.overwrite(text => String.trim(text))
  | ("toLowerCase", _) => Check.overwrite(text => String.toLowerCase(text))
  | ("gt", Number(limit)) => Check.greaterThan(limit, false, params)
  | ("gte", Number(limit)) => Check.greaterThan(limit, true, params)
  | ("lt", Number(limit)) => Check.lessThan(limit, false, params)
  | ("lte", Number(limit)) => Check.lessThan(limit, true, params)
  | ("multipleOf", Number(divisor)) => Check.multipleOf(divisor, params)
  | ("refine", _) => Check.refine(value => Functions.refinement(name, value), d.path->Option.getOr([]), params)
  | ("superRefine", _) => Check.superRefine((value, addIssue) => Functions.superRefinement(name, value, addIssue))
  | (check, _) => Functions.unknown("check", check)
  }
}

let textOf = value =>
  switch value {
  | Value.String(text) => Some(text)
  | _ => None
  }

let rec build = (d: description, definitions) => {
  let checks = d.checks->Option.mapOr([], checks => checks->Array.map(buildCheck))
  let params: Types.params = {error: d.message, abort: d.abort->Option.getOr(false)}
  let part = (field, name) => field->required(name)->build(definitions)
  let list = (field, name) => field->required(name)->Array.map(d => build(d, definitions))
  let coerce = d.coerce->Option.getOr(false)
  switch d.kind {
  | "string" => Primitives.string(~coerce, params, checks)
  | "number" => Primitives.number(~coerce, params, checks)
  | "boolean" => Primitives.boolean(~coerce, params, checks)
  | "int" => Primitives.int(params, checks)
  | "email" => Primitives.email(params, checks)
  | "url" => Primitives.url(params, checks)
  | "uuid" => Primitives.uuid(params, checks)
  | "null" => Primitives.null(params, checks)
  | "undefined" => Primitives.undefined(params, checks)
  | "any" | "unknown" => Primitives.any(checks)
  | "never" => Primitives.never(params, checks)
  | "literal" => Primitives.literal(d.values->required("values"), params, checks)
  | "enum" => Primitives.enum(d.values->required("values")->Array.filterMap(textOf), params, checks)
  | "array" => Containers.array(part(d.element, "element"), params, checks)
  | "tuple" =>
    Containers.tuple(list(d.items, "items"), d.rest->Option.map(rest => build(rest, definitions)), params, checks)
  | "object" =>
    let catchall = switch (d.catchall, d.mode) {
    | (Some(catchall), _) => Some(build(catchall, definitions))
    | (None, Some("strict")) => Some(Primitives.never(Schema.none, []))
    | (None, Some("loose")) => Some(Primitives.any([]))
    | (None, _) => None
    }
    let shape = d.shape->required("shape")->Dict.mapValues(field => build(field, definitions))
    ObjectSchema.make(shape, catchall, params, checks)
  | "record" =>
    RecordSchema.make(part(d.key, "key"), part(d.value->Option.map(asDescription), "value"), params, checks)
  | "union" => UnionSchema.union(list(d.options, "options"), params, checks)
  | "discriminatedUnion" =>
    UnionSchema.discriminated(d.discriminator->required("discriminator"), list(d.options, "options"), params, checks)
  | "intersection" => IntersectionSchema.make(part(d.left, "left"), part(d.right, "right"), checks)
  | "optional" => Wrappers.optional(part(d.inner, "inner"), checks)
  | "nullable" => Wrappers.nullable(part(d.inner, "inner"), checks)
  | "default" => Wrappers.default(part(d.inner, "inner"), d.value->Option.getOr(Undefined), checks)
  | "catch" =>
    let caught = d.value->Option.getOr(Undefined)
    Wrappers.catch_(part(d.inner, "inner"), _ => caught, checks)
  | "transform" =>
    let name = d.name->required("name")
    Wrappers.transform((value, payload) => Functions.transform(name, value, payload), checks)
  | "pipe" => Wrappers.pipe(part(d.from, "in"), part(d.to, "out"), checks)
  | "ref" =>
    let name = d.name->required("name")
    Wrappers.lazy_(() => definitions->Map.get(name)->required(name), checks)
  | kind => Functions.unknown("schema type", kind)
  }
}

let buildAll = (schema, defs) => {
  let definitions = Map.make()
  defs->Dict.forEachWithKey((d, name) => definitions->Map.set(name, build(d, definitions)))
  build(schema, definitions)
}
