// Issues, payloads, checks and schemas.

@unboxed type pathKey = Index(float) | Name(string)

type bound = {origin: string, limit: float, inclusive: bool, exact: bool, note: option<string>}

type format =
  // A format with a name in the messages; `url` has no pattern.
  | Named({format: string, label: string, pattern: option<string>})
  | Regex(string)
  | Includes(string)
  | StartsWith(string)
  | EndsWith(string)

type rec details =
  | InvalidType({expected: string, received: option<string>, format: option<string>})
  | InvalidValue(array<Value.t>)
  | TooBig(bound)
  | TooSmall(bound)
  | InvalidFormat(format)
  | NotMultipleOf(float)
  | UnrecognizedKeys(array<string>)
  | InvalidKey(array<zodIssue>)
  | InvalidUnion(array<array<zodIssue>>)
  | NoMatchingDiscriminator({discriminator: string, options: array<Value.t>})
  | Custom
// An issue as `safeParse` reports it.
and zodIssue = {details: details, path: array<pathKey>, message: string}

// What the user passed to a schema or a check.
type params = {error: option<string>, abort: bool}

// An issue on its way out of the parsers. `inst` raised it, and `schema` is the schema `inst`
// belongs to if that is a check. `resume` is Zod's `continue`: a missing one aborts too, but only
// `false` stops the length checks.
type issue = {
  details: details,
  input: Value.t,
  mutable path: option<array<pathKey>>,
  message: option<string>,
  inst: option<params>,
  mutable schema: option<params>,
  mutable resume: option<bool>,
}

type payload = {
  mutable value: Value.t,
  issues: array<issue>,
  mutable aborted: bool,
  // The value is a container that is still being parsed further up.
  mutable memo: bool,
}

type check = {
  run: payload => unit,
  // The length checks run even after an issue, on any value this accepts.
  applies: option<payload => bool>,
  // The length a container may have at most, for the length checks that say so.
  cap: option<float>,
}

// What a schema makes of an absent key.
type optin = Required | Optional | Defaulted

type rec schema = {
  params: params,
  checks: array<check>,
  parts: parts,
  mutable parse: (payload, context) => payload,
  mutable run: (payload, context) => payload,
  optin: LazyProp.t<optin>,
  // `optout === "optional"`: the output may lack the key.
  optionalOut: LazyProp.t<bool>,
  // Every value the schema accepts, when that is a finite list.
  values: LazyProp.t<option<Set.t<Value.t>>>,
  // The finite lists of values of an object's fields, for discriminators.
  propValues: LazyProp.t<option<Map.t<string, Set.t<Value.t>>>>,
}
and parts =
  | Leaf
  | Never
  | Shape(dict<schema>, option<schema>)
  | Schemas(array<schema>)
  | Lazy(lazyInner)
and lazyInner = {getter: unit => schema, mutable cached: option<schema>}

// What one `safeParse` call shares: Zod's `ctx` with the memoizer's state on it.
and context = {mutable buckets: option<WeakMap.t<schema, bucket>>, mutable backEdges: option<WeakSet.t<Value.t>>}
and bucket = WeakMap.t<Value.t, entry>
// `issues` is `None` until the container is finished.
and entry = {output: Value.t, mutable issues: option<array<issue>>}
