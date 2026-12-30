// The hashes of the output, and the full results for `detail`.
open Types

let mix = (hash, word) => Math.Int.imul(Int.bitwiseXor(hash, word), 16777619)

let mixText = (hash, text) => {
  let unit = index => String.charCodeAt(text, index)->Option.getOr(0)
  let length = String.length(text)
  let hash = hash->mix(length)
  length == 0 ? hash : hash->mix(unit(0))->mix(unit(Int.shiftRight(length, 1)))->mix(unit(length - 1))
}

// A finite double as two words: the integer part modulo 2^31, and the first ten fraction bits.
let mixNumber = (hash, number) => {
  let low = number -. Math.floor(number /. 2147483648.0) *. 2147483648.0
  let whole = Math.floor(low)
  hash->mix(Float.toInt(whole))->mix(Float.toInt((low -. whole) *. 1024.0))
}

let rec mixValue = (hash, value) =>
  switch value {
  | Value.Undefined => hash->mix(1)
  | Null => hash->mix(2)
  | Boolean(flag) => hash->mix(flag ? 4 : 3)
  | Number(number) => hash->mix(5)->mixNumber(number)
  | String(text) => hash->mix(6)->mixText(text)
  | Function(_) => JsError.throwWithMessage("a function has no digest")
  | Array(items) => items->Array.reduce(hash->mix(7)->mix(Array.length(items)), mixValue)
  | Object(object) =>
    let keys = object->Dict.keysToArray
    keys->Array.reduce(hash->mix(8)->mix(Array.length(keys)), (hash, key) =>
      hash->mixText(key)->mixValue(object->Dict.getUnsafe(key))
    )
  }

let code = details =>
  switch details {
  | InvalidType(_) => "invalid_type"
  | InvalidValue(_) => "invalid_value"
  | TooBig(_) => "too_big"
  | TooSmall(_) => "too_small"
  | InvalidFormat(_) => "invalid_format"
  | NotMultipleOf(_) => "not_multiple_of"
  | UnrecognizedKeys(_) => "unrecognized_keys"
  | InvalidKey(_) => "invalid_key"
  | InvalidUnion(_) | NoMatchingDiscriminator(_) => "invalid_union"
  | Custom => "custom"
  }

let rec mixIssues = (hash, issues) =>
  issues->Array.reduce(hash->mix(Array.length(issues)), (hash, {details, path, message}: zodIssue) => {
    let hash = path->Array.reduce(hash->mixText(code(details))->mix(Array.length(path)), (hash, key) =>
      switch key {
      | Index(index) => hash->mix(Float.toInt(index))
      | Name(name) => hash->mixText(name)
      }
    )
    let hash = hash->mixText(message)
    switch details {
    | InvalidUnion(errors) => errors->Array.reduce(hash, mixIssues)
    | InvalidKey(issues) => hash->mixIssues(issues)
    | _ => hash
    }
  })

let keyValue = key =>
  switch key {
  | Index(number) => Value.Number(number)
  | Name(name) => String(name)
  }

let texts = texts => Value.Array(texts->Array.map(text => Value.String(text)))

// An issue with its fields in the order of libraries/zod/program.mjs.
let rec show = ({details, path, message}: zodIssue) => {
  let shown = dict{"code": Value.String(code(details))}
  let set = (key, value) => shown->Dict.set(key, value)
  let setText = (key, text) => text->Option.forEach(text => set(key, Value.String(text)))
  let setBound = (limitKey, {origin, limit, inclusive, exact, note}) => {
    set("origin", String(origin))
    set(limitKey, Number(limit))
    set("inclusive", Boolean(inclusive))
    if exact {
      set("exact", Boolean(true))
    }
    setText("note", note)
  }
  let setFormat = (format, key, value) => {
    set("format", String(format))
    if value->Option.isSome {
      set("origin", String("string"))
    }
    setText(key, value)
  }
  switch details {
  | InvalidType({expected, received, format}) =>
    set("expected", String(expected))
    setText("received", received)
    setText("format", format)
  | InvalidValue(values) => set("values", Array(values))
  | TooBig(bound) => setBound("maximum", bound)
  | TooSmall(bound) => setBound("minimum", bound)
  | InvalidFormat(Named({format, pattern})) => setFormat(format, "pattern", pattern)
  | InvalidFormat(Regex(pattern)) => setFormat("regex", "pattern", Some(pattern))
  | InvalidFormat(Includes(part)) => setFormat("includes", "includes", Some(part))
  | InvalidFormat(StartsWith(prefix)) => setFormat("starts_with", "prefix", Some(prefix))
  | InvalidFormat(EndsWith(suffix)) => setFormat("ends_with", "suffix", Some(suffix))
  | NotMultipleOf(divisor) =>
    set("origin", String("number"))
    set("divisor", Number(divisor))
  | UnrecognizedKeys(keys) => set("keys", texts(keys))
  | InvalidKey(issues) =>
    set("origin", String("record"))
    set("issues", Array(issues->Array.map(show)))
  | InvalidUnion(errors) => set("errors", Array(errors->Array.map(branch => Value.Array(branch->Array.map(show)))))
  | NoMatchingDiscriminator({discriminator, options}) =>
    set("discriminator", String(discriminator))
    set("options", Array(options))
    set("note", String("No matching discriminator"))
    set("errors", Array([]))
  | Custom => ()
  }
  set("path", Array(path->Array.map(keyValue)))
  set("message", String(message))
  Value.Object(shown)
}

// Zod's `flattenError`.
let flatten = (issues: array<zodIssue>) => {
  let formErrors = []
  let fieldErrors: dict<Value.t> = dict{}
  issues->Array.forEach(({path, message}) =>
    switch path->Array.get(0) {
    | None => formErrors->Array.push(message)
    | Some(key) =>
      let name = key->keyValue->Value.toText
      if !(fieldErrors->Value.hasOwn(name)) {
        fieldErrors->Dict.set(name, Array([]))
      }
      switch fieldErrors->Dict.getUnsafe(name) {
      | Array(messages) => messages->Array.push(String(message))
      | _ => ()
      }
    }
  )
  Value.Object(dict{"formErrors": texts(formErrors), "fieldErrors": Value.Object(fieldErrors)})
}

let success = value => Value.Object(dict{"success": Value.Boolean(true), "data": value})

let failure = issues => Value.Object(
  dict{"success": Value.Boolean(false), "issues": Value.Array(issues->Array.map(show)), "flat": flatten(issues)},
)
