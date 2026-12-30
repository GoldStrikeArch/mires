// Zod's checks: refinements that run on a value after its schema accepted the type.
open Types

let maxSafeInteger = 9007199254740991.0

let push = (payload, params, details, ~resume=!params.abort, ~path=?) =>
  payload->Issue.fail(Issue.make(details, payload.value, ~inst=params, ~path?, ~resume))->ignore

let make = run => {run, applies: None, cap: None}

// A check is only attached to schemas whose values it accepts, so other values never arrive.
let onNumber = check =>
  make(payload =>
    switch payload.value {
    | Number(number) => check(payload, number)
    | _ => ()
    }
  )

let onString = check =>
  make(payload =>
    switch payload.value {
    | String(text) => check(payload, text)
    | _ => ()
    }
  )

let lessThan = (limit, inclusive, params) =>
  onNumber((payload, number) =>
    if !(inclusive ? number <= limit : number < limit) {
      payload->push(params, TooBig({origin: "number", limit, inclusive, exact: false, note: None}))
    }
  )

let greaterThan = (limit, inclusive, params) =>
  onNumber((payload, number) =>
    if !(inclusive ? number >= limit : number > limit) {
      payload->push(params, TooSmall({origin: "number", limit, inclusive, exact: false, note: None}))
    }
  )

let floatSafeRemainder = (value, step) => {
  let ratio = value /. step
  let rounded = Math.round(ratio)
  let tolerance = 4.0 *. Float.Constants.epsilon *. Math.max(Math.abs(ratio), 1.0)
  Math.abs(ratio -. rounded) < tolerance ? 0.0 : ratio -. rounded
}

let multipleOf = (divisor, params) =>
  onNumber((payload, number) =>
    if floatSafeRemainder(number, divisor) != 0.0 {
      payload->push(params, NotMultipleOf(divisor))
    }
  )

let safeInteger = params =>
  onNumber((payload, number) => {
    let bound = limit => {
      origin: "int",
      limit,
      inclusive: true,
      exact: false,
      note: Some("Integers must be within the safe integer range."),
    }
    if !Float.isFinite(number) || Math.floor(number) != number {
      payload->push(params, InvalidType({expected: "int", received: None, format: Some("safeint")}), ~resume=false)
    } else if Math.abs(number) > maxSafeInteger {
      payload->push(params, number > 0.0 ? TooBig(bound(maxSafeInteger)) : TooSmall(bound(-.maxSafeInteger)))
    }
  })

// Zod's `codePointLength`: UTF-16 units, with each surrogate pair counted once.
let highSurrogate = Value.regExp("[\\uD800-\\uDBFF]")
let codePointLength = text => {
  let units = String.length(text)
  if highSurrogate->RegExp.test(text) {
    let unitAt = index => String.charCodeAt(text, index)->Option.getOr(0)->Int.bitwiseAnd(0xfc00)
    let count = ref(units)
    let index = ref(0)
    while index.contents < units - 1 {
      if unitAt(index.contents) == 0xd800 && unitAt(index.contents + 1) == 0xdc00 {
        count := count.contents - 1
        index := index.contents + 1
      }
      index := index.contents + 1
    }
    count.contents
  } else {
    units
  }
}

// A check on `length`, which any value can have. It can be NaN as a number, and the checks test for that, because
// ReScript compiles `!(a <= b)` to `a > b`. `counted` tells for which numbers of UTF-16 units the code points have to be counted.
let onLength = (~cap, ~counted, check) => {
  run: payload =>
    switch payload.value {
    | String(text) =>
      let units = String.length(text)->Int.toFloat
      check(payload, "string", counted(units) ? codePointLength(text)->Int.toFloat : units)
    | Array(items) => check(payload, "array", Array.length(items)->Int.toFloat)
    | value =>
      Value.lengthOf(value)->Option.forEach(length => check(payload, "unknown", Value.toNumber(length)))
    },
  applies: Some(payload => Value.lengthOf(payload.value)->Option.isSome),
  cap,
}

let maxLength = (limit, params) =>
  onLength(~cap=Some(limit), ~counted=units => units > limit, (payload, origin, length) =>
    if length > limit || Float.isNaN(length) {
      payload->push(params, TooBig({origin, limit, inclusive: true, exact: false, note: None}))
    }
  )

let minLength = (limit, params) =>
  onLength(~cap=None, ~counted=units => units >= limit && units < limit *. 2.0, (payload, origin, length) =>
    if length < limit || Float.isNaN(length) {
      payload->push(params, TooSmall({origin, limit, inclusive: true, exact: false, note: None}))
    }
  )

let length = (limit, params) =>
  onLength(~cap=Some(limit), ~counted=units => units >= limit && units <= limit *. 2.0, (payload, origin, length) => {
    let isNumber = switch Value.lengthOf(payload.value) {
    | Some(Number(_)) => true
    | _ => false
    }
    if length != limit || !isNumber {
      let bound = {origin, limit, inclusive: true, exact: true, note: None}
      payload->push(params, length > limit ? TooBig(bound) : TooSmall(bound))
    }
  })

let lineBreaks = Value.regExp("[\\t\\n\\r]", ~flags="g")

let matches = (pattern, text) => {
  pattern->RegExp.setLastIndex(0)
  pattern->RegExp.test(text)
}

let format = (format, label, pattern, params) =>
  onString((payload, text) =>
    if !matches(pattern, text) {
      payload->push(params, InvalidFormat(Named({format, label, pattern: Some(Value.patternText(pattern))})))
    }
  )

let url = params =>
  onString((payload, text) => {
    let trimmed = String.trim(text)
    if Value.canParseUrl(trimmed) {
      payload.value = String(trimmed->String.replaceRegExp(lineBreaks, ""))
    } else {
      payload->push(params, InvalidFormat(Named({format: "url", label: "URL", pattern: None})))
    }
  })

let regex = (pattern, params) =>
  onString((payload, text) =>
    if !matches(pattern, text) {
      payload->push(params, InvalidFormat(Regex(Value.patternText(pattern))))
    }
  )

let includes = (part, params) =>
  onString((payload, text) =>
    if !String.includes(text, part) {
      payload->push(params, InvalidFormat(Includes(part)))
    }
  )

let startsWith = (prefix, params) =>
  onString((payload, text) =>
    if !String.startsWith(text, prefix) {
      payload->push(params, InvalidFormat(StartsWith(prefix)))
    }
  )

let endsWith = (suffix, params) =>
  onString((payload, text) =>
    if !String.endsWith(text, suffix) {
      payload->push(params, InvalidFormat(EndsWith(suffix)))
    }
  )

let overwrite = change => onString((payload, text) => payload.value = String(change(text)))

let refine = (holds, path, params) =>
  make(payload =>
    if !holds(payload.value) {
      payload->push(params, Custom, ~path=path->Array.copy)
    }
  )

// `refinement` gets the value and Zod's `addIssue`.
let superRefine = refinement =>
  make(payload =>
    refinement(payload.value, (path, message) =>
      payload->Issue.fail(Issue.make(Custom, payload.value, ~path, ~message, ~resume=true))->ignore
    )
  )
