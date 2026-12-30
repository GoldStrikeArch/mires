// Zod's English locale.
open Types

// Zod's `stringifyPrimitive`.
let quoted = value =>
  switch value {
  | Value.String(text) => `"${text}"`
  | other => Value.toText(other)
  }

let joined = (values, separator) => values->Array.map(quoted)->Array.join(separator)

// Zod's `parsedType`, with the locale's names for the numbers that are not finite.
let received = input =>
  switch input {
  | Value.Undefined => "undefined"
  | Null => "null"
  | Boolean(_) => "boolean"
  | Number(number) => Float.isFinite(number) ? "number" : Float.toString(number)
  | String(_) => "string"
  | Array(_) => "array"
  | Function(_) => "function"
  | Object(object) =>
    let isPlain = Value.prototypeOf(object) === Value.prototypeOf(dict{})
    let constructor = object->Value.constructor
    !isPlain && Type.typeof(constructor) == #function ? constructor->Value.className : "object"
  }

let size = ({origin, limit, inclusive, exact}, sign) => {
  let amount = `${exact ? "exactly " : inclusive ? sign ++ "=" : sign}${Float.toString(limit)}`
  switch origin {
  | "string" => `string to have ${amount} characters`
  | "array" => `array to have ${amount} items`
  | _ => `${origin} to be ${amount}`
  }
}

let english = ({details, input}: issue) =>
  switch details {
  | InvalidType({expected}) => `Invalid input: expected ${expected}, received ${received(input)}`
  | InvalidValue([only]) => `Invalid input: expected ${quoted(only)}`
  | InvalidValue(values) => `Invalid option: expected one of ${joined(values, "|")}`
  | TooBig(bound) => `Too big: expected ${size(bound, "<")}`
  | TooSmall(bound) => `Too small: expected ${size(bound, ">")}`
  | InvalidFormat(Named({label})) => `Invalid ${label}`
  | InvalidFormat(Regex(pattern)) => `Invalid string: must match pattern ${pattern}`
  | InvalidFormat(Includes(part)) => `Invalid string: must include "${part}"`
  | InvalidFormat(StartsWith(prefix)) => `Invalid string: must start with "${prefix}"`
  | InvalidFormat(EndsWith(suffix)) => `Invalid string: must end with "${suffix}"`
  | NotMultipleOf(divisor) => `Invalid number: must be a multiple of ${Float.toString(divisor)}`
  | UnrecognizedKeys(keys) =>
    let names = keys->Array.map(key => Value.String(key))
    `Unrecognized key${Array.length(keys) > 1 ? "s" : ""}: ${joined(names, ", ")}`
  | InvalidKey(_) => "Invalid key in record"
  | NoMatchingDiscriminator({options}) if Array.length(options) > 0 =>
    let names = options->Array.map(option => `'${Value.toText(option)}'`)
    `Invalid discriminator value. Expected ${names->Array.join(" | ")}`
  | NoMatchingDiscriminator(_) | InvalidUnion(_) | Custom => "Invalid input"
  }
