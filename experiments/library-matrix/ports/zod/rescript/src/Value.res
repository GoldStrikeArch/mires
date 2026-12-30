// The untyped JavaScript values Zod reads and builds, and the host functions it calls on them.

@unboxed
type rec t =
  | @as(undefined) Undefined
  | @as(null) Null
  | Boolean(bool)
  | Number(float)
  | String(string)
  | Array(array<t>)
  | Object(dict<t>)
  // Only from a name an input object inherits, such as `toString`.
  | Function(unit => t)

@new external arrayOfLength: int => array<t> = "Array"
@set external setLength: (array<t>, int) => unit = "length"
@scope("Object") @val external assign: (dict<t>, dict<t>) => dict<t> = "assign"
@scope("Object") @val external prototypeOf: dict<t> => t = "getPrototypeOf"
@scope("Reflect") @val external ownKeys: dict<t> => array<string> = "ownKeys"
@scope(("Object", "prototype", "propertyIsEnumerable")) @val
external isEnumerable: (dict<t>, string) => bool = "call"
@scope(("Object", "prototype", "hasOwnProperty")) @val
external hasOwn: (dict<t>, string) => bool = "call"

@val external toText: t => string = "String"
@val external toNumber: t => float = "Number"
@val external toBoolean: t => bool = "Boolean"
@scope("URL") @val external canParseUrl: string => bool = "canParse"

@new external regExp: (string, ~flags: string=?) => RegExp.t = "RegExp"
@send external patternText: RegExp.t => string = "toString"

// `length` of any value that has one, which need not be a number.
@get external rawLength: t => t = "length"
let lengthOf = value =>
  switch value {
  | Undefined | Null => None
  | _ =>
    switch value->rawLength {
    | Undefined => None
    | length => Some(length)
    }
  }

// What `value.constructor` can be: a class, or whatever the input holds under that name.
type constructor
@get external constructor: dict<t> => constructor = "constructor"
@get external prototype: constructor => t = "prototype"
@get external className: constructor => string = "name"

// Zod's `isPlainObject`: not an instance of a class.
let isPlainObject = object => {
  let constructor = object->constructor
  Type.typeof(constructor) != #function ||
    switch constructor->prototype {
    | Object(prototype) => prototype->hasOwn("isPrototypeOf")
    | _ => false
    }
}

// Zod's `shallowClone`, for the values a default can have here.
let shallowClone = value =>
  switch value {
  | Object(object) if isPlainObject(object) => Object(assign(dict{}, object))
  | Array(items) => Array(items->Array.copy)
  | _ => value
  }
