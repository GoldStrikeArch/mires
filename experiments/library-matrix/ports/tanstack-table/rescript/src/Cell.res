/** The value of a cell, a plain JS value at run time. `Unset` marks a cache slot that has not been
    filled yet and never leaves the caches. */
@unboxed
type t =
  | @as(null) Unset
  | @as(undefined) Undefined
  | Text(string)
  | Number(float)

/** A cache with one empty slot per column. */
let slots = (count): array<t> => Array.make(~length=count, Unset)

/** `String(value)` */
let toString = value =>
  switch value {
  | Text(text) => text
  | Number(number) => Float.toString(number)
  | Undefined | Unset => "undefined"
  }

/** `Number(value)`, `NaN` for a value that is not a number. */
let toNumber = value =>
  switch value {
  | Number(number) => number
  | Text(text) => Float.fromString(text)->Option.getOr(Float.Constants.nan)
  | Undefined | Unset => Float.Constants.nan
  }
