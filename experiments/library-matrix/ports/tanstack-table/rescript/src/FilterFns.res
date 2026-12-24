// The built-in filter functions with their resolvers.

type value = Search(string) | Range(float, float)

/** Whether a filter with this value does nothing and is not kept in the state. */
let autoRemove = value =>
  switch value {
  | Search(text) => text === ""
  | Range(_) => false
  }

/** Normalises a filter value once, before any row is tested. */
let resolveFilterValue = (filterFn: Row.filterFn, value) =>
  switch (filterFn, value) {
  | (InNumberRange, Range(min, max)) =>
    let min = Float.isNaN(min) ? Float.Constants.negativeInfinity : min
    let max = Float.isNaN(max) ? Float.Constants.positiveInfinity : max
    min > max ? Range(max, min) : Range(min, max)
  | (InNumberRange, Search(_)) | (_, Range(_)) => value
  | (_, Search(text)) => Search(String.toLowerCase(text))
  }

let resolveDataValue = (value: Cell.t) =>
  switch value {
  | Undefined | Unset => None
  | value => Some(String.toLowerCase(Cell.toString(value)))
  }

let test = (filterFn: Row.filterFn, row, column, filterValue) => {
  let value = Row.getValue(row, column)
  switch (filterFn, filterValue) {
  | (InNumberRange, Range(min, max)) =>
    switch value {
    | Number(number) => !Float.isNaN(number) && number >= min && number <= max
    | _ => false
    }
  | (IncludesString, Search(search)) =>
    switch resolveDataValue(value) {
    | Some(text) => text->String.includes(search)
    | None => false
    }
  | (StartsWith, Search(search)) =>
    switch resolveDataValue(value) {
    | Some(text) => text->String.startsWith(search)
    | None => false
    }
  | (EqualsString, Search(search)) =>
    switch resolveDataValue(value) {
    | Some(text) => text === search
    | None => false
    }
  | (InNumberRange, Search(_)) | (_, Range(_)) => false
  }
}
