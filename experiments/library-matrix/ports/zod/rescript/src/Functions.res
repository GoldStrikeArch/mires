// The user-written functions of libraries/zod/functions.mjs.

let unknown = (kind, name) => JsError.throwWithMessage(`unknown ${kind} ${name}`)

let textField = (object, key) => object->Dict.getUnsafe(key)->Value.toText
let numberField = (object, key) => object->Dict.getUnsafe(key)->Value.toNumber

let toNumber = (value, payload) => {
  let number = Value.toNumber(value)
  if Float.isNaN(number) {
    payload->Issue.fail(Issue.make(Custom, value, ~path=[], ~message="Not a number"))->ignore
    Value.Undefined
  } else {
    Number(number)
  }
}

let transform = (name, value, payload) =>
  switch (name, value) {
  | ("size", Value.String(text)) => Value.Number(String.length(text)->Int.toFloat)
  | ("size", Array(items)) => Number(Array.length(items)->Int.toFloat)
  | ("cents", Number(amount)) => Number(Math.round(amount *. 100.0))
  | ("upper", String(text)) => String(String.toUpperCase(text))
  | ("split", String(text)) => Array(text->String.split(",")->Array.map(part => Value.String(part)))
  | ("wrap", _) => Object(dict{"value": value})
  | ("fullName", Object(person)) => String(`${textField(person, "first")} ${textField(person, "last")}`)
  | ("toNumber", _) => toNumber(value, payload)
  | _ => unknown("transform", name)
  }

let refinement = (name, value) =>
  switch (name, value) {
  | ("even", Value.Number(number)) => number % 2.0 == 0.0
  | ("noSpaces", String(text)) => !String.includes(text, " ")
  | ("passwordsMatch", Object(form)) => form->Dict.getUnsafe("password") === form->Dict.getUnsafe("confirm")
  | ("endAfterStart", Object(range)) => numberField(range, "end") >= numberField(range, "start")
  | ("notEmpty", Object(object)) => Array.length(Dict.keysToArray(object)) > 0
  | ("notEmpty", Array(items)) => Array.length(items) > 0
  | _ => unknown("refinement", name)
  }

let totalMatches = (order, addIssue) => {
  let items = switch order->Dict.getUnsafe("items") {
  | Value.Array(items) => items
  | _ => []
  }
  let sum = items->Array.reduce(0.0, (sum, item) =>
    switch item {
    | Value.Object(item) => sum +. numberField(item, "qty") *. numberField(item, "price")
    | _ => sum
    }
  )
  if Math.abs(sum -. numberField(order, "total")) > 0.005 {
    addIssue([Types.Name("total")], "Total does not match the items")
  }
}

let superRefinement = (name, value, addIssue) =>
  switch (name, value) {
  | ("uniqueItems", Value.Array(items)) =>
    items->Array.forEachWithIndex((item, index) =>
      if items->Array.indexOf(item) < index {
        addIssue([Types.Index(Int.toFloat(index))], `Duplicate item at ${Int.toString(index)}`)
      }
    )
  | ("totalMatches", Object(order)) => totalMatches(order, addIssue)
  | _ => unknown("super refinement", name)
  }
