// fractional-indexing 3.2: strings that sort between two others. A key is an integer part, whose
// first character gives its length, and a fraction.

exception InvalidKey(string)

let digits = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
let smallestInteger = "A" ++ "0"->String.repeat(26)

let from = (text, start) => text->String.slice(~start)
let isBefore = (a: string, b: string) => a < b
let digitOf = text => digits->String.indexOf(text->String.charAt(0))
let endsWithZero = text => text->String.endsWith("0")

/** A fraction between two fractions; without `b`, between `a` and 1. */
let rec midpoint = (a, b) => {
  switch b {
  | Some(b) if !isBefore(a, b) => throw(InvalidKey(`${a} >= ${b}`))
  | _ => ()
  }
  if endsWithZero(a) || b->Option.mapOr(false, endsWithZero) {
    throw(InvalidKey("trailing zero"))
  }
  let digitAt = (text, i) => i < String.length(text) ? text->String.charAt(i) : "0"
  let rec commonPrefix = (b, n) =>
    n < String.length(b) && digitAt(a, n) == String.charAt(b, n) ? commonPrefix(b, n + 1) : n
  switch b->Option.map(b => (b, commonPrefix(b, 0))) {
  | Some((b, n)) if n > 0 =>
    String.slice(b, ~start=0, ~end=n) ++ midpoint(from(a, n), Some(from(b, n)))
  | _ =>
    let digitA = a == "" ? 0 : digitOf(a)
    let digitB = b->Option.mapOr(String.length(digits), digitOf)
    if digitB - digitA > 1 {
      digits->String.charAt(Float.toInt(Math.round(0.5 *. Int.toFloat(digitA + digitB))))
    } else {
      switch b {
      | Some(b) if String.length(b) > 1 => b->String.charAt(0)
      | _ => digits->String.charAt(digitA) ++ midpoint(from(a, 1), None)
      }
    }
  }
}

let integerLength = key => {
  let head = key->String.charAt(0)
  let code = head->String.charCodeAt(0)->Option.getOr(0)
  if head >= "a" && head <= "z" {
    code - 97 + 2
  } else if head >= "A" && head <= "Z" {
    90 - code + 2
  } else {
    throw(InvalidKey(`invalid order key head: ${head}`))
  }
}

let integerPart = key => {
  let length = integerLength(key)
  if length > String.length(key) {
    throw(InvalidKey(`invalid order key: ${key}`))
  }
  key->String.slice(~start=0, ~end=length)
}

let split = key => {
  let integer = integerPart(key)
  (integer, from(key, String.length(integer)))
}

let validate = key => {
  let (_, fraction) = split(key)
  if key == smallestInteger || endsWithZero(fraction) {
    throw(InvalidKey(`invalid order key: ${key}`))
  }
}

/** Adds one to the digits, or takes one away; the flag says that the result needs another length. */
let step = (text, ~wrapped, ~wrapTo, ~by) => {
  let digitsOf = text->String.split("")
  let rec go = i =>
    if i < 0 {
      true
    } else {
      let digit = digitOf(digitsOf->Array.getUnsafe(i))
      if digit == wrapped {
        digitsOf->Array.setUnsafe(i, wrapTo)
        go(i - 1)
      } else {
        digitsOf->Array.setUnsafe(i, digits->String.charAt(digit + by))
        false
      }
    }
  let overflows = go(Array.length(digitsOf) - 1)
  (digitsOf->Array.join(""), overflows)
}

let headAfter = (head, by) =>
  String.fromCharCode(head->String.charCodeAt(0)->Option.getOr(0) + by)

let increment = integer => {
  let head = integer->String.charAt(0)
  switch integer->from(1)->step(~wrapped=61, ~wrapTo="0", ~by=1) {
  | (rest, false) => Some(head ++ rest)
  | (_, true) if head == "Z" => Some("a0")
  | (_, true) if head == "z" => None
  | (rest, true) =>
    let head = headAfter(head, 1)
    Some(head ++ (isBefore("a", head) ? rest ++ "0" : rest->String.slice(~start=0, ~end=-1)))
  }
}

let decrement = integer => {
  let head = integer->String.charAt(0)
  switch integer->from(1)->step(~wrapped=0, ~wrapTo="z", ~by=-1) {
  | (rest, false) => Some(head ++ rest)
  | (_, true) if head == "a" => Some("Zz")
  | (_, true) if head == "A" => None
  | (rest, true) =>
    let head = headAfter(head, -1)
    Some(head ++ (isBefore(head, "Z") ? rest ++ "z" : rest->String.slice(~start=0, ~end=-1)))
  }
}

/** `generateKeyBetween`: without a bound, the key is open on that side. */
let between = (a, b) => {
  a->Option.forEach(validate)
  b->Option.forEach(validate)
  switch (a, b) {
  | (None, None) => "a0"
  | (None, Some(b)) =>
    let (integer, fraction) = split(b)
    if integer == smallestInteger {
      integer ++ midpoint("", Some(fraction))
    } else if isBefore(integer, b) {
      integer
    } else {
      switch decrement(integer) {
      | Some(key) => key
      | None => throw(InvalidKey("cannot decrement any more"))
      }
    }
  | (Some(a), None) =>
    let (integer, fraction) = split(a)
    switch increment(integer) {
    | Some(key) => key
    | None => integer ++ midpoint(fraction, None)
    }
  | (Some(a), Some(b)) =>
    if !isBefore(a, b) {
      throw(InvalidKey(`${a} >= ${b}`))
    }
    let (integerA, fractionA) = split(a)
    let (integerB, fractionB) = split(b)
    if integerA == integerB {
      integerA ++ midpoint(fractionA, Some(fractionB))
    } else {
      switch increment(integerA) {
      | Some(key) if isBefore(key, b) => key
      | Some(_) => integerA ++ midpoint(fractionA, None)
      | None => throw(InvalidKey("cannot increment any more"))
      }
    }
  }
}

/** `generateNKeysBetween`: `count` keys in order. */
let rec manyBetween = (a, b, count) =>
  if count == 0 {
    []
  } else if count == 1 {
    [between(a, b)]
  } else {
    switch (a, b) {
    | (_, None) =>
      let keys = [between(a, b)]
      for i in 0 to count - 2 {
        keys->Array.push(between(keys->Array.get(i), None))
      }
      keys
    | (None, Some(_)) =>
      let keys = [between(a, b)]
      for i in 0 to count - 2 {
        keys->Array.push(between(None, keys->Array.get(i)))
      }
      keys->Array.reverse
      keys
    | (Some(_), Some(_)) =>
      let middle = count / 2
      let key = between(a, b)
      [
        ...manyBetween(a, Some(key), middle),
        key,
        ...manyBetween(Some(key), b, count - middle - 1),
      ]
    }
  }
