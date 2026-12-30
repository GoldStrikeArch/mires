// The numeric parameters of a sequence; -1 stands for an empty sub-parameter.

// Parameters and sub-parameters kept per sequence; more are ignored.
let maxLength = 32

type t = {
  params: Int32Array.t,
  mutable length: int,
  subParams: Int32Array.t,
  mutable subParamsLength: int,
  // Start and end of the sub-parameters of each parameter.
  subParamsStart: Int32Array.t,
  subParamsEnd: Int32Array.t,
  mutable rejectDigits: bool,
  mutable rejectSubDigits: bool,
  mutable digitIsSub: bool,
}

let make = () => {
  params: Int32Array.fromLength(maxLength),
  length: 0,
  subParams: Int32Array.fromLength(maxLength),
  subParamsLength: 0,
  subParamsStart: Int32Array.fromLength(maxLength),
  subParamsEnd: Int32Array.fromLength(maxLength),
  rejectDigits: false,
  rejectSubDigits: false,
  digitIsSub: false,
}

let clone = t => {
  ...t,
  params: t.params->TypedArray.copy,
  subParams: t.subParams->TypedArray.copy,
  subParamsStart: t.subParamsStart->TypedArray.copy,
  subParamsEnd: t.subParamsEnd->TypedArray.copy,
}

let get = (t, index) => t.params->Ints.get(index)

// The first parameter, with 0 read as 1.
let count = t => Math.Int.max(t->get(0), 1)

// Calls `f` with every parameter.
let forEach = (t, f) =>
  for i in 0 to t.length - 1 {
    f(t->get(i))
  }

let hasSubParams = (t, index) => t.subParamsEnd->Ints.get(index) > t.subParamsStart->Ints.get(index)

let subParamsCount = (t, index) =>
  t.subParamsEnd->Ints.get(index) - t.subParamsStart->Ints.get(index)

let getSubParam = (t, index, subIndex) =>
  t.subParams->Ints.get(t.subParamsStart->Ints.get(index) + subIndex)

let addParam = (t, value) => {
  t.digitIsSub = false
  if t.length >= maxLength {
    t.rejectDigits = true
  } else {
    t.subParamsStart->TypedArray.set(t.length, t.subParamsLength)
    t.subParamsEnd->TypedArray.set(t.length, t.subParamsLength)
    t.params->TypedArray.set(t.length, value)
    t.length = t.length + 1
  }
}

let addSubParam = (t, value) => {
  t.digitIsSub = true
  if t.length > 0 {
    if t.rejectDigits || t.subParamsLength >= maxLength {
      t.rejectSubDigits = true
    } else {
      t.subParams->TypedArray.set(t.subParamsLength, value)
      t.subParamsLength = t.subParamsLength + 1
      t.subParamsEnd->TypedArray.set(t.length - 1, t.subParamsLength)
    }
  }
}

// Appends a decimal digit, up to the largest `int`.
let appendDigit = (value, digit) =>
  value > (Int.Constants.maxValue - digit) / 10 ? Int.Constants.maxValue : value * 10 + digit

let addDigit = (t, digit) => {
  let (store, length) = t.digitIsSub ? (t.subParams, t.subParamsLength) : (t.params, t.length)
  if !t.rejectDigits && length > 0 && !(t.digitIsSub && t.rejectSubDigits) {
    let current = store->Ints.get(length - 1)
    store->TypedArray.set(length - 1, current === -1 ? digit : appendDigit(current, digit))
  }
}

// Zero default mode: the first parameter is 0 until digits arrive.
let reset = t => {
  t.length = 0
  t.subParamsLength = 0
  t.rejectDigits = false
  t.rejectSubDigits = false
  t.digitIsSub = false
  t->addParam(0)
}
