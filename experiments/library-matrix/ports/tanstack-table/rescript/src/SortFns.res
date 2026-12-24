// The built-in sorting functions, in ascending order.

let compareText = (a: string, b: string) =>
  if a === b {
    0
  } else if a > b {
    1
  } else {
    -1
  }

let compareNumber = (a: float, b: float) =>
  if a === b {
    0
  } else if a > b {
    1
  } else {
    -1
  }

let compareBasic = (a: Cell.t, b: Cell.t) =>
  switch (a, b) {
  | (Number(a), Number(b)) => compareNumber(a, b)
  | (Text(a), Text(b)) => compareText(a, b)
  | _ => a === b ? 0 : -1
  }

let toString = (value: Cell.t) =>
  switch value {
  | Text(text) => text
  | Number(number) if Float.isFinite(number) => Float.toString(number)
  | _ => ""
  }

let isDigit = charCode => (charCode ^^^ 48) <= 9

let codeAt = String.charCodeAtUnsafe

/** `parseInt` of a run of digits */
let parseDigits = (text, start, end) =>
  text->String.slice(~start, ~end)->Float.fromString->Option.getOr(Float.Constants.nan)

let rec countChunks = (text, index, wasDigit, chunks) =>
  if index >= String.length(text) {
    chunks
  } else {
    let digit = isDigit(text->codeAt(index))
    if digit !== wasDigit {
      countChunks(text, index + 1, digit, chunks + 1)
    } else if chunks === 0 {
      1
    } else {
      countChunks(text, index + 1, digit, chunks)
    }
  }

let countRemainingChunks = (text, index) =>
  if index > 0 {
    countChunks(text, index, isDigit(text->codeAt(index - 1)), 0)
  } else if String.length(text) > 0 {
    // The first character always starts a chunk.
    countChunks(text, 1, isDigit(text->codeAt(0)), 1)
  } else {
    0
  }

/** Compares runs of digits as numbers and the other characters one by one. */
let rec compareChunks = (a, b, ~ignoreCase) => {
  let aLength = String.length(a)
  let bLength = String.length(b)
  let ai = ref(0)
  let bi = ref(0)
  let result = ref(None)
  while result.contents === None && ai.contents < aLength && bi.contents < bLength {
    let ac = a->codeAt(ai.contents)
    let bc = b->codeAt(bi.contents)
    if !isDigit(ac) {
      if ac !== bc || ac === 931 {
        if isDigit(bc) {
          result := Some(ai.contents > 0 ? 1 : -1)
        } else if ignoreCase && (ac > 127 || bc > 127) {
          result :=
            Some(compareChunks(String.toLowerCase(a), String.toLowerCase(b), ~ignoreCase=false))
        } else {
          let ac = ignoreCase && ac > 64 && ac < 91 ? ac + 32 : ac
          let bc = ignoreCase && bc > 64 && bc < 91 ? bc + 32 : bc
          if ac !== bc {
            result := Some(ac > bc ? 1 : -1)
          }
        }
      }
      ai := ai.contents + 1
      bi := bi.contents + 1
    } else if !isDigit(bc) {
      result := Some(ai.contents > 0 ? -1 : 1)
    } else {
      let aStart = ai.contents
      let bStart = bi.contents
      let aNumber = ref(Int.toFloat(ac - 48))
      let digits = ref(true)
      ai := ai.contents + 1
      while digits.contents && ai.contents < aLength {
        let code = a->codeAt(ai.contents)
        digits := isDigit(code)
        if digits.contents {
          aNumber := aNumber.contents *. 10. +. Int.toFloat(code - 48)
          ai := ai.contents + 1
        }
      }
      let bNumber = ref(Int.toFloat(bc - 48))
      let digits = ref(true)
      bi := bi.contents + 1
      while digits.contents && bi.contents < bLength {
        let code = b->codeAt(bi.contents)
        digits := isDigit(code)
        if digits.contents {
          bNumber := bNumber.contents *. 10. +. Int.toFloat(code - 48)
          bi := bi.contents + 1
        }
      }
      if aNumber.contents >= 1e15 {
        aNumber := parseDigits(a, aStart, ai.contents)
      }
      if bNumber.contents >= 1e15 {
        bNumber := parseDigits(b, bStart, bi.contents)
      }
      if aNumber.contents !== bNumber.contents {
        result := Some(aNumber.contents > bNumber.contents ? 1 : -1)
      }
    }
  }
  switch result.contents {
  | Some(result) => result
  | None => countRemainingChunks(a, ai.contents) - countRemainingChunks(b, bi.contents)
  }
}

let isSafeInteger = number =>
  Math.floor(number) === number && Math.abs(number) <= 9007199254740991.

let compareAlphanumeric = (a: Cell.t, b: Cell.t) =>
  switch (a, b) {
  | (Number(a), Number(b)) if isSafeInteger(a) && isSafeInteger(b) && a >= 0. && b >= 0. =>
    compareNumber(a, b)
  | _ => compareChunks(toString(a), toString(b), ~ignoreCase=true)
  }

/** Compares two rows by a column with the column's sorting function. */
let compare = (rowA, rowB, column: Row.column) => {
  let a = Row.getValue(rowA, column)
  let b = Row.getValue(rowB, column)
  switch column.sortFn {
  | Text => compareText(String.toLowerCase(toString(a)), String.toLowerCase(toString(b)))
  | Alphanumeric => compareAlphanumeric(a, b)
  | Basic => compareBasic(a, b)
  }
}
