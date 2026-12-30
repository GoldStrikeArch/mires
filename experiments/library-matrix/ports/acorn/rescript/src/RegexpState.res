// The state of the regular expression validator, and how it reads a pattern.

// An alternative of a disjunction. Groups of the same name must be in alternatives that exclude each
// other.
type rec branch = {
  parent: option<branch>,
  /** The last branch that `isSeparated` was asked about below this one. */
  mutable mark: option<branch>,
}

type t = {
  source: string,
  ecmaVersion: int,
  /** The `v` flag. */
  switchV: bool,
  /** Whether the pattern is a sequence of code points, not of UTF-16 units. */
  switchU: bool,
  /** Whether `\k` is always a reference to a named group. */
  mutable switchN: bool,
  mutable pos: int,
  mutable lastIntValue: float,
  mutable lastStringValue: string,
  mutable lastAssertionIsQuantifiable: bool,
  mutable capturingParens: int,
  mutable maxBackReference: float,
  groupNames: Map.t<string, array<option<branch>>>,
  mutable backReferences: array<string>,
  mutable branch: option<branch>,
}

exception Invalid(string)

let create = (~ecmaVersion, source, flags) => {
  let has = flag => flags->String.includes(flag)
  let switchV = has("v") && ecmaVersion >= 15
  {
    source,
    ecmaVersion,
    switchV,
    switchU: switchV || (has("u") && ecmaVersion >= 6),
    switchN: switchV || (has("u") && ecmaVersion >= 9),
    pos: 0,
    lastIntValue: 0.,
    lastStringValue: "",
    lastAssertionIsQuantifiable: false,
    capturingParens: 0,
    maxBackReference: 0.,
    groupNames: Map.make(),
    backReferences: [],
    branch: None,
  }
}

let raiseError = (s, message) =>
  throw(Invalid("Invalid regular expression: /" ++ s.source ++ "/: " ++ message))

// Characters. `forceU` reads code points even without the `u` flag.

let endOfPattern = -1

let at = (~forceU=false, s, i) => {
  let count = String.length(s.source)
  if i >= count {
    endOfPattern
  } else {
    let code = s.source->String.charCodeAtUnsafe(i)
    if !(forceU || s.switchU) || code <= 0xd7ff || code >= 0xe000 || i + 1 >= count {
      code
    } else {
      let next = s.source->String.charCodeAtUnsafe(i + 1)
      next >= 0xdc00 && next <= 0xdfff ? (code << 10) + next - 0x35fdc00 : code
    }
  }
}

let nextIndex = (~forceU=?, s, i) => {
  let count = String.length(s.source)
  if i >= count {
    count
  } else if at(~forceU?, s, i) > 0xffff {
    i + 2
  } else {
    i + 1
  }
}

let current = (~forceU=?, s) => at(~forceU?, s, s.pos)
let lookahead = s => at(s, nextIndex(s, s.pos))
let advance = (~forceU=?, s) => s.pos = nextIndex(~forceU?, s, s.pos)
let isCurrent = (s, char: char) => current(s) == (char :> int)

let eat = (s, char) =>
  isCurrent(s, char) && {
    advance(s)
    true
  }

let eatChars = (s, first: char, second: char) =>
  isCurrent(s, first) &&
  lookahead(s) == (second :> int) && {
    advance(s)
    advance(s)
    true
  }

// Eats the current character, which stands for `value`.
let eatValue = (s, value) => {
  s.lastIntValue = Int.toFloat(value)
  advance(s)
  true
}

// Runs `parse`, and moves back if it returns false.
let attempt = (s, parse) => {
  let start = s.pos
  parse() || {
    s.pos = start
    false
  }
}

// Character classes

let isOneOf = (code, chars) => code >= 0 && chars->String.includes(String.fromCodePoint(code))
let isSyntaxCharacter = code => isOneOf(code, "$()*+.?[\\]^{|}")
let isControlLetter = code => (code >= 65 && code <= 90) || (code >= 97 && code <= 122)
let isDecimalDigit = code => code >= 48 && code <= 57

// The value of a digit, or -1.
let digitValue = (code, radix) => {
  let digit = if isDecimalDigit(code) {
    code - 48
  } else if code >= 97 && code <= 102 {
    code - 87
  } else if code >= 65 && code <= 70 {
    code - 55
  } else {
    -1
  }

  digit < radix ? digit : -1
}

// Digits. The values are floats because any number of digits may follow.

let eatDigits = (s, radix) => {
  let start = s.pos
  let rec eat = total => {
    let digit = digitValue(current(s), radix)
    if digit < 0 {
      s.lastIntValue = total
    } else {
      advance(s)
      eat(total *. Int.toFloat(radix) +. Int.toFloat(digit))
    }
  }

  eat(0.)
  s.pos != start
}

let eatDecimalDigits = s => eatDigits(s, 10)

let eatOctalDigit = s => {
  let digit = digitValue(current(s), 8)
  digit >= 0 && eatValue(s, digit)
}

let eatFixedHexDigits = (s, length) => {
  let start = s.pos
  let rec eat = (remaining, total) => {
    let digit = digitValue(current(s), 16)
    if remaining == 0 {
      s.lastIntValue = total
      true
    } else if digit < 0 {
      s.pos = start
      false
    } else {
      advance(s)
      eat(remaining - 1, total *. 16. +. Int.toFloat(digit))
    }
  }

  eat(length, 0.)
}
