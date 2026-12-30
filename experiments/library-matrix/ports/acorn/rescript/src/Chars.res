// Character classes. A code is a character as `Text.codeAt` gives it or a whole code point.

let isNewLine = code => code == 0x0a || code == 0x0d || code == 0x2028 || code == 0x2029

// Linear in `code`, like acorn's: astral identifiers are assumed to be rare.
let isInAstralSet = (code, set) => {
  let rec search = (i, pos) =>
    if i >= Array.length(set) {
      false
    } else {
      let gapEnd = pos + set->Array.getUnsafe(i)
      if gapEnd > code {
        false
      } else {
        let rangeEnd = gapEnd + set->Array.getUnsafe(i + 1)
        rangeEnd >= code || search(i + 2, rangeEnd)
      }
    }

  search(0, 0x10000)
}

let isIdentifierStart = (~astral=true, code) =>
  if code < 65 {
    code == 36
  } else if code < 91 {
    true
  } else if code < 97 {
    code == 95
  } else if code < 123 {
    true
  } else if code <= 0xffff {
    code >= 0xaa && IdentifierClass.isStart(code)
  } else {
    astral && isInAstralSet(code, UnicodeTables.astralIdentifierStartCodes)
  }

let isIdentifierChar = (~astral=true, code) =>
  if code < 48 {
    code == 36
  } else if code < 58 {
    true
  } else if code < 65 {
    false
  } else if code < 91 {
    true
  } else if code < 97 {
    code == 95
  } else if code < 123 {
    true
  } else if code <= 0xffff {
    code >= 0xaa && IdentifierClass.isPart(code)
  } else {
    astral &&
    (isInAstralSet(code, UnicodeTables.astralIdentifierStartCodes) ||
    isInAstralSet(code, UnicodeTables.astralIdentifierCodes))
  }

// The offset after the first line break in `from` .. `stop - 1`, or -1. CRLF is one break.
let rec nextLineBreak = (text, from, stop) =>
  if from >= stop {
    -1
  } else {
    let code = Text.codeAt(text, from)
    if !isNewLine(code) {
      nextLineBreak(text, from + Text.width(code), stop)
    } else if code == 0x0d && from + 1 < stop && Text.isAt(text, from + 1, '\n') {
      from + 2
    } else {
      from + Text.width(code)
    }
  }
