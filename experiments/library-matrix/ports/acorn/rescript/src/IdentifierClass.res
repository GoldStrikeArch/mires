// The characters outside ASCII that identifiers and white space consist of.

let start = RegExp.fromString("[" ++ UnicodeTables.nonAsciiIdentifierStartChars ++ "]")
let part = RegExp.fromString(
  "[" ++ UnicodeTables.nonAsciiIdentifierStartChars ++ UnicodeTables.nonAsciiIdentifierChars ++ "]",
)
let whiteSpace = /[\u1680\u2000-\u200a\u202f\u205f\u3000\ufeff]/
let isInClass = (regexp, code) => regexp->RegExp.test(String.fromCharCode(code))
let isStart = code => isInClass(start, code)
let isPart = code => isInClass(part, code)
let isWhiteSpace = code => isInClass(whiteSpace, code)
