// Text. Offsets count UTF-16 units, and `codeAt` gives one.

let endOfText = -1
let codeAt = (text, index) =>
  index < String.length(text) ? text->String.charCodeAtUnsafe(index) : endOfText

// The whole code point at the index.
let fullCodeAt = (text, index) => text->String.codePointAt(index)->Option.getOr(endOfText)

// How many offsets a character takes. The end of the text counts as one.
let width = code => code <= 0xffff ? 1 : 2
let isAt = (text, index, char: char) => codeAt(text, index) == (char :> int)

// The character with the code, to compare with literals. Any number may be given.
external toChar: int => char = "%identity"

let sub = (text, start, stop) => text->String.slice(~start, ~end=stop)

// The index of the character from `index` on, or -1.
let find = (text, char, index) => text->String.indexOfFrom(char, index)

// The index of the end marker of a block comment from `index` on, or -1.
let findBlockCommentEnd = (text, index) => text->String.indexOfFrom("*/", index)

let ofCode = String.fromCodePoint

let loneSurrogate = /(?:[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?:[^\uD800-\uDBFF]|^)[\uDC00-\uDFFF])/
let hasLoneSurrogate = text => loneSurrogate->RegExp.test(text)

let withoutUnderscores = text => text->String.replaceRegExp(/_/g, "")

// Turns CR and CRLF into LF.
let normalizeLineBreaks = text => text->String.replaceRegExp(/\r\n?/g, "\n")
