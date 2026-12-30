// The regular expressions that acorn looks ahead with.

let skipWhiteSpace = /(?:[\n\r\u2028\u2029]\s*(:?-->.*)?|\s|\/\/.*|<!--.*|\/\*[^]*?\*\/)*/g
let skipWhiteSpaceModule = /(?:\s|\/\/.*|\/\*[^]*?\*\/)*/g

// The end of the white space and comments at the index. HTML-like comments exist only in scripts.
let spaceEnd = (~inModule, text, index) => {
  let regexp = inModule ? skipWhiteSpaceModule : skipWhiteSpace
  regexp->RegExp.setLastIndex(index)
  switch regexp->RegExp.exec(text) {
  | Some(result) => index + result->RegExp.Result.fullMatch->String.length
  | None => index
  }
}

let lineBreak = /\r\n?|\n|\u2028|\u2029/
let hasLineBreak = (text, from, until) => lineBreak->RegExp.test(Text.sub(text, from, until))
let literal = /(?:'((?:\\[^]|[^'\\])*?)'|"((?:\\[^]|[^"\\])*?)")/y

// The end of the string literal at the index, or None.
let stringLiteralEnd = (text, index) => {
  literal->RegExp.setLastIndex(index)
  literal->RegExp.test(text) ? Some(literal->RegExp.lastIndex) : None
}
