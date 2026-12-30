// The tokenizer's number, string, template and regular expression literals.

open State
open Words

// Counts the line break that ends at the current position.
let startLine = p =>
  if p.options.locations {
    p.curLine = p.curLine + 1
    p.lineStart = p.pos
  }

// Moves behind the character `code` at the current position.
let skip = (p, code) => p.pos = p.pos + Text.width(code)

// Moves behind the line break `code` at the current position; CRLF is one.
let skipLineBreak = (p, code) => {
  skip(p, code)
  if code == 0x0d && isAt(p, p.pos, '\n') {
    p.pos = p.pos + 1
  }
  startLine(p)
}

// Numbers

let finishNumber = (p, literal) => {
  p.literal = literal
  finishToken(p, Num)
}

let readBigInt = (p, start) => {
  let digits = Text.withoutUnderscores(Text.sub(p.input, start, p.pos))
  p.pos = p.pos + 1
  Ast.BigInt(Host.bigIntDigits(digits))
}

let checkNumberEnd = p =>
  if Chars.isIdentifierStart(fullCodeAt(p, p.pos)) {
    raiseAt(p, p.pos, "Identifier directly after number")
  }

let readRadixNumber = (p, radix) => {
  let start = p.pos
  p.pos = p.pos + 2
  switch readInt(p, radix) {
  | None => raiseAt(p, p.start + 2, "Expected number in radix " ++ Int.toString(radix))
  | Some(_) if p.ecmaVersion >= 11 && isAt(p, p.pos, 'n') => finishNumber(p, readBigInt(p, start))
  | Some(number) =>
    checkNumberEnd(p)
    finishNumber(p, Number(number))
  }
}

let readExponent = (p, start) =>
  if isAt(p, p.pos, 'E') || isAt(p, p.pos, 'e') {
    p.pos = p.pos + 1
    if isAt(p, p.pos, '+') || isAt(p, p.pos, '-') {
      p.pos = p.pos + 1
    }
    if Option.isNone(readInt(p, 10)) {
      raiseAt(p, start, "Invalid number")
    }
  }

let readNumber = (p, ~startsWithDot) => {
  let start = p.pos
  if !startsWithDot && Option.isNone(readInt(p, ~maybeLegacyOctal=true, 10)) {
    raiseAt(p, start, "Invalid number")
  }
  let hasLeadingZero = p.pos - start >= 2 && isAt(p, start, '0')
  if hasLeadingZero && p.strict {
    raiseAt(p, start, "Invalid number")
  }
  if !hasLeadingZero && !startsWithDot && p.ecmaVersion >= 11 && isAt(p, p.pos, 'n') {
    let value = readBigInt(p, start)
    checkNumberEnd(p)
    finishNumber(p, value)
  } else {
    let isOctal = hasLeadingZero && !(/[89]/->RegExp.test(Text.sub(p.input, start, p.pos)))

    if !isOctal {
      if isAt(p, p.pos, '.') {
        p.pos = p.pos + 1
        ignore(readInt(p, 10))
      }
      readExponent(p, start)
    }
    checkNumberEnd(p)
    let text = Text.sub(p.input, start, p.pos)
    finishNumber(
      p,
      Number(isOctal ? Host.parseOctal(text) : Float.parseFloat(Text.withoutUnderscores(text))),
    )
  }
}

let readNumericToken = p => {
  let next = isAt(p, p.pos, '0') ? codeAt(p, p.pos + 1) : Text.endOfText
  switch Text.toChar(next) {
  | 'x' | 'X' => readRadixNumber(p, 16)
  | 'o' | 'O' if p.ecmaVersion >= 6 => readRadixNumber(p, 8)
  | 'b' | 'B' if p.ecmaVersion >= 6 => readRadixNumber(p, 2)
  | _ => readNumber(p, ~startsWithDot=false)
  }
}

// Strings

let isOctalDigit = code => code >= 48 && code <= 55

// Reads up to three octal digits, of which the first is already consumed, up to `\377`.
let readOctalEscape = (p, ~inTemplate) => {
  let start = p.pos - 1
  let rec read = (stop, octal) => {
    let code = codeAt(p, stop)
    stop < start + 3 && isOctalDigit(code) && octal * 8 + code - 48 <= 255
      ? read(stop + 1, octal * 8 + code - 48)
      : (stop, octal)
  }

  let (stop, octal) = read(start, 0)
  p.pos = stop
  let isNull = stop == start + 1 && octal == 0 && !(isAt(p, stop, '8') || isAt(p, stop, '9'))
  if !isNull && (p.strict || inTemplate) {
    invalidStringToken(
      p,
      start - 1,
      inTemplate ? "Octal literal in template string" : "Octal literal in strict mode",
    )
  }
  octal
}

// Reads an escape from its backslash on, and returns what it stands for.
let readEscapedChar = (p, ~inTemplate) => {
  p.pos = p.pos + 1
  let code = codeAt(p, p.pos)
  skip(p, code)
  switch Text.toChar(code) {
  | 'n' => "\n"
  | 'r' => "\r"
  | 'x' => Text.ofCode(Float.toInt(readHexChar(p, 2)))
  | 'u' => Text.ofCode(readCodePoint(p))
  | 't' => "\t"
  | 'b' => "\b"
  | 'v' => "\u000b"
  | 'f' => "\f"
  | '8' | '9' =>
    if p.strict {
      invalidStringToken(p, p.pos - 1, "Invalid escape sequence")
    }
    if inTemplate {
      invalidStringToken(p, p.pos - 1, "Invalid escape sequence in template string")
    }
    Text.ofCode(code)
  | '0' .. '7' => Text.ofCode(readOctalEscape(p, ~inTemplate))
  | _ if Chars.isNewLine(code) =>
    if code == 0x0d && isAt(p, p.pos, '\n') {
      p.pos = p.pos + 1
    }
    startLine(p)
    ""
  | _ => code == Text.endOfText ? "" : Text.ofCode(code)
  }
}

let readString = (p, quote) => {
  let out = ref("")
  let unterminated = () => raiseAt(p, p.start, "Unterminated string constant")
  let rec read = chunkStart => {
    let code = codeAt(p, p.pos)
    if code == quote {
      out := out.contents ++ Text.sub(p.input, chunkStart, p.pos)
    } else if code == Text.endOfText {
      unterminated()
    } else if code == ('\\' :> int) {
      out := out.contents ++ Text.sub(p.input, chunkStart, p.pos)
      out := out.contents ++ readEscapedChar(p, ~inTemplate=false)
      read(p.pos)
    } else {
      if Chars.isNewLine(code) {
        if p.ecmaVersion < 10 || code == 0x0a || code == 0x0d {
          unterminated()
        }
        skip(p, code)
        startLine(p)
      } else {
        skip(p, code)
      }
      read(chunkStart)
    }
  }

  p.pos = p.pos + 1
  read(p.pos)
  p.pos = p.pos + 1
  let value = out.contents
  p.literal = String(value)
  finishToken(p, ~value, String)
}

// Templates

let isSubstitution = p => isAt(p, p.pos, '$') && isAt(p, p.pos + 1, '{')

let readTemplateElement = p => {
  let out = ref("")
  let rec read = chunkStart => {
    let code = codeAt(p, p.pos)
    if code == Text.endOfText {
      raiseAt(p, p.start, "Unterminated template")
    } else if code == ('`' :> int) || isSubstitution(p) {
      out := out.contents ++ Text.sub(p.input, chunkStart, p.pos)
    } else if code == ('\\' :> int) {
      out := out.contents ++ Text.sub(p.input, chunkStart, p.pos)
      out := out.contents ++ readEscapedChar(p, ~inTemplate=true)
      read(p.pos)
    } else if Chars.isNewLine(code) {
      out := out.contents ++ Text.sub(p.input, chunkStart, p.pos)
      skipLineBreak(p, code)
      out := out.contents ++ Text.ofCode(code == 0x0d ? 0x0a : code)
      read(p.pos)
    } else {
      skip(p, code)
      read(chunkStart)
    }
  }

  read(p.pos)
  finishToken(p, ~value=out.contents, Template)
}

// Skips to the end of a template element with a malformed escape.
let rec readInvalidTemplateElement = p => {
  let code = codeAt(p, p.pos)
  if code == Text.endOfText {
    raiseAt(p, p.start, "Unterminated template")
  } else if code == ('`' :> int) || isSubstitution(p) {
    finishToken(p, ~value=Text.sub(p.input, p.start, p.pos), InvalidTemplate)
  } else {
    if code == ('\\' :> int) {
      // An escaped line break is not counted.
      p.pos = p.pos + 1
      skip(p, codeAt(p, p.pos))
    } else if Chars.isNewLine(code) {
      skip(p, code)
      if code == 0x0d && isAt(p, p.pos, '\n') {
        p.pos = p.pos + 1
      }
      p.curLine = p.curLine + 1
      p.lineStart = p.pos
    } else {
      skip(p, code)
    }
    readInvalidTemplateElement(p)
  }
}

let readTemplateToken = p => {
  let isAfterElement = p.token == Template || p.token == InvalidTemplate
  if isAfterElement && isAt(p, p.pos, '`') {
    p.pos = p.pos + 1
    finishToken(p, BackQuote)
  } else if isAfterElement && isSubstitution(p) {
    p.pos = p.pos + 2
    finishToken(p, DollarBraceL)
  } else {
    p.inTemplateElement = true
    try readTemplateElement(p) catch {
    | InvalidTemplateEscape => readInvalidTemplateElement(p)
    }
    p.inTemplateElement = false
  }
}

// Regular expressions

// Reads a regular expression literal after its opening slash.
let readRegexp = p => {
  let start = p.pos
  let rec read = (~escaped, ~inClass) => {
    let code = codeAt(p, p.pos)
    if code == Text.endOfText || Chars.isNewLine(code) {
      raiseAt(p, start, "Unterminated regular expression")
    }
    if escaped {
      skip(p, code)
      read(~escaped=false, ~inClass)
    } else if code != ('/' :> int) || inClass {
      let inClass = code == ('[' :> int) || (inClass && code != (']' :> int))
      skip(p, code)
      read(~escaped=code == ('\\' :> int), ~inClass)
    }
  }

  read(~escaped=false, ~inClass=false)
  let pattern = Text.sub(p.input, start, p.pos)
  p.pos = p.pos + 1
  let flagsStart = p.pos
  let flags = readWord1(p)
  if p.containsEsc {
    unexpectedAt(p, flagsStart)
  }
  try RegexpValidator.validate(~ecmaVersion=p.ecmaVersion, pattern, flags) catch {
  | RegexpState.Invalid(message) => raiseAt(p, start, message)
  }
  p.literal = Regexp({pattern, flags, isValid: Host.isRegexp(pattern, flags)})
  finishToken(p, Regexp)
}
