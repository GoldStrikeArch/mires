// The end of every token, and the tokens that are words.

open State

let finishToken = (p, ~value="", token) => {
  p.stop = p.pos
  if p.options.locations {
    p.stopLoc = curPosition(p)
  }
  let prev = p.token
  p.token = token
  p.value = value
  Context.update(p, prev)
}

// Raised for a malformed escape inside a template, which is only an error if the template is
// untagged.
exception InvalidTemplateEscape

let invalidStringToken = (p, pos, message) =>
  p.inTemplateElement && p.ecmaVersion >= 9
    ? throw(InvalidTemplateEscape)
    : raiseAt(p, pos, message)

// Reads digits of the radix: `length` of them if given, otherwise as many as there are, with
// separators. Returns None if there are too few.
let readInt = (p, ~length=?, ~maybeLegacyOctal=false, radix) => {
  let allowSeparators = p.ecmaVersion >= 12 && Option.isNone(length)
  let isLegacyOctal = maybeLegacyOctal && isAt(p, p.pos, '0')
  let start = p.pos
  let digit = code =>
    if code >= 97 {
      code - 97 + 10
    } else if code >= 65 {
      code - 65 + 10
    } else if code >= 48 && code <= 57 {
      code - 48
    } else {
      radix
    }

  let isComplete = () =>
    switch length {
    | Some(length) => p.pos - start >= length
    | None => false
    }
  let rec read = (total, ~afterSeparator) => {
    let code = isComplete() ? Text.endOfText : codeAt(p, p.pos)
    if allowSeparators && code == ('_' :> int) {
      if isLegacyOctal {
        raiseAt(p, p.pos, "Numeric separator is not allowed in legacy octal numeric literals")
      }
      if afterSeparator {
        raiseAt(p, p.pos, "Numeric separator must be exactly one underscore")
      }
      if p.pos == start {
        raiseAt(p, p.pos, "Numeric separator is not allowed at the first of digits")
      }
      p.pos = p.pos + 1
      read(total, ~afterSeparator=true)
    } else {
      let digit = digit(code)
      if digit < radix {
        p.pos = p.pos + 1
        read(total *. Int.toFloat(radix) +. Int.toFloat(digit), ~afterSeparator=false)
      } else {
        if afterSeparator {
          raiseAt(p, p.pos - 1, "Numeric separator is not allowed at the last of digits")
        }
        total
      }
    }
  }

  let total = read(0., ~afterSeparator=false)
  let isShort = switch length {
  | Some(length) => p.pos - start != length
  | None => false
  }
  p.pos == start || isShort ? None : Some(total)
}

let readHexChar = (p, length) => {
  let codePos = p.pos
  switch readInt(p, ~length, 16) {
  | Some(code) => code
  | None => invalidStringToken(p, codePos, "Bad character escape sequence")
  }
}

// Reads the digits of a `\u` escape, with or without braces.
let readCodePoint = p =>
  if !isAt(p, p.pos, '{') {
    Float.toInt(readHexChar(p, 4))
  } else {
    if p.ecmaVersion < 6 {
      unexpected(p)
    }
    p.pos = p.pos + 1
    let codePos = p.pos
    let code = readHexChar(p, Text.find(p.input, "}", p.pos) - p.pos)
    p.pos = p.pos + 1
    code > 1114111. ? invalidStringToken(p, codePos, "Code point out of bounds") : Float.toInt(code)
  }

// Reads an identifier or the flags of a regular expression, with its escapes resolved.
let readWord1 = p => {
  p.containsEsc = false
  let astral = p.ecmaVersion >= 6
  let word = ref("")
  let rec read = (~first, chunkStart) => {
    let code = fullCodeAt(p, p.pos)
    if Chars.isIdentifierChar(~astral, code) {
      p.pos = p.pos + Text.width(code)
      read(~first=false, chunkStart)
    } else {
      word := word.contents ++ Text.sub(p.input, chunkStart, p.pos)
      if code == ('\\' :> int) {
        p.containsEsc = true
        let escStart = p.pos
        p.pos = p.pos + 1
        if !isAt(p, p.pos, 'u') {
          invalidStringToken(p, p.pos, "Expecting Unicode escape sequence \\uXXXX")
        }
        p.pos = p.pos + 1
        let esc = readCodePoint(p)
        let isValid = first ? Chars.isIdentifierStart : Chars.isIdentifierChar
        if !isValid(~astral, esc) {
          invalidStringToken(p, escStart, "Invalid Unicode escape")
        }
        word := word.contents ++ Text.ofCode(esc)
        read(~first=false, p.pos)
      }
    }
  }

  read(~first=true, p.pos)
  word.contents
}

let readWord = p => {
  let word = readWord1(p)
  switch p.keywords->Set.has(word) ? Token.ofKeyword(word) : None {
  // Escaped, these two are read as names.
  | Some(In | Instanceof) if p.containsEsc => finishToken(p, ~value=word, Name)
  | Some(keyword) => finishToken(p, ~value=word, keyword)
  | None => finishToken(p, ~value=word, Name)
  }
}
