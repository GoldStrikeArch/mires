// The tokenizer: white space, comments and punctuation.

open State
open Words

// White space and comments

let addComment = (p, ~isBlock, textStart, textStop, mark) =>
  if p.options.comments {
    p.comments->Array.push({
      Ast.isBlock,
      text: Text.sub(p.input, textStart, textStop),
      span: span(p, mark, p.pos, curPosition(p)),
    })
  }

let skipBlockComment = p => {
  let mark = {at: p.pos, atLoc: curPosition(p)}
  let stop = Text.findBlockCommentEnd(p.input, p.pos + 2)
  p.pos = p.pos + 2
  if stop == -1 {
    raiseAt(p, mark.at, "Unterminated comment")
  }
  p.pos = stop + 2
  if p.options.locations {
    let rec count = from => {
      let next = Chars.nextLineBreak(p.input, from, p.pos)
      if next > -1 {
        p.curLine = p.curLine + 1
        p.lineStart = next
        count(next)
      }
    }

    count(mark.at)
  }
  addComment(p, ~isBlock=true, mark.at + 2, stop, mark)
}

let skipLineComment = (p, startSkip) => {
  let mark = {at: p.pos, atLoc: curPosition(p)}
  let rec skip = () => {
    let code = codeAt(p, p.pos)
    if code != Text.endOfText && !Chars.isNewLine(code) {
      Literals.skip(p, code)
      skip()
    }
  }

  p.pos = p.pos + startSkip
  skip()
  addComment(p, ~isBlock=false, mark.at + startSkip, p.pos, mark)
}

let rec skipSpace = p => {
  let code = codeAt(p, p.pos)
  if code == 32 {
    p.pos = p.pos + 1
    skipSpace(p)
  } else if Chars.isNewLine(code) {
    Literals.skipLineBreak(p, code)
    skipSpace(p)
  } else if code == ('/' :> int) && isAt(p, p.pos + 1, '*') {
    skipBlockComment(p)
    skipSpace(p)
  } else if code == ('/' :> int) && isAt(p, p.pos + 1, '/') {
    skipLineComment(p, 2)
    skipSpace(p)
  } else if (
    (code > 8 && code < 14) || code == 160 || (code >= 5760 && IdentifierClass.isWhiteSpace(code))
  ) {
    Literals.skip(p, code)
    skipSpace(p)
  }
}

// Punctuation

let finishOp = (p, token, size) => {
  let value = Text.sub(p.input, p.pos, p.pos + size)
  p.pos = p.pos + size
  finishToken(p, ~value, token)
}

let finishPunctuation = (p, ~size=1, token) => {
  p.pos = p.pos + size
  finishToken(p, token)
}

let unexpectedCharacter = (p, code) =>
  raiseAt(p, p.pos, "Unexpected character '" ++ Text.ofCode(code) ++ "'")

let readTokenDot = p => {
  let next = codeAt(p, p.pos + 1)
  if next >= 48 && next <= 57 {
    Literals.readNumber(p, ~startsWithDot=true)
  } else if p.ecmaVersion >= 6 && isAt(p, p.pos + 1, '.') && isAt(p, p.pos + 2, '.') {
    finishPunctuation(p, ~size=3, Ellipsis)
  } else {
    finishPunctuation(p, Dot)
  }
}

let readTokenSlash = p =>
  if p.exprAllowed {
    p.pos = p.pos + 1
    Literals.readRegexp(p)
  } else if isAt(p, p.pos + 1, '=') {
    finishOp(p, Assign, 2)
  } else {
    finishOp(p, Slash, 1)
  }

let readTokenStarOrModulo = (p, char) => {
  let isPower = p.ecmaVersion >= 7 && char == '*' && isAt(p, p.pos + 1, '*')
  let size = isPower ? 2 : 1
  if isAt(p, p.pos + size, '=') {
    finishOp(p, Assign, size + 1)
  } else {
    finishOp(
      p,
      if isPower {
        StarStar
      } else if char == '*' {
        Star
      } else {
        Modulo
      },
      size,
    )
  }
}

let readTokenPipeOrAmpersand = (p, char) => {
  let isPipe = char == '|'
  if isAt(p, p.pos + 1, char) {
    if p.ecmaVersion >= 12 && isAt(p, p.pos + 2, '=') {
      finishOp(p, Assign, 3)
    } else {
      finishOp(p, isPipe ? LogicalOr : LogicalAnd, 2)
    }
  } else if isAt(p, p.pos + 1, '=') {
    finishOp(p, Assign, 2)
  } else {
    finishOp(p, isPipe ? BitwiseOr : BitwiseAnd, 1)
  }
}

let readTokenCaret = p =>
  isAt(p, p.pos + 1, '=') ? finishOp(p, Assign, 2) : finishOp(p, BitwiseXor, 1)

let readTokenEqualsOrExclamation = (p, char) =>
  if isAt(p, p.pos + 1, '=') {
    finishOp(p, Equality, isAt(p, p.pos + 2, '=') ? 3 : 2)
  } else if char == '=' && isAt(p, p.pos + 1, '>') && p.ecmaVersion >= 6 {
    finishPunctuation(p, ~size=2, Arrow)
  } else {
    finishOp(p, char == '=' ? Eq : Prefix, 1)
  }

let readTokenQuestion = p => {
  let next2 = codeAt(p, p.pos + 2)
  let isDigit = next2 >= 48 && next2 <= 57
  if p.ecmaVersion >= 11 && isAt(p, p.pos + 1, '.') && next2 != Text.endOfText && !isDigit {
    finishOp(p, QuestionDot, 2)
  } else if p.ecmaVersion >= 11 && isAt(p, p.pos + 1, '?') {
    p.ecmaVersion >= 12 && isAt(p, p.pos + 2, '=')
      ? finishOp(p, Assign, 3)
      : finishOp(p, Coalesce, 2)
  } else {
    finishOp(p, Question, 1)
  }
}

let readTokenNumberSign = p =>
  if p.ecmaVersion >= 13 && p.pos < String.length(p.input) - 1 {
    p.pos = p.pos + 1
    let code = fullCodeAt(p, p.pos)
    Chars.isIdentifierStart(code) || code == ('\\' :> int)
      ? finishToken(p, ~value=readWord1(p), PrivateId)
      : unexpectedCharacter(p, code)
  } else {
    unexpectedCharacter(p, ('#' :> int))
  }

// These two may find an HTML-like comment, and then read the token after it.

let rec readTokenPlusOrMinus = (p, char) =>
  if isAt(p, p.pos + 1, char) {
    if (
      char == '-' &&
      !p.inModule &&
      isAt(p, p.pos + 2, '>') &&
      (p.lastTokStop == 0 || hasLineBreakBetween(p, p.lastTokStop, p.pos))
    ) {
      skipHtmlComment(p, 3)
    } else {
      finishOp(p, IncDec, 2)
    }
  } else if isAt(p, p.pos + 1, '=') {
    finishOp(p, Assign, 2)
  } else {
    finishOp(p, PlusMin, 1)
  }

and readTokenLessOrGreater = (p, char) =>
  if isAt(p, p.pos + 1, char) {
    let size = char == '>' && isAt(p, p.pos + 2, '>') ? 3 : 2
    isAt(p, p.pos + size, '=') ? finishOp(p, Assign, size + 1) : finishOp(p, BitShift, size)
  } else if !p.inModule && p.input->String.startsWithFrom("<!--", p.pos) {
    skipHtmlComment(p, 4)
  } else {
    finishOp(p, Relational, isAt(p, p.pos + 1, '=') ? 2 : 1)
  }

and skipHtmlComment = (p, startSkip) => {
  skipLineComment(p, startSkip)
  skipSpace(p)
  nextToken(p)
}

and readTokenFromCode = (p, code) =>
  if code > 126 {
    unexpectedCharacter(p, code)
  } else {
    switch Text.toChar(code) {
    | '.' => readTokenDot(p)
    | '(' => finishPunctuation(p, ParenL)
    | ')' => finishPunctuation(p, ParenR)
    | ';' => finishPunctuation(p, Semi)
    | ',' => finishPunctuation(p, Comma)
    | '[' => finishPunctuation(p, BracketL)
    | ']' => finishPunctuation(p, BracketR)
    | '{' => finishPunctuation(p, BraceL)
    | '}' => finishPunctuation(p, BraceR)
    | ':' => finishPunctuation(p, Colon)
    | '`' if p.ecmaVersion >= 6 => finishPunctuation(p, BackQuote)
    | '0' .. '9' => Literals.readNumericToken(p)
    | '"' | '\'' => Literals.readString(p, code)
    | '/' => readTokenSlash(p)
    | ('%' | '*') as char => readTokenStarOrModulo(p, char)
    | ('|' | '&') as char => readTokenPipeOrAmpersand(p, char)
    | '^' => readTokenCaret(p)
    | ('+' | '-') as char => readTokenPlusOrMinus(p, char)
    | ('<' | '>') as char => readTokenLessOrGreater(p, char)
    | ('=' | '!') as char => readTokenEqualsOrExclamation(p, char)
    | '?' => readTokenQuestion(p)
    | '~' => finishOp(p, Prefix, 1)
    | '#' => readTokenNumberSign(p)
    | _ => unexpectedCharacter(p, code)
    }
  }

and nextToken = p => {
  let inTemplate = Context.current(p) == Template
  if !inTemplate {
    skipSpace(p)
  }
  p.start = p.pos
  if p.options.locations {
    p.startLoc = curPosition(p)
  }
  let code = fullCodeAt(p, p.pos)
  if code == Text.endOfText {
    finishToken(p, Eof)
  } else if inTemplate {
    Literals.readTemplateToken(p)
  } else if Chars.isIdentifierStart(~astral=p.ecmaVersion >= 6, code) || code == ('\\' :> int) {
    readWord(p)
  } else {
    readTokenFromCode(p, code)
  }
}

// Moving on

// `keywordIsName` is set where the current keyword is used as a name.
let next = (~keywordIsName=false, p) => {
  switch Token.keyword(p.token) {
  | Some(keyword) if p.containsEsc && !keywordIsName =>
    raiseAt(p, p.start, "Escape sequence in keyword " ++ keyword)
  | _ => ()
  }
  p.lastTokStop = p.stop
  p.lastTokStart = p.start
  p.lastTokStopLoc = p.stopLoc
  p.lastTokStartLoc = p.startLoc
  nextToken(p)
}

let eat = (p, token) =>
  p.token == token && {
      next(p)
      true
    }

let expect = (p, token) =>
  if !eat(p, token) {
    unexpected(p)
  }

let eatContextual = (p, name) =>
  isContextual(p, name) && {
    next(p)
    true
  }

let expectContextual = (p, name) =>
  if !eatContextual(p, name) {
    unexpected(p)
  }
let semicolon = p =>
  if !(eat(p, Semi) || canInsertSemicolon(p)) {
    unexpected(p)
  }

// Whether a list ends after a trailing comma; also eats the closing token.
let afterTrailingComma = (p, close) => eat(p, close)
