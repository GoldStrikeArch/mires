// The tokenizer: white space, comments, punctuation and words. Literals are in Literals.scala.

package acorn

trait Tokenizer:
  self: Parser =>

  import options.{ecmaVersion, inModule}

  /** Moves to the next token. `ignoreEscapeSequenceInKeyword` is set where the keyword is used as a name. */
  def next(ignoreEscapeSequenceInKeyword: Boolean = false): Unit =
    if !ignoreEscapeSequenceInKeyword && containsEsc then
      for keyword <- token.keyword do raise(start, s"Escape sequence in keyword $keyword")
    lastTokEnd = end
    lastTokStart = start
    lastTokEndLoc = endLoc
    lastTokStartLoc = startLoc
    nextToken()

  def nextToken(): Unit =
    val inTemplate = curContext == TokContext.Template
    if !inTemplate then skipSpace()
    start = pos
    startLoc = curPosition
    if pos >= input.length then finishToken(Token.Eof)
    else if inTemplate then tryReadTemplateToken()
    else readToken(fullCodeAt(pos))

  private def readToken(code: Int): Unit =
    if isIdentifierStart(code, ecmaVersion >= 6) || code == '\\' then readWord() else getTokenFromCode(code)

  def finishToken(token: Token, value: String = ""): Unit =
    end = pos
    endLoc = curPosition
    val prevType = this.token
    this.token = token
    this.value = value
    updateContext(prevType)

  // White space and comments

  /** Counts the line break that ends at the current position. */
  def startLine(): Unit =
    if options.locations then
      curLine += 1
      lineStart = pos

  private def skipBlockComment(): Unit =
    val startLoc = curPosition
    val start = pos
    pos += 2
    val end = input.indexOf("*/", pos)
    if end == -1 then raise(pos - 2, "Unterminated comment")
    pos = end + 2
    if options.locations then
      var next = nextLineBreak(input, start, pos)
      while next.isDefined do
        curLine += 1
        lineStart = next.get
        next = nextLineBreak(input, lineStart, pos)
    addComment(true, start + 2, end, start, startLoc)

  def skipLineComment(startSkip: Int): Unit =
    val start = pos
    val startLoc = curPosition
    pos += startSkip
    while pos < input.length && !isNewLine(input.charAt(pos)) do pos += 1
    addComment(false, start + startSkip, pos, start, startLoc)

  private def addComment(isBlock: Boolean, textStart: Int, textEnd: Int, start: Int, startLoc: Option[Position]): Unit =
    if options.comments then
      val loc = for start <- startLoc; end <- curPosition yield SourceLocation(start, end)
      val range = Option.when(options.ranges)(Range(start, pos))
      comments += Comment(isBlock, input.substring(textStart, textEnd), start, pos, loc, range)

  private def skipSpace(): Unit =
    var done = false
    while !done && pos < input.length do
      val code = input.charAt(pos).toInt
      if code == ' ' || code == 160 then pos += 1
      else if isNewLine(code) then
        pos += (if code == '\r' && codeAt(pos + 1) == '\n' then 2 else 1)
        startLine()
      else if code == '/' then
        codeAt(pos + 1) match
          case '*' => skipBlockComment()
          case '/' => skipLineComment(2)
          case _ => done = true
      else if code > 8 && code < 14 || isNonAsciiWhitespace(code) then pos += 1
      else done = true

  /** Skips a `<!--` or `-->` comment and reads the token after it instead. */
  private def skipHtmlComment(startSkip: Int): Unit =
    skipLineComment(startSkip)
    skipSpace()
    nextToken()

  // Punctuation

  private def finishOp(token: Token, size: Int): Unit =
    val text = input.substring(pos, pos + size)
    pos += size
    finishToken(token, text)

  private def finishPunctuation(token: Token, size: Int = 1): Unit =
    pos += size
    finishToken(token)

  private def unexpectedCharacter(code: Int): Nothing = raise(pos, s"Unexpected character '${Character.toString(code)}'")

  private def getTokenFromCode(code: Int): Unit = code match
    case '.' => readTokenDot()
    case '(' => finishPunctuation(Token.ParenL)
    case ')' => finishPunctuation(Token.ParenR)
    case ';' => finishPunctuation(Token.Semi)
    case ',' => finishPunctuation(Token.Comma)
    case '[' => finishPunctuation(Token.BracketL)
    case ']' => finishPunctuation(Token.BracketR)
    case '{' => finishPunctuation(Token.BraceL)
    case '}' => finishPunctuation(Token.BraceR)
    case ':' => finishPunctuation(Token.Colon)
    case '`' if ecmaVersion >= 6 => finishPunctuation(Token.BackQuote)
    case '0' | '1' | '2' | '3' | '4' | '5' | '6' | '7' | '8' | '9' => readNumericToken()
    case '"' | '\'' => readString(code)
    case '/' => readTokenSlash()
    case '%' | '*' => readTokenStarOrModulo(code)
    case '|' | '&' => readTokenPipeOrAmpersand(code)
    case '^' => if codeAt(pos + 1) == '=' then finishOp(Token.Assign, 2) else finishOp(Token.BitwiseXor, 1)
    case '+' | '-' => readTokenPlusOrMinus(code)
    case '<' | '>' => readTokenLessOrGreater(code)
    case '=' | '!' => readTokenEqualsOrExclamation(code)
    case '?' => readTokenQuestion()
    case '~' => finishOp(Token.Prefix, 1)
    case '#' => readTokenNumberSign()
    case _ => unexpectedCharacter(code)

  private def readTokenDot(): Unit =
    val next = codeAt(pos + 1)
    if next >= '0' && next <= '9' then readNumber(startsWithDot = true)
    else if ecmaVersion >= 6 && next == '.' && codeAt(pos + 2) == '.' then finishPunctuation(Token.Ellipsis, 3)
    else finishPunctuation(Token.Dot)

  private def readTokenSlash(): Unit =
    if exprAllowed then
      pos += 1
      readRegexp()
    else if codeAt(pos + 1) == '=' then finishOp(Token.Assign, 2)
    else finishOp(Token.Slash, 1)

  private def readTokenStarOrModulo(code: Int): Unit =
    val isPower = ecmaVersion >= 7 && code == '*' && codeAt(pos + 1) == '*'
    val size = if isPower then 2 else 1
    if codeAt(pos + size) == '=' then finishOp(Token.Assign, size + 1)
    else finishOp(if isPower then Token.StarStar else if code == '*' then Token.Star else Token.Modulo, size)

  private def readTokenPipeOrAmpersand(code: Int): Unit =
    val next = codeAt(pos + 1)
    val isPipe = code == '|'
    if next == code then
      if ecmaVersion >= 12 && codeAt(pos + 2) == '=' then finishOp(Token.Assign, 3)
      else finishOp(if isPipe then Token.LogicalOr else Token.LogicalAnd, 2)
    else if next == '=' then finishOp(Token.Assign, 2)
    else finishOp(if isPipe then Token.BitwiseOr else Token.BitwiseAnd, 1)

  private def readTokenPlusOrMinus(code: Int): Unit =
    val next = codeAt(pos + 1)
    if next == code then
      val isComment = next == '-' && !inModule && codeAt(pos + 2) == '>' && (lastTokEnd == 0 || hasLineBreak(lastTokEnd, pos))
      if isComment then skipHtmlComment(3) else finishOp(Token.IncDec, 2)
    else if next == '=' then finishOp(Token.Assign, 2)
    else finishOp(Token.PlusMin, 1)

  private def readTokenLessOrGreater(code: Int): Unit =
    val next = codeAt(pos + 1)
    if next == code then
      val size = if code == '>' && codeAt(pos + 2) == '>' then 3 else 2
      if codeAt(pos + size) == '=' then finishOp(Token.Assign, size + 1) else finishOp(Token.BitShift, size)
    else if !inModule && input.startsWith("<!--", pos) then skipHtmlComment(4)
    else finishOp(Token.Relational, if next == '=' then 2 else 1)

  private def readTokenEqualsOrExclamation(code: Int): Unit =
    val next = codeAt(pos + 1)
    if next == '=' then finishOp(Token.Equality, if codeAt(pos + 2) == '=' then 3 else 2)
    else if code == '=' && next == '>' && ecmaVersion >= 6 then finishPunctuation(Token.Arrow, 2)
    else finishOp(if code == '=' then Token.Eq else Token.Prefix, 1)

  private def readTokenQuestion(): Unit =
    val next = codeAt(pos + 1)
    val next2 = codeAt(pos + 2)
    if ecmaVersion >= 11 && next == '.' && next2 != End && (next2 < '0' || next2 > '9') then finishOp(Token.QuestionDot, 2)
    else if ecmaVersion >= 12 && next == '?' && next2 == '=' then finishOp(Token.Assign, 3)
    else if ecmaVersion >= 11 && next == '?' then finishOp(Token.Coalesce, 2)
    else finishOp(Token.Question, 1)

  private def readTokenNumberSign(): Unit =
    if ecmaVersion >= 13 && pos < input.length - 1 then
      pos += 1
      val code = fullCodeAt(pos)
      if isIdentifierStart(code) || code == '\\' then finishToken(Token.PrivateId, readWord1()) else unexpectedCharacter(code)
    else unexpectedCharacter('#')

  // Words

  /** Reads an identifier or the flags of a regular expression, with its escapes resolved. */
  def readWord1(): String =
    containsEsc = false
    var word = ""
    var first = true
    var chunkStart = pos
    val astral = ecmaVersion >= 6
    var done = false
    while !done && pos < input.length do
      val code = fullCodeAt(pos)
      if isIdentifierChar(code, astral) then pos += unitsOf(code)
      else if code == '\\' then
        containsEsc = true
        word += input.substring(chunkStart, pos)
        val escStart = pos
        pos += 1
        if codeAt(pos) != 'u' then invalidStringToken(pos, "Expecting Unicode escape sequence \\uXXXX")
        pos += 1
        val esc = readCodePoint()
        if !(if first then isIdentifierStart(esc, astral) else isIdentifierChar(esc, astral)) then
          invalidStringToken(escStart, "Invalid Unicode escape")
        word += Character.toString(esc)
        chunkStart = pos
      else done = true
      first = false
    word + input.substring(chunkStart, pos)

  private def readWord(): Unit =
    val word = readWord1()
    val token = if keywords.contains(word) then Token.ofKeyword(word) else Token.Name
    // Escaped, these two are read as names.
    val isName = containsEsc && (token == Token.In || token == Token.Instanceof)
    finishToken(if isName then Token.Name else token, word)
