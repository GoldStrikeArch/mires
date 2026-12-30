// The tokenizer: white space, comments, punctuation and words. Literals are in Literals.kt.

package acorn

/** Moves to the next token. `ignoreEscapeSequenceInKeyword` is set where the keyword is used as a name. */
fun Parser.next(ignoreEscapeSequenceInKeyword: Boolean = false) {
    if (!ignoreEscapeSequenceInKeyword && type.keyword != null && containsEsc) {
        raise(start, "Escape sequence in keyword ${type.keyword}")
    }
    lastTokEnd = end
    lastTokStart = start
    lastTokEndLoc = endLoc
    lastTokStartLoc = startLoc
    nextToken()
}

fun Parser.nextToken() {
    val inTemplate = curContext() == TokContext.TEMPLATE
    if (!inTemplate) skipSpace()
    start = pos
    if (options.locations) startLoc = curPosition()
    when {
        pos >= input.length -> finishToken(Token.EOF)
        inTemplate -> tryReadTemplateToken()
        else -> readToken(fullCodeAt(pos))
    }
}

private fun Parser.readToken(code: Int) {
    if (isIdentifierStart(code, ecmaVersion >= 6) || code == '\\'.code) readWord() else getTokenFromCode(code)
}

fun Parser.finishToken(type: Token, value: String? = null) {
    end = pos
    if (options.locations) endLoc = curPosition()
    val prevType = this.type
    this.type = type
    this.value = value
    updateContext(prevType)
}

// White space and comments

/** Counts the line break that ends at the current position. */
fun Parser.startLine() {
    if (options.locations) {
        curLine++
        lineStart = pos
    }
}

private fun Parser.skipBlockComment() {
    val startLoc = curPosition()
    val start = pos
    pos += 2
    val end = input.indexOf("*/", pos)
    if (end == -1) raise(pos - 2, "Unterminated comment")
    pos = end + 2
    if (options.locations) {
        var from = start
        while (true) {
            val nextBreak = nextLineBreak(input, from, pos)
            if (nextBreak == -1) break
            curLine++
            from = nextBreak
            lineStart = nextBreak
        }
    }
    addComment(true, start + 2, end, start, startLoc)
}

fun Parser.skipLineComment(startSkip: Int) {
    val start = pos
    val startLoc = curPosition()
    pos += startSkip
    while (pos < input.length && !isNewLine(input[pos].code)) pos++
    addComment(false, start + startSkip, pos, start, startLoc)
}

private fun Parser.addComment(isBlock: Boolean, textStart: Int, textEnd: Int, start: Int, startLoc: Position?) {
    if (!options.comments) return
    val endLoc = curPosition()
    val loc = if (startLoc != null && endLoc != null) SourceLocation(startLoc, endLoc) else null
    val range = if (options.ranges) Range(start, pos) else null
    comments.add(Comment(isBlock, input.substring(textStart, textEnd), start, pos, loc, range))
}

private fun Parser.skipSpace() {
    while (pos < input.length) {
        val code = input[pos].code
        when {
            code == ' '.code || code == 160 -> pos++
            isNewLine(code) -> {
                pos += if (code == 13 && codeAt(pos + 1) == 10) 2 else 1
                startLine()
            }
            code == '/'.code -> when (codeAt(pos + 1)) {
                '*'.code -> skipBlockComment()
                '/'.code -> skipLineComment(2)
                else -> return
            }
            code > 8 && code < 14 || isNonAsciiWhitespace(code) -> pos++
            else -> return
        }
    }
}

/** Skips a `<!--` or `-->` comment and reads the token after it instead. */
private fun Parser.skipHtmlComment(startSkip: Int) {
    skipLineComment(startSkip)
    skipSpace()
    nextToken()
}

// Punctuation

private fun Parser.finishOp(type: Token, size: Int) {
    val text = input.substring(pos, pos + size)
    pos += size
    finishToken(type, text)
}

private fun Parser.finishPunctuation(type: Token, size: Int = 1) {
    pos += size
    finishToken(type)
}

private fun Parser.unexpectedCharacter(code: Int): Nothing = raise(pos, "Unexpected character '${codePointToString(code)}'")

private fun Parser.getTokenFromCode(code: Int) {
    if (code > 126) unexpectedCharacter(code)
    when (code.toChar()) {
        '.' -> readTokenDot()
        '(' -> finishPunctuation(Token.PAREN_L)
        ')' -> finishPunctuation(Token.PAREN_R)
        ';' -> finishPunctuation(Token.SEMI)
        ',' -> finishPunctuation(Token.COMMA)
        '[' -> finishPunctuation(Token.BRACKET_L)
        ']' -> finishPunctuation(Token.BRACKET_R)
        '{' -> finishPunctuation(Token.BRACE_L)
        '}' -> finishPunctuation(Token.BRACE_R)
        ':' -> finishPunctuation(Token.COLON)
        '`' -> if (ecmaVersion >= 6) finishPunctuation(Token.BACK_QUOTE) else unexpectedCharacter(code)
        in '0'..'9' -> readNumericToken()
        '"', '\'' -> readString(code)
        '/' -> readTokenSlash()
        '%', '*' -> readTokenStarOrModulo(code)
        '|', '&' -> readTokenPipeOrAmpersand(code)
        '^' -> if (codeAt(pos + 1) == '='.code) finishOp(Token.ASSIGN, 2) else finishOp(Token.BITWISE_XOR, 1)
        '+', '-' -> readTokenPlusOrMinus(code)
        '<', '>' -> readTokenLessOrGreater(code)
        '=', '!' -> readTokenEqualsOrExclamation(code)
        '?' -> readTokenQuestion()
        '~' -> finishOp(Token.PREFIX, 1)
        '#' -> readTokenNumberSign()
        else -> unexpectedCharacter(code)
    }
}

private fun Parser.readTokenDot() {
    val next = codeAt(pos + 1)
    when {
        next >= 48 && next <= 57 -> readNumber(true)
        ecmaVersion >= 6 && next == '.'.code && codeAt(pos + 2) == '.'.code -> finishPunctuation(Token.ELLIPSIS, 3)
        else -> finishPunctuation(Token.DOT)
    }
}

private fun Parser.readTokenSlash() {
    if (exprAllowed) {
        pos++
        readRegexp()
    } else if (codeAt(pos + 1) == '='.code) {
        finishOp(Token.ASSIGN, 2)
    } else {
        finishOp(Token.SLASH, 1)
    }
}

private fun Parser.readTokenStarOrModulo(code: Int) {
    var size = 1
    var type = if (code == '*'.code) Token.STAR else Token.MODULO
    if (ecmaVersion >= 7 && code == '*'.code && codeAt(pos + 1) == '*'.code) {
        size = 2
        type = Token.STAR_STAR
    }
    if (codeAt(pos + size) == '='.code) finishOp(Token.ASSIGN, size + 1) else finishOp(type, size)
}

private fun Parser.readTokenPipeOrAmpersand(code: Int) {
    val next = codeAt(pos + 1)
    val isPipe = code == '|'.code
    when {
        next == code && ecmaVersion >= 12 && codeAt(pos + 2) == '='.code -> finishOp(Token.ASSIGN, 3)
        next == code -> finishOp(if (isPipe) Token.LOGICAL_OR else Token.LOGICAL_AND, 2)
        next == '='.code -> finishOp(Token.ASSIGN, 2)
        else -> finishOp(if (isPipe) Token.BITWISE_OR else Token.BITWISE_AND, 1)
    }
}

private fun Parser.readTokenPlusOrMinus(code: Int) {
    val next = codeAt(pos + 1)
    if (next == code) {
        val isComment = next == '-'.code && !inModule && codeAt(pos + 2) == '>'.code &&
            (lastTokEnd == 0 || hasLineBreak(lastTokEnd, pos))
        if (isComment) skipHtmlComment(3) else finishOp(Token.INC_DEC, 2)
    } else if (next == '='.code) {
        finishOp(Token.ASSIGN, 2)
    } else {
        finishOp(Token.PLUS_MIN, 1)
    }
}

private fun Parser.readTokenLessOrGreater(code: Int) {
    val next = codeAt(pos + 1)
    if (next == code) {
        val size = if (code == '>'.code && codeAt(pos + 2) == '>'.code) 3 else 2
        if (codeAt(pos + size) == '='.code) finishOp(Token.ASSIGN, size + 1) else finishOp(Token.BIT_SHIFT, size)
    } else if (!inModule && input.startsWith("<!--", pos)) {
        skipHtmlComment(4)
    } else {
        finishOp(Token.RELATIONAL, if (next == '='.code) 2 else 1)
    }
}

private fun Parser.readTokenEqualsOrExclamation(code: Int) {
    val next = codeAt(pos + 1)
    when {
        next == '='.code -> finishOp(Token.EQUALITY, if (codeAt(pos + 2) == '='.code) 3 else 2)
        code == '='.code && next == '>'.code && ecmaVersion >= 6 -> finishPunctuation(Token.ARROW, 2)
        else -> finishOp(if (code == '='.code) Token.EQ else Token.PREFIX, 1)
    }
}

private fun Parser.readTokenQuestion() {
    val next = codeAt(pos + 1)
    val next2 = codeAt(pos + 2)
    when {
        ecmaVersion >= 11 && next == '.'.code && next2 != END && (next2 < 48 || next2 > 57) -> finishOp(Token.QUESTION_DOT, 2)
        ecmaVersion >= 12 && next == '?'.code && next2 == '='.code -> finishOp(Token.ASSIGN, 3)
        ecmaVersion >= 11 && next == '?'.code -> finishOp(Token.COALESCE, 2)
        else -> finishOp(Token.QUESTION, 1)
    }
}

private fun Parser.readTokenNumberSign() {
    var code = '#'.code
    if (ecmaVersion >= 13 && pos < input.length - 1) {
        pos++
        code = fullCodeAt(pos)
        if (isIdentifierStart(code) || code == '\\'.code) {
            finishToken(Token.PRIVATE_ID, readWord1())
            return
        }
    }
    unexpectedCharacter(code)
}

// Words

/** Reads an identifier or the flags of a regular expression, with its escapes resolved. */
fun Parser.readWord1(): String {
    containsEsc = false
    var word = ""
    var first = true
    var chunkStart = pos
    val astral = ecmaVersion >= 6
    while (pos < input.length) {
        val code = fullCodeAt(pos)
        if (isIdentifierChar(code, astral)) {
            pos += if (code <= 0xffff) 1 else 2
        } else if (code == '\\'.code) {
            containsEsc = true
            word += input.substring(chunkStart, pos)
            val escStart = pos
            pos++
            if (codeAt(pos) != 'u'.code) invalidStringToken(pos, "Expecting Unicode escape sequence \\uXXXX")
            pos++
            val esc = readCodePoint()
            if (!(if (first) isIdentifierStart(esc, astral) else isIdentifierChar(esc, astral))) {
                invalidStringToken(escStart, "Invalid Unicode escape")
            }
            word += codePointToString(esc)
            chunkStart = pos
        } else {
            break
        }
        first = false
    }
    return word + input.substring(chunkStart, pos)
}

private fun Parser.readWord() {
    val word = readWord1()
    val keyword = if (word in keywords) Token.ofKeyword(word) else null
    val isKeyword = keyword != null && (!containsEsc || keyword != Token.IN && keyword != Token.INSTANCEOF)
    finishToken(if (isKeyword) keyword else Token.NAME, word)
}
