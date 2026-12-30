// The tokenizer's number, string, template and regular expression literals.

package acorn

/** Thrown for a malformed escape inside a template, which is only an error if the template is untagged. */
private object InvalidTemplateEscape : Exception() {
    private fun readResolve(): Any = InvalidTemplateEscape
}

// Numbers

/**
 * Reads digits of the radix: `len` of them if given, otherwise as many as there are, with
 * separators. Returns null if there are too few.
 */
private fun Parser.readInt(radix: Int, len: Int? = null, maybeLegacyOctalNumericLiteral: Boolean = false): Double? {
    val allowSeparators = ecmaVersion >= 12 && len == null
    val isLegacyOctalNumericLiteral = maybeLegacyOctalNumericLiteral && codeAt(pos) == 48
    val start = pos
    var total = 0.0
    var lastCode = 0
    while (len == null || pos - start < len) {
        val code = codeAt(pos)
        if (allowSeparators && code == '_'.code) {
            if (isLegacyOctalNumericLiteral) raise(pos, "Numeric separator is not allowed in legacy octal numeric literals")
            if (lastCode == '_'.code) raise(pos, "Numeric separator must be exactly one underscore")
            if (pos == start) raise(pos, "Numeric separator is not allowed at the first of digits")
            lastCode = code
            pos++
            continue
        }
        val digit = when {
            code >= 97 -> code - 97 + 10
            code >= 65 -> code - 65 + 10
            code >= 48 && code <= 57 -> code - 48
            else -> radix
        }
        if (digit >= radix) break
        lastCode = code
        total = total * radix + digit
        pos++
    }
    if (allowSeparators && lastCode == '_'.code) raise(pos - 1, "Numeric separator is not allowed at the last of digits")
    return if (pos == start || len != null && pos - start != len) null else total
}

fun Parser.readNumericToken() {
    val next = if (codeAt(pos) == 48) codeAt(pos + 1) else END
    when {
        next == 'x'.code || next == 'X'.code -> readRadixNumber(16)
        ecmaVersion >= 6 && (next == 'o'.code || next == 'O'.code) -> readRadixNumber(8)
        ecmaVersion >= 6 && (next == 'b'.code || next == 'B'.code) -> readRadixNumber(2)
        else -> readNumber(false)
    }
}

private fun Parser.finishNumber(value: LiteralValue) {
    literal = value
    finishToken(Token.NUM)
}

private fun Parser.readBigInt(start: Int): LiteralValue {
    val value = BigIntValue(bigIntDigits(input.substring(start, pos).replace("_", "")))
    pos++
    return value
}

private fun Parser.checkNumberEnd() {
    if (isIdentifierStart(fullCodeAt(pos))) raise(pos, "Identifier directly after number")
}

private fun Parser.readRadixNumber(radix: Int) {
    val start = pos
    pos += 2
    val number = readInt(radix) ?: raise(this.start + 2, "Expected number in radix $radix")
    if (ecmaVersion >= 11 && codeAt(pos) == 'n'.code) {
        finishNumber(readBigInt(start))
    } else {
        checkNumberEnd()
        finishNumber(NumberValue(number))
    }
}

fun Parser.readNumber(startsWithDot: Boolean) {
    val start = pos
    if (!startsWithDot && readInt(10, maybeLegacyOctalNumericLiteral = true) == null) raise(start, "Invalid number")
    var octal = pos - start >= 2 && input[start] == '0'
    if (octal && strict) raise(start, "Invalid number")
    var next = codeAt(pos)
    if (!octal && !startsWithDot && ecmaVersion >= 11 && next == 'n'.code) {
        val value = readBigInt(start)
        checkNumberEnd()
        finishNumber(value)
        return
    }
    if (octal && input.substring(start, pos).any { it == '8' || it == '9' }) octal = false
    if (next == '.'.code && !octal) {
        pos++
        readInt(10)
        next = codeAt(pos)
    }
    if ((next == 'E'.code || next == 'e'.code) && !octal) {
        pos++
        next = codeAt(pos)
        if (next == '+'.code || next == '-'.code) pos++
        if (readInt(10) == null) raise(start, "Invalid number")
    }
    checkNumberEnd()
    val text = input.substring(start, pos)
    finishNumber(NumberValue(if (octal) parseInt(text, 8) else text.replace("_", "").toDouble()))
}

// Strings

/** Reads the digits of a `\u` escape, with or without braces. */
fun Parser.readCodePoint(): Int {
    if (codeAt(pos) != '{'.code) return readHexChar(4).toInt()
    if (ecmaVersion < 6) unexpected()
    val codePos = ++pos
    val code = readHexChar(input.indexOf('}', pos) - pos)
    pos++
    if (code > 0x10ffff) invalidStringToken(codePos, "Code point out of bounds")
    return code.toInt()
}

fun Parser.readString(quote: Int) {
    var out = ""
    var chunkStart = ++pos
    while (true) {
        val code = codeAt(pos)
        if (code == END) raise(start, "Unterminated string constant")
        if (code == quote) break
        if (code == '\\'.code) {
            out += input.substring(chunkStart, pos)
            out += readEscapedChar(false)
            chunkStart = pos
        } else if (code == 0x2028 || code == 0x2029) {
            if (ecmaVersion < 10) raise(start, "Unterminated string constant")
            pos++
            startLine()
        } else {
            if (isNewLine(code)) raise(start, "Unterminated string constant")
            pos++
        }
    }
    out += input.substring(chunkStart, pos++)
    literal = StringValue(out)
    finishToken(Token.STRING, out)
}

/** Raises a syntax error, or in a template a failure that only untagged templates report. */
fun Parser.invalidStringToken(position: Int, message: String): Nothing {
    if (inTemplateElement && ecmaVersion >= 9) throw InvalidTemplateEscape
    raise(position, message)
}

private fun Parser.readEscapedChar(inTemplate: Boolean): String {
    val code = codeAt(++pos)
    pos++
    // The literal is unterminated.
    if (code == END) return ""
    val char = code.toChar()
    when (char) {
        'n' -> return "\n"
        'r' -> return "\r"
        'x' -> return readHexChar(2).toInt().toChar().toString()
        'u' -> return codePointToString(readCodePoint())
        't' -> return "\t"
        'b' -> return "\b"
        'v' -> return "\u000b"
        'f' -> return "\u000c"
        '8', '9' -> {
            if (strict) invalidStringToken(pos - 1, "Invalid escape sequence")
            if (inTemplate) invalidStringToken(pos - 1, "Invalid escape sequence in template string")
        }
        in '0'..'7' -> return readOctalEscape(inTemplate)
        else -> if (isNewLine(code)) {
            if (char == '\r' && codeAt(pos) == 10) pos++
            startLine()
            return ""
        }
    }
    return char.toString()
}

/** Reads up to three octal digits, of which the first is already consumed, up to `\377`. */
private fun Parser.readOctalEscape(inTemplate: Boolean): String {
    var octalStr = input.substring(pos - 1, minOf(pos + 2, input.length)).takeWhile { it in '0'..'7' }
    var octal = octalStr.toInt(8)
    if (octal > 255) {
        octalStr = octalStr.dropLast(1)
        octal = octalStr.toInt(8)
    }
    pos += octalStr.length - 1
    val next = codeAt(pos)
    if ((octalStr != "0" || next == '8'.code || next == '9'.code) && (strict || inTemplate)) {
        invalidStringToken(
            pos - 1 - octalStr.length,
            if (inTemplate) "Octal literal in template string" else "Octal literal in strict mode",
        )
    }
    return octal.toChar().toString()
}

private fun Parser.readHexChar(len: Int): Double {
    val codePos = pos
    return readInt(16, len) ?: invalidStringToken(codePos, "Bad character escape sequence")
}

// Templates

fun Parser.tryReadTemplateToken() {
    inTemplateElement = true
    try {
        readTemplateToken()
    } catch (_: InvalidTemplateEscape) {
        readInvalidTemplateToken()
    }
    inTemplateElement = false
}

private fun Parser.readTemplateToken() {
    var out = ""
    var chunkStart = pos
    while (true) {
        val code = codeAt(pos)
        if (code == END) raise(start, "Unterminated template")
        if (code == '`'.code || code == '$'.code && codeAt(pos + 1) == '{'.code) {
            if (pos == start && (type == Token.TEMPLATE || type == Token.INVALID_TEMPLATE)) {
                pos += if (code == '$'.code) 2 else 1
                finishToken(if (code == '$'.code) Token.DOLLAR_BRACE_L else Token.BACK_QUOTE)
                return
            }
            out += input.substring(chunkStart, pos)
            finishToken(Token.TEMPLATE, out)
            return
        }
        if (code == '\\'.code) {
            out += input.substring(chunkStart, pos)
            out += readEscapedChar(true)
            chunkStart = pos
        } else if (isNewLine(code)) {
            out += input.substring(chunkStart, pos)
            pos++
            if (code == 13 && codeAt(pos) == 10) pos++
            out += if (code == 13) "\n" else code.toChar().toString()
            startLine()
            chunkStart = pos
        } else {
            pos++
        }
    }
}

/** Skips to the end of a template element with a malformed escape. */
private fun Parser.readInvalidTemplateToken() {
    while (pos < input.length) {
        val char = input[pos]
        if (char == '`' || char == '$' && codeAt(pos + 1) == '{'.code) {
            finishToken(Token.INVALID_TEMPLATE, input.substring(start, pos))
            return
        }
        if (char == '\\') {
            pos++
        } else if (isNewLine(char.code)) {
            if (char == '\r' && codeAt(pos + 1) == 10) pos++
            curLine++
            lineStart = pos + 1
        }
        pos++
    }
    raise(start, "Unterminated template")
}

// Regular expressions

/** Reads a regular expression literal after its opening slash. */
fun Parser.readRegexp() {
    var escaped = false
    var inClass = false
    val start = pos
    while (true) {
        if (pos >= input.length || isNewLine(input[pos].code)) raise(start, "Unterminated regular expression")
        val char = input[pos]
        if (escaped) {
            escaped = false
        } else {
            if (char == '[') inClass = true
            else if (char == ']') inClass = false
            else if (char == '/' && !inClass) break
            escaped = char == '\\'
        }
        pos++
    }
    val pattern = input.substring(start, pos)
    pos++
    val flagsStart = pos
    val flags = readWord1()
    if (containsEsc) unexpected(flagsStart)
    try {
        RegExpValidator(pattern, flags, ecmaVersion).validate()
    } catch (error: RegExpError) {
        raise(start, error.message)
    }
    literal = RegExpValue(pattern, flags, isHostRegExp(pattern, flags))
    finishToken(Token.REGEXP)
}
