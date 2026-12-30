// Character classes. A code is a UTF-16 unit or a code point; END stands for the end of the text.

package acorn

const val END = -1

private val nonAsciiIdentifierStart = Regex("[$NON_ASCII_IDENTIFIER_START_CHARS]")
private val nonAsciiIdentifier = Regex("[$NON_ASCII_IDENTIFIER_START_CHARS$NON_ASCII_IDENTIFIER_CHARS]")
private val nonAsciiWhitespace = Regex("[\\u1680\\u2000-\\u200a\\u202f\\u205f\\u3000\\ufeff]")

val lineBreak = Regex("\\r\\n?|\\n|\\u2028|\\u2029")

fun isNewLine(code: Int): Boolean = code == 10 || code == 13 || code == 0x2028 || code == 0x2029

fun isNonAsciiWhitespace(code: Int): Boolean = code >= 5760 && nonAsciiWhitespace.containsMatchIn(code.toChar().toString())

/** Linear in `code`, like acorn's: astral identifiers are assumed to be rare. */
private fun isInAstralSet(code: Int, set: IntArray): Boolean {
    var pos = 0x10000
    for (i in set.indices step 2) {
        pos += set[i]
        if (pos > code) return false
        pos += set[i + 1]
        if (pos >= code) return true
    }
    return false
}

fun isIdentifierStart(code: Int, astral: Boolean = true): Boolean = when {
    code < 65 -> code == 36
    code < 91 -> true
    code < 97 -> code == 95
    code < 123 -> true
    code <= 0xffff -> code >= 0xaa && nonAsciiIdentifierStart.containsMatchIn(code.toChar().toString())
    else -> astral && isInAstralSet(code, ASTRAL_IDENTIFIER_START_CODES)
}

fun isIdentifierChar(code: Int, astral: Boolean = true): Boolean = when {
    code < 48 -> code == 36
    code < 58 -> true
    code < 65 -> false
    code < 91 -> true
    code < 97 -> code == 95
    code < 123 -> true
    code <= 0xffff -> code >= 0xaa && nonAsciiIdentifier.containsMatchIn(code.toChar().toString())
    else -> astral && (isInAstralSet(code, ASTRAL_IDENTIFIER_START_CODES) || isInAstralSet(code, ASTRAL_IDENTIFIER_CODES))
}

fun codePointToString(code: Int): String {
    if (code <= 0xffff) return code.toChar().toString()
    val offset = code - 0x10000
    return charArrayOf(((offset shr 10) + 0xd800).toChar(), ((offset and 1023) + 0xdc00).toChar()).concatToString()
}

/** The offset after the first line break in `from..<end`, or -1. CRLF is one break. */
fun nextLineBreak(text: String, from: Int, end: Int): Int {
    for (i in from until end) {
        val code = text[i].code
        if (isNewLine(code)) return if (i < end - 1 && code == 13 && text[i + 1].code == 10) i + 2 else i + 1
    }
    return -1
}

fun lineInfo(text: String, offset: Int): Position {
    var line = 1
    var lineStart = 0
    while (true) {
        val next = nextLineBreak(text, lineStart, offset)
        if (next < 0) return Position(line, offset - lineStart)
        line++
        lineStart = next
    }
}
