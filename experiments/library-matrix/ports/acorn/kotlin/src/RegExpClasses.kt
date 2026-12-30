// The regular expression validator: character classes, their set notation and class escapes.

package acorn

/** What a class construct can match: nothing was eaten, single characters, or other strings too. */
enum class CharSet { NONE, OK, STRING }

/** The value of an atom that stands for more than one character. */
private const val CLASS = -1.0

// Class escapes

/** Eats `d`, `p{..}` and the like after a backslash. */
fun RegExpValidator.eatCharacterClassEscape(): CharSet {
    val code = current()
    if (isOneOf(code, "dDsSwW")) {
        eatValue(-1)
        return CharSet.OK
    }
    if (!switchU || ecmaVersion < 9 || !isOneOf(code, "pP")) return CharSet.NONE
    eatValue(-1)
    if (eat('{')) {
        val result = eatUnicodePropertyValueExpression()
        if (result != CharSet.NONE && eat('}')) {
            if (code == 'P'.code && result == CharSet.STRING) raise("Invalid property name")
            return result
        }
    }
    raise("Invalid property name")
}

/** Eats `name=value`, or a lone name or general category. */
private fun RegExpValidator.eatUnicodePropertyValueExpression(): CharSet {
    val start = pos
    val name = eatPropertyName { isControlLetter(it) || it == '_'.code }
    if (name.isNotEmpty() && eat('=')) {
        val value = eatPropertyValue()
        if (value.isNotEmpty()) {
            when (isPropertyValue(name, value, ecmaVersion)) {
                true -> return CharSet.OK
                false -> raise("Invalid property value")
                null -> raise("Invalid property name")
            }
        }
    }
    pos = start
    val nameOrValue = eatPropertyValue()
    if (nameOrValue.isEmpty()) return CharSet.NONE
    if (isBinaryProperty(nameOrValue, ecmaVersion)) return CharSet.OK
    if (switchV && isPropertyOfStrings(nameOrValue, ecmaVersion)) return CharSet.STRING
    raise("Invalid property name")
}

private fun RegExpValidator.eatPropertyValue(): String =
    eatPropertyName { isControlLetter(it) || isDecimalDigit(it) || it == '_'.code }

private inline fun RegExpValidator.eatPropertyName(isAllowed: (Int) -> Boolean): String {
    var name = ""
    while (isAllowed(current())) {
        name += codePointToString(current())
        advance()
    }
    return name
}

// Classes

fun RegExpValidator.eatCharacterClass(): Boolean {
    if (!eat('[')) return false
    val negate = eat('^')
    val result = classContents()
    if (!eat(']')) raise("Unterminated character class")
    if (negate && result == CharSet.STRING) raise("Negated character class may contain strings")
    return true
}

private fun RegExpValidator.classContents(): CharSet {
    if (current() == ']'.code) return CharSet.OK
    if (switchV) return classSetExpression()
    nonEmptyClassRanges()
    return CharSet.OK
}

private fun RegExpValidator.nonEmptyClassRanges() {
    while (eatClassAtom()) {
        val left = lastIntValue
        if (eat('-') && eatClassAtom()) {
            val right = lastIntValue
            if (switchU && (left == CLASS || right == CLASS)) raise("Invalid character class")
            if (left != CLASS && right != CLASS && left > right) raise("Range out of order in character class")
        }
    }
}

private fun RegExpValidator.eatClassAtom(): Boolean {
    val start = pos
    if (eat('\\')) {
        if (eatClassEscape()) return true
        if (switchU) {
            // Make the same message as V8.
            raise(if (isOneOf(current(), "c01234567")) "Invalid class escape" else "Invalid escape")
        }
        pos = start
    }
    val code = current()
    return code != END && code != ']'.code && eatValue(code)
}

private fun RegExpValidator.eatClassEscape(): Boolean {
    val start = pos
    if (current() == 'b'.code) return eatValue(0x08)
    if (switchU && current() == '-'.code) return eatValue('-'.code)
    if (!switchU && eat('c')) {
        // `\c` takes digits and the underscore only in a class.
        val code = current()
        if (isDecimalDigit(code) || code == '_'.code) return eatValue(code % 0x20)
        pos = start
    }
    return eatCharacterClassEscape() != CharSet.NONE || eatCharacterEscape()
}

// Set notation, with the `v` flag

private const val INVALID_CHARACTER = "Invalid character in character class"

private fun RegExpValidator.classSetExpression(): CharSet {
    var result = CharSet.OK
    if (!eatClassSetRange()) {
        val first = eatClassSetOperand()
        if (first == CharSet.NONE) raise(INVALID_CHARACTER)
        if (first == CharSet.STRING) result = CharSet.STRING
        val start = pos
        while (eatChars('&', '&')) {
            val operand = if (current() == '&'.code) CharSet.NONE else eatClassSetOperand()
            if (operand == CharSet.NONE) raise(INVALID_CHARACTER)
            if (operand != CharSet.STRING) result = CharSet.OK
        }
        if (start != pos) return result
        while (eatChars('-', '-')) {
            if (eatClassSetOperand() == CharSet.NONE) raise(INVALID_CHARACTER)
        }
        if (start != pos) return result
    }
    while (true) {
        if (eatClassSetRange()) continue
        val operand = eatClassSetOperand()
        if (operand == CharSet.NONE) return result
        if (operand == CharSet.STRING) result = CharSet.STRING
    }
}

private fun RegExpValidator.eatClassSetRange(): Boolean {
    val start = pos
    if (eatClassSetCharacter()) {
        val left = lastIntValue
        if (eat('-') && eatClassSetCharacter()) {
            if (left > lastIntValue) raise("Range out of order in character class")
            return true
        }
        pos = start
    }
    return false
}

private fun RegExpValidator.eatClassSetOperand(): CharSet {
    if (eatClassSetCharacter()) return CharSet.OK
    val result = eatClassStringDisjunction()
    return if (result != CharSet.NONE) result else eatNestedClass()
}

private fun RegExpValidator.eatNestedClass(): CharSet {
    val start = pos
    if (eat('[')) {
        val negate = eat('^')
        val result = classContents()
        if (eat(']')) {
            if (negate && result == CharSet.STRING) raise("Negated character class may contain strings")
            return result
        }
        pos = start
    }
    if (eat('\\')) {
        val result = eatCharacterClassEscape()
        if (result != CharSet.NONE) return result
        pos = start
    }
    return CharSet.NONE
}

/** Eats `\q{abc|d}`. */
private fun RegExpValidator.eatClassStringDisjunction(): CharSet {
    val start = pos
    if (eatChars('\\', 'q')) {
        if (!eat('{')) raise("Invalid escape")
        var result = classString()
        while (eat('|')) {
            if (classString() == CharSet.STRING) result = CharSet.STRING
        }
        if (eat('}')) return result
        pos = start
    }
    return CharSet.NONE
}

private fun RegExpValidator.classString(): CharSet {
    var count = 0
    while (eatClassSetCharacter()) count++
    return if (count == 1) CharSet.OK else CharSet.STRING
}

private fun RegExpValidator.eatClassSetCharacter(): Boolean {
    val start = pos
    if (eat('\\')) {
        if (eatCharacterEscape()) return true
        if (isOneOf(current(), "!#%&,-:;<=>@`~")) return eatValue(current())
        if (current() == 'b'.code) return eatValue(0x08)
        pos = start
        return false
    }
    val code = current()
    if (code == END || code == lookahead() && isOneOf(code, "!#$%&*+,.:;<=>?@^`~")) return false
    return !isOneOf(code, "()-/[\\]{|}") && eatValue(code)
}
