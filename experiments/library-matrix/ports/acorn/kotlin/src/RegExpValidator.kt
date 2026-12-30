// The regular expression validator: disjunctions, terms, groups and escapes. Character classes are
// in RegExpClasses.kt.

package acorn

class RegExpError(override val message: String) : Exception(message)

/** An alternative of a disjunction. Groups of the same name must be in alternatives that exclude each other. */
private class BranchId(val parent: BranchId?) {
    /** The last branch that `isSeparatedFrom` was asked about below this one. */
    private var mark: BranchId? = null

    /** Whether the branches are different alternatives of one disjunction, or inside such. */
    fun isSeparatedFrom(other: BranchId): Boolean {
        var branch: BranchId? = this
        while (branch != null) {
            branch.mark = this
            branch = branch.parent
        }
        var scan: BranchId? = other
        while (scan != null) {
            if (scan.mark === this) return scan !== other && scan !== this
            scan = scan.parent
        }
        return other !== this
    }
}

class RegExpValidator(private val source: String, private val flags: String, val ecmaVersion: Int) {
    /** The `v` flag. */
    val switchV = 'v' in flags && ecmaVersion >= 15

    /** Whether the pattern is a sequence of code points, not of UTF-16 units. */
    val switchU = switchV || 'u' in flags && ecmaVersion >= 6

    /** Whether `\k` is always a reference to a named group. */
    private var switchN = switchV || 'u' in flags && ecmaVersion >= 9

    var pos = 0
    var lastIntValue = 0.0
    var lastStringValue = ""
    private var lastAssertionIsQuantifiable = false
    private var numCapturingParens = 0
    private var maxBackReference = 0.0
    private val groupNames = mutableMapOf<String, MutableList<BranchId?>>()
    private val backReferenceNames = mutableListOf<String>()
    private var branchId: BranchId? = null

    fun validate() {
        validateFlags()
        pattern()
        // A named group turns `\k` into a reference everywhere in the pattern.
        if (!switchN && ecmaVersion >= 9 && groupNames.isNotEmpty()) {
            switchN = true
            pattern()
        }
    }

    private fun validateFlags() {
        val validFlags = "gim" + (if (ecmaVersion >= 6) "uy" else "") + (if (ecmaVersion >= 9) "s" else "") +
            (if (ecmaVersion >= 13) "d" else "") + (if (ecmaVersion >= 15) "v" else "")
        for (i in flags.indices) {
            if (flags[i] !in validFlags) throw RegExpError("Invalid regular expression flag")
            if (flags.indexOf(flags[i], i + 1) > -1) throw RegExpError("Duplicate regular expression flag")
        }
        if (ecmaVersion >= 15 && 'u' in flags && 'v' in flags) throw RegExpError("Invalid regular expression flag")
    }

    fun raise(message: String): Nothing = throw RegExpError("Invalid regular expression: /$source/: $message")

    // Characters. `forceU` reads code points even without the `u` flag.

    private fun at(i: Int, forceU: Boolean = false): Int {
        if (i >= source.length) return END
        val code = source[i].code
        if (!(forceU || switchU) || code <= 0xd7ff || code >= 0xe000 || i + 1 >= source.length) return code
        val next = source[i + 1].code
        return if (next in 0xdc00..0xdfff) (code shl 10) + next - 0x35fdc00 else code
    }

    private fun nextIndex(i: Int, forceU: Boolean = false): Int =
        if (i >= source.length) source.length else if (at(i, forceU) > 0xffff) i + 2 else i + 1

    fun current(forceU: Boolean = false): Int = at(pos, forceU)

    fun lookahead(): Int = at(nextIndex(pos))

    fun advance(forceU: Boolean = false) {
        pos = nextIndex(pos, forceU)
    }

    fun eat(char: Char): Boolean {
        if (current() != char.code) return false
        advance()
        return true
    }

    fun eatChars(first: Char, second: Char): Boolean {
        if (at(pos) != first.code) return false
        val next = nextIndex(pos)
        if (at(next) != second.code) return false
        pos = nextIndex(next)
        return true
    }

    // Pattern

    private fun pattern() {
        pos = 0
        lastIntValue = 0.0
        lastStringValue = ""
        lastAssertionIsQuantifiable = false
        numCapturingParens = 0
        maxBackReference = 0.0
        groupNames.clear()
        backReferenceNames.clear()
        branchId = null

        disjunction()

        if (pos != source.length) {
            if (eat(')')) raise("Unmatched ')'")
            if (eat(']') || eat('}')) raise("Lone quantifier brackets")
        }
        if (maxBackReference > numCapturingParens) raise("Invalid escape")
        for (name in backReferenceNames) {
            if (name !in groupNames) raise("Invalid named capture referenced")
        }
    }

    private fun disjunction() {
        val trackDisjunction = ecmaVersion >= 16
        val parent = branchId
        if (trackDisjunction) branchId = BranchId(parent)
        alternative()
        while (eat('|')) {
            if (trackDisjunction) branchId = BranchId(parent)
            alternative()
        }
        branchId = parent
        if (eatQuantifier(noError = true)) raise("Nothing to repeat")
        if (eat('{')) raise("Lone quantifier brackets")
    }

    private fun alternative() {
        while (pos < source.length && eatTerm()) {
            // Each term moves the position.
        }
    }

    private fun eatTerm(): Boolean {
        if (eatAssertion()) {
            if (lastAssertionIsQuantifiable && eatQuantifier() && switchU) raise("Invalid quantifier")
            return true
        }
        if (if (switchU) eatAtom() else eatExtendedAtom()) {
            eatQuantifier()
            return true
        }
        return false
    }

    private fun eatAssertion(): Boolean {
        val start = pos
        lastAssertionIsQuantifiable = false
        if (eat('^') || eat('$')) return true
        if (eat('\\')) {
            if (eat('B') || eat('b')) return true
            pos = start
        }
        if (eat('(') && eat('?')) {
            val lookbehind = ecmaVersion >= 9 && eat('<')
            if (eat('=') || eat('!')) {
                disjunction()
                if (!eat(')')) raise("Unterminated group")
                lastAssertionIsQuantifiable = !lookbehind
                return true
            }
        }
        pos = start
        return false
    }

    // Quantifiers

    private fun eatQuantifier(noError: Boolean = false): Boolean {
        if (!eat('*') && !eat('+') && !eat('?') && !eatBracedQuantifier(noError)) return false
        eat('?')
        return true
    }

    private fun eatBracedQuantifier(noError: Boolean): Boolean {
        val start = pos
        if (!eat('{')) return false
        if (eatDecimalDigits()) {
            val min = lastIntValue
            var max = -1.0
            if (eat(',') && eatDecimalDigits()) max = lastIntValue
            if (eat('}')) {
                if (max != -1.0 && max < min && !noError) raise("numbers out of order in {} quantifier")
                return true
            }
        }
        if (switchU && !noError) raise("Incomplete quantifier")
        pos = start
        return false
    }

    // Atoms

    private fun eatAtom(): Boolean =
        eatPatternCharacters() || eat('.') || eatReverseSolidusAtomEscape() || eatCharacterClass() || eatUncapturingGroup() ||
            eatCapturingGroup()

    private fun eatExtendedAtom(): Boolean =
        eat('.') || eatReverseSolidusAtomEscape() || eatCharacterClass() || eatUncapturingGroup() || eatCapturingGroup() ||
            eatInvalidBracedQuantifier() || eatExtendedPatternCharacter()

    private fun eatInvalidBracedQuantifier(): Boolean {
        if (eatBracedQuantifier(noError = true)) raise("Nothing to repeat")
        return false
    }

    private fun eatPatternCharacters(): Boolean {
        val start = pos
        while (current().let { it != END && !isSyntaxCharacter(it) }) advance()
        return pos != start
    }

    private fun eatExtendedPatternCharacter(): Boolean {
        val code = current()
        if (code == END || isOneOf(code, "$()*+.?[^|")) return false
        advance()
        return true
    }

    // Groups

    private fun eatUncapturingGroup(): Boolean {
        val start = pos
        if (eat('(')) {
            if (eat('?')) {
                if (ecmaVersion >= 16) modifiers()
                if (eat(':')) {
                    disjunction()
                    if (eat(')')) return true
                    raise("Unterminated group")
                }
            }
            pos = start
        }
        return false
    }

    private fun modifiers() {
        val addModifiers = eatModifiers()
        val hasHyphen = eat('-')
        if (hasDuplicate(addModifiers)) raise("Duplicate regular expression modifiers")
        if (hasHyphen) {
            val removeModifiers = eatModifiers()
            if (addModifiers.isEmpty() && removeModifiers.isEmpty() && current() == ':'.code) {
                raise("Invalid regular expression modifiers")
            }
            if (hasDuplicate(removeModifiers) || removeModifiers.any { it in addModifiers }) {
                raise("Duplicate regular expression modifiers")
            }
        }
    }

    private fun hasDuplicate(modifiers: String): Boolean = modifiers.indices.any { modifiers.indexOf(modifiers[it], it + 1) > -1 }

    private fun eatModifiers(): String {
        var modifiers = ""
        while (isOneOf(current(), "ims")) {
            modifiers += codePointToString(current())
            advance()
        }
        return modifiers
    }

    private fun eatCapturingGroup(): Boolean {
        if (!eat('(')) return false
        if (ecmaVersion >= 9) groupSpecifier() else if (current() == '?'.code) raise("Invalid group")
        disjunction()
        if (!eat(')')) raise("Unterminated group")
        numCapturingParens++
        return true
    }

    private fun groupSpecifier() {
        if (!eat('?')) return
        if (!eatGroupName()) raise("Invalid group")
        val branch = branchId
        val known = groupNames[lastStringValue]
        if (known == null) {
            groupNames[lastStringValue] = mutableListOf(branch)
            return
        }
        // Before ES2025 there are no branches, and a name may not be used twice.
        if (branch == null || known.any { it == null || !it.isSeparatedFrom(branch) }) raise("Duplicate capture group name")
        known.add(branch)
    }

    /** Eats `<name>` into `lastStringValue`. */
    private fun eatGroupName(): Boolean {
        lastStringValue = ""
        if (!eat('<')) return false
        if (eatIdentifierName() && eat('>')) return true
        raise("Invalid capture group name")
    }

    private fun eatIdentifierName(): Boolean {
        lastStringValue = ""
        if (!eatIdentifierCharacter { isIdentifierStart(it) || it == '$'.code || it == '_'.code }) return false
        lastStringValue += codePointToString(lastIntValue.toInt())
        while (eatIdentifierCharacter { isIdentifierChar(it) || it == 0x200c || it == 0x200d }) {
            lastStringValue += codePointToString(lastIntValue.toInt())
        }
        return true
    }

    /** Names take whole characters even without the `u` flag, since ES2020. */
    private inline fun eatIdentifierCharacter(isAllowed: (Int) -> Boolean): Boolean {
        val start = pos
        val forceU = ecmaVersion >= 11
        var code = current(forceU)
        advance(forceU)
        if (code == '\\'.code && eatUnicodeEscape(forceU)) code = lastIntValue.toInt()
        if (isAllowed(code)) {
            lastIntValue = code.toDouble()
            return true
        }
        pos = start
        return false
    }

    // Escapes

    private fun eatReverseSolidusAtomEscape(): Boolean {
        val start = pos
        if (eat('\\')) {
            if (eatAtomEscape()) return true
            pos = start
        }
        return false
    }

    private fun eatAtomEscape(): Boolean {
        if (eatBackReference() || eatCharacterClassEscape() != CharSet.NONE || eatCharacterEscape() || switchN && eatNamedBackReference()) {
            return true
        }
        // Make the same message as V8.
        if (switchU) raise(if (current() == 'c'.code) "Invalid unicode escape" else "Invalid escape")
        return false
    }

    private fun eatBackReference(): Boolean {
        val start = pos
        if (!eatDecimalEscape()) return false
        if (switchU) {
            // The groups are counted at the end of the pattern.
            if (lastIntValue > maxBackReference) maxBackReference = lastIntValue
            return true
        }
        if (lastIntValue <= numCapturingParens) return true
        pos = start
        return false
    }

    private fun eatDecimalEscape(): Boolean = current() in '1'.code..'9'.code && eatDecimalDigits()

    private fun eatNamedBackReference(): Boolean {
        if (!eat('k')) return false
        if (!eatGroupName()) raise("Invalid named reference")
        backReferenceNames.add(lastStringValue)
        return true
    }

    /** Eats an escape for one character into `lastIntValue`. */
    fun eatCharacterEscape(): Boolean =
        eatControlEscape() || eatControlLetterEscape() || eatZero() || eatHexEscapeSequence() || eatUnicodeEscape(forceU = false) ||
            !switchU && eatLegacyOctalEscape() || eatIdentityEscape()

    fun eatValue(value: Int): Boolean {
        lastIntValue = value.toDouble()
        advance()
        return true
    }

    private fun eatControlEscape(): Boolean = when (current()) {
        't'.code -> eatValue(0x09)
        'n'.code -> eatValue(0x0a)
        'v'.code -> eatValue(0x0b)
        'f'.code -> eatValue(0x0c)
        'r'.code -> eatValue(0x0d)
        else -> false
    }

    private fun eatControlLetterEscape(): Boolean {
        val start = pos
        if (eat('c')) {
            if (isControlLetter(current())) return eatValue(current() % 0x20)
            pos = start
        }
        return false
    }

    private fun eatZero(): Boolean = current() == '0'.code && !isDecimalDigit(lookahead()) && eatValue(0)

    private fun eatHexEscapeSequence(): Boolean {
        val start = pos
        if (eat('x')) {
            if (eatFixedHexDigits(2)) return true
            if (switchU) raise("Invalid escape")
            pos = start
        }
        return false
    }

    private fun eatUnicodeEscape(forceU: Boolean): Boolean {
        val start = pos
        val unicode = forceU || switchU
        if (!eat('u')) return false
        if (eatFixedHexDigits(4)) {
            val lead = lastIntValue.toInt()
            if (unicode && lead in 0xd800..0xdbff) {
                val leadSurrogateEnd = pos
                if (eat('\\') && eat('u') && eatFixedHexDigits(4)) {
                    val trail = lastIntValue.toInt()
                    if (trail in 0xdc00..0xdfff) {
                        lastIntValue = (lead - 0xd800) * 0x400 + (trail - 0xdc00) + 0x10000.toDouble()
                        return true
                    }
                }
                pos = leadSurrogateEnd
                lastIntValue = lead.toDouble()
            }
            return true
        }
        if (unicode && eat('{') && eatHexDigits() && eat('}') && lastIntValue <= 0x10ffff) return true
        if (unicode) raise("Invalid unicode escape")
        pos = start
        return false
    }

    private fun eatLegacyOctalEscape(): Boolean {
        if (!eatOctalDigit()) return false
        val n1 = lastIntValue
        if (eatOctalDigit()) {
            val n2 = lastIntValue
            lastIntValue = if (n1 <= 3 && eatOctalDigit()) n1 * 64 + n2 * 8 + lastIntValue else n1 * 8 + n2
        } else {
            lastIntValue = n1
        }
        return true
    }

    private fun eatIdentityEscape(): Boolean {
        val code = current()
        val allowed = if (switchU) isSyntaxCharacter(code) || code == '/'.code
        else code != END && code != 'c'.code && (!switchN || code != 'k'.code)
        return allowed && eatValue(code)
    }

    // Digits. The values are doubles because any number of digits may follow.

    private fun eatDigits(radix: Int): Boolean {
        val start = pos
        lastIntValue = 0.0
        while (true) {
            val digit = digitValue(current(), radix)
            if (digit < 0) break
            lastIntValue = radix * lastIntValue + digit
            advance()
        }
        return pos != start
    }

    private fun eatDecimalDigits(): Boolean = eatDigits(10)

    private fun eatHexDigits(): Boolean = eatDigits(16)

    private fun eatOctalDigit(): Boolean {
        val digit = digitValue(current(), 8)
        return digit >= 0 && eatValue(digit)
    }

    private fun eatFixedHexDigits(length: Int): Boolean {
        val start = pos
        lastIntValue = 0.0
        repeat(length) {
            val digit = digitValue(current(), 16)
            if (digit < 0) {
                pos = start
                return false
            }
            lastIntValue = 16 * lastIntValue + digit
            advance()
        }
        return true
    }
}

/** The value of a digit, or -1. */
private fun digitValue(code: Int, radix: Int): Int {
    val digit = when (code) {
        in '0'.code..'9'.code -> code - '0'.code
        in 'a'.code..'f'.code -> code - 'a'.code + 10
        in 'A'.code..'F'.code -> code - 'A'.code + 10
        else -> -1
    }
    return if (digit < radix) digit else -1
}

fun isOneOf(code: Int, chars: String): Boolean = code in 0..0xffff && code.toChar() in chars

private fun isSyntaxCharacter(code: Int): Boolean = isOneOf(code, "$()*+.?[\\]^{|}")

fun isControlLetter(code: Int): Boolean = code in 'A'.code..'Z'.code || code in 'a'.code..'z'.code

fun isDecimalDigit(code: Int): Boolean = code in '0'.code..'9'.code
