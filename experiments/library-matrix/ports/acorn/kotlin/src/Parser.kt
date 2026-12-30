// The parser state and the helpers every part of the grammar shares. The grammar itself is a set of
// extension functions, one file per concern.

package acorn

class Options(
    /** The edition: 3, 5, 6 for ES2015 and so on. */
    val ecmaVersion: Int,
    val inModule: Boolean,
    val locations: Boolean,
    val ranges: Boolean,
    val comments: Boolean,
)

class Comment(val isBlock: Boolean, val text: String, val start: Int, val end: Int, val loc: SourceLocation?, val range: Range?)

class SyntaxError(override val message: String, val pos: Int, val loc: Position, val raisedAt: Int) : Exception(message)

enum class LabelKind { LOOP, SWITCH }

/** `name` is null for the label a loop or switch statement sets itself. */
class Label(val name: String?, var kind: LabelKind?, var statementStart: Int = -1)

/** Positions of what is valid in a pattern or in an expression but not in both, or -1. */
class DestructuringErrors {
    var shorthandAssign = -1
    var trailingComma = -1
    var parenthesizedAssign = -1
    var parenthesizedBind = -1
    var doubleProto = -1

    val hasExpressionErrors: Boolean get() = shorthandAssign >= 0 || doubleProto >= 0
}

/** Whether `in` ends the expression, as in the head of a `for` loop. */
enum class ForInit { NO, YES, AWAIT }

private val whitespace = Regex("(?:[\\n\\r\\u2028\\u2029]\\s*(:?-->.*)?|\\s|\\/\\/.*|<!--.*|\\/\\*[^]*?\\*\\/)*")
private val moduleWhitespace = Regex("(?:\\s|\\/\\/.*|\\/\\*[^]*?\\*\\/)*")
private val stringLiteral = Regex("(?:'((?:\\\\[^]|[^'\\\\])*?)'|\"((?:\\\\[^]|[^\"\\\\])*?)\")")

class Parser(val options: Options, val input: String) {
    val ecmaVersion = options.ecmaVersion
    val inModule = options.inModule
    val keywords = Token.keywords(ecmaVersion, inModule)
    val reservedWords = ReservedWords(ecmaVersion, inModule)
    private val skipWhitespace = if (inModule) moduleWhitespace else whitespace

    var pos = 0
    var curLine = 1
    var lineStart = 0

    /** Whether the last word had an escape in it. */
    var containsEsc = false

    // The current token. `value` is the text of a word, operator, string or template element, and
    // `literal` the value of a number, string or regular expression.
    var type = Token.EOF
    var value: String? = null
    var literal: LiteralValue = NullValue
    var start = 0
    var end = 0
    var startLoc = curPosition()
    var endLoc = startLoc

    // The previous token.
    var lastTokStart = 0
    var lastTokEnd = 0
    var lastTokStartLoc: Position? = null
    var lastTokEndLoc: Position? = null

    /** Tells a regular expression from a division, and a block from an object. */
    val context = mutableListOf(TokContext.BRACE_STAT)
    var exprAllowed = true
    var inTemplateElement = false

    var strict = inModule || strictDirective(0)

    /** Where a parenthesis or a name could start an arrow function. */
    var potentialArrowAt = -1
    var potentialArrowInForAwait = false
    var statementStart = -1

    // Where `yield`, `await` and the identifier `await` were seen, or 0, for the functions they turn
    // out to be parameters of.
    var yieldPos = 0
    var awaitPos = 0
    var awaitIdentPos = 0

    var labels = mutableListOf<Label>()

    /** Exported names without a declaration so far, with their positions. */
    val undefinedExports = LinkedHashMap<String, Int>()
    val scopeStack = mutableListOf<Scope>()
    val privateNameStack = mutableListOf<PrivateNames>()
    val comments = mutableListOf<Comment>()

    init {
        if (ecmaVersion >= 14 && input.startsWith("#!")) skipLineComment(2)
        enterScope(SCOPE_TOP)
    }

    fun parse(): Program {
        val start = start
        val startLoc = startLoc
        nextToken()
        return parseTopLevel(start, startLoc)
    }

    // Characters

    fun codeAt(index: Int): Int = if (index < input.length) input[index].code else END

    fun fullCodeAt(index: Int): Int {
        val code = codeAt(index)
        if (code <= 0xd7ff || code >= 0xdc00) return code
        val next = codeAt(index + 1)
        return if (next <= 0xdbff || next >= 0xe000) code else (code shl 10) + next - 0x35fdc00
    }

    /** The end of the white space and comments at `index`, for looking ahead. */
    fun skipSpaceFrom(index: Int): Int = index + skipWhitespace.matchAt(input, index)!!.value.length

    fun hasLineBreak(from: Int, to: Int): Boolean = lineBreak.containsMatchIn(input.substring(from, to))

    // Nodes

    fun curPosition(): Position? = if (options.locations) Position(curLine, pos - lineStart) else null

    fun <T : Node> finishNode(node: T, start: Int, startLoc: Position?): T = finishNodeAt(node, start, startLoc, lastTokEnd, lastTokEndLoc)

    fun <T : Node> finishNodeAt(node: T, start: Int, startLoc: Position?, end: Int, endLoc: Position?): T {
        node.start = start
        node.end = end
        if (startLoc != null && endLoc != null) node.loc = SourceLocation(startLoc, endLoc)
        if (options.ranges) node.range = Range(start, end)
        return node
    }

    // Errors

    fun raise(pos: Int, message: String): Nothing {
        val loc = lineInfo(input, pos)
        throw SyntaxError("$message (${loc.line}:${loc.column})", pos, loc, this.pos)
    }

    fun unexpected(pos: Int = start): Nothing = raise(pos, "Unexpected token")

    // Tokens

    fun eat(type: Token): Boolean {
        if (this.type != type) return false
        next()
        return true
    }

    fun expect(type: Token) {
        if (!eat(type)) unexpected()
    }

    fun isContextual(name: String): Boolean = type == Token.NAME && value == name && !containsEsc

    fun eatContextual(name: String): Boolean {
        if (!isContextual(name)) return false
        next()
        return true
    }

    fun expectContextual(name: String) {
        if (!eatContextual(name)) unexpected()
    }

    fun hasLineBreakBeforeToken(): Boolean = hasLineBreak(lastTokEnd, start)

    fun canInsertSemicolon(): Boolean = type == Token.EOF || type == Token.BRACE_R || hasLineBreakBeforeToken()

    fun semicolon() {
        if (!eat(Token.SEMI) && !canInsertSemicolon()) unexpected()
    }

    /** Whether a list ends after a trailing comma; also eats the closing token. */
    fun afterTrailingComma(close: Token): Boolean = eat(close)

    // Destructuring errors

    fun checkPatternErrors(errors: DestructuringErrors, isAssign: Boolean) {
        if (errors.trailingComma > -1) raise(errors.trailingComma, "Comma is not permitted after the rest element")
        val parens = if (isAssign) errors.parenthesizedAssign else errors.parenthesizedBind
        if (parens > -1) raise(parens, if (isAssign) "Assigning to rvalue" else "Parenthesized pattern")
    }

    fun checkExpressionErrors(errors: DestructuringErrors) {
        if (errors.shorthandAssign >= 0) {
            raise(errors.shorthandAssign, "Shorthand property assignments are valid only in destructuring patterns")
        }
        if (errors.doubleProto >= 0) raise(errors.doubleProto, "Redefinition of __proto__ property")
    }

    fun checkYieldAwaitInDefaultParams() {
        if (yieldPos != 0 && (awaitPos == 0 || yieldPos < awaitPos)) raise(yieldPos, "Yield expression cannot be a default value")
        if (awaitPos != 0) raise(awaitPos, "Await expression cannot be a default value")
    }

    // Directives

    /** Whether a `"use strict"` directive is in the prologue at `from`. */
    fun strictDirective(from: Int): Boolean {
        if (ecmaVersion < 5) return false
        var start = from
        while (true) {
            start = skipSpaceFrom(start)
            val match = stringLiteral.matchAt(input, start) ?: return false
            val end = start + match.value.length
            if (input.substring(start + 1, end - 1) == "use strict") return endsDirective(end)
            start = skipSpaceFrom(end)
            if (codeAt(start) == ';'.code) start++
        }
    }

    /** Whether the text after a directive's string cannot continue the expression. */
    private fun endsDirective(stringEnd: Int): Boolean {
        val end = skipSpaceFrom(stringEnd)
        if (end == input.length) return true
        val after = codeAt(end + 1)
        return when (val next = input[end]) {
            ';', '}' -> true
            '(', '`', '.', '[', '/', '*', '%', '<', '>', '=', ',', '?', '^', '&' -> false
            '+', '-' -> after == next.code && hasLineBreak(stringEnd, end)
            '!' -> after != '='.code && hasLineBreak(stringEnd, end)
            'i' -> !isKeywordOperatorAt(end) && hasLineBreak(stringEnd, end)
            else -> hasLineBreak(stringEnd, end)
        }
    }

    /** Whether `in` or `instanceof` is at `pos`. */
    private fun isKeywordOperatorAt(pos: Int): Boolean {
        var end = pos + 1
        val stop = minOf(input.length, pos + 11)
        while (end < stop) {
            val code = fullCodeAt(end)
            if (!isIdentifierChar(code)) break
            end += if (code <= 0xffff) 1 else 2
        }
        if (codeAt(end) == '\\'.code) return false
        return end == pos + 2 && input.startsWith("in", pos) || end == pos + 10 && input.startsWith("instanceof", pos)
    }
}
