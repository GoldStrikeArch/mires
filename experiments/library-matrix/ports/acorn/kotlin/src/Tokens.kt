// Token types.

package acorn

/**
 * `beforeExpr` tells that an expression may follow, so that a slash starts a regular expression.
 * `startsExpr` tells that the token can start an expression, or continue one like the inside of a
 * string. `binop` is the precedence of a binary operator.
 */
enum class Token(
    val keyword: String? = null,
    val beforeExpr: Boolean = false,
    val startsExpr: Boolean = false,
    val isLoop: Boolean = false,
    val isAssign: Boolean = false,
    val prefix: Boolean = false,
    val binop: Int? = null,
) {
    NUM(startsExpr = true),
    REGEXP(startsExpr = true),
    STRING(startsExpr = true),
    NAME(startsExpr = true),
    PRIVATE_ID(startsExpr = true),
    EOF,

    BRACKET_L(beforeExpr = true, startsExpr = true),
    BRACKET_R,
    BRACE_L(beforeExpr = true, startsExpr = true),
    BRACE_R,
    PAREN_L(beforeExpr = true, startsExpr = true),
    PAREN_R,
    COMMA(beforeExpr = true),
    SEMI(beforeExpr = true),
    COLON(beforeExpr = true),
    DOT,
    QUESTION(beforeExpr = true),
    QUESTION_DOT,
    ARROW(beforeExpr = true),
    TEMPLATE,
    INVALID_TEMPLATE,
    ELLIPSIS(beforeExpr = true),
    BACK_QUOTE(startsExpr = true),
    DOLLAR_BRACE_L(beforeExpr = true, startsExpr = true),

    EQ(beforeExpr = true, isAssign = true),
    ASSIGN(beforeExpr = true, isAssign = true),
    INC_DEC(startsExpr = true, prefix = true),
    PREFIX(beforeExpr = true, startsExpr = true, prefix = true),
    LOGICAL_OR(beforeExpr = true, binop = 1),
    LOGICAL_AND(beforeExpr = true, binop = 2),
    BITWISE_OR(beforeExpr = true, binop = 3),
    BITWISE_XOR(beforeExpr = true, binop = 4),
    BITWISE_AND(beforeExpr = true, binop = 5),
    EQUALITY(beforeExpr = true, binop = 6),
    RELATIONAL(beforeExpr = true, binop = 7),
    BIT_SHIFT(beforeExpr = true, binop = 8),
    PLUS_MIN(beforeExpr = true, startsExpr = true, prefix = true, binop = 9),
    MODULO(beforeExpr = true, binop = 10),
    STAR(beforeExpr = true, binop = 10),
    SLASH(beforeExpr = true, binop = 10),
    STAR_STAR(beforeExpr = true),
    COALESCE(beforeExpr = true, binop = 1),

    BREAK("break"),
    CASE("case", beforeExpr = true),
    CATCH("catch"),
    CONTINUE("continue"),
    DEBUGGER("debugger"),
    DEFAULT("default", beforeExpr = true),
    DO("do", isLoop = true, beforeExpr = true),
    ELSE("else", beforeExpr = true),
    FINALLY("finally"),
    FOR("for", isLoop = true),
    FUNCTION("function", startsExpr = true),
    IF("if"),
    RETURN("return", beforeExpr = true),
    SWITCH("switch"),
    THROW("throw", beforeExpr = true),
    TRY("try"),
    VAR("var"),
    CONST("const"),
    WHILE("while", isLoop = true),
    WITH("with"),
    NEW("new", beforeExpr = true, startsExpr = true),
    THIS("this", startsExpr = true),
    SUPER("super", startsExpr = true),
    CLASS("class", startsExpr = true),
    EXTENDS("extends", beforeExpr = true),
    EXPORT("export"),
    IMPORT("import", startsExpr = true),
    NULL("null", startsExpr = true),
    TRUE("true", startsExpr = true),
    FALSE("false", startsExpr = true),
    IN("in", beforeExpr = true, binop = 7),
    INSTANCEOF("instanceof", beforeExpr = true, binop = 7),
    TYPEOF("typeof", beforeExpr = true, prefix = true, startsExpr = true),
    VOID("void", beforeExpr = true, prefix = true, startsExpr = true),
    DELETE("delete", beforeExpr = true, prefix = true, startsExpr = true);

    companion object {
        private val byKeyword = entries.mapNotNull { token -> token.keyword?.let { it to token } }.toMap()
        private val keywords = byKeyword.keys.toSet()
        private val es5Only = keywords - setOf("const", "class", "extends", "export", "import", "super")
        private val es5Module = es5Only + setOf("export", "import")

        fun ofKeyword(word: String): Token = byKeyword.getValue(word)

        /** The keywords of an edition. */
        fun keywords(ecmaVersion: Int, inModule: Boolean): Set<String> = when {
            ecmaVersion >= 6 -> keywords
            inModule -> es5Module
            else -> es5Only
        }
    }
}
