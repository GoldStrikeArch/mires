// The token context stack. It decides whether a slash starts a regular expression and whether a
// brace opens a block, without help from the parser.

package acorn

/** STAT and EXPR tell whether the bracket or function belongs to a statement or an expression. */
enum class TokContext(val isExpr: Boolean, val isFunction: Boolean = false, val isGenerator: Boolean = false) {
    BRACE_STAT(false),
    BRACE_EXPR(true),
    BRACE_TEMPLATE(false),
    PAREN_STAT(false),
    PAREN_EXPR(true),
    TEMPLATE(true),
    FUNCTION_STAT(false, isFunction = true),
    FUNCTION_EXPR(true, isFunction = true),
    GENERATOR_STAT(false, isFunction = true, isGenerator = true),
    GENERATOR_EXPR(true, isFunction = true, isGenerator = true),
}

fun Parser.curContext(): TokContext = context[context.size - 1]

fun Parser.overrideContext(tokenContext: TokContext) {
    context[context.size - 1] = tokenContext
}

private fun Parser.popContext(): TokContext = context.removeAt(context.size - 1)

private fun Parser.braceIsBlock(prevType: Token): Boolean {
    val parent = curContext()
    if (parent == TokContext.FUNCTION_EXPR || parent == TokContext.FUNCTION_STAT) return true
    if (prevType == Token.COLON && (parent == TokContext.BRACE_STAT || parent == TokContext.BRACE_EXPR)) return !parent.isExpr
    if (prevType == Token.RETURN || prevType == Token.NAME && exprAllowed) return hasLineBreakBeforeToken()
    return when (prevType) {
        Token.ELSE, Token.SEMI, Token.EOF, Token.PAREN_R, Token.ARROW -> true
        Token.BRACE_L -> parent == TokContext.BRACE_STAT
        Token.VAR, Token.CONST, Token.NAME -> false
        else -> !exprAllowed
    }
}

private fun Parser.inGeneratorContext(): Boolean {
    for (i in context.size - 1 downTo 1) {
        if (context[i].isFunction) return context[i].isGenerator
    }
    return false
}

private fun Parser.isFunctionExpression(prevType: Token): Boolean =
    prevType.beforeExpr && prevType != Token.ELSE &&
        !(prevType == Token.SEMI && curContext() != TokContext.PAREN_STAT) &&
        !(prevType == Token.RETURN && hasLineBreakBeforeToken()) &&
        !((prevType == Token.COLON || prevType == Token.BRACE_L) && curContext() == TokContext.BRACE_STAT)

fun Parser.updateContext(prevType: Token) {
    val afterDot = prevType == Token.DOT || prevType == Token.QUESTION_DOT
    if (afterDot && type.keyword != null) {
        exprAllowed = false
        return
    }
    when (type) {
        Token.PAREN_R, Token.BRACE_R -> {
            if (context.size == 1) {
                exprAllowed = true
                return
            }
            var out = popContext()
            if (out == TokContext.BRACE_STAT && curContext().isFunction) out = popContext()
            exprAllowed = !out.isExpr
        }
        Token.BRACE_L -> {
            context.add(if (braceIsBlock(prevType)) TokContext.BRACE_STAT else TokContext.BRACE_EXPR)
            exprAllowed = true
        }
        Token.DOLLAR_BRACE_L -> {
            context.add(TokContext.BRACE_TEMPLATE)
            exprAllowed = true
        }
        Token.PAREN_L -> {
            val statementParens = prevType == Token.IF || prevType == Token.FOR || prevType == Token.WITH || prevType == Token.WHILE
            context.add(if (statementParens) TokContext.PAREN_STAT else TokContext.PAREN_EXPR)
            exprAllowed = true
        }
        // Whether an expression may follow stays as it was.
        Token.INC_DEC -> {}
        Token.FUNCTION, Token.CLASS -> {
            context.add(if (isFunctionExpression(prevType)) TokContext.FUNCTION_EXPR else TokContext.FUNCTION_STAT)
            exprAllowed = false
        }
        Token.COLON -> {
            if (curContext().isFunction) popContext()
            exprAllowed = true
        }
        Token.BACK_QUOTE -> {
            if (curContext() == TokContext.TEMPLATE) popContext() else context.add(TokContext.TEMPLATE)
            exprAllowed = false
        }
        Token.STAR -> {
            if (prevType == Token.FUNCTION) {
                overrideContext(if (curContext() == TokContext.FUNCTION_EXPR) TokContext.GENERATOR_EXPR else TokContext.GENERATOR_STAT)
            }
            exprAllowed = true
        }
        Token.NAME -> {
            exprAllowed = ecmaVersion >= 6 && !afterDot &&
                (value == "of" && !exprAllowed || value == "yield" && inGeneratorContext())
        }
        else -> exprAllowed = type.beforeExpr
    }
}
