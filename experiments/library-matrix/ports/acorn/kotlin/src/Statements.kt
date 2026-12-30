// Statements.

package acorn

/**
 * The statement whose single-statement body is being parsed. BLOCK is a statement list, where
 * declarations are allowed, and OTHER a loop, `with`, or a label inside one of the others.
 */
enum class StatementContext { BLOCK, IF, LABEL, OTHER }

fun Parser.parseTopLevel(start: Int, startLoc: Position?): Program {
    val exports = mutableSetOf<String>()
    val body = mutableListOf<Node>()
    while (type != Token.EOF) body.add(parseStatement(StatementContext.BLOCK, exports))
    if (inModule) {
        for ((name, pos) in undefinedExports) raise(pos, "Export '$name' is not defined")
    }
    adaptDirectivePrologue(body)
    next()
    return finishNode(Program(if (inModule) "module" else "script", body), start, startLoc)
}

/** `exports` holds the names exported so far, at the top level only. */
fun Parser.parseStatement(context: StatementContext, exports: MutableSet<String>? = null): Node {
    val start = start
    val startLoc = startLoc
    statementStart = start
    val isBody = context != StatementContext.BLOCK
    if (isLet(isBody)) return parseVarStatement(start, startLoc, "let", isBody)
    return when (type) {
        Token.BREAK, Token.CONTINUE -> parseBreakContinueStatement(start, startLoc)
        Token.DEBUGGER -> {
            next()
            semicolon()
            finishNode(DebuggerStatement(), start, startLoc)
        }
        Token.DO -> parseDoStatement(start, startLoc)
        Token.FOR -> parseForStatement(start, startLoc)
        Token.FUNCTION -> {
            val allowed = context == StatementContext.BLOCK || !strict && context != StatementContext.OTHER
            if (!allowed && ecmaVersion >= 6) unexpected()
            parseFunctionStatement(start, startLoc, isAsync = false, isDeclaration = !isBody)
        }
        Token.CLASS -> {
            if (isBody) unexpected()
            parseClassDeclaration(start, startLoc, nullableId = false)
        }
        Token.IF -> parseIfStatement(start, startLoc)
        Token.RETURN -> parseReturnStatement(start, startLoc)
        Token.SWITCH -> parseSwitchStatement(start, startLoc)
        Token.THROW -> parseThrowStatement(start, startLoc)
        Token.TRY -> parseTryStatement(start, startLoc)
        Token.CONST, Token.VAR -> parseVarStatement(start, startLoc, value!!, isBody)
        Token.WHILE -> parseWhileStatement(start, startLoc)
        Token.WITH -> parseWithStatement(start, startLoc)
        Token.BRACE_L -> parseBlock(start, startLoc)
        Token.SEMI -> {
            next()
            finishNode(EmptyStatement(), start, startLoc)
        }
        Token.EXPORT, Token.IMPORT -> parseModuleStatement(start, startLoc, exports)
        else -> parseOtherStatement(start, startLoc, context)
    }
}

private fun Parser.parseModuleStatement(start: Int, startLoc: Position?, exports: MutableSet<String>?): Node {
    if (ecmaVersion > 10 && type == Token.IMPORT) {
        val next = codeAt(skipSpaceFrom(pos))
        if (next == '('.code || next == '.'.code) return parseExpressionStatement(start, startLoc, parseExpression())
    }
    if (exports == null) raise(start, "'import' and 'export' may only appear at the top level")
    if (!inModule) raise(start, "'import' and 'export' may appear only with 'sourceType: module'")
    return if (type == Token.IMPORT) parseImport(start, startLoc) else parseExport(start, startLoc, exports)
}

/** Parses the statements that start with a name or an expression. */
private fun Parser.parseOtherStatement(start: Int, startLoc: Position?, context: StatementContext): Node {
    val isBody = context != StatementContext.BLOCK
    if (isAsyncFunction()) {
        if (isBody) unexpected()
        next()
        return parseFunctionStatement(start, startLoc, isAsync = true, isDeclaration = true)
    }
    val usingKind = usingKind(isFor = false)
    if (usingKind != null) {
        if (!allowUsing) {
            raise(start, "Using declaration cannot appear in the top level when source type is `script` or in the bare case statement")
        }
        if (isBody) raise(start, "Using declaration is not allowed in single-statement positions")
        if (usingKind == "await using") {
            if (!canAwait) raise(start, "Await using cannot appear outside of async function")
            next()
        }
        next()
        val declarations = parseVar(isFor = false, usingKind)
        semicolon()
        return finishNode(VariableDeclaration(usingKind, declarations), start, startLoc)
    }
    val startsWithName = type == Token.NAME
    val expression = parseExpression()
    if (startsWithName && expression is Identifier && eat(Token.COLON)) return parseLabeledStatement(start, startLoc, expression, context)
    return parseExpressionStatement(start, startLoc, expression)
}

private fun Parser.parseBreakContinueStatement(start: Int, startLoc: Position?): Node {
    val isBreak = type == Token.BREAK
    next()
    var label: Identifier? = null
    if (!eat(Token.SEMI) && !canInsertSemicolon()) {
        if (type != Token.NAME) unexpected()
        label = parseIdent()
        semicolon()
    }
    val hasTarget = labels.any {
        if (label == null) it.kind != null && (isBreak || it.kind == LabelKind.LOOP)
        else it.name == label.name && (isBreak || it.kind == LabelKind.LOOP)
    }
    if (!hasTarget) raise(start, if (isBreak) "Unsyntactic break" else "Unsyntactic continue")
    return finishNode(if (isBreak) BreakStatement(label) else ContinueStatement(label), start, startLoc)
}

private fun Parser.parseDoStatement(start: Int, startLoc: Position?): Node {
    next()
    labels.add(Label(null, LabelKind.LOOP))
    val body = parseStatement(StatementContext.OTHER)
    labels.removeAt(labels.size - 1)
    expect(Token.WHILE)
    val test = parseParenExpression()
    if (ecmaVersion >= 6) eat(Token.SEMI) else semicolon()
    return finishNode(DoWhileStatement(body, test), start, startLoc)
}

private fun Parser.parseIfStatement(start: Int, startLoc: Position?): Node {
    next()
    val test = parseParenExpression()
    val consequent = parseStatement(StatementContext.IF)
    val alternate = if (eat(Token.ELSE)) parseStatement(StatementContext.IF) else null
    return finishNode(IfStatement(test, consequent, alternate), start, startLoc)
}

private fun Parser.parseReturnStatement(start: Int, startLoc: Position?): Node {
    if (!inFunction) raise(start, "'return' outside of function")
    next()
    var argument: Node? = null
    if (!eat(Token.SEMI) && !canInsertSemicolon()) {
        argument = parseExpression()
        semicolon()
    }
    return finishNode(ReturnStatement(argument), start, startLoc)
}

private fun Parser.parseSwitchStatement(start: Int, startLoc: Position?): Node {
    next()
    val discriminant = parseParenExpression()
    val cases = mutableListOf<Node>()
    expect(Token.BRACE_L)
    labels.add(Label(null, LabelKind.SWITCH))
    enterScope(SCOPE_SWITCH)
    var sawDefault = false
    while (type != Token.BRACE_R) {
        val caseStart = this.start
        val caseStartLoc = this.startLoc
        val isCase = type == Token.CASE
        if (!isCase && type != Token.DEFAULT) unexpected()
        next()
        var test: Node? = null
        if (isCase) {
            test = parseExpression()
        } else {
            if (sawDefault) raise(lastTokStart, "Multiple default clauses")
            sawDefault = true
        }
        expect(Token.COLON)
        val consequent = mutableListOf<Node>()
        while (type != Token.BRACE_R && type != Token.CASE && type != Token.DEFAULT) {
            consequent.add(parseStatement(StatementContext.BLOCK))
        }
        cases.add(finishNode(SwitchCase(test, consequent), caseStart, caseStartLoc))
    }
    exitScope()
    next()
    labels.removeAt(labels.size - 1)
    return finishNode(SwitchStatement(discriminant, cases), start, startLoc)
}

private fun Parser.parseThrowStatement(start: Int, startLoc: Position?): Node {
    next()
    if (hasLineBreakBeforeToken()) raise(lastTokEnd, "Illegal newline after throw")
    val argument = parseExpression()
    semicolon()
    return finishNode(ThrowStatement(argument), start, startLoc)
}

private fun Parser.parseTryStatement(start: Int, startLoc: Position?): Node {
    next()
    val block = parseBlock(this.start, this.startLoc)
    val handler = if (type == Token.CATCH) parseCatchClause() else null
    val finalizer = if (eat(Token.FINALLY)) parseBlock(this.start, this.startLoc) else null
    if (handler == null && finalizer == null) raise(start, "Missing catch or finally clause")
    return finishNode(TryStatement(block, handler, finalizer), start, startLoc)
}

private fun Parser.parseCatchClause(): Node {
    val start = start
    val startLoc = startLoc
    next()
    var param: Node? = null
    if (eat(Token.PAREN_L)) {
        param = parseBindingAtom()
        val isSimple = param is Identifier
        enterScope(if (isSimple) SCOPE_SIMPLE_CATCH else 0)
        checkLValPattern(param, if (isSimple) Binding.SIMPLE_CATCH else Binding.LEXICAL)
        expect(Token.PAREN_R)
    } else {
        if (ecmaVersion < 10) unexpected()
        enterScope(0)
    }
    val body = parseBlock(this.start, this.startLoc, createsScope = false)
    exitScope()
    return finishNode(CatchClause(param, body), start, startLoc)
}

private fun Parser.parseWhileStatement(start: Int, startLoc: Position?): Node {
    next()
    val test = parseParenExpression()
    labels.add(Label(null, LabelKind.LOOP))
    val body = parseStatement(StatementContext.OTHER)
    labels.removeAt(labels.size - 1)
    return finishNode(WhileStatement(test, body), start, startLoc)
}

private fun Parser.parseWithStatement(start: Int, startLoc: Position?): Node {
    if (strict) raise(start, "'with' in strict mode")
    next()
    val target = parseParenExpression()
    val body = parseStatement(StatementContext.OTHER)
    return finishNode(WithStatement(target, body), start, startLoc)
}

private fun Parser.parseLabeledStatement(start: Int, startLoc: Position?, label: Identifier, context: StatementContext): Node {
    if (labels.any { it.name == label.name }) raise(label.start, "Label '${label.name}' is already declared")
    val kind = if (type.isLoop) LabelKind.LOOP else if (type == Token.SWITCH) LabelKind.SWITCH else null
    for (i in labels.size - 1 downTo 0) {
        val outer = labels[i]
        if (outer.statementStart != start) break
        // Labels in a row all name the statement after the last one.
        outer.statementStart = this.start
        outer.kind = kind
    }
    labels.add(Label(label.name, kind, this.start))
    val isPlain = context == StatementContext.BLOCK || context == StatementContext.LABEL
    val body = parseStatement(if (isPlain) StatementContext.LABEL else StatementContext.OTHER)
    labels.removeAt(labels.size - 1)
    return finishNode(LabeledStatement(label, body), start, startLoc)
}

private fun Parser.parseExpressionStatement(start: Int, startLoc: Position?, expression: Node): Node {
    semicolon()
    return finishNode(ExpressionStatement(expression), start, startLoc)
}

/** `exitStrict` ends the strict mode of a function body before the token after it is read. */
fun Parser.parseBlock(start: Int, startLoc: Position?, createsScope: Boolean = true, exitStrict: Boolean = false): BlockStatement {
    val body = mutableListOf<Node>()
    expect(Token.BRACE_L)
    if (createsScope) enterScope(0)
    while (type != Token.BRACE_R) body.add(parseStatement(StatementContext.BLOCK))
    if (exitStrict) strict = false
    next()
    if (createsScope) exitScope()
    return finishNode(BlockStatement(body), start, startLoc)
}

/** Parses `static { .. }` after its opening brace. */
fun Parser.parseClassStaticBlock(start: Int, startLoc: Position?): StaticBlock {
    val body = mutableListOf<Node>()
    val oldLabels = labels
    labels = mutableListOf()
    enterScope(SCOPE_CLASS_STATIC_BLOCK or SCOPE_SUPER)
    while (type != Token.BRACE_R) body.add(parseStatement(StatementContext.BLOCK))
    next()
    exitScope()
    labels = oldLabels
    return finishNode(StaticBlock(body), start, startLoc)
}

private fun Parser.parseFunctionStatement(start: Int, startLoc: Position?, isAsync: Boolean, isDeclaration: Boolean): Node {
    next()
    return parseFunction(start, startLoc, if (isDeclaration) FunctionKind.DECLARATION else FunctionKind.HANGING, isAsync)
}

/** Marks the leading string statements of a program or function body as directives. */
fun Parser.adaptDirectivePrologue(statements: List<Node>) {
    if (ecmaVersion < 5) return
    for (statement in statements) {
        val literal = (statement as? ExpressionStatement)?.expression as? Literal ?: return
        // A parenthesized string starts after its statement.
        if (literal.value !is StringValue || literal.start != statement.start) return
        statement.directive = literal.raw.substring(1, literal.raw.length - 1)
    }
}
