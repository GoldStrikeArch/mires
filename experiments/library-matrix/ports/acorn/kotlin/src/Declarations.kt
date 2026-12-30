// Variable declarations, and the `for` statements that may start with one.

package acorn

// Looking ahead

/** The end of the identifier-like word at `start`. */
private fun Parser.wordEnd(start: Int): Int {
    var end = start
    while (true) {
        val code = fullCodeAt(end)
        if (end != start && !isIdentifierChar(code)) return end
        end += if (code <= 0xffff) 1 else 2
    }
}

private fun isWordPart(code: Int): Boolean = isIdentifierChar(code) || code == '\\'.code

/**
 * Whether `let` starts a declaration. `isBody` is set in single-statement positions, where only
 * `let [` is certainly not an identifier.
 */
fun Parser.isLet(isBody: Boolean = false): Boolean {
    if (ecmaVersion < 6 || !isContextual("let")) return false
    val next = skipSpaceFrom(pos)
    val code = fullCodeAt(next)
    if (code == '['.code || code == '\\'.code) return true
    if (isBody) return false
    if (code == '{'.code) return true
    if (!isIdentifierStart(code)) return false
    val end = wordEnd(next)
    if (codeAt(end) == '\\'.code) return true
    val word = input.substring(next, end)
    return word != "in" && word != "instanceof"
}

/** Whether `async` is followed by `function` on the same line. */
fun Parser.isAsyncFunction(): Boolean {
    if (ecmaVersion < 8 || !isContextual("async")) return false
    val next = skipSpaceFrom(pos)
    return !hasLineBreak(pos, next) && input.startsWith("function", next) && !isWordPart(fullCodeAt(next + 8))
}

private fun Parser.isUsingKeyword(isAwaitUsing: Boolean, isFor: Boolean): Boolean {
    if (ecmaVersion < 17 || !isContextual(if (isAwaitUsing) "await" else "using")) return false
    var next = skipSpaceFrom(pos)
    if (hasLineBreak(pos, next)) return false
    if (isAwaitUsing) {
        val usingEnd = next + 5
        if (!input.startsWith("using", next) || usingEnd == input.length || isWordPart(fullCodeAt(usingEnd))) return false
        next = skipSpaceFrom(usingEnd)
        if (hasLineBreak(usingEnd, next)) return false
    }
    val code = fullCodeAt(next)
    if (!isIdentifierStart(code) && code != '\\'.code) return false
    val end = wordEnd(next)
    if (codeAt(end) == '\\'.code) return true
    val word = input.substring(next, end)
    if (isFor && !isAwaitUsing && word == "of") {
        val afterOf = skipSpaceFrom(end)
        val following = codeAt(afterOf + 1)
        return codeAt(afterOf) == '='.code && following != '='.code && following != '>'.code
    }
    return word != "in" && word != "instanceof"
}

/** The kind of the `using` or `await using` declaration that starts here, if one does. */
fun Parser.usingKind(isFor: Boolean): String? = when {
    isUsingKeyword(false, isFor) -> "using"
    isUsingKeyword(true, isFor) -> "await using"
    else -> null
}

private fun Parser.isOf(): Boolean = ecmaVersion >= 6 && isContextual("of")

private fun isUsing(kind: String): Boolean = kind == "using" || kind == "await using"

// Declarations

fun Parser.parseVarStatement(start: Int, startLoc: Position?, kind: String, isBody: Boolean): Node {
    if (isBody && kind != "var") unexpected()
    next()
    val declarations = parseVar(isFor = false, kind)
    semicolon()
    return finishNode(VariableDeclaration(kind, declarations), start, startLoc)
}

/** Parses the declarators after the keyword. */
fun Parser.parseVar(isFor: Boolean, kind: String): List<VariableDeclarator> {
    val declarations = mutableListOf<VariableDeclarator>()
    while (true) {
        val start = start
        val startLoc = startLoc
        val id = if (isUsing(kind)) parseIdent(liberal = false) else parseBindingAtom()
        checkLValPattern(id, if (kind == "var") Binding.VAR else Binding.LEXICAL)
        var init: Node? = null
        if (eat(Token.EQ)) {
            init = parseMaybeAssign(if (isFor) ForInit.YES else ForInit.NO)
        } else if (id !is Identifier || kind != "var" && kind != "let") {
            if (!(isFor && (type == Token.IN || isOf()))) {
                raise(
                    lastTokEnd,
                    if (id is Identifier) "Missing initializer in $kind declaration"
                    else "Complex binding patterns require an initialization value",
                )
            }
        }
        declarations.add(finishNode(VariableDeclarator(id, init), start, startLoc))
        if (!eat(Token.COMMA)) return declarations
    }
}

// Loops

/** Tells apart `for (init; test; update)`, `for (left in right)` and `for (left of right)`. */
fun Parser.parseForStatement(start: Int, startLoc: Position?): Node {
    next()
    val awaitAt = if (ecmaVersion >= 9 && canAwait && eatContextual("await")) lastTokStart else -1
    labels.add(Label(null, LabelKind.LOOP))
    enterScope(0)
    expect(Token.PAREN_L)
    if (type == Token.SEMI) {
        if (awaitAt > -1) unexpected(awaitAt)
        return parseFor(start, startLoc, null)
    }
    val initStart = this.start
    val initStartLoc = this.startLoc
    val isLet = isLet()
    if (type == Token.VAR || type == Token.CONST || isLet) {
        val kind = if (isLet) "let" else value!!
        next()
        return parseForAfterDeclaration(start, startLoc, initStart, initStartLoc, kind, awaitAt)
    }
    val startsWithLet = isContextual("let")
    val usingKind = usingKind(isFor = true)
    if (usingKind != null) {
        next()
        if (usingKind == "await using") {
            if (!canAwait) raise(this.start, "Await using cannot appear outside of async function")
            next()
        }
        return parseForAfterDeclaration(start, startLoc, initStart, initStartLoc, usingKind, awaitAt)
    }
    val containsEsc = containsEsc
    val errors = DestructuringErrors()
    val init = if (awaitAt > -1) parseExprSubscripts(errors, ForInit.AWAIT) else parseExpression(ForInit.YES, errors)
    val isForOf = type != Token.IN && isOf()
    if (type == Token.IN || isForOf) {
        if (awaitAt > -1) {
            if (type == Token.IN) unexpected(awaitAt)
        } else if (isForOf && ecmaVersion >= 8) {
            // `for (async of` could start an arrow function.
            if (init.start == initStart && !containsEsc && init is Identifier && init.name == "async") unexpected()
        }
        if (startsWithLet && isForOf) raise(init.start, "The left-hand side of a for-of loop may not start with 'let'.")
        val left = toAssignable(init, false, errors)
        checkLValPattern(left)
        return parseForIn(start, startLoc, left, awaitAt > -1)
    }
    checkExpressionErrors(errors)
    if (awaitAt > -1) unexpected(awaitAt)
    return parseFor(start, startLoc, init)
}

private fun Parser.parseForAfterDeclaration(
    start: Int,
    startLoc: Position?,
    initStart: Int,
    initStartLoc: Position?,
    kind: String,
    awaitAt: Int,
): Node {
    val declarations = parseVar(isFor = true, kind)
    val init = finishNode(VariableDeclaration(kind, declarations), initStart, initStartLoc)
    if ((type == Token.IN || isOf()) && declarations.size == 1) {
        if (type == Token.IN) {
            if (isUsing(kind) && declarations[0].init == null) raise(this.start, "Using declaration is not allowed in for-in loops")
            if (awaitAt > -1) unexpected(awaitAt)
        }
        return parseForIn(start, startLoc, init, awaitAt > -1)
    }
    if (awaitAt > -1) unexpected(awaitAt)
    return parseFor(start, startLoc, init)
}

private fun Parser.parseFor(start: Int, startLoc: Position?, init: Node?): Node {
    expect(Token.SEMI)
    val test = if (type == Token.SEMI) null else parseExpression()
    expect(Token.SEMI)
    val update = if (type == Token.PAREN_R) null else parseExpression()
    expect(Token.PAREN_R)
    val body = parseLoopBody()
    return finishNode(ForStatement(init, test, update, body), start, startLoc)
}

private fun Parser.parseLoopBody(): Node {
    val body = parseStatement(StatementContext.OTHER)
    exitScope()
    labels.removeAt(labels.size - 1)
    return body
}

private fun Parser.parseForIn(start: Int, startLoc: Position?, init: Node, isAwait: Boolean): Node {
    val isForIn = type == Token.IN
    next()
    if (init is VariableDeclaration && init.declarations[0].init != null) {
        // ES2017 allows `for (var name = value in object)` in sloppy mode.
        val allowed = isForIn && ecmaVersion >= 8 && !strict && init.kind == "var" && init.declarations[0].id is Identifier
        if (!allowed) {
            raise(init.start, "${if (isForIn) "for-in" else "for-of"} loop variable declaration may not have an initializer")
        }
    }
    val right = if (isForIn) parseExpression() else parseMaybeAssign()
    expect(Token.PAREN_R)
    val body = parseLoopBody()
    return finishNode(if (isForIn) ForInStatement(init, right, body) else ForOfStatement(isAwait, init, right, body), start, startLoc)
}
